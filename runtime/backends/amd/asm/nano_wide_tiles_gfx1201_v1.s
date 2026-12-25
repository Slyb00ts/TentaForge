// =============================================================================
// File: nano_wide_tiles_gfx1201_v1.s
// Description: Nano Q6_K and Q8_0 products of four matrix rows and up to sixteen token rows a wave over unmodified blocks.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_wide_tiles_gfx1201_v1.s
// =============================================================================

        .text
        // weights, inputs, output, turns of 256 columns, GGUF type, indexed lane table
        // tile records, tiles, 2^32 / tiles rounded up, bytes between output rows
        // a record: weight bytes, output bytes, live token rows, 0, sixteen 16-bit input offsets in KiB
        // type bit 31 stores (16 * tanh(max(sum, 0) / 16))^2 instead of the row sum
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_mov_b32 s98, ttmp9
        v_lshlrev_b32 v1, 2, v0
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Ldone
        s_mul_hi_u32 s99, s98, s17
        s_cmp_eq_u32 s16, 1
        s_cselect_b32 s99, s98, s99
        s_mul_i32 s100, s99, s16
        s_sub_u32 s98, s98, s100
        s_lshl_b32 s98, s98, 6
        s_add_u32 s14, s14, s98
        s_addc_u32 s15, s15, 0
        s_load_dwordx16 s[20:35], s[14:15], 0x0
        s_lshr_b32 s101, s11, 31
        s_and_b32 s11, s11, 0x7fffffff
        s_mov_b32 s76, 0x76543210
        s_mov_b32 s77, 0xfedcba98
        s_mov_b32 s78, 0xffff0000
        s_mov_b32 s79, 0xff00ff00
        s_mov_b32 s80, 0xf0f0f0f0
        s_mov_b32 s81, 0xcccccccc
        s_mov_b32 s82, 0xaaaaaaaa
        s_wait_kmcnt 0x0
        s_add_u32 s4, s4, s20
        s_addc_u32 s5, s5, 0
        s_add_u32 s8, s8, s21
        s_addc_u32 s9, s9, 0
        s_lshl_b32 s99, s99, 2
        s_lshl_b32 s98, s99, 2
        s_add_u32 s8, s8, s98
        s_addc_u32 s9, s9, 0
        s_cmp_gt_u32 s22, 8
        s_cbranch_scc1 .Lwide
        s_and_b32 s98, s24, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s36, s6, s98
        s_addc_u32 s37, s7, 0
        s_lshr_b32 s98, s24, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s38, s6, s98
        s_addc_u32 s39, s7, 0
        s_and_b32 s98, s25, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s40, s6, s98
        s_addc_u32 s41, s7, 0
        s_lshr_b32 s98, s25, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s42, s6, s98
        s_addc_u32 s43, s7, 0
        s_and_b32 s98, s26, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s44, s6, s98
        s_addc_u32 s45, s7, 0
        s_lshr_b32 s98, s26, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s46, s6, s98
        s_addc_u32 s47, s7, 0
        s_and_b32 s98, s27, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s48, s6, s98
        s_addc_u32 s49, s7, 0
        s_lshr_b32 s98, s27, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s50, s6, s98
        s_addc_u32 s51, s7, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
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
        s_cmp_eq_u32 s11, 14
        s_cbranch_scc1 .Ltype14x8
        s_cmp_eq_u32 s11, 8
        s_cbranch_scc1 .Ltype8x8
        s_branch .Ldone
.Ltype14x8:
        s_mul_i32 s96, s10, 210
        s_mul_i32 s98, s96, s99
        s_add_u32 s68, s4, s98
        s_addc_u32 s69, s5, 0
        s_add_u32 s70, s68, s96
        s_addc_u32 s71, s69, 0
        s_add_u32 s72, s70, s96
        s_addc_u32 s73, s71, 0
        s_add_u32 s74, s72, s96
        s_addc_u32 s75, s73, 0
        s_mov_b32 s84, 0x000f000f
        s_mov_b32 s85, 0x00f000f0
        s_mov_b32 s86, 0xe420e420
        s_mov_b32 s87, 0xd600d600
        s_mov_b32 s88, 0x00300030
        s_mov_b32 s89, 0x03000300
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s96, v3
        v_and_b32 v4, 3, v0
        v_mov_b32 v2, v0
        v_lshrrev_b32 v5, 4, v0
        v_lshl_add_u32 v5, v4, 1, v5
        v_add_u32 v5, v3, v5
        v_mov_b32 v4, 0x80000000
.Lturn14x8:
        global_load_sbyte v88, v5, s[68:69] offset:192
        global_load_sbyte v89, v5, s[68:69] offset:200
        global_load_ushort v15, v3, s[68:69] offset:208
        global_load_ubyte v64, v2, s[68:69]
        global_load_ubyte v65, v2, s[68:69] offset:32
        global_load_ubyte v66, v2, s[68:69] offset:64
        global_load_ubyte v67, v2, s[68:69] offset:96
        global_load_ubyte v68, v2, s[68:69] offset:128
        global_load_ubyte v69, v2, s[68:69] offset:160
        global_load_ubyte v70, v2, s[70:71]
        global_load_ubyte v71, v2, s[70:71] offset:32
        global_load_ubyte v72, v2, s[70:71] offset:64
        global_load_ubyte v73, v2, s[70:71] offset:96
        global_load_ubyte v74, v2, s[70:71] offset:128
        global_load_ubyte v75, v2, s[70:71] offset:160
        global_load_ubyte v76, v2, s[72:73]
        global_load_ubyte v77, v2, s[72:73] offset:32
        global_load_ubyte v78, v2, s[72:73] offset:64
        global_load_ubyte v79, v2, s[72:73] offset:96
        global_load_ubyte v80, v2, s[72:73] offset:128
        global_load_ubyte v81, v2, s[72:73] offset:160
        global_load_ubyte v82, v2, s[74:75]
        global_load_ubyte v83, v2, s[74:75] offset:32
        global_load_ubyte v84, v2, s[74:75] offset:64
        global_load_ubyte v85, v2, s[74:75] offset:96
        global_load_ubyte v86, v2, s[74:75] offset:128
        global_load_ubyte v87, v2, s[74:75] offset:160
        global_load_dword v48, v1, s[36:37]
        global_load_dword v49, v1, s[38:39]
        global_load_dword v50, v1, s[40:41]
        global_load_dword v51, v1, s[42:43]
        global_load_dword v52, v1, s[44:45]
        global_load_dword v53, v1, s[46:47]
        global_load_dword v54, v1, s[48:49]
        global_load_dword v55, v1, s[50:51]
        global_load_dword v56, v1, s[36:37] offset:128
        global_load_dword v57, v1, s[38:39] offset:128
        global_load_dword v58, v1, s[40:41] offset:128
        global_load_dword v59, v1, s[42:43] offset:128
        global_load_dword v60, v1, s[44:45] offset:128
        global_load_dword v61, v1, s[46:47] offset:128
        global_load_dword v62, v1, s[48:49] offset:128
        global_load_dword v63, v1, s[50:51] offset:128
        s_wait_loadcnt 0x28
        v_cvt_f32_f16 v15, v15
        v_cvt_f32_i32 v88, v88
        v_mul_f32 v88, v88, v15
        v_cvt_f32_i32 v89, v89
        v_mul_f32 v89, v89, v15
        s_wait_loadcnt 0x22
        v_lshl_or_b32 v12, v65, 16, v64
        v_mul_u32_u24 v13, 0x00040010, v68
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v64, v12, s84, v14
        v_pk_add_f16 v64, v64, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v65, v12, s85, v14
        v_pk_add_f16 v65, v65, s87
        v_lshl_or_b32 v12, v67, 16, v66
        v_mul_u32_u24 v13, 0x00040010, v69
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v66, v12, s84, v14
        v_pk_add_f16 v66, v66, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v67, v12, s85, v14
        v_pk_add_f16 v67, v67, s87
        s_wait_loadcnt 0x1c
        v_lshl_or_b32 v12, v71, 16, v70
        v_mul_u32_u24 v13, 0x00040010, v74
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v70, v12, s84, v14
        v_pk_add_f16 v70, v70, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v71, v12, s85, v14
        v_pk_add_f16 v71, v71, s87
        v_lshl_or_b32 v12, v73, 16, v72
        v_mul_u32_u24 v13, 0x00040010, v75
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v72, v12, s84, v14
        v_pk_add_f16 v72, v72, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v73, v12, s85, v14
        v_pk_add_f16 v73, v73, s87
        s_wait_loadcnt 0x16
        v_lshl_or_b32 v12, v77, 16, v76
        v_mul_u32_u24 v13, 0x00040010, v80
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v76, v12, s84, v14
        v_pk_add_f16 v76, v76, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v77, v12, s85, v14
        v_pk_add_f16 v77, v77, s87
        v_lshl_or_b32 v12, v79, 16, v78
        v_mul_u32_u24 v13, 0x00040010, v81
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v78, v12, s84, v14
        v_pk_add_f16 v78, v78, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v79, v12, s85, v14
        v_pk_add_f16 v79, v79, s87
        s_wait_loadcnt 0x10
        v_lshl_or_b32 v12, v83, 16, v82
        v_mul_u32_u24 v13, 0x00040010, v86
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v82, v12, s84, v14
        v_pk_add_f16 v82, v82, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v83, v12, s85, v14
        v_pk_add_f16 v83, v83, s87
        v_lshl_or_b32 v12, v85, 16, v84
        v_mul_u32_u24 v13, 0x00040010, v87
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v84, v12, s84, v14
        v_pk_add_f16 v84, v84, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v85, v12, s85, v14
        v_pk_add_f16 v85, v85, s87
        v_fma_mix_f32_e64_dpp v8, v88, v64, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v88, v70, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v88, v76, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v88, v82, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[36:37] offset:256
        global_load_dword v49, v1, s[38:39] offset:256
        global_load_dword v50, v1, s[40:41] offset:256
        global_load_dword v51, v1, s[42:43] offset:256
        global_load_dword v52, v1, s[44:45] offset:256
        global_load_dword v53, v1, s[46:47] offset:256
        global_load_dword v54, v1, s[48:49] offset:256
        global_load_dword v55, v1, s[50:51] offset:256
        v_fma_mix_f32_e64_dpp v8, v88, v64, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v88, v70, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v88, v76, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v88, v82, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[36:37] offset:384
        global_load_dword v57, v1, s[38:39] offset:384
        global_load_dword v58, v1, s[40:41] offset:384
        global_load_dword v59, v1, s[42:43] offset:384
        global_load_dword v60, v1, s[44:45] offset:384
        global_load_dword v61, v1, s[46:47] offset:384
        global_load_dword v62, v1, s[48:49] offset:384
        global_load_dword v63, v1, s[50:51] offset:384
        v_fma_mix_f32_e64_dpp v8, v88, v65, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v88, v71, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v88, v77, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v88, v83, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[36:37] offset:512
        global_load_dword v49, v1, s[38:39] offset:512
        global_load_dword v50, v1, s[40:41] offset:512
        global_load_dword v51, v1, s[42:43] offset:512
        global_load_dword v52, v1, s[44:45] offset:512
        global_load_dword v53, v1, s[46:47] offset:512
        global_load_dword v54, v1, s[48:49] offset:512
        global_load_dword v55, v1, s[50:51] offset:512
        v_fma_mix_f32_e64_dpp v8, v88, v65, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v88, v71, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v88, v77, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v88, v83, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[36:37] offset:640
        global_load_dword v57, v1, s[38:39] offset:640
        global_load_dword v58, v1, s[40:41] offset:640
        global_load_dword v59, v1, s[42:43] offset:640
        global_load_dword v60, v1, s[44:45] offset:640
        global_load_dword v61, v1, s[46:47] offset:640
        global_load_dword v62, v1, s[48:49] offset:640
        global_load_dword v63, v1, s[50:51] offset:640
        v_fma_mix_f32_e64_dpp v8, v89, v66, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v89, v72, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v89, v78, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v89, v84, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[36:37] offset:768
        global_load_dword v49, v1, s[38:39] offset:768
        global_load_dword v50, v1, s[40:41] offset:768
        global_load_dword v51, v1, s[42:43] offset:768
        global_load_dword v52, v1, s[44:45] offset:768
        global_load_dword v53, v1, s[46:47] offset:768
        global_load_dword v54, v1, s[48:49] offset:768
        global_load_dword v55, v1, s[50:51] offset:768
        v_fma_mix_f32_e64_dpp v8, v89, v66, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v89, v72, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v89, v78, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v89, v84, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[36:37] offset:896
        global_load_dword v57, v1, s[38:39] offset:896
        global_load_dword v58, v1, s[40:41] offset:896
        global_load_dword v59, v1, s[42:43] offset:896
        global_load_dword v60, v1, s[44:45] offset:896
        global_load_dword v61, v1, s[46:47] offset:896
        global_load_dword v62, v1, s[48:49] offset:896
        global_load_dword v63, v1, s[50:51] offset:896
        v_fma_mix_f32_e64_dpp v8, v89, v67, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v89, v73, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v89, v79, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v89, v85, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        v_fma_mix_f32_e64_dpp v8, v89, v67, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v89, v73, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v89, v79, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v89, v85, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        v_add_u32 v5, 210, v5
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 210, v2
        v_add_u32 v3, 210, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn14x8
        s_branch .Lreduce8
.Ltype8x8:
        s_mul_i32 s96, s10, 272
        s_mul_i32 s98, s96, s99
        s_add_u32 s68, s4, s98
        s_addc_u32 s69, s5, 0
        s_add_u32 s70, s68, s96
        s_addc_u32 s71, s69, 0
        s_add_u32 s72, s70, s96
        s_addc_u32 s73, s71, 0
        s_add_u32 s74, s72, s96
        s_addc_u32 s75, s73, 0
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s96, v3
        v_and_b32 v4, 3, v0
        v_mul_u32_u24 v4, 34, v4
        v_add_u32 v3, v3, v4
        v_mov_b32 v2, v0
.Lturn8x8:
        global_load_ushort v12, v3, s[68:69]
        global_load_ushort v13, v3, s[68:69] offset:136
        global_load_sbyte v64, v2, s[68:69] offset:2
        global_load_sbyte v65, v2, s[70:71] offset:2
        global_load_sbyte v66, v2, s[72:73] offset:2
        global_load_sbyte v67, v2, s[74:75] offset:2
        global_load_sbyte v68, v2, s[68:69] offset:36
        global_load_sbyte v69, v2, s[70:71] offset:36
        global_load_sbyte v70, v2, s[72:73] offset:36
        global_load_sbyte v71, v2, s[74:75] offset:36
        global_load_sbyte v72, v2, s[68:69] offset:70
        global_load_sbyte v73, v2, s[70:71] offset:70
        global_load_sbyte v74, v2, s[72:73] offset:70
        global_load_sbyte v75, v2, s[74:75] offset:70
        global_load_sbyte v76, v2, s[68:69] offset:104
        global_load_sbyte v77, v2, s[70:71] offset:104
        global_load_sbyte v78, v2, s[72:73] offset:104
        global_load_sbyte v79, v2, s[74:75] offset:104
        global_load_dword v48, v1, s[36:37]
        global_load_dword v49, v1, s[38:39]
        global_load_dword v50, v1, s[40:41]
        global_load_dword v51, v1, s[42:43]
        global_load_dword v52, v1, s[44:45]
        global_load_dword v53, v1, s[46:47]
        global_load_dword v54, v1, s[48:49]
        global_load_dword v55, v1, s[50:51]
        global_load_dword v56, v1, s[36:37] offset:128
        global_load_dword v57, v1, s[38:39] offset:128
        global_load_dword v58, v1, s[40:41] offset:128
        global_load_dword v59, v1, s[42:43] offset:128
        global_load_dword v60, v1, s[44:45] offset:128
        global_load_dword v61, v1, s[46:47] offset:128
        global_load_dword v62, v1, s[48:49] offset:128
        global_load_dword v63, v1, s[50:51] offset:128
        s_wait_loadcnt 0x20
        v_cvt_f32_f16 v12, v12
        v_cvt_f32_f16 v13, v13
        s_wait_loadcnt 0x1c
        v_cvt_f32_i32 v8, v64
        v_cvt_f32_i32 v9, v65
        v_cvt_f32_i32 v10, v66
        v_cvt_f32_i32 v11, v67
        v_mul_f32_dpp v8, v12, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v12, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v12, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v12, v11 row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[36:37] offset:256
        global_load_dword v49, v1, s[38:39] offset:256
        global_load_dword v50, v1, s[40:41] offset:256
        global_load_dword v51, v1, s[42:43] offset:256
        global_load_dword v52, v1, s[44:45] offset:256
        global_load_dword v53, v1, s[46:47] offset:256
        global_load_dword v54, v1, s[48:49] offset:256
        global_load_dword v55, v1, s[50:51] offset:256
        global_load_sbyte v80, v2, s[68:69] offset:138
        global_load_sbyte v81, v2, s[70:71] offset:138
        global_load_sbyte v82, v2, s[72:73] offset:138
        global_load_sbyte v83, v2, s[74:75] offset:138
        global_load_sbyte v84, v2, s[68:69] offset:172
        global_load_sbyte v85, v2, s[70:71] offset:172
        global_load_sbyte v86, v2, s[72:73] offset:172
        global_load_sbyte v87, v2, s[74:75] offset:172
        global_load_sbyte v88, v2, s[68:69] offset:206
        global_load_sbyte v89, v2, s[70:71] offset:206
        global_load_sbyte v90, v2, s[72:73] offset:206
        global_load_sbyte v91, v2, s[74:75] offset:206
        global_load_sbyte v92, v2, s[68:69] offset:240
        global_load_sbyte v93, v2, s[70:71] offset:240
        global_load_sbyte v94, v2, s[72:73] offset:240
        global_load_sbyte v95, v2, s[74:75] offset:240
        v_cvt_f32_i32 v8, v68
        v_cvt_f32_i32 v9, v69
        v_cvt_f32_i32 v10, v70
        v_cvt_f32_i32 v11, v71
        v_mul_f32_dpp v8, v12, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v12, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v12, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v12, v11 row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x18
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[36:37] offset:384
        global_load_dword v57, v1, s[38:39] offset:384
        global_load_dword v58, v1, s[40:41] offset:384
        global_load_dword v59, v1, s[42:43] offset:384
        global_load_dword v60, v1, s[44:45] offset:384
        global_load_dword v61, v1, s[46:47] offset:384
        global_load_dword v62, v1, s[48:49] offset:384
        global_load_dword v63, v1, s[50:51] offset:384
        v_cvt_f32_i32 v8, v72
        v_cvt_f32_i32 v9, v73
        v_cvt_f32_i32 v10, v74
        v_cvt_f32_i32 v11, v75
        v_mul_f32_dpp v8, v12, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v12, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v12, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v12, v11 row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x18
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[36:37] offset:512
        global_load_dword v49, v1, s[38:39] offset:512
        global_load_dword v50, v1, s[40:41] offset:512
        global_load_dword v51, v1, s[42:43] offset:512
        global_load_dword v52, v1, s[44:45] offset:512
        global_load_dword v53, v1, s[46:47] offset:512
        global_load_dword v54, v1, s[48:49] offset:512
        global_load_dword v55, v1, s[50:51] offset:512
        v_cvt_f32_i32 v8, v76
        v_cvt_f32_i32 v9, v77
        v_cvt_f32_i32 v10, v78
        v_cvt_f32_i32 v11, v79
        v_mul_f32_dpp v8, v12, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v12, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v12, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v12, v11 row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[36:37] offset:640
        global_load_dword v57, v1, s[38:39] offset:640
        global_load_dword v58, v1, s[40:41] offset:640
        global_load_dword v59, v1, s[42:43] offset:640
        global_load_dword v60, v1, s[44:45] offset:640
        global_load_dword v61, v1, s[46:47] offset:640
        global_load_dword v62, v1, s[48:49] offset:640
        global_load_dword v63, v1, s[50:51] offset:640
        v_cvt_f32_i32 v8, v80
        v_cvt_f32_i32 v9, v81
        v_cvt_f32_i32 v10, v82
        v_cvt_f32_i32 v11, v83
        v_mul_f32_dpp v8, v13, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v13, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v13, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v13, v11 row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[36:37] offset:768
        global_load_dword v49, v1, s[38:39] offset:768
        global_load_dword v50, v1, s[40:41] offset:768
        global_load_dword v51, v1, s[42:43] offset:768
        global_load_dword v52, v1, s[44:45] offset:768
        global_load_dword v53, v1, s[46:47] offset:768
        global_load_dword v54, v1, s[48:49] offset:768
        global_load_dword v55, v1, s[50:51] offset:768
        v_cvt_f32_i32 v8, v84
        v_cvt_f32_i32 v9, v85
        v_cvt_f32_i32 v10, v86
        v_cvt_f32_i32 v11, v87
        v_mul_f32_dpp v8, v13, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v13, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v13, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v13, v11 row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[36:37] offset:896
        global_load_dword v57, v1, s[38:39] offset:896
        global_load_dword v58, v1, s[40:41] offset:896
        global_load_dword v59, v1, s[42:43] offset:896
        global_load_dword v60, v1, s[44:45] offset:896
        global_load_dword v61, v1, s[46:47] offset:896
        global_load_dword v62, v1, s[48:49] offset:896
        global_load_dword v63, v1, s[50:51] offset:896
        v_cvt_f32_i32 v8, v88
        v_cvt_f32_i32 v9, v89
        v_cvt_f32_i32 v10, v90
        v_cvt_f32_i32 v11, v91
        v_mul_f32_dpp v8, v13, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v13, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v13, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v13, v11 row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        v_cvt_f32_i32 v8, v92
        v_cvt_f32_i32 v9, v93
        v_cvt_f32_i32 v10, v94
        v_cvt_f32_i32 v11, v95
        v_mul_f32_dpp v8, v13, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v13, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v13, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v13, v11 row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 272, v2
        v_add_u32 v3, 272, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn8x8
        s_branch .Lreduce8
.Lreduce8:
        v_cndmask_b32 v12, v32, v16, s78
        v_cndmask_b32 v16, v16, v32, s78
        v_cndmask_b32 v13, v33, v17, s78
        v_cndmask_b32 v17, v17, v33, s78
        v_cndmask_b32 v14, v34, v18, s78
        v_cndmask_b32 v18, v18, v34, s78
        v_cndmask_b32 v15, v35, v19, s78
        v_cndmask_b32 v19, v19, v35, s78
        v_permlanex16_b32 v12, v12, s76, s77
        v_permlanex16_b32 v13, v13, s76, s77
        v_permlanex16_b32 v14, v14, s76, s77
        v_permlanex16_b32 v15, v15, s76, s77
        v_dual_add_f32 v16, v16, v12 :: v_dual_add_f32 v17, v17, v13
        v_dual_add_f32 v18, v18, v14 :: v_dual_add_f32 v19, v19, v15
        v_cndmask_b32 v12, v36, v20, s78
        v_cndmask_b32 v20, v20, v36, s78
        v_cndmask_b32 v13, v37, v21, s78
        v_cndmask_b32 v21, v21, v37, s78
        v_cndmask_b32 v14, v38, v22, s78
        v_cndmask_b32 v22, v22, v38, s78
        v_cndmask_b32 v15, v39, v23, s78
        v_cndmask_b32 v23, v23, v39, s78
        v_permlanex16_b32 v12, v12, s76, s77
        v_permlanex16_b32 v13, v13, s76, s77
        v_permlanex16_b32 v14, v14, s76, s77
        v_permlanex16_b32 v15, v15, s76, s77
        v_dual_add_f32 v20, v20, v12 :: v_dual_add_f32 v21, v21, v13
        v_dual_add_f32 v22, v22, v14 :: v_dual_add_f32 v23, v23, v15
        v_cndmask_b32 v12, v40, v24, s78
        v_cndmask_b32 v24, v24, v40, s78
        v_cndmask_b32 v13, v41, v25, s78
        v_cndmask_b32 v25, v25, v41, s78
        v_cndmask_b32 v14, v42, v26, s78
        v_cndmask_b32 v26, v26, v42, s78
        v_cndmask_b32 v15, v43, v27, s78
        v_cndmask_b32 v27, v27, v43, s78
        v_permlanex16_b32 v12, v12, s76, s77
        v_permlanex16_b32 v13, v13, s76, s77
        v_permlanex16_b32 v14, v14, s76, s77
        v_permlanex16_b32 v15, v15, s76, s77
        v_dual_add_f32 v24, v24, v12 :: v_dual_add_f32 v25, v25, v13
        v_dual_add_f32 v26, v26, v14 :: v_dual_add_f32 v27, v27, v15
        v_cndmask_b32 v12, v44, v28, s78
        v_cndmask_b32 v28, v28, v44, s78
        v_cndmask_b32 v13, v45, v29, s78
        v_cndmask_b32 v29, v29, v45, s78
        v_cndmask_b32 v14, v46, v30, s78
        v_cndmask_b32 v30, v30, v46, s78
        v_cndmask_b32 v15, v47, v31, s78
        v_cndmask_b32 v31, v31, v47, s78
        v_permlanex16_b32 v12, v12, s76, s77
        v_permlanex16_b32 v13, v13, s76, s77
        v_permlanex16_b32 v14, v14, s76, s77
        v_permlanex16_b32 v15, v15, s76, s77
        v_dual_add_f32 v28, v28, v12 :: v_dual_add_f32 v29, v29, v13
        v_dual_add_f32 v30, v30, v14 :: v_dual_add_f32 v31, v31, v15
        v_add_f32_dpp v16, v16, v16 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v24, v24, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v25, v25, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v26, v26, v26 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v27, v27, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v28, v28, v28 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v29, v29, v29 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v30, v30, v30 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v31, v31, v31 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v24, s79
        v_cndmask_b32 v17, v17, v25, s79
        v_cndmask_b32 v18, v18, v26, s79
        v_cndmask_b32 v19, v19, v27, s79
        v_cndmask_b32 v20, v20, v28, s79
        v_cndmask_b32 v21, v21, v29, s79
        v_cndmask_b32 v22, v22, v30, s79
        v_cndmask_b32 v23, v23, v31, s79
        v_add_f32_dpp v16, v16, v16 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v20, s80
        v_cndmask_b32 v17, v17, v21, s80
        v_cndmask_b32 v18, v18, v22, s80
        v_cndmask_b32 v19, v19, v23, s80
        v_add_f32_dpp v16, v16, v16 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v18, s81
        v_cndmask_b32 v17, v17, v19, s81
        v_add_f32_dpp v16, v16, v16 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v17, s82
        s_cmp_eq_u32 s101, 0
        s_cbranch_scc1 .Lstore8
        v_mov_b32 v4, 0
        v_maximum_f32 v16, v16, v4
        v_mul_f32 v5, 0x3d800000, v16
        v_mul_f32 v8, 0xc038aa3b, v5
        v_exp_f32 v8, v8
        v_mul_f32 v6, v5, v5
        v_mov_b32 v7, 0x3cb327a4
        v_fma_f32 v7, v7, v6, 0xbd5d0dd1
        v_sub_f32 v9, 1.0, v8
        v_add_f32 v10, 1.0, v8
        v_rcp_f32 v10, v10
        v_fma_f32 v7, v7, v6, 0x3e088889
        v_fma_f32 v7, v7, v6, 0xbeaaaaab
        v_fma_f32 v7, v7, v6, 1.0
        v_mul_f32 v7, v7, v5
        v_mul_f32 v11, v9, v10
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v5
        v_cndmask_b32 v16, v11, v7, vcc_lo
        v_mul_f32 v16, 0x41800000, v16
        v_mul_f32 v16, v16, v16
.Lstore8:
        v_and_b32 v4, 3, v0
        v_lshlrev_b32 v4, 2, v4
        v_lshrrev_b32 v5, 2, v0
        v_mul_u32_u24 v6, s18, v5
        v_add_u32 v6, v4, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_and_saveexec_b32 s98, vcc_lo
        global_store_dword v6, v16, s[8:9]
        s_wait_storecnt 0x0
        s_branch .Ldone
.Lwide:
        s_and_b32 s98, s24, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s36, s6, s98
        s_addc_u32 s37, s7, 0
        s_lshr_b32 s98, s24, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s38, s6, s98
        s_addc_u32 s39, s7, 0
        s_and_b32 s98, s25, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s40, s6, s98
        s_addc_u32 s41, s7, 0
        s_lshr_b32 s98, s25, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s42, s6, s98
        s_addc_u32 s43, s7, 0
        s_and_b32 s98, s26, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s44, s6, s98
        s_addc_u32 s45, s7, 0
        s_lshr_b32 s98, s26, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s46, s6, s98
        s_addc_u32 s47, s7, 0
        s_and_b32 s98, s27, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s48, s6, s98
        s_addc_u32 s49, s7, 0
        s_lshr_b32 s98, s27, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s50, s6, s98
        s_addc_u32 s51, s7, 0
        s_and_b32 s98, s28, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s52, s6, s98
        s_addc_u32 s53, s7, 0
        s_lshr_b32 s98, s28, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s54, s6, s98
        s_addc_u32 s55, s7, 0
        s_and_b32 s98, s29, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s56, s6, s98
        s_addc_u32 s57, s7, 0
        s_lshr_b32 s98, s29, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s58, s6, s98
        s_addc_u32 s59, s7, 0
        s_and_b32 s98, s30, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s60, s6, s98
        s_addc_u32 s61, s7, 0
        s_lshr_b32 s98, s30, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s62, s6, s98
        s_addc_u32 s63, s7, 0
        s_and_b32 s98, s31, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s64, s6, s98
        s_addc_u32 s65, s7, 0
        s_lshr_b32 s98, s31, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s66, s6, s98
        s_addc_u32 s67, s7, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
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
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mov_b32 v52, 0
        v_mov_b32 v53, 0
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        v_mov_b32 v56, 0
        v_mov_b32 v57, 0
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        v_mov_b32 v60, 0
        v_mov_b32 v61, 0
        v_mov_b32 v62, 0
        v_mov_b32 v63, 0
        v_mov_b32 v64, 0
        v_mov_b32 v65, 0
        v_mov_b32 v66, 0
        v_mov_b32 v67, 0
        v_mov_b32 v68, 0
        v_mov_b32 v69, 0
        v_mov_b32 v70, 0
        v_mov_b32 v71, 0
        v_mov_b32 v72, 0
        v_mov_b32 v73, 0
        v_mov_b32 v74, 0
        v_mov_b32 v75, 0
        v_mov_b32 v76, 0
        v_mov_b32 v77, 0
        v_mov_b32 v78, 0
        v_mov_b32 v79, 0
        s_cmp_eq_u32 s11, 14
        s_cbranch_scc1 .Ltype14x16
        s_cmp_eq_u32 s11, 8
        s_cbranch_scc1 .Ltype8x16
        s_branch .Ldone
.Ltype14x16:
        s_mul_i32 s96, s10, 210
        s_mul_i32 s98, s96, s99
        s_add_u32 s68, s4, s98
        s_addc_u32 s69, s5, 0
        s_add_u32 s70, s68, s96
        s_addc_u32 s71, s69, 0
        s_add_u32 s72, s70, s96
        s_addc_u32 s73, s71, 0
        s_add_u32 s74, s72, s96
        s_addc_u32 s75, s73, 0
        s_mov_b32 s84, 0x000f000f
        s_mov_b32 s85, 0x00f000f0
        s_mov_b32 s86, 0xe420e420
        s_mov_b32 s87, 0xd600d600
        s_mov_b32 s88, 0x00300030
        s_mov_b32 s89, 0x03000300
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s96, v3
        v_and_b32 v4, 3, v0
        v_mov_b32 v2, v0
        v_lshrrev_b32 v5, 4, v0
        v_lshl_add_u32 v5, v4, 1, v5
        v_add_u32 v5, v3, v5
        v_mov_b32 v4, 0x80000000
.Lturn14x16:
        global_load_sbyte v136, v5, s[68:69] offset:192
        global_load_sbyte v137, v5, s[68:69] offset:200
        global_load_ushort v15, v3, s[68:69] offset:208
        global_load_ubyte v112, v2, s[68:69]
        global_load_ubyte v113, v2, s[68:69] offset:32
        global_load_ubyte v114, v2, s[68:69] offset:64
        global_load_ubyte v115, v2, s[68:69] offset:96
        global_load_ubyte v116, v2, s[68:69] offset:128
        global_load_ubyte v117, v2, s[68:69] offset:160
        global_load_ubyte v118, v2, s[70:71]
        global_load_ubyte v119, v2, s[70:71] offset:32
        global_load_ubyte v120, v2, s[70:71] offset:64
        global_load_ubyte v121, v2, s[70:71] offset:96
        global_load_ubyte v122, v2, s[70:71] offset:128
        global_load_ubyte v123, v2, s[70:71] offset:160
        global_load_ubyte v124, v2, s[72:73]
        global_load_ubyte v125, v2, s[72:73] offset:32
        global_load_ubyte v126, v2, s[72:73] offset:64
        global_load_ubyte v127, v2, s[72:73] offset:96
        global_load_ubyte v128, v2, s[72:73] offset:128
        global_load_ubyte v129, v2, s[72:73] offset:160
        global_load_ubyte v130, v2, s[74:75]
        global_load_ubyte v131, v2, s[74:75] offset:32
        global_load_ubyte v132, v2, s[74:75] offset:64
        global_load_ubyte v133, v2, s[74:75] offset:96
        global_load_ubyte v134, v2, s[74:75] offset:128
        global_load_ubyte v135, v2, s[74:75] offset:160
        global_load_dword v80, v1, s[36:37]
        global_load_dword v81, v1, s[38:39]
        global_load_dword v82, v1, s[40:41]
        global_load_dword v83, v1, s[42:43]
        global_load_dword v84, v1, s[44:45]
        global_load_dword v85, v1, s[46:47]
        global_load_dword v86, v1, s[48:49]
        global_load_dword v87, v1, s[50:51]
        global_load_dword v88, v1, s[52:53]
        global_load_dword v89, v1, s[54:55]
        global_load_dword v90, v1, s[56:57]
        global_load_dword v91, v1, s[58:59]
        global_load_dword v92, v1, s[60:61]
        global_load_dword v93, v1, s[62:63]
        global_load_dword v94, v1, s[64:65]
        global_load_dword v95, v1, s[66:67]
        global_load_dword v96, v1, s[36:37] offset:128
        global_load_dword v97, v1, s[38:39] offset:128
        global_load_dword v98, v1, s[40:41] offset:128
        global_load_dword v99, v1, s[42:43] offset:128
        global_load_dword v100, v1, s[44:45] offset:128
        global_load_dword v101, v1, s[46:47] offset:128
        global_load_dword v102, v1, s[48:49] offset:128
        global_load_dword v103, v1, s[50:51] offset:128
        global_load_dword v104, v1, s[52:53] offset:128
        global_load_dword v105, v1, s[54:55] offset:128
        global_load_dword v106, v1, s[56:57] offset:128
        global_load_dword v107, v1, s[58:59] offset:128
        global_load_dword v108, v1, s[60:61] offset:128
        global_load_dword v109, v1, s[62:63] offset:128
        global_load_dword v110, v1, s[64:65] offset:128
        global_load_dword v111, v1, s[66:67] offset:128
        s_wait_loadcnt 0x38
        v_cvt_f32_f16 v15, v15
        v_cvt_f32_i32 v136, v136
        v_mul_f32 v136, v136, v15
        v_cvt_f32_i32 v137, v137
        v_mul_f32 v137, v137, v15
        s_wait_loadcnt 0x32
        v_lshl_or_b32 v12, v113, 16, v112
        v_mul_u32_u24 v13, 0x00040010, v116
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v112, v12, s84, v14
        v_pk_add_f16 v112, v112, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v113, v12, s85, v14
        v_pk_add_f16 v113, v113, s87
        v_lshl_or_b32 v12, v115, 16, v114
        v_mul_u32_u24 v13, 0x00040010, v117
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v114, v12, s84, v14
        v_pk_add_f16 v114, v114, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v115, v12, s85, v14
        v_pk_add_f16 v115, v115, s87
        s_wait_loadcnt 0x2c
        v_lshl_or_b32 v12, v119, 16, v118
        v_mul_u32_u24 v13, 0x00040010, v122
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v118, v12, s84, v14
        v_pk_add_f16 v118, v118, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v119, v12, s85, v14
        v_pk_add_f16 v119, v119, s87
        v_lshl_or_b32 v12, v121, 16, v120
        v_mul_u32_u24 v13, 0x00040010, v123
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v120, v12, s84, v14
        v_pk_add_f16 v120, v120, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v121, v12, s85, v14
        v_pk_add_f16 v121, v121, s87
        s_wait_loadcnt 0x26
        v_lshl_or_b32 v12, v125, 16, v124
        v_mul_u32_u24 v13, 0x00040010, v128
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v124, v12, s84, v14
        v_pk_add_f16 v124, v124, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v125, v12, s85, v14
        v_pk_add_f16 v125, v125, s87
        v_lshl_or_b32 v12, v127, 16, v126
        v_mul_u32_u24 v13, 0x00040010, v129
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v126, v12, s84, v14
        v_pk_add_f16 v126, v126, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v127, v12, s85, v14
        v_pk_add_f16 v127, v127, s87
        s_wait_loadcnt 0x20
        v_lshl_or_b32 v12, v131, 16, v130
        v_mul_u32_u24 v13, 0x00040010, v134
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v130, v12, s84, v14
        v_pk_add_f16 v130, v130, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v131, v12, s85, v14
        v_pk_add_f16 v131, v131, s87
        v_lshl_or_b32 v12, v133, 16, v132
        v_mul_u32_u24 v13, 0x00040010, v135
        v_and_or_b32 v14, v13, s88, 0x64006400
        v_and_or_b32 v132, v12, s84, v14
        v_pk_add_f16 v132, v132, s86
        v_and_or_b32 v14, v13, s89, 0x54005400
        v_and_or_b32 v133, v12, s85, v14
        v_pk_add_f16 v133, v133, s87
        v_fma_mix_f32_e64_dpp v8, v136, v112, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v136, v118, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v136, v124, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v136, v130, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v8, v80 :: v_dual_fmac_f32 v21, v9, v81
        v_dual_fmac_f32 v20, v8, v81 :: v_dual_fmac_f32 v17, v9, v80
        v_dual_fmac_f32 v18, v10, v80 :: v_dual_fmac_f32 v23, v11, v81
        v_dual_fmac_f32 v22, v10, v81 :: v_dual_fmac_f32 v19, v11, v80
        v_dual_fmac_f32 v24, v8, v82 :: v_dual_fmac_f32 v29, v9, v83
        v_dual_fmac_f32 v28, v8, v83 :: v_dual_fmac_f32 v25, v9, v82
        v_dual_fmac_f32 v26, v10, v82 :: v_dual_fmac_f32 v31, v11, v83
        v_dual_fmac_f32 v30, v10, v83 :: v_dual_fmac_f32 v27, v11, v82
        v_dual_fmac_f32 v32, v8, v84 :: v_dual_fmac_f32 v37, v9, v85
        v_dual_fmac_f32 v36, v8, v85 :: v_dual_fmac_f32 v33, v9, v84
        v_dual_fmac_f32 v34, v10, v84 :: v_dual_fmac_f32 v39, v11, v85
        v_dual_fmac_f32 v38, v10, v85 :: v_dual_fmac_f32 v35, v11, v84
        v_dual_fmac_f32 v40, v8, v86 :: v_dual_fmac_f32 v45, v9, v87
        v_dual_fmac_f32 v44, v8, v87 :: v_dual_fmac_f32 v41, v9, v86
        v_dual_fmac_f32 v42, v10, v86 :: v_dual_fmac_f32 v47, v11, v87
        v_dual_fmac_f32 v46, v10, v87 :: v_dual_fmac_f32 v43, v11, v86
        v_dual_fmac_f32 v48, v8, v88 :: v_dual_fmac_f32 v53, v9, v89
        v_dual_fmac_f32 v52, v8, v89 :: v_dual_fmac_f32 v49, v9, v88
        v_dual_fmac_f32 v50, v10, v88 :: v_dual_fmac_f32 v55, v11, v89
        v_dual_fmac_f32 v54, v10, v89 :: v_dual_fmac_f32 v51, v11, v88
        v_dual_fmac_f32 v56, v8, v90 :: v_dual_fmac_f32 v61, v9, v91
        v_dual_fmac_f32 v60, v8, v91 :: v_dual_fmac_f32 v57, v9, v90
        v_dual_fmac_f32 v58, v10, v90 :: v_dual_fmac_f32 v63, v11, v91
        v_dual_fmac_f32 v62, v10, v91 :: v_dual_fmac_f32 v59, v11, v90
        v_dual_fmac_f32 v64, v8, v92 :: v_dual_fmac_f32 v69, v9, v93
        v_dual_fmac_f32 v68, v8, v93 :: v_dual_fmac_f32 v65, v9, v92
        v_dual_fmac_f32 v66, v10, v92 :: v_dual_fmac_f32 v71, v11, v93
        v_dual_fmac_f32 v70, v10, v93 :: v_dual_fmac_f32 v67, v11, v92
        v_dual_fmac_f32 v72, v8, v94 :: v_dual_fmac_f32 v77, v9, v95
        v_dual_fmac_f32 v76, v8, v95 :: v_dual_fmac_f32 v73, v9, v94
        v_dual_fmac_f32 v74, v10, v94 :: v_dual_fmac_f32 v79, v11, v95
        v_dual_fmac_f32 v78, v10, v95 :: v_dual_fmac_f32 v75, v11, v94
        global_load_dword v80, v1, s[36:37] offset:256
        global_load_dword v81, v1, s[38:39] offset:256
        global_load_dword v82, v1, s[40:41] offset:256
        global_load_dword v83, v1, s[42:43] offset:256
        global_load_dword v84, v1, s[44:45] offset:256
        global_load_dword v85, v1, s[46:47] offset:256
        global_load_dword v86, v1, s[48:49] offset:256
        global_load_dword v87, v1, s[50:51] offset:256
        global_load_dword v88, v1, s[52:53] offset:256
        global_load_dword v89, v1, s[54:55] offset:256
        global_load_dword v90, v1, s[56:57] offset:256
        global_load_dword v91, v1, s[58:59] offset:256
        global_load_dword v92, v1, s[60:61] offset:256
        global_load_dword v93, v1, s[62:63] offset:256
        global_load_dword v94, v1, s[64:65] offset:256
        global_load_dword v95, v1, s[66:67] offset:256
        v_fma_mix_f32_e64_dpp v8, v136, v112, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v136, v118, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v136, v124, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v136, v130, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v8, v96 :: v_dual_fmac_f32 v21, v9, v97
        v_dual_fmac_f32 v20, v8, v97 :: v_dual_fmac_f32 v17, v9, v96
        v_dual_fmac_f32 v18, v10, v96 :: v_dual_fmac_f32 v23, v11, v97
        v_dual_fmac_f32 v22, v10, v97 :: v_dual_fmac_f32 v19, v11, v96
        v_dual_fmac_f32 v24, v8, v98 :: v_dual_fmac_f32 v29, v9, v99
        v_dual_fmac_f32 v28, v8, v99 :: v_dual_fmac_f32 v25, v9, v98
        v_dual_fmac_f32 v26, v10, v98 :: v_dual_fmac_f32 v31, v11, v99
        v_dual_fmac_f32 v30, v10, v99 :: v_dual_fmac_f32 v27, v11, v98
        v_dual_fmac_f32 v32, v8, v100 :: v_dual_fmac_f32 v37, v9, v101
        v_dual_fmac_f32 v36, v8, v101 :: v_dual_fmac_f32 v33, v9, v100
        v_dual_fmac_f32 v34, v10, v100 :: v_dual_fmac_f32 v39, v11, v101
        v_dual_fmac_f32 v38, v10, v101 :: v_dual_fmac_f32 v35, v11, v100
        v_dual_fmac_f32 v40, v8, v102 :: v_dual_fmac_f32 v45, v9, v103
        v_dual_fmac_f32 v44, v8, v103 :: v_dual_fmac_f32 v41, v9, v102
        v_dual_fmac_f32 v42, v10, v102 :: v_dual_fmac_f32 v47, v11, v103
        v_dual_fmac_f32 v46, v10, v103 :: v_dual_fmac_f32 v43, v11, v102
        v_dual_fmac_f32 v48, v8, v104 :: v_dual_fmac_f32 v53, v9, v105
        v_dual_fmac_f32 v52, v8, v105 :: v_dual_fmac_f32 v49, v9, v104
        v_dual_fmac_f32 v50, v10, v104 :: v_dual_fmac_f32 v55, v11, v105
        v_dual_fmac_f32 v54, v10, v105 :: v_dual_fmac_f32 v51, v11, v104
        v_dual_fmac_f32 v56, v8, v106 :: v_dual_fmac_f32 v61, v9, v107
        v_dual_fmac_f32 v60, v8, v107 :: v_dual_fmac_f32 v57, v9, v106
        v_dual_fmac_f32 v58, v10, v106 :: v_dual_fmac_f32 v63, v11, v107
        v_dual_fmac_f32 v62, v10, v107 :: v_dual_fmac_f32 v59, v11, v106
        v_dual_fmac_f32 v64, v8, v108 :: v_dual_fmac_f32 v69, v9, v109
        v_dual_fmac_f32 v68, v8, v109 :: v_dual_fmac_f32 v65, v9, v108
        v_dual_fmac_f32 v66, v10, v108 :: v_dual_fmac_f32 v71, v11, v109
        v_dual_fmac_f32 v70, v10, v109 :: v_dual_fmac_f32 v67, v11, v108
        v_dual_fmac_f32 v72, v8, v110 :: v_dual_fmac_f32 v77, v9, v111
        v_dual_fmac_f32 v76, v8, v111 :: v_dual_fmac_f32 v73, v9, v110
        v_dual_fmac_f32 v74, v10, v110 :: v_dual_fmac_f32 v79, v11, v111
        v_dual_fmac_f32 v78, v10, v111 :: v_dual_fmac_f32 v75, v11, v110
        global_load_dword v96, v1, s[36:37] offset:384
        global_load_dword v97, v1, s[38:39] offset:384
        global_load_dword v98, v1, s[40:41] offset:384
        global_load_dword v99, v1, s[42:43] offset:384
        global_load_dword v100, v1, s[44:45] offset:384
        global_load_dword v101, v1, s[46:47] offset:384
        global_load_dword v102, v1, s[48:49] offset:384
        global_load_dword v103, v1, s[50:51] offset:384
        global_load_dword v104, v1, s[52:53] offset:384
        global_load_dword v105, v1, s[54:55] offset:384
        global_load_dword v106, v1, s[56:57] offset:384
        global_load_dword v107, v1, s[58:59] offset:384
        global_load_dword v108, v1, s[60:61] offset:384
        global_load_dword v109, v1, s[62:63] offset:384
        global_load_dword v110, v1, s[64:65] offset:384
        global_load_dword v111, v1, s[66:67] offset:384
        v_fma_mix_f32_e64_dpp v8, v136, v113, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v136, v119, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v136, v125, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v136, v131, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v8, v80 :: v_dual_fmac_f32 v21, v9, v81
        v_dual_fmac_f32 v20, v8, v81 :: v_dual_fmac_f32 v17, v9, v80
        v_dual_fmac_f32 v18, v10, v80 :: v_dual_fmac_f32 v23, v11, v81
        v_dual_fmac_f32 v22, v10, v81 :: v_dual_fmac_f32 v19, v11, v80
        v_dual_fmac_f32 v24, v8, v82 :: v_dual_fmac_f32 v29, v9, v83
        v_dual_fmac_f32 v28, v8, v83 :: v_dual_fmac_f32 v25, v9, v82
        v_dual_fmac_f32 v26, v10, v82 :: v_dual_fmac_f32 v31, v11, v83
        v_dual_fmac_f32 v30, v10, v83 :: v_dual_fmac_f32 v27, v11, v82
        v_dual_fmac_f32 v32, v8, v84 :: v_dual_fmac_f32 v37, v9, v85
        v_dual_fmac_f32 v36, v8, v85 :: v_dual_fmac_f32 v33, v9, v84
        v_dual_fmac_f32 v34, v10, v84 :: v_dual_fmac_f32 v39, v11, v85
        v_dual_fmac_f32 v38, v10, v85 :: v_dual_fmac_f32 v35, v11, v84
        v_dual_fmac_f32 v40, v8, v86 :: v_dual_fmac_f32 v45, v9, v87
        v_dual_fmac_f32 v44, v8, v87 :: v_dual_fmac_f32 v41, v9, v86
        v_dual_fmac_f32 v42, v10, v86 :: v_dual_fmac_f32 v47, v11, v87
        v_dual_fmac_f32 v46, v10, v87 :: v_dual_fmac_f32 v43, v11, v86
        v_dual_fmac_f32 v48, v8, v88 :: v_dual_fmac_f32 v53, v9, v89
        v_dual_fmac_f32 v52, v8, v89 :: v_dual_fmac_f32 v49, v9, v88
        v_dual_fmac_f32 v50, v10, v88 :: v_dual_fmac_f32 v55, v11, v89
        v_dual_fmac_f32 v54, v10, v89 :: v_dual_fmac_f32 v51, v11, v88
        v_dual_fmac_f32 v56, v8, v90 :: v_dual_fmac_f32 v61, v9, v91
        v_dual_fmac_f32 v60, v8, v91 :: v_dual_fmac_f32 v57, v9, v90
        v_dual_fmac_f32 v58, v10, v90 :: v_dual_fmac_f32 v63, v11, v91
        v_dual_fmac_f32 v62, v10, v91 :: v_dual_fmac_f32 v59, v11, v90
        v_dual_fmac_f32 v64, v8, v92 :: v_dual_fmac_f32 v69, v9, v93
        v_dual_fmac_f32 v68, v8, v93 :: v_dual_fmac_f32 v65, v9, v92
        v_dual_fmac_f32 v66, v10, v92 :: v_dual_fmac_f32 v71, v11, v93
        v_dual_fmac_f32 v70, v10, v93 :: v_dual_fmac_f32 v67, v11, v92
        v_dual_fmac_f32 v72, v8, v94 :: v_dual_fmac_f32 v77, v9, v95
        v_dual_fmac_f32 v76, v8, v95 :: v_dual_fmac_f32 v73, v9, v94
        v_dual_fmac_f32 v74, v10, v94 :: v_dual_fmac_f32 v79, v11, v95
        v_dual_fmac_f32 v78, v10, v95 :: v_dual_fmac_f32 v75, v11, v94
        global_load_dword v80, v1, s[36:37] offset:512
        global_load_dword v81, v1, s[38:39] offset:512
        global_load_dword v82, v1, s[40:41] offset:512
        global_load_dword v83, v1, s[42:43] offset:512
        global_load_dword v84, v1, s[44:45] offset:512
        global_load_dword v85, v1, s[46:47] offset:512
        global_load_dword v86, v1, s[48:49] offset:512
        global_load_dword v87, v1, s[50:51] offset:512
        global_load_dword v88, v1, s[52:53] offset:512
        global_load_dword v89, v1, s[54:55] offset:512
        global_load_dword v90, v1, s[56:57] offset:512
        global_load_dword v91, v1, s[58:59] offset:512
        global_load_dword v92, v1, s[60:61] offset:512
        global_load_dword v93, v1, s[62:63] offset:512
        global_load_dword v94, v1, s[64:65] offset:512
        global_load_dword v95, v1, s[66:67] offset:512
        v_fma_mix_f32_e64_dpp v8, v136, v113, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v136, v119, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v136, v125, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v136, v131, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v8, v96 :: v_dual_fmac_f32 v21, v9, v97
        v_dual_fmac_f32 v20, v8, v97 :: v_dual_fmac_f32 v17, v9, v96
        v_dual_fmac_f32 v18, v10, v96 :: v_dual_fmac_f32 v23, v11, v97
        v_dual_fmac_f32 v22, v10, v97 :: v_dual_fmac_f32 v19, v11, v96
        v_dual_fmac_f32 v24, v8, v98 :: v_dual_fmac_f32 v29, v9, v99
        v_dual_fmac_f32 v28, v8, v99 :: v_dual_fmac_f32 v25, v9, v98
        v_dual_fmac_f32 v26, v10, v98 :: v_dual_fmac_f32 v31, v11, v99
        v_dual_fmac_f32 v30, v10, v99 :: v_dual_fmac_f32 v27, v11, v98
        v_dual_fmac_f32 v32, v8, v100 :: v_dual_fmac_f32 v37, v9, v101
        v_dual_fmac_f32 v36, v8, v101 :: v_dual_fmac_f32 v33, v9, v100
        v_dual_fmac_f32 v34, v10, v100 :: v_dual_fmac_f32 v39, v11, v101
        v_dual_fmac_f32 v38, v10, v101 :: v_dual_fmac_f32 v35, v11, v100
        v_dual_fmac_f32 v40, v8, v102 :: v_dual_fmac_f32 v45, v9, v103
        v_dual_fmac_f32 v44, v8, v103 :: v_dual_fmac_f32 v41, v9, v102
        v_dual_fmac_f32 v42, v10, v102 :: v_dual_fmac_f32 v47, v11, v103
        v_dual_fmac_f32 v46, v10, v103 :: v_dual_fmac_f32 v43, v11, v102
        v_dual_fmac_f32 v48, v8, v104 :: v_dual_fmac_f32 v53, v9, v105
        v_dual_fmac_f32 v52, v8, v105 :: v_dual_fmac_f32 v49, v9, v104
        v_dual_fmac_f32 v50, v10, v104 :: v_dual_fmac_f32 v55, v11, v105
        v_dual_fmac_f32 v54, v10, v105 :: v_dual_fmac_f32 v51, v11, v104
        v_dual_fmac_f32 v56, v8, v106 :: v_dual_fmac_f32 v61, v9, v107
        v_dual_fmac_f32 v60, v8, v107 :: v_dual_fmac_f32 v57, v9, v106
        v_dual_fmac_f32 v58, v10, v106 :: v_dual_fmac_f32 v63, v11, v107
        v_dual_fmac_f32 v62, v10, v107 :: v_dual_fmac_f32 v59, v11, v106
        v_dual_fmac_f32 v64, v8, v108 :: v_dual_fmac_f32 v69, v9, v109
        v_dual_fmac_f32 v68, v8, v109 :: v_dual_fmac_f32 v65, v9, v108
        v_dual_fmac_f32 v66, v10, v108 :: v_dual_fmac_f32 v71, v11, v109
        v_dual_fmac_f32 v70, v10, v109 :: v_dual_fmac_f32 v67, v11, v108
        v_dual_fmac_f32 v72, v8, v110 :: v_dual_fmac_f32 v77, v9, v111
        v_dual_fmac_f32 v76, v8, v111 :: v_dual_fmac_f32 v73, v9, v110
        v_dual_fmac_f32 v74, v10, v110 :: v_dual_fmac_f32 v79, v11, v111
        v_dual_fmac_f32 v78, v10, v111 :: v_dual_fmac_f32 v75, v11, v110
        global_load_dword v96, v1, s[36:37] offset:640
        global_load_dword v97, v1, s[38:39] offset:640
        global_load_dword v98, v1, s[40:41] offset:640
        global_load_dword v99, v1, s[42:43] offset:640
        global_load_dword v100, v1, s[44:45] offset:640
        global_load_dword v101, v1, s[46:47] offset:640
        global_load_dword v102, v1, s[48:49] offset:640
        global_load_dword v103, v1, s[50:51] offset:640
        global_load_dword v104, v1, s[52:53] offset:640
        global_load_dword v105, v1, s[54:55] offset:640
        global_load_dword v106, v1, s[56:57] offset:640
        global_load_dword v107, v1, s[58:59] offset:640
        global_load_dword v108, v1, s[60:61] offset:640
        global_load_dword v109, v1, s[62:63] offset:640
        global_load_dword v110, v1, s[64:65] offset:640
        global_load_dword v111, v1, s[66:67] offset:640
        v_fma_mix_f32_e64_dpp v8, v137, v114, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v137, v120, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v137, v126, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v137, v132, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v8, v80 :: v_dual_fmac_f32 v21, v9, v81
        v_dual_fmac_f32 v20, v8, v81 :: v_dual_fmac_f32 v17, v9, v80
        v_dual_fmac_f32 v18, v10, v80 :: v_dual_fmac_f32 v23, v11, v81
        v_dual_fmac_f32 v22, v10, v81 :: v_dual_fmac_f32 v19, v11, v80
        v_dual_fmac_f32 v24, v8, v82 :: v_dual_fmac_f32 v29, v9, v83
        v_dual_fmac_f32 v28, v8, v83 :: v_dual_fmac_f32 v25, v9, v82
        v_dual_fmac_f32 v26, v10, v82 :: v_dual_fmac_f32 v31, v11, v83
        v_dual_fmac_f32 v30, v10, v83 :: v_dual_fmac_f32 v27, v11, v82
        v_dual_fmac_f32 v32, v8, v84 :: v_dual_fmac_f32 v37, v9, v85
        v_dual_fmac_f32 v36, v8, v85 :: v_dual_fmac_f32 v33, v9, v84
        v_dual_fmac_f32 v34, v10, v84 :: v_dual_fmac_f32 v39, v11, v85
        v_dual_fmac_f32 v38, v10, v85 :: v_dual_fmac_f32 v35, v11, v84
        v_dual_fmac_f32 v40, v8, v86 :: v_dual_fmac_f32 v45, v9, v87
        v_dual_fmac_f32 v44, v8, v87 :: v_dual_fmac_f32 v41, v9, v86
        v_dual_fmac_f32 v42, v10, v86 :: v_dual_fmac_f32 v47, v11, v87
        v_dual_fmac_f32 v46, v10, v87 :: v_dual_fmac_f32 v43, v11, v86
        v_dual_fmac_f32 v48, v8, v88 :: v_dual_fmac_f32 v53, v9, v89
        v_dual_fmac_f32 v52, v8, v89 :: v_dual_fmac_f32 v49, v9, v88
        v_dual_fmac_f32 v50, v10, v88 :: v_dual_fmac_f32 v55, v11, v89
        v_dual_fmac_f32 v54, v10, v89 :: v_dual_fmac_f32 v51, v11, v88
        v_dual_fmac_f32 v56, v8, v90 :: v_dual_fmac_f32 v61, v9, v91
        v_dual_fmac_f32 v60, v8, v91 :: v_dual_fmac_f32 v57, v9, v90
        v_dual_fmac_f32 v58, v10, v90 :: v_dual_fmac_f32 v63, v11, v91
        v_dual_fmac_f32 v62, v10, v91 :: v_dual_fmac_f32 v59, v11, v90
        v_dual_fmac_f32 v64, v8, v92 :: v_dual_fmac_f32 v69, v9, v93
        v_dual_fmac_f32 v68, v8, v93 :: v_dual_fmac_f32 v65, v9, v92
        v_dual_fmac_f32 v66, v10, v92 :: v_dual_fmac_f32 v71, v11, v93
        v_dual_fmac_f32 v70, v10, v93 :: v_dual_fmac_f32 v67, v11, v92
        v_dual_fmac_f32 v72, v8, v94 :: v_dual_fmac_f32 v77, v9, v95
        v_dual_fmac_f32 v76, v8, v95 :: v_dual_fmac_f32 v73, v9, v94
        v_dual_fmac_f32 v74, v10, v94 :: v_dual_fmac_f32 v79, v11, v95
        v_dual_fmac_f32 v78, v10, v95 :: v_dual_fmac_f32 v75, v11, v94
        global_load_dword v80, v1, s[36:37] offset:768
        global_load_dword v81, v1, s[38:39] offset:768
        global_load_dword v82, v1, s[40:41] offset:768
        global_load_dword v83, v1, s[42:43] offset:768
        global_load_dword v84, v1, s[44:45] offset:768
        global_load_dword v85, v1, s[46:47] offset:768
        global_load_dword v86, v1, s[48:49] offset:768
        global_load_dword v87, v1, s[50:51] offset:768
        global_load_dword v88, v1, s[52:53] offset:768
        global_load_dword v89, v1, s[54:55] offset:768
        global_load_dword v90, v1, s[56:57] offset:768
        global_load_dword v91, v1, s[58:59] offset:768
        global_load_dword v92, v1, s[60:61] offset:768
        global_load_dword v93, v1, s[62:63] offset:768
        global_load_dword v94, v1, s[64:65] offset:768
        global_load_dword v95, v1, s[66:67] offset:768
        v_fma_mix_f32_e64_dpp v8, v137, v114, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v137, v120, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v137, v126, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v137, v132, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v8, v96 :: v_dual_fmac_f32 v21, v9, v97
        v_dual_fmac_f32 v20, v8, v97 :: v_dual_fmac_f32 v17, v9, v96
        v_dual_fmac_f32 v18, v10, v96 :: v_dual_fmac_f32 v23, v11, v97
        v_dual_fmac_f32 v22, v10, v97 :: v_dual_fmac_f32 v19, v11, v96
        v_dual_fmac_f32 v24, v8, v98 :: v_dual_fmac_f32 v29, v9, v99
        v_dual_fmac_f32 v28, v8, v99 :: v_dual_fmac_f32 v25, v9, v98
        v_dual_fmac_f32 v26, v10, v98 :: v_dual_fmac_f32 v31, v11, v99
        v_dual_fmac_f32 v30, v10, v99 :: v_dual_fmac_f32 v27, v11, v98
        v_dual_fmac_f32 v32, v8, v100 :: v_dual_fmac_f32 v37, v9, v101
        v_dual_fmac_f32 v36, v8, v101 :: v_dual_fmac_f32 v33, v9, v100
        v_dual_fmac_f32 v34, v10, v100 :: v_dual_fmac_f32 v39, v11, v101
        v_dual_fmac_f32 v38, v10, v101 :: v_dual_fmac_f32 v35, v11, v100
        v_dual_fmac_f32 v40, v8, v102 :: v_dual_fmac_f32 v45, v9, v103
        v_dual_fmac_f32 v44, v8, v103 :: v_dual_fmac_f32 v41, v9, v102
        v_dual_fmac_f32 v42, v10, v102 :: v_dual_fmac_f32 v47, v11, v103
        v_dual_fmac_f32 v46, v10, v103 :: v_dual_fmac_f32 v43, v11, v102
        v_dual_fmac_f32 v48, v8, v104 :: v_dual_fmac_f32 v53, v9, v105
        v_dual_fmac_f32 v52, v8, v105 :: v_dual_fmac_f32 v49, v9, v104
        v_dual_fmac_f32 v50, v10, v104 :: v_dual_fmac_f32 v55, v11, v105
        v_dual_fmac_f32 v54, v10, v105 :: v_dual_fmac_f32 v51, v11, v104
        v_dual_fmac_f32 v56, v8, v106 :: v_dual_fmac_f32 v61, v9, v107
        v_dual_fmac_f32 v60, v8, v107 :: v_dual_fmac_f32 v57, v9, v106
        v_dual_fmac_f32 v58, v10, v106 :: v_dual_fmac_f32 v63, v11, v107
        v_dual_fmac_f32 v62, v10, v107 :: v_dual_fmac_f32 v59, v11, v106
        v_dual_fmac_f32 v64, v8, v108 :: v_dual_fmac_f32 v69, v9, v109
        v_dual_fmac_f32 v68, v8, v109 :: v_dual_fmac_f32 v65, v9, v108
        v_dual_fmac_f32 v66, v10, v108 :: v_dual_fmac_f32 v71, v11, v109
        v_dual_fmac_f32 v70, v10, v109 :: v_dual_fmac_f32 v67, v11, v108
        v_dual_fmac_f32 v72, v8, v110 :: v_dual_fmac_f32 v77, v9, v111
        v_dual_fmac_f32 v76, v8, v111 :: v_dual_fmac_f32 v73, v9, v110
        v_dual_fmac_f32 v74, v10, v110 :: v_dual_fmac_f32 v79, v11, v111
        v_dual_fmac_f32 v78, v10, v111 :: v_dual_fmac_f32 v75, v11, v110
        global_load_dword v96, v1, s[36:37] offset:896
        global_load_dword v97, v1, s[38:39] offset:896
        global_load_dword v98, v1, s[40:41] offset:896
        global_load_dword v99, v1, s[42:43] offset:896
        global_load_dword v100, v1, s[44:45] offset:896
        global_load_dword v101, v1, s[46:47] offset:896
        global_load_dword v102, v1, s[48:49] offset:896
        global_load_dword v103, v1, s[50:51] offset:896
        global_load_dword v104, v1, s[52:53] offset:896
        global_load_dword v105, v1, s[54:55] offset:896
        global_load_dword v106, v1, s[56:57] offset:896
        global_load_dword v107, v1, s[58:59] offset:896
        global_load_dword v108, v1, s[60:61] offset:896
        global_load_dword v109, v1, s[62:63] offset:896
        global_load_dword v110, v1, s[64:65] offset:896
        global_load_dword v111, v1, s[66:67] offset:896
        v_fma_mix_f32_e64_dpp v8, v137, v115, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v137, v121, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v137, v127, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v137, v133, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v8, v80 :: v_dual_fmac_f32 v21, v9, v81
        v_dual_fmac_f32 v20, v8, v81 :: v_dual_fmac_f32 v17, v9, v80
        v_dual_fmac_f32 v18, v10, v80 :: v_dual_fmac_f32 v23, v11, v81
        v_dual_fmac_f32 v22, v10, v81 :: v_dual_fmac_f32 v19, v11, v80
        v_dual_fmac_f32 v24, v8, v82 :: v_dual_fmac_f32 v29, v9, v83
        v_dual_fmac_f32 v28, v8, v83 :: v_dual_fmac_f32 v25, v9, v82
        v_dual_fmac_f32 v26, v10, v82 :: v_dual_fmac_f32 v31, v11, v83
        v_dual_fmac_f32 v30, v10, v83 :: v_dual_fmac_f32 v27, v11, v82
        v_dual_fmac_f32 v32, v8, v84 :: v_dual_fmac_f32 v37, v9, v85
        v_dual_fmac_f32 v36, v8, v85 :: v_dual_fmac_f32 v33, v9, v84
        v_dual_fmac_f32 v34, v10, v84 :: v_dual_fmac_f32 v39, v11, v85
        v_dual_fmac_f32 v38, v10, v85 :: v_dual_fmac_f32 v35, v11, v84
        v_dual_fmac_f32 v40, v8, v86 :: v_dual_fmac_f32 v45, v9, v87
        v_dual_fmac_f32 v44, v8, v87 :: v_dual_fmac_f32 v41, v9, v86
        v_dual_fmac_f32 v42, v10, v86 :: v_dual_fmac_f32 v47, v11, v87
        v_dual_fmac_f32 v46, v10, v87 :: v_dual_fmac_f32 v43, v11, v86
        v_dual_fmac_f32 v48, v8, v88 :: v_dual_fmac_f32 v53, v9, v89
        v_dual_fmac_f32 v52, v8, v89 :: v_dual_fmac_f32 v49, v9, v88
        v_dual_fmac_f32 v50, v10, v88 :: v_dual_fmac_f32 v55, v11, v89
        v_dual_fmac_f32 v54, v10, v89 :: v_dual_fmac_f32 v51, v11, v88
        v_dual_fmac_f32 v56, v8, v90 :: v_dual_fmac_f32 v61, v9, v91
        v_dual_fmac_f32 v60, v8, v91 :: v_dual_fmac_f32 v57, v9, v90
        v_dual_fmac_f32 v58, v10, v90 :: v_dual_fmac_f32 v63, v11, v91
        v_dual_fmac_f32 v62, v10, v91 :: v_dual_fmac_f32 v59, v11, v90
        v_dual_fmac_f32 v64, v8, v92 :: v_dual_fmac_f32 v69, v9, v93
        v_dual_fmac_f32 v68, v8, v93 :: v_dual_fmac_f32 v65, v9, v92
        v_dual_fmac_f32 v66, v10, v92 :: v_dual_fmac_f32 v71, v11, v93
        v_dual_fmac_f32 v70, v10, v93 :: v_dual_fmac_f32 v67, v11, v92
        v_dual_fmac_f32 v72, v8, v94 :: v_dual_fmac_f32 v77, v9, v95
        v_dual_fmac_f32 v76, v8, v95 :: v_dual_fmac_f32 v73, v9, v94
        v_dual_fmac_f32 v74, v10, v94 :: v_dual_fmac_f32 v79, v11, v95
        v_dual_fmac_f32 v78, v10, v95 :: v_dual_fmac_f32 v75, v11, v94
        v_fma_mix_f32_e64_dpp v8, v137, v115, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v137, v121, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v10, v137, v127, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v11, v137, v133, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v8, v96 :: v_dual_fmac_f32 v21, v9, v97
        v_dual_fmac_f32 v20, v8, v97 :: v_dual_fmac_f32 v17, v9, v96
        v_dual_fmac_f32 v18, v10, v96 :: v_dual_fmac_f32 v23, v11, v97
        v_dual_fmac_f32 v22, v10, v97 :: v_dual_fmac_f32 v19, v11, v96
        v_dual_fmac_f32 v24, v8, v98 :: v_dual_fmac_f32 v29, v9, v99
        v_dual_fmac_f32 v28, v8, v99 :: v_dual_fmac_f32 v25, v9, v98
        v_dual_fmac_f32 v26, v10, v98 :: v_dual_fmac_f32 v31, v11, v99
        v_dual_fmac_f32 v30, v10, v99 :: v_dual_fmac_f32 v27, v11, v98
        v_dual_fmac_f32 v32, v8, v100 :: v_dual_fmac_f32 v37, v9, v101
        v_dual_fmac_f32 v36, v8, v101 :: v_dual_fmac_f32 v33, v9, v100
        v_dual_fmac_f32 v34, v10, v100 :: v_dual_fmac_f32 v39, v11, v101
        v_dual_fmac_f32 v38, v10, v101 :: v_dual_fmac_f32 v35, v11, v100
        v_dual_fmac_f32 v40, v8, v102 :: v_dual_fmac_f32 v45, v9, v103
        v_dual_fmac_f32 v44, v8, v103 :: v_dual_fmac_f32 v41, v9, v102
        v_dual_fmac_f32 v42, v10, v102 :: v_dual_fmac_f32 v47, v11, v103
        v_dual_fmac_f32 v46, v10, v103 :: v_dual_fmac_f32 v43, v11, v102
        v_dual_fmac_f32 v48, v8, v104 :: v_dual_fmac_f32 v53, v9, v105
        v_dual_fmac_f32 v52, v8, v105 :: v_dual_fmac_f32 v49, v9, v104
        v_dual_fmac_f32 v50, v10, v104 :: v_dual_fmac_f32 v55, v11, v105
        v_dual_fmac_f32 v54, v10, v105 :: v_dual_fmac_f32 v51, v11, v104
        v_dual_fmac_f32 v56, v8, v106 :: v_dual_fmac_f32 v61, v9, v107
        v_dual_fmac_f32 v60, v8, v107 :: v_dual_fmac_f32 v57, v9, v106
        v_dual_fmac_f32 v58, v10, v106 :: v_dual_fmac_f32 v63, v11, v107
        v_dual_fmac_f32 v62, v10, v107 :: v_dual_fmac_f32 v59, v11, v106
        v_dual_fmac_f32 v64, v8, v108 :: v_dual_fmac_f32 v69, v9, v109
        v_dual_fmac_f32 v68, v8, v109 :: v_dual_fmac_f32 v65, v9, v108
        v_dual_fmac_f32 v66, v10, v108 :: v_dual_fmac_f32 v71, v11, v109
        v_dual_fmac_f32 v70, v10, v109 :: v_dual_fmac_f32 v67, v11, v108
        v_dual_fmac_f32 v72, v8, v110 :: v_dual_fmac_f32 v77, v9, v111
        v_dual_fmac_f32 v76, v8, v111 :: v_dual_fmac_f32 v73, v9, v110
        v_dual_fmac_f32 v74, v10, v110 :: v_dual_fmac_f32 v79, v11, v111
        v_dual_fmac_f32 v78, v10, v111 :: v_dual_fmac_f32 v75, v11, v110
        v_add_u32 v5, 210, v5
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 210, v2
        v_add_u32 v3, 210, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn14x16
        s_branch .Lreduce16
.Ltype8x16:
        s_mul_i32 s96, s10, 272
        s_mul_i32 s98, s96, s99
        s_add_u32 s68, s4, s98
        s_addc_u32 s69, s5, 0
        s_add_u32 s70, s68, s96
        s_addc_u32 s71, s69, 0
        s_add_u32 s72, s70, s96
        s_addc_u32 s73, s71, 0
        s_add_u32 s74, s72, s96
        s_addc_u32 s75, s73, 0
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s96, v3
        v_and_b32 v4, 3, v0
        v_mul_u32_u24 v4, 34, v4
        v_add_u32 v3, v3, v4
        v_mov_b32 v2, v0
.Lturn8x16:
        global_load_ushort v12, v3, s[68:69]
        global_load_ushort v13, v3, s[68:69] offset:136
        global_load_sbyte v112, v2, s[68:69] offset:2
        global_load_sbyte v113, v2, s[70:71] offset:2
        global_load_sbyte v114, v2, s[72:73] offset:2
        global_load_sbyte v115, v2, s[74:75] offset:2
        global_load_sbyte v116, v2, s[68:69] offset:36
        global_load_sbyte v117, v2, s[70:71] offset:36
        global_load_sbyte v118, v2, s[72:73] offset:36
        global_load_sbyte v119, v2, s[74:75] offset:36
        global_load_sbyte v120, v2, s[68:69] offset:70
        global_load_sbyte v121, v2, s[70:71] offset:70
        global_load_sbyte v122, v2, s[72:73] offset:70
        global_load_sbyte v123, v2, s[74:75] offset:70
        global_load_sbyte v124, v2, s[68:69] offset:104
        global_load_sbyte v125, v2, s[70:71] offset:104
        global_load_sbyte v126, v2, s[72:73] offset:104
        global_load_sbyte v127, v2, s[74:75] offset:104
        global_load_dword v80, v1, s[36:37]
        global_load_dword v81, v1, s[38:39]
        global_load_dword v82, v1, s[40:41]
        global_load_dword v83, v1, s[42:43]
        global_load_dword v84, v1, s[44:45]
        global_load_dword v85, v1, s[46:47]
        global_load_dword v86, v1, s[48:49]
        global_load_dword v87, v1, s[50:51]
        global_load_dword v88, v1, s[52:53]
        global_load_dword v89, v1, s[54:55]
        global_load_dword v90, v1, s[56:57]
        global_load_dword v91, v1, s[58:59]
        global_load_dword v92, v1, s[60:61]
        global_load_dword v93, v1, s[62:63]
        global_load_dword v94, v1, s[64:65]
        global_load_dword v95, v1, s[66:67]
        global_load_dword v96, v1, s[36:37] offset:128
        global_load_dword v97, v1, s[38:39] offset:128
        global_load_dword v98, v1, s[40:41] offset:128
        global_load_dword v99, v1, s[42:43] offset:128
        global_load_dword v100, v1, s[44:45] offset:128
        global_load_dword v101, v1, s[46:47] offset:128
        global_load_dword v102, v1, s[48:49] offset:128
        global_load_dword v103, v1, s[50:51] offset:128
        global_load_dword v104, v1, s[52:53] offset:128
        global_load_dword v105, v1, s[54:55] offset:128
        global_load_dword v106, v1, s[56:57] offset:128
        global_load_dword v107, v1, s[58:59] offset:128
        global_load_dword v108, v1, s[60:61] offset:128
        global_load_dword v109, v1, s[62:63] offset:128
        global_load_dword v110, v1, s[64:65] offset:128
        global_load_dword v111, v1, s[66:67] offset:128
        s_wait_loadcnt 0x30
        v_cvt_f32_f16 v12, v12
        v_cvt_f32_f16 v13, v13
        s_wait_loadcnt 0x2c
        v_cvt_f32_i32 v8, v112
        v_cvt_f32_i32 v9, v113
        v_cvt_f32_i32 v10, v114
        v_cvt_f32_i32 v11, v115
        v_mul_f32_dpp v8, v12, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v12, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v12, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v12, v11 row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v8, v80 :: v_dual_fmac_f32 v21, v9, v81
        v_dual_fmac_f32 v20, v8, v81 :: v_dual_fmac_f32 v17, v9, v80
        v_dual_fmac_f32 v18, v10, v80 :: v_dual_fmac_f32 v23, v11, v81
        v_dual_fmac_f32 v22, v10, v81 :: v_dual_fmac_f32 v19, v11, v80
        v_dual_fmac_f32 v24, v8, v82 :: v_dual_fmac_f32 v29, v9, v83
        v_dual_fmac_f32 v28, v8, v83 :: v_dual_fmac_f32 v25, v9, v82
        v_dual_fmac_f32 v26, v10, v82 :: v_dual_fmac_f32 v31, v11, v83
        v_dual_fmac_f32 v30, v10, v83 :: v_dual_fmac_f32 v27, v11, v82
        v_dual_fmac_f32 v32, v8, v84 :: v_dual_fmac_f32 v37, v9, v85
        v_dual_fmac_f32 v36, v8, v85 :: v_dual_fmac_f32 v33, v9, v84
        v_dual_fmac_f32 v34, v10, v84 :: v_dual_fmac_f32 v39, v11, v85
        v_dual_fmac_f32 v38, v10, v85 :: v_dual_fmac_f32 v35, v11, v84
        v_dual_fmac_f32 v40, v8, v86 :: v_dual_fmac_f32 v45, v9, v87
        v_dual_fmac_f32 v44, v8, v87 :: v_dual_fmac_f32 v41, v9, v86
        v_dual_fmac_f32 v42, v10, v86 :: v_dual_fmac_f32 v47, v11, v87
        v_dual_fmac_f32 v46, v10, v87 :: v_dual_fmac_f32 v43, v11, v86
        v_dual_fmac_f32 v48, v8, v88 :: v_dual_fmac_f32 v53, v9, v89
        v_dual_fmac_f32 v52, v8, v89 :: v_dual_fmac_f32 v49, v9, v88
        v_dual_fmac_f32 v50, v10, v88 :: v_dual_fmac_f32 v55, v11, v89
        v_dual_fmac_f32 v54, v10, v89 :: v_dual_fmac_f32 v51, v11, v88
        v_dual_fmac_f32 v56, v8, v90 :: v_dual_fmac_f32 v61, v9, v91
        v_dual_fmac_f32 v60, v8, v91 :: v_dual_fmac_f32 v57, v9, v90
        v_dual_fmac_f32 v58, v10, v90 :: v_dual_fmac_f32 v63, v11, v91
        v_dual_fmac_f32 v62, v10, v91 :: v_dual_fmac_f32 v59, v11, v90
        v_dual_fmac_f32 v64, v8, v92 :: v_dual_fmac_f32 v69, v9, v93
        v_dual_fmac_f32 v68, v8, v93 :: v_dual_fmac_f32 v65, v9, v92
        v_dual_fmac_f32 v66, v10, v92 :: v_dual_fmac_f32 v71, v11, v93
        v_dual_fmac_f32 v70, v10, v93 :: v_dual_fmac_f32 v67, v11, v92
        v_dual_fmac_f32 v72, v8, v94 :: v_dual_fmac_f32 v77, v9, v95
        v_dual_fmac_f32 v76, v8, v95 :: v_dual_fmac_f32 v73, v9, v94
        v_dual_fmac_f32 v74, v10, v94 :: v_dual_fmac_f32 v79, v11, v95
        v_dual_fmac_f32 v78, v10, v95 :: v_dual_fmac_f32 v75, v11, v94
        global_load_dword v80, v1, s[36:37] offset:256
        global_load_dword v81, v1, s[38:39] offset:256
        global_load_dword v82, v1, s[40:41] offset:256
        global_load_dword v83, v1, s[42:43] offset:256
        global_load_dword v84, v1, s[44:45] offset:256
        global_load_dword v85, v1, s[46:47] offset:256
        global_load_dword v86, v1, s[48:49] offset:256
        global_load_dword v87, v1, s[50:51] offset:256
        global_load_dword v88, v1, s[52:53] offset:256
        global_load_dword v89, v1, s[54:55] offset:256
        global_load_dword v90, v1, s[56:57] offset:256
        global_load_dword v91, v1, s[58:59] offset:256
        global_load_dword v92, v1, s[60:61] offset:256
        global_load_dword v93, v1, s[62:63] offset:256
        global_load_dword v94, v1, s[64:65] offset:256
        global_load_dword v95, v1, s[66:67] offset:256
        global_load_sbyte v128, v2, s[68:69] offset:138
        global_load_sbyte v129, v2, s[70:71] offset:138
        global_load_sbyte v130, v2, s[72:73] offset:138
        global_load_sbyte v131, v2, s[74:75] offset:138
        global_load_sbyte v132, v2, s[68:69] offset:172
        global_load_sbyte v133, v2, s[70:71] offset:172
        global_load_sbyte v134, v2, s[72:73] offset:172
        global_load_sbyte v135, v2, s[74:75] offset:172
        global_load_sbyte v136, v2, s[68:69] offset:206
        global_load_sbyte v137, v2, s[70:71] offset:206
        global_load_sbyte v138, v2, s[72:73] offset:206
        global_load_sbyte v139, v2, s[74:75] offset:206
        global_load_sbyte v140, v2, s[68:69] offset:240
        global_load_sbyte v141, v2, s[70:71] offset:240
        global_load_sbyte v142, v2, s[72:73] offset:240
        global_load_sbyte v143, v2, s[74:75] offset:240
        v_cvt_f32_i32 v8, v116
        v_cvt_f32_i32 v9, v117
        v_cvt_f32_i32 v10, v118
        v_cvt_f32_i32 v11, v119
        v_mul_f32_dpp v8, v12, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v12, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v12, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v12, v11 row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v96 :: v_dual_fmac_f32 v21, v9, v97
        v_dual_fmac_f32 v20, v8, v97 :: v_dual_fmac_f32 v17, v9, v96
        v_dual_fmac_f32 v18, v10, v96 :: v_dual_fmac_f32 v23, v11, v97
        v_dual_fmac_f32 v22, v10, v97 :: v_dual_fmac_f32 v19, v11, v96
        v_dual_fmac_f32 v24, v8, v98 :: v_dual_fmac_f32 v29, v9, v99
        v_dual_fmac_f32 v28, v8, v99 :: v_dual_fmac_f32 v25, v9, v98
        v_dual_fmac_f32 v26, v10, v98 :: v_dual_fmac_f32 v31, v11, v99
        v_dual_fmac_f32 v30, v10, v99 :: v_dual_fmac_f32 v27, v11, v98
        v_dual_fmac_f32 v32, v8, v100 :: v_dual_fmac_f32 v37, v9, v101
        v_dual_fmac_f32 v36, v8, v101 :: v_dual_fmac_f32 v33, v9, v100
        v_dual_fmac_f32 v34, v10, v100 :: v_dual_fmac_f32 v39, v11, v101
        v_dual_fmac_f32 v38, v10, v101 :: v_dual_fmac_f32 v35, v11, v100
        v_dual_fmac_f32 v40, v8, v102 :: v_dual_fmac_f32 v45, v9, v103
        v_dual_fmac_f32 v44, v8, v103 :: v_dual_fmac_f32 v41, v9, v102
        v_dual_fmac_f32 v42, v10, v102 :: v_dual_fmac_f32 v47, v11, v103
        v_dual_fmac_f32 v46, v10, v103 :: v_dual_fmac_f32 v43, v11, v102
        v_dual_fmac_f32 v48, v8, v104 :: v_dual_fmac_f32 v53, v9, v105
        v_dual_fmac_f32 v52, v8, v105 :: v_dual_fmac_f32 v49, v9, v104
        v_dual_fmac_f32 v50, v10, v104 :: v_dual_fmac_f32 v55, v11, v105
        v_dual_fmac_f32 v54, v10, v105 :: v_dual_fmac_f32 v51, v11, v104
        v_dual_fmac_f32 v56, v8, v106 :: v_dual_fmac_f32 v61, v9, v107
        v_dual_fmac_f32 v60, v8, v107 :: v_dual_fmac_f32 v57, v9, v106
        v_dual_fmac_f32 v58, v10, v106 :: v_dual_fmac_f32 v63, v11, v107
        v_dual_fmac_f32 v62, v10, v107 :: v_dual_fmac_f32 v59, v11, v106
        v_dual_fmac_f32 v64, v8, v108 :: v_dual_fmac_f32 v69, v9, v109
        v_dual_fmac_f32 v68, v8, v109 :: v_dual_fmac_f32 v65, v9, v108
        v_dual_fmac_f32 v66, v10, v108 :: v_dual_fmac_f32 v71, v11, v109
        v_dual_fmac_f32 v70, v10, v109 :: v_dual_fmac_f32 v67, v11, v108
        v_dual_fmac_f32 v72, v8, v110 :: v_dual_fmac_f32 v77, v9, v111
        v_dual_fmac_f32 v76, v8, v111 :: v_dual_fmac_f32 v73, v9, v110
        v_dual_fmac_f32 v74, v10, v110 :: v_dual_fmac_f32 v79, v11, v111
        v_dual_fmac_f32 v78, v10, v111 :: v_dual_fmac_f32 v75, v11, v110
        global_load_dword v96, v1, s[36:37] offset:384
        global_load_dword v97, v1, s[38:39] offset:384
        global_load_dword v98, v1, s[40:41] offset:384
        global_load_dword v99, v1, s[42:43] offset:384
        global_load_dword v100, v1, s[44:45] offset:384
        global_load_dword v101, v1, s[46:47] offset:384
        global_load_dword v102, v1, s[48:49] offset:384
        global_load_dword v103, v1, s[50:51] offset:384
        global_load_dword v104, v1, s[52:53] offset:384
        global_load_dword v105, v1, s[54:55] offset:384
        global_load_dword v106, v1, s[56:57] offset:384
        global_load_dword v107, v1, s[58:59] offset:384
        global_load_dword v108, v1, s[60:61] offset:384
        global_load_dword v109, v1, s[62:63] offset:384
        global_load_dword v110, v1, s[64:65] offset:384
        global_load_dword v111, v1, s[66:67] offset:384
        v_cvt_f32_i32 v8, v120
        v_cvt_f32_i32 v9, v121
        v_cvt_f32_i32 v10, v122
        v_cvt_f32_i32 v11, v123
        v_mul_f32_dpp v8, v12, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v12, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v12, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v12, v11 row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v80 :: v_dual_fmac_f32 v21, v9, v81
        v_dual_fmac_f32 v20, v8, v81 :: v_dual_fmac_f32 v17, v9, v80
        v_dual_fmac_f32 v18, v10, v80 :: v_dual_fmac_f32 v23, v11, v81
        v_dual_fmac_f32 v22, v10, v81 :: v_dual_fmac_f32 v19, v11, v80
        v_dual_fmac_f32 v24, v8, v82 :: v_dual_fmac_f32 v29, v9, v83
        v_dual_fmac_f32 v28, v8, v83 :: v_dual_fmac_f32 v25, v9, v82
        v_dual_fmac_f32 v26, v10, v82 :: v_dual_fmac_f32 v31, v11, v83
        v_dual_fmac_f32 v30, v10, v83 :: v_dual_fmac_f32 v27, v11, v82
        v_dual_fmac_f32 v32, v8, v84 :: v_dual_fmac_f32 v37, v9, v85
        v_dual_fmac_f32 v36, v8, v85 :: v_dual_fmac_f32 v33, v9, v84
        v_dual_fmac_f32 v34, v10, v84 :: v_dual_fmac_f32 v39, v11, v85
        v_dual_fmac_f32 v38, v10, v85 :: v_dual_fmac_f32 v35, v11, v84
        v_dual_fmac_f32 v40, v8, v86 :: v_dual_fmac_f32 v45, v9, v87
        v_dual_fmac_f32 v44, v8, v87 :: v_dual_fmac_f32 v41, v9, v86
        v_dual_fmac_f32 v42, v10, v86 :: v_dual_fmac_f32 v47, v11, v87
        v_dual_fmac_f32 v46, v10, v87 :: v_dual_fmac_f32 v43, v11, v86
        v_dual_fmac_f32 v48, v8, v88 :: v_dual_fmac_f32 v53, v9, v89
        v_dual_fmac_f32 v52, v8, v89 :: v_dual_fmac_f32 v49, v9, v88
        v_dual_fmac_f32 v50, v10, v88 :: v_dual_fmac_f32 v55, v11, v89
        v_dual_fmac_f32 v54, v10, v89 :: v_dual_fmac_f32 v51, v11, v88
        v_dual_fmac_f32 v56, v8, v90 :: v_dual_fmac_f32 v61, v9, v91
        v_dual_fmac_f32 v60, v8, v91 :: v_dual_fmac_f32 v57, v9, v90
        v_dual_fmac_f32 v58, v10, v90 :: v_dual_fmac_f32 v63, v11, v91
        v_dual_fmac_f32 v62, v10, v91 :: v_dual_fmac_f32 v59, v11, v90
        v_dual_fmac_f32 v64, v8, v92 :: v_dual_fmac_f32 v69, v9, v93
        v_dual_fmac_f32 v68, v8, v93 :: v_dual_fmac_f32 v65, v9, v92
        v_dual_fmac_f32 v66, v10, v92 :: v_dual_fmac_f32 v71, v11, v93
        v_dual_fmac_f32 v70, v10, v93 :: v_dual_fmac_f32 v67, v11, v92
        v_dual_fmac_f32 v72, v8, v94 :: v_dual_fmac_f32 v77, v9, v95
        v_dual_fmac_f32 v76, v8, v95 :: v_dual_fmac_f32 v73, v9, v94
        v_dual_fmac_f32 v74, v10, v94 :: v_dual_fmac_f32 v79, v11, v95
        v_dual_fmac_f32 v78, v10, v95 :: v_dual_fmac_f32 v75, v11, v94
        global_load_dword v80, v1, s[36:37] offset:512
        global_load_dword v81, v1, s[38:39] offset:512
        global_load_dword v82, v1, s[40:41] offset:512
        global_load_dword v83, v1, s[42:43] offset:512
        global_load_dword v84, v1, s[44:45] offset:512
        global_load_dword v85, v1, s[46:47] offset:512
        global_load_dword v86, v1, s[48:49] offset:512
        global_load_dword v87, v1, s[50:51] offset:512
        global_load_dword v88, v1, s[52:53] offset:512
        global_load_dword v89, v1, s[54:55] offset:512
        global_load_dword v90, v1, s[56:57] offset:512
        global_load_dword v91, v1, s[58:59] offset:512
        global_load_dword v92, v1, s[60:61] offset:512
        global_load_dword v93, v1, s[62:63] offset:512
        global_load_dword v94, v1, s[64:65] offset:512
        global_load_dword v95, v1, s[66:67] offset:512
        v_cvt_f32_i32 v8, v124
        v_cvt_f32_i32 v9, v125
        v_cvt_f32_i32 v10, v126
        v_cvt_f32_i32 v11, v127
        v_mul_f32_dpp v8, v12, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v12, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v12, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v12, v11 row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v8, v96 :: v_dual_fmac_f32 v21, v9, v97
        v_dual_fmac_f32 v20, v8, v97 :: v_dual_fmac_f32 v17, v9, v96
        v_dual_fmac_f32 v18, v10, v96 :: v_dual_fmac_f32 v23, v11, v97
        v_dual_fmac_f32 v22, v10, v97 :: v_dual_fmac_f32 v19, v11, v96
        v_dual_fmac_f32 v24, v8, v98 :: v_dual_fmac_f32 v29, v9, v99
        v_dual_fmac_f32 v28, v8, v99 :: v_dual_fmac_f32 v25, v9, v98
        v_dual_fmac_f32 v26, v10, v98 :: v_dual_fmac_f32 v31, v11, v99
        v_dual_fmac_f32 v30, v10, v99 :: v_dual_fmac_f32 v27, v11, v98
        v_dual_fmac_f32 v32, v8, v100 :: v_dual_fmac_f32 v37, v9, v101
        v_dual_fmac_f32 v36, v8, v101 :: v_dual_fmac_f32 v33, v9, v100
        v_dual_fmac_f32 v34, v10, v100 :: v_dual_fmac_f32 v39, v11, v101
        v_dual_fmac_f32 v38, v10, v101 :: v_dual_fmac_f32 v35, v11, v100
        v_dual_fmac_f32 v40, v8, v102 :: v_dual_fmac_f32 v45, v9, v103
        v_dual_fmac_f32 v44, v8, v103 :: v_dual_fmac_f32 v41, v9, v102
        v_dual_fmac_f32 v42, v10, v102 :: v_dual_fmac_f32 v47, v11, v103
        v_dual_fmac_f32 v46, v10, v103 :: v_dual_fmac_f32 v43, v11, v102
        v_dual_fmac_f32 v48, v8, v104 :: v_dual_fmac_f32 v53, v9, v105
        v_dual_fmac_f32 v52, v8, v105 :: v_dual_fmac_f32 v49, v9, v104
        v_dual_fmac_f32 v50, v10, v104 :: v_dual_fmac_f32 v55, v11, v105
        v_dual_fmac_f32 v54, v10, v105 :: v_dual_fmac_f32 v51, v11, v104
        v_dual_fmac_f32 v56, v8, v106 :: v_dual_fmac_f32 v61, v9, v107
        v_dual_fmac_f32 v60, v8, v107 :: v_dual_fmac_f32 v57, v9, v106
        v_dual_fmac_f32 v58, v10, v106 :: v_dual_fmac_f32 v63, v11, v107
        v_dual_fmac_f32 v62, v10, v107 :: v_dual_fmac_f32 v59, v11, v106
        v_dual_fmac_f32 v64, v8, v108 :: v_dual_fmac_f32 v69, v9, v109
        v_dual_fmac_f32 v68, v8, v109 :: v_dual_fmac_f32 v65, v9, v108
        v_dual_fmac_f32 v66, v10, v108 :: v_dual_fmac_f32 v71, v11, v109
        v_dual_fmac_f32 v70, v10, v109 :: v_dual_fmac_f32 v67, v11, v108
        v_dual_fmac_f32 v72, v8, v110 :: v_dual_fmac_f32 v77, v9, v111
        v_dual_fmac_f32 v76, v8, v111 :: v_dual_fmac_f32 v73, v9, v110
        v_dual_fmac_f32 v74, v10, v110 :: v_dual_fmac_f32 v79, v11, v111
        v_dual_fmac_f32 v78, v10, v111 :: v_dual_fmac_f32 v75, v11, v110
        global_load_dword v96, v1, s[36:37] offset:640
        global_load_dword v97, v1, s[38:39] offset:640
        global_load_dword v98, v1, s[40:41] offset:640
        global_load_dword v99, v1, s[42:43] offset:640
        global_load_dword v100, v1, s[44:45] offset:640
        global_load_dword v101, v1, s[46:47] offset:640
        global_load_dword v102, v1, s[48:49] offset:640
        global_load_dword v103, v1, s[50:51] offset:640
        global_load_dword v104, v1, s[52:53] offset:640
        global_load_dword v105, v1, s[54:55] offset:640
        global_load_dword v106, v1, s[56:57] offset:640
        global_load_dword v107, v1, s[58:59] offset:640
        global_load_dword v108, v1, s[60:61] offset:640
        global_load_dword v109, v1, s[62:63] offset:640
        global_load_dword v110, v1, s[64:65] offset:640
        global_load_dword v111, v1, s[66:67] offset:640
        v_cvt_f32_i32 v8, v128
        v_cvt_f32_i32 v9, v129
        v_cvt_f32_i32 v10, v130
        v_cvt_f32_i32 v11, v131
        v_mul_f32_dpp v8, v13, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v13, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v13, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v13, v11 row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v8, v80 :: v_dual_fmac_f32 v21, v9, v81
        v_dual_fmac_f32 v20, v8, v81 :: v_dual_fmac_f32 v17, v9, v80
        v_dual_fmac_f32 v18, v10, v80 :: v_dual_fmac_f32 v23, v11, v81
        v_dual_fmac_f32 v22, v10, v81 :: v_dual_fmac_f32 v19, v11, v80
        v_dual_fmac_f32 v24, v8, v82 :: v_dual_fmac_f32 v29, v9, v83
        v_dual_fmac_f32 v28, v8, v83 :: v_dual_fmac_f32 v25, v9, v82
        v_dual_fmac_f32 v26, v10, v82 :: v_dual_fmac_f32 v31, v11, v83
        v_dual_fmac_f32 v30, v10, v83 :: v_dual_fmac_f32 v27, v11, v82
        v_dual_fmac_f32 v32, v8, v84 :: v_dual_fmac_f32 v37, v9, v85
        v_dual_fmac_f32 v36, v8, v85 :: v_dual_fmac_f32 v33, v9, v84
        v_dual_fmac_f32 v34, v10, v84 :: v_dual_fmac_f32 v39, v11, v85
        v_dual_fmac_f32 v38, v10, v85 :: v_dual_fmac_f32 v35, v11, v84
        v_dual_fmac_f32 v40, v8, v86 :: v_dual_fmac_f32 v45, v9, v87
        v_dual_fmac_f32 v44, v8, v87 :: v_dual_fmac_f32 v41, v9, v86
        v_dual_fmac_f32 v42, v10, v86 :: v_dual_fmac_f32 v47, v11, v87
        v_dual_fmac_f32 v46, v10, v87 :: v_dual_fmac_f32 v43, v11, v86
        v_dual_fmac_f32 v48, v8, v88 :: v_dual_fmac_f32 v53, v9, v89
        v_dual_fmac_f32 v52, v8, v89 :: v_dual_fmac_f32 v49, v9, v88
        v_dual_fmac_f32 v50, v10, v88 :: v_dual_fmac_f32 v55, v11, v89
        v_dual_fmac_f32 v54, v10, v89 :: v_dual_fmac_f32 v51, v11, v88
        v_dual_fmac_f32 v56, v8, v90 :: v_dual_fmac_f32 v61, v9, v91
        v_dual_fmac_f32 v60, v8, v91 :: v_dual_fmac_f32 v57, v9, v90
        v_dual_fmac_f32 v58, v10, v90 :: v_dual_fmac_f32 v63, v11, v91
        v_dual_fmac_f32 v62, v10, v91 :: v_dual_fmac_f32 v59, v11, v90
        v_dual_fmac_f32 v64, v8, v92 :: v_dual_fmac_f32 v69, v9, v93
        v_dual_fmac_f32 v68, v8, v93 :: v_dual_fmac_f32 v65, v9, v92
        v_dual_fmac_f32 v66, v10, v92 :: v_dual_fmac_f32 v71, v11, v93
        v_dual_fmac_f32 v70, v10, v93 :: v_dual_fmac_f32 v67, v11, v92
        v_dual_fmac_f32 v72, v8, v94 :: v_dual_fmac_f32 v77, v9, v95
        v_dual_fmac_f32 v76, v8, v95 :: v_dual_fmac_f32 v73, v9, v94
        v_dual_fmac_f32 v74, v10, v94 :: v_dual_fmac_f32 v79, v11, v95
        v_dual_fmac_f32 v78, v10, v95 :: v_dual_fmac_f32 v75, v11, v94
        global_load_dword v80, v1, s[36:37] offset:768
        global_load_dword v81, v1, s[38:39] offset:768
        global_load_dword v82, v1, s[40:41] offset:768
        global_load_dword v83, v1, s[42:43] offset:768
        global_load_dword v84, v1, s[44:45] offset:768
        global_load_dword v85, v1, s[46:47] offset:768
        global_load_dword v86, v1, s[48:49] offset:768
        global_load_dword v87, v1, s[50:51] offset:768
        global_load_dword v88, v1, s[52:53] offset:768
        global_load_dword v89, v1, s[54:55] offset:768
        global_load_dword v90, v1, s[56:57] offset:768
        global_load_dword v91, v1, s[58:59] offset:768
        global_load_dword v92, v1, s[60:61] offset:768
        global_load_dword v93, v1, s[62:63] offset:768
        global_load_dword v94, v1, s[64:65] offset:768
        global_load_dword v95, v1, s[66:67] offset:768
        v_cvt_f32_i32 v8, v132
        v_cvt_f32_i32 v9, v133
        v_cvt_f32_i32 v10, v134
        v_cvt_f32_i32 v11, v135
        v_mul_f32_dpp v8, v13, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v13, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v13, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v13, v11 row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v8, v96 :: v_dual_fmac_f32 v21, v9, v97
        v_dual_fmac_f32 v20, v8, v97 :: v_dual_fmac_f32 v17, v9, v96
        v_dual_fmac_f32 v18, v10, v96 :: v_dual_fmac_f32 v23, v11, v97
        v_dual_fmac_f32 v22, v10, v97 :: v_dual_fmac_f32 v19, v11, v96
        v_dual_fmac_f32 v24, v8, v98 :: v_dual_fmac_f32 v29, v9, v99
        v_dual_fmac_f32 v28, v8, v99 :: v_dual_fmac_f32 v25, v9, v98
        v_dual_fmac_f32 v26, v10, v98 :: v_dual_fmac_f32 v31, v11, v99
        v_dual_fmac_f32 v30, v10, v99 :: v_dual_fmac_f32 v27, v11, v98
        v_dual_fmac_f32 v32, v8, v100 :: v_dual_fmac_f32 v37, v9, v101
        v_dual_fmac_f32 v36, v8, v101 :: v_dual_fmac_f32 v33, v9, v100
        v_dual_fmac_f32 v34, v10, v100 :: v_dual_fmac_f32 v39, v11, v101
        v_dual_fmac_f32 v38, v10, v101 :: v_dual_fmac_f32 v35, v11, v100
        v_dual_fmac_f32 v40, v8, v102 :: v_dual_fmac_f32 v45, v9, v103
        v_dual_fmac_f32 v44, v8, v103 :: v_dual_fmac_f32 v41, v9, v102
        v_dual_fmac_f32 v42, v10, v102 :: v_dual_fmac_f32 v47, v11, v103
        v_dual_fmac_f32 v46, v10, v103 :: v_dual_fmac_f32 v43, v11, v102
        v_dual_fmac_f32 v48, v8, v104 :: v_dual_fmac_f32 v53, v9, v105
        v_dual_fmac_f32 v52, v8, v105 :: v_dual_fmac_f32 v49, v9, v104
        v_dual_fmac_f32 v50, v10, v104 :: v_dual_fmac_f32 v55, v11, v105
        v_dual_fmac_f32 v54, v10, v105 :: v_dual_fmac_f32 v51, v11, v104
        v_dual_fmac_f32 v56, v8, v106 :: v_dual_fmac_f32 v61, v9, v107
        v_dual_fmac_f32 v60, v8, v107 :: v_dual_fmac_f32 v57, v9, v106
        v_dual_fmac_f32 v58, v10, v106 :: v_dual_fmac_f32 v63, v11, v107
        v_dual_fmac_f32 v62, v10, v107 :: v_dual_fmac_f32 v59, v11, v106
        v_dual_fmac_f32 v64, v8, v108 :: v_dual_fmac_f32 v69, v9, v109
        v_dual_fmac_f32 v68, v8, v109 :: v_dual_fmac_f32 v65, v9, v108
        v_dual_fmac_f32 v66, v10, v108 :: v_dual_fmac_f32 v71, v11, v109
        v_dual_fmac_f32 v70, v10, v109 :: v_dual_fmac_f32 v67, v11, v108
        v_dual_fmac_f32 v72, v8, v110 :: v_dual_fmac_f32 v77, v9, v111
        v_dual_fmac_f32 v76, v8, v111 :: v_dual_fmac_f32 v73, v9, v110
        v_dual_fmac_f32 v74, v10, v110 :: v_dual_fmac_f32 v79, v11, v111
        v_dual_fmac_f32 v78, v10, v111 :: v_dual_fmac_f32 v75, v11, v110
        global_load_dword v96, v1, s[36:37] offset:896
        global_load_dword v97, v1, s[38:39] offset:896
        global_load_dword v98, v1, s[40:41] offset:896
        global_load_dword v99, v1, s[42:43] offset:896
        global_load_dword v100, v1, s[44:45] offset:896
        global_load_dword v101, v1, s[46:47] offset:896
        global_load_dword v102, v1, s[48:49] offset:896
        global_load_dword v103, v1, s[50:51] offset:896
        global_load_dword v104, v1, s[52:53] offset:896
        global_load_dword v105, v1, s[54:55] offset:896
        global_load_dword v106, v1, s[56:57] offset:896
        global_load_dword v107, v1, s[58:59] offset:896
        global_load_dword v108, v1, s[60:61] offset:896
        global_load_dword v109, v1, s[62:63] offset:896
        global_load_dword v110, v1, s[64:65] offset:896
        global_load_dword v111, v1, s[66:67] offset:896
        v_cvt_f32_i32 v8, v136
        v_cvt_f32_i32 v9, v137
        v_cvt_f32_i32 v10, v138
        v_cvt_f32_i32 v11, v139
        v_mul_f32_dpp v8, v13, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v13, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v13, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v13, v11 row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v8, v80 :: v_dual_fmac_f32 v21, v9, v81
        v_dual_fmac_f32 v20, v8, v81 :: v_dual_fmac_f32 v17, v9, v80
        v_dual_fmac_f32 v18, v10, v80 :: v_dual_fmac_f32 v23, v11, v81
        v_dual_fmac_f32 v22, v10, v81 :: v_dual_fmac_f32 v19, v11, v80
        v_dual_fmac_f32 v24, v8, v82 :: v_dual_fmac_f32 v29, v9, v83
        v_dual_fmac_f32 v28, v8, v83 :: v_dual_fmac_f32 v25, v9, v82
        v_dual_fmac_f32 v26, v10, v82 :: v_dual_fmac_f32 v31, v11, v83
        v_dual_fmac_f32 v30, v10, v83 :: v_dual_fmac_f32 v27, v11, v82
        v_dual_fmac_f32 v32, v8, v84 :: v_dual_fmac_f32 v37, v9, v85
        v_dual_fmac_f32 v36, v8, v85 :: v_dual_fmac_f32 v33, v9, v84
        v_dual_fmac_f32 v34, v10, v84 :: v_dual_fmac_f32 v39, v11, v85
        v_dual_fmac_f32 v38, v10, v85 :: v_dual_fmac_f32 v35, v11, v84
        v_dual_fmac_f32 v40, v8, v86 :: v_dual_fmac_f32 v45, v9, v87
        v_dual_fmac_f32 v44, v8, v87 :: v_dual_fmac_f32 v41, v9, v86
        v_dual_fmac_f32 v42, v10, v86 :: v_dual_fmac_f32 v47, v11, v87
        v_dual_fmac_f32 v46, v10, v87 :: v_dual_fmac_f32 v43, v11, v86
        v_dual_fmac_f32 v48, v8, v88 :: v_dual_fmac_f32 v53, v9, v89
        v_dual_fmac_f32 v52, v8, v89 :: v_dual_fmac_f32 v49, v9, v88
        v_dual_fmac_f32 v50, v10, v88 :: v_dual_fmac_f32 v55, v11, v89
        v_dual_fmac_f32 v54, v10, v89 :: v_dual_fmac_f32 v51, v11, v88
        v_dual_fmac_f32 v56, v8, v90 :: v_dual_fmac_f32 v61, v9, v91
        v_dual_fmac_f32 v60, v8, v91 :: v_dual_fmac_f32 v57, v9, v90
        v_dual_fmac_f32 v58, v10, v90 :: v_dual_fmac_f32 v63, v11, v91
        v_dual_fmac_f32 v62, v10, v91 :: v_dual_fmac_f32 v59, v11, v90
        v_dual_fmac_f32 v64, v8, v92 :: v_dual_fmac_f32 v69, v9, v93
        v_dual_fmac_f32 v68, v8, v93 :: v_dual_fmac_f32 v65, v9, v92
        v_dual_fmac_f32 v66, v10, v92 :: v_dual_fmac_f32 v71, v11, v93
        v_dual_fmac_f32 v70, v10, v93 :: v_dual_fmac_f32 v67, v11, v92
        v_dual_fmac_f32 v72, v8, v94 :: v_dual_fmac_f32 v77, v9, v95
        v_dual_fmac_f32 v76, v8, v95 :: v_dual_fmac_f32 v73, v9, v94
        v_dual_fmac_f32 v74, v10, v94 :: v_dual_fmac_f32 v79, v11, v95
        v_dual_fmac_f32 v78, v10, v95 :: v_dual_fmac_f32 v75, v11, v94
        v_cvt_f32_i32 v8, v140
        v_cvt_f32_i32 v9, v141
        v_cvt_f32_i32 v10, v142
        v_cvt_f32_i32 v11, v143
        v_mul_f32_dpp v8, v13, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v13, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v13, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v13, v11 row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v8, v96 :: v_dual_fmac_f32 v21, v9, v97
        v_dual_fmac_f32 v20, v8, v97 :: v_dual_fmac_f32 v17, v9, v96
        v_dual_fmac_f32 v18, v10, v96 :: v_dual_fmac_f32 v23, v11, v97
        v_dual_fmac_f32 v22, v10, v97 :: v_dual_fmac_f32 v19, v11, v96
        v_dual_fmac_f32 v24, v8, v98 :: v_dual_fmac_f32 v29, v9, v99
        v_dual_fmac_f32 v28, v8, v99 :: v_dual_fmac_f32 v25, v9, v98
        v_dual_fmac_f32 v26, v10, v98 :: v_dual_fmac_f32 v31, v11, v99
        v_dual_fmac_f32 v30, v10, v99 :: v_dual_fmac_f32 v27, v11, v98
        v_dual_fmac_f32 v32, v8, v100 :: v_dual_fmac_f32 v37, v9, v101
        v_dual_fmac_f32 v36, v8, v101 :: v_dual_fmac_f32 v33, v9, v100
        v_dual_fmac_f32 v34, v10, v100 :: v_dual_fmac_f32 v39, v11, v101
        v_dual_fmac_f32 v38, v10, v101 :: v_dual_fmac_f32 v35, v11, v100
        v_dual_fmac_f32 v40, v8, v102 :: v_dual_fmac_f32 v45, v9, v103
        v_dual_fmac_f32 v44, v8, v103 :: v_dual_fmac_f32 v41, v9, v102
        v_dual_fmac_f32 v42, v10, v102 :: v_dual_fmac_f32 v47, v11, v103
        v_dual_fmac_f32 v46, v10, v103 :: v_dual_fmac_f32 v43, v11, v102
        v_dual_fmac_f32 v48, v8, v104 :: v_dual_fmac_f32 v53, v9, v105
        v_dual_fmac_f32 v52, v8, v105 :: v_dual_fmac_f32 v49, v9, v104
        v_dual_fmac_f32 v50, v10, v104 :: v_dual_fmac_f32 v55, v11, v105
        v_dual_fmac_f32 v54, v10, v105 :: v_dual_fmac_f32 v51, v11, v104
        v_dual_fmac_f32 v56, v8, v106 :: v_dual_fmac_f32 v61, v9, v107
        v_dual_fmac_f32 v60, v8, v107 :: v_dual_fmac_f32 v57, v9, v106
        v_dual_fmac_f32 v58, v10, v106 :: v_dual_fmac_f32 v63, v11, v107
        v_dual_fmac_f32 v62, v10, v107 :: v_dual_fmac_f32 v59, v11, v106
        v_dual_fmac_f32 v64, v8, v108 :: v_dual_fmac_f32 v69, v9, v109
        v_dual_fmac_f32 v68, v8, v109 :: v_dual_fmac_f32 v65, v9, v108
        v_dual_fmac_f32 v66, v10, v108 :: v_dual_fmac_f32 v71, v11, v109
        v_dual_fmac_f32 v70, v10, v109 :: v_dual_fmac_f32 v67, v11, v108
        v_dual_fmac_f32 v72, v8, v110 :: v_dual_fmac_f32 v77, v9, v111
        v_dual_fmac_f32 v76, v8, v111 :: v_dual_fmac_f32 v73, v9, v110
        v_dual_fmac_f32 v74, v10, v110 :: v_dual_fmac_f32 v79, v11, v111
        v_dual_fmac_f32 v78, v10, v111 :: v_dual_fmac_f32 v75, v11, v110
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 272, v2
        v_add_u32 v3, 272, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn8x16
        s_branch .Lreduce16
.Lreduce16:
        v_cndmask_b32 v12, v32, v16, s78
        v_cndmask_b32 v16, v16, v32, s78
        v_cndmask_b32 v13, v33, v17, s78
        v_cndmask_b32 v17, v17, v33, s78
        v_cndmask_b32 v14, v34, v18, s78
        v_cndmask_b32 v18, v18, v34, s78
        v_cndmask_b32 v15, v35, v19, s78
        v_cndmask_b32 v19, v19, v35, s78
        v_permlanex16_b32 v12, v12, s76, s77
        v_permlanex16_b32 v13, v13, s76, s77
        v_permlanex16_b32 v14, v14, s76, s77
        v_permlanex16_b32 v15, v15, s76, s77
        v_dual_add_f32 v16, v16, v12 :: v_dual_add_f32 v17, v17, v13
        v_dual_add_f32 v18, v18, v14 :: v_dual_add_f32 v19, v19, v15
        v_cndmask_b32 v12, v36, v20, s78
        v_cndmask_b32 v20, v20, v36, s78
        v_cndmask_b32 v13, v37, v21, s78
        v_cndmask_b32 v21, v21, v37, s78
        v_cndmask_b32 v14, v38, v22, s78
        v_cndmask_b32 v22, v22, v38, s78
        v_cndmask_b32 v15, v39, v23, s78
        v_cndmask_b32 v23, v23, v39, s78
        v_permlanex16_b32 v12, v12, s76, s77
        v_permlanex16_b32 v13, v13, s76, s77
        v_permlanex16_b32 v14, v14, s76, s77
        v_permlanex16_b32 v15, v15, s76, s77
        v_dual_add_f32 v20, v20, v12 :: v_dual_add_f32 v21, v21, v13
        v_dual_add_f32 v22, v22, v14 :: v_dual_add_f32 v23, v23, v15
        v_cndmask_b32 v12, v40, v24, s78
        v_cndmask_b32 v24, v24, v40, s78
        v_cndmask_b32 v13, v41, v25, s78
        v_cndmask_b32 v25, v25, v41, s78
        v_cndmask_b32 v14, v42, v26, s78
        v_cndmask_b32 v26, v26, v42, s78
        v_cndmask_b32 v15, v43, v27, s78
        v_cndmask_b32 v27, v27, v43, s78
        v_permlanex16_b32 v12, v12, s76, s77
        v_permlanex16_b32 v13, v13, s76, s77
        v_permlanex16_b32 v14, v14, s76, s77
        v_permlanex16_b32 v15, v15, s76, s77
        v_dual_add_f32 v24, v24, v12 :: v_dual_add_f32 v25, v25, v13
        v_dual_add_f32 v26, v26, v14 :: v_dual_add_f32 v27, v27, v15
        v_cndmask_b32 v12, v44, v28, s78
        v_cndmask_b32 v28, v28, v44, s78
        v_cndmask_b32 v13, v45, v29, s78
        v_cndmask_b32 v29, v29, v45, s78
        v_cndmask_b32 v14, v46, v30, s78
        v_cndmask_b32 v30, v30, v46, s78
        v_cndmask_b32 v15, v47, v31, s78
        v_cndmask_b32 v31, v31, v47, s78
        v_permlanex16_b32 v12, v12, s76, s77
        v_permlanex16_b32 v13, v13, s76, s77
        v_permlanex16_b32 v14, v14, s76, s77
        v_permlanex16_b32 v15, v15, s76, s77
        v_dual_add_f32 v28, v28, v12 :: v_dual_add_f32 v29, v29, v13
        v_dual_add_f32 v30, v30, v14 :: v_dual_add_f32 v31, v31, v15
        v_add_f32_dpp v16, v16, v16 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v24, v24, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v25, v25, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v26, v26, v26 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v27, v27, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v28, v28, v28 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v29, v29, v29 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v30, v30, v30 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v31, v31, v31 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v24, s79
        v_cndmask_b32 v17, v17, v25, s79
        v_cndmask_b32 v18, v18, v26, s79
        v_cndmask_b32 v19, v19, v27, s79
        v_cndmask_b32 v20, v20, v28, s79
        v_cndmask_b32 v21, v21, v29, s79
        v_cndmask_b32 v22, v22, v30, s79
        v_cndmask_b32 v23, v23, v31, s79
        v_add_f32_dpp v16, v16, v16 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v20, s80
        v_cndmask_b32 v17, v17, v21, s80
        v_cndmask_b32 v18, v18, v22, s80
        v_cndmask_b32 v19, v19, v23, s80
        v_add_f32_dpp v16, v16, v16 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v18, s81
        v_cndmask_b32 v17, v17, v19, s81
        v_add_f32_dpp v16, v16, v16 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v17, s82
        v_cndmask_b32 v12, v64, v48, s78
        v_cndmask_b32 v48, v48, v64, s78
        v_cndmask_b32 v13, v65, v49, s78
        v_cndmask_b32 v49, v49, v65, s78
        v_cndmask_b32 v14, v66, v50, s78
        v_cndmask_b32 v50, v50, v66, s78
        v_cndmask_b32 v15, v67, v51, s78
        v_cndmask_b32 v51, v51, v67, s78
        v_permlanex16_b32 v12, v12, s76, s77
        v_permlanex16_b32 v13, v13, s76, s77
        v_permlanex16_b32 v14, v14, s76, s77
        v_permlanex16_b32 v15, v15, s76, s77
        v_dual_add_f32 v48, v48, v12 :: v_dual_add_f32 v49, v49, v13
        v_dual_add_f32 v50, v50, v14 :: v_dual_add_f32 v51, v51, v15
        v_cndmask_b32 v12, v68, v52, s78
        v_cndmask_b32 v52, v52, v68, s78
        v_cndmask_b32 v13, v69, v53, s78
        v_cndmask_b32 v53, v53, v69, s78
        v_cndmask_b32 v14, v70, v54, s78
        v_cndmask_b32 v54, v54, v70, s78
        v_cndmask_b32 v15, v71, v55, s78
        v_cndmask_b32 v55, v55, v71, s78
        v_permlanex16_b32 v12, v12, s76, s77
        v_permlanex16_b32 v13, v13, s76, s77
        v_permlanex16_b32 v14, v14, s76, s77
        v_permlanex16_b32 v15, v15, s76, s77
        v_dual_add_f32 v52, v52, v12 :: v_dual_add_f32 v53, v53, v13
        v_dual_add_f32 v54, v54, v14 :: v_dual_add_f32 v55, v55, v15
        v_cndmask_b32 v12, v72, v56, s78
        v_cndmask_b32 v56, v56, v72, s78
        v_cndmask_b32 v13, v73, v57, s78
        v_cndmask_b32 v57, v57, v73, s78
        v_cndmask_b32 v14, v74, v58, s78
        v_cndmask_b32 v58, v58, v74, s78
        v_cndmask_b32 v15, v75, v59, s78
        v_cndmask_b32 v59, v59, v75, s78
        v_permlanex16_b32 v12, v12, s76, s77
        v_permlanex16_b32 v13, v13, s76, s77
        v_permlanex16_b32 v14, v14, s76, s77
        v_permlanex16_b32 v15, v15, s76, s77
        v_dual_add_f32 v56, v56, v12 :: v_dual_add_f32 v57, v57, v13
        v_dual_add_f32 v58, v58, v14 :: v_dual_add_f32 v59, v59, v15
        v_cndmask_b32 v12, v76, v60, s78
        v_cndmask_b32 v60, v60, v76, s78
        v_cndmask_b32 v13, v77, v61, s78
        v_cndmask_b32 v61, v61, v77, s78
        v_cndmask_b32 v14, v78, v62, s78
        v_cndmask_b32 v62, v62, v78, s78
        v_cndmask_b32 v15, v79, v63, s78
        v_cndmask_b32 v63, v63, v79, s78
        v_permlanex16_b32 v12, v12, s76, s77
        v_permlanex16_b32 v13, v13, s76, s77
        v_permlanex16_b32 v14, v14, s76, s77
        v_permlanex16_b32 v15, v15, s76, s77
        v_dual_add_f32 v60, v60, v12 :: v_dual_add_f32 v61, v61, v13
        v_dual_add_f32 v62, v62, v14 :: v_dual_add_f32 v63, v63, v15
        v_add_f32_dpp v48, v48, v48 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v49, v49, v49 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v50, v50, v50 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v51, v51, v51 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v52, v52, v52 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v53, v53, v53 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v54, v54, v54 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v55, v55, v55 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v56, v56, v56 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v57, v57, v57 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v58, v58, v58 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v59, v59, v59 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v61, v61, v61 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v62, v62, v62 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v63, v63, v63 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v48, v48, v56, s79
        v_cndmask_b32 v49, v49, v57, s79
        v_cndmask_b32 v50, v50, v58, s79
        v_cndmask_b32 v51, v51, v59, s79
        v_cndmask_b32 v52, v52, v60, s79
        v_cndmask_b32 v53, v53, v61, s79
        v_cndmask_b32 v54, v54, v62, s79
        v_cndmask_b32 v55, v55, v63, s79
        v_add_f32_dpp v48, v48, v48 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v49, v49, v49 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v50, v50, v50 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v51, v51, v51 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v52, v52, v52 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v53, v53, v53 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v54, v54, v54 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v55, v55, v55 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v48, v48, v52, s80
        v_cndmask_b32 v49, v49, v53, s80
        v_cndmask_b32 v50, v50, v54, s80
        v_cndmask_b32 v51, v51, v55, s80
        v_add_f32_dpp v48, v48, v48 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v49, v49, v49 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v50, v50, v50 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v51, v51, v51 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v48, v48, v50, s81
        v_cndmask_b32 v49, v49, v51, s81
        v_add_f32_dpp v48, v48, v48 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v49, v49, v49 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v48, v48, v49, s82
        s_cmp_eq_u32 s101, 0
        s_cbranch_scc1 .Lstore16
        v_mov_b32 v4, 0
        v_maximum_f32 v16, v16, v4
        v_mul_f32 v5, 0x3d800000, v16
        v_mul_f32 v8, 0xc038aa3b, v5
        v_exp_f32 v8, v8
        v_mul_f32 v6, v5, v5
        v_mov_b32 v7, 0x3cb327a4
        v_fma_f32 v7, v7, v6, 0xbd5d0dd1
        v_sub_f32 v9, 1.0, v8
        v_add_f32 v10, 1.0, v8
        v_rcp_f32 v10, v10
        v_fma_f32 v7, v7, v6, 0x3e088889
        v_fma_f32 v7, v7, v6, 0xbeaaaaab
        v_fma_f32 v7, v7, v6, 1.0
        v_mul_f32 v7, v7, v5
        v_mul_f32 v11, v9, v10
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v5
        v_cndmask_b32 v16, v11, v7, vcc_lo
        v_mul_f32 v16, 0x41800000, v16
        v_mul_f32 v16, v16, v16
        v_mov_b32 v4, 0
        v_maximum_f32 v48, v48, v4
        v_mul_f32 v5, 0x3d800000, v48
        v_mul_f32 v8, 0xc038aa3b, v5
        v_exp_f32 v8, v8
        v_mul_f32 v6, v5, v5
        v_mov_b32 v7, 0x3cb327a4
        v_fma_f32 v7, v7, v6, 0xbd5d0dd1
        v_sub_f32 v9, 1.0, v8
        v_add_f32 v10, 1.0, v8
        v_rcp_f32 v10, v10
        v_fma_f32 v7, v7, v6, 0x3e088889
        v_fma_f32 v7, v7, v6, 0xbeaaaaab
        v_fma_f32 v7, v7, v6, 1.0
        v_mul_f32 v7, v7, v5
        v_mul_f32 v11, v9, v10
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v48, v11, v7, vcc_lo
        v_mul_f32 v48, 0x41800000, v48
        v_mul_f32 v48, v48, v48
.Lstore16:
        v_and_b32 v4, 3, v0
        v_lshlrev_b32 v4, 2, v4
        v_lshrrev_b32 v5, 2, v0
        v_mul_u32_u24 v6, s18, v5
        v_add_u32 v6, v4, v6
        global_store_dword v6, v16, s[8:9]
        v_add_u32 v5, 8, v5
        v_mul_u32_u24 v6, s18, v5
        v_add_u32 v6, v4, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_and_saveexec_b32 s98, vcc_lo
        global_store_dword v6, v48, s[8:9]
        s_wait_storecnt 0x0
        s_branch .Ldone
.Ldone:
        s_endpgm
