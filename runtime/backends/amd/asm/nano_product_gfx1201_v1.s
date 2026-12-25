// =============================================================================
// File: nano_product_gfx1201_v1.s
// Description: Nano matrix products of four matrix rows a wave over one token row and unmodified F32, BF16, Q8_0, MXFP4 and K blocks.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_product_gfx1201_v1.s
// =============================================================================

        .text
        // weights, input, output, turns of 256 columns, GGUF type, table of an indexed type
        // bytes between two runs of matrix rows, waves of a run or zero: the results lie side by side
        // -1 for those bytes: the weights are a list of matrices of one run each, the address of its weights, or zero for none, and of its input
        // type bit 31 stores (16 * tanh(max(sum, 0) / 16))^2 instead of the row sum
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[28:31], s[0:1], 0x20
        s_mov_b32 s12, ttmp9
        s_mov_b32 s76, 0x76543210
        s_mov_b32 s77, 0xfedcba98
        s_mov_b32 s78, 0xffff0000
        s_mov_b32 s79, 0xcccccccc
        s_mov_b32 s80, 0xaaaaaaaa
        s_mov_b32 s81, 0xff00ff00
        v_lshlrev_b32 v1, 2, v0
        v_mov_b32 v4, 0x80000000
        v_mov_b32 v6, 0x05040100
        v_mov_b32 v7, 0x06020400
        v_cndmask_b32 v6, v6, 0x03020706, s79
        v_cndmask_b32 v7, v7, 0x03070105, s80
        v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0
        v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v19, 0
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Ldone
        s_lshr_b32 s24, s11, 31
        s_and_b32 s11, s11, 0x7fffffff
        s_lshl_b32 s14, s12, 4
        s_add_u32 s8, s8, s14
        s_addc_u32 s9, s9, 0
        s_cmp_eq_u32 s31, 0
        s_cbranch_scc1 .Lplaced
        s_mov_b32 s13, 0
        s_cmp_eq_u32 s30, -1
        s_cbranch_scc1 .Lpart
        s_mov_b32 s13, s12
.Lrun:
        s_cmp_lt_u32 s13, s31
        s_cbranch_scc1 .Lplaced
        s_sub_u32 s13, s13, s31
        s_add_u32 s4, s4, s30
        s_addc_u32 s5, s5, 0
        s_branch .Lrun
.Lnext:
        s_add_u32 s13, s13, 16
        s_sub_u32 s12, s12, s31
.Lpart:
        s_cmp_ge_u32 s12, s31
        s_cbranch_scc1 .Lnext
        s_load_dwordx4 s[4:7], s[4:5], s13
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ldone
.Lplaced:
        s_cmp_eq_u32 s11, 39
        s_cbranch_scc1 .Ltype39
        s_cmp_eq_u32 s11, 8
        s_cbranch_scc1 .Ltype8
        s_cmp_eq_u32 s11, 14
        s_cbranch_scc1 .Ltype14
        s_cmp_eq_u32 s11, 13
        s_cbranch_scc1 .Ltype13
        s_cmp_eq_u32 s11, 12
        s_cbranch_scc1 .Ltype12
        s_cmp_eq_u32 s11, 30
        s_cbranch_scc1 .Ltype30
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Ltype0
        s_branch .Ldone
.Ltype39:
        s_mul_i32 s15, s10, 136
        s_mul_i32 s14, s15, s12
        s_lshl_b32 s14, s14, 2
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_and_b32 v10, 3, v0
        v_mul_u32_u24 v2, s15, v10
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s15, v3
        v_mul_u32_u24 v11, 17, v10
        v_add_u32 v3, v3, v11
        v_and_b32 v11, 12, v0
        v_lshrrev_b32 v14, 4, v0
        v_mul_u32_u24 v15, 17, v14
        v_add3_u32 v2, v2, v11, v15
        v_add_u32 v2, 1, v2
        v_lshlrev_b32 v5, 2, v14
        v_sub_u32 v84, 4, v5
        s_mov_b32 s84, 0x07070707
        s_mov_b32 s85, 0x46444240
        s_mov_b32 s86, 0x3e3c3800
        s_mov_b32 s87, 0x80808080
        s_mov_b32 s88, 0x010c000c
        s_mov_b32 s89, 0x030c020c
        s_mov_b32 s90, 0x00400000
        global_load_ubyte v28, v3, s[4:5]
        global_load_ubyte v29, v3, s[4:5] offset:68
        global_load_dword v20, v2, s[4:5]
        global_load_dword v22, v1, s[6:7]
        global_load_dword v23, v1, s[6:7] offset:128
        global_load_dword v21, v2, s[4:5] offset:34
        global_load_dword v26, v1, s[6:7] offset:256
        global_load_dword v27, v1, s[6:7] offset:384
        global_load_dword v24, v2, s[4:5] offset:68
        global_load_dword v30, v1, s[6:7] offset:512
        global_load_dword v31, v1, s[6:7] offset:640
        global_load_dword v25, v2, s[4:5] offset:102
        global_load_dword v34, v1, s[6:7] offset:768
        global_load_dword v35, v1, s[6:7] offset:896
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lshort39
        global_load_ubyte v44, v3, s[4:5] offset:136
        global_load_ubyte v45, v3, s[4:5] offset:204
        global_load_dword v36, v2, s[4:5] offset:136
        global_load_dword v38, v1, s[6:7] offset:1024
        global_load_dword v39, v1, s[6:7] offset:1152
        global_load_dword v37, v2, s[4:5] offset:170
        global_load_dword v42, v1, s[6:7] offset:1280
        global_load_dword v43, v1, s[6:7] offset:1408
        global_load_dword v40, v2, s[4:5] offset:204
        global_load_dword v46, v1, s[6:7] offset:1536
        global_load_dword v47, v1, s[6:7] offset:1664
        global_load_dword v41, v2, s[4:5] offset:238
        global_load_dword v50, v1, s[6:7] offset:1792
        global_load_dword v51, v1, s[6:7] offset:1920
        s_cmp_eq_u32 s10, 2
        s_cbranch_scc1 .Lshort39
        global_load_ubyte v60, v3, s[4:5] offset:272
        global_load_ubyte v61, v3, s[4:5] offset:340
        global_load_dword v52, v2, s[4:5] offset:272
        global_load_dword v54, v1, s[6:7] offset:2048
        global_load_dword v55, v1, s[6:7] offset:2176
        global_load_dword v53, v2, s[4:5] offset:306
        global_load_dword v58, v1, s[6:7] offset:2304
        global_load_dword v59, v1, s[6:7] offset:2432
        global_load_dword v56, v2, s[4:5] offset:340
        global_load_dword v62, v1, s[6:7] offset:2560
        global_load_dword v63, v1, s[6:7] offset:2688
        global_load_dword v57, v2, s[4:5] offset:374
        global_load_dword v66, v1, s[6:7] offset:2816
        global_load_dword v67, v1, s[6:7] offset:2944
        s_cmp_eq_u32 s10, 3
        s_cbranch_scc1 .Lshort39
        global_load_ubyte v76, v3, s[4:5] offset:408
        global_load_ubyte v77, v3, s[4:5] offset:476
        global_load_dword v68, v2, s[4:5] offset:408
        global_load_dword v70, v1, s[6:7] offset:3072
        global_load_dword v71, v1, s[6:7] offset:3200
        global_load_dword v69, v2, s[4:5] offset:442
        global_load_dword v74, v1, s[6:7] offset:3328
        global_load_dword v75, v1, s[6:7] offset:3456
        global_load_dword v72, v2, s[4:5] offset:476
        global_load_dword v78, v1, s[6:7] offset:3584
        global_load_dword v79, v1, s[6:7] offset:3712
        global_load_dword v73, v2, s[4:5] offset:510
        global_load_dword v82, v1, s[6:7] offset:3840
        global_load_dword v83, v1, s[6:7] offset:3968
.Lslot39x0:
        s_wait_loadcnt 0x36
        v_lshlrev_b32 v28, 23, v28
        v_cmp_class_f32 vcc_lo, v28, 0x240
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, 0, s90, vcc_lo
        v_or_b32 v28, v28, v10
        s_wait_loadcnt 0x35
        v_perm_b32_e64_dpp v20, v20, v20, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v20, v20, v20, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v20, s76, s77
        v_cndmask_b32 v11, v20, v10, s78
        v_cndmask_b32 v20, v10, v20, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v28, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v28, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v28, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v28, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x34
        v_dual_fmac_f32 v16, v8, v22 :: v_dual_fmac_f32 v17, v22, v9
        v_dual_fmac_f32 v18, v12, v22 :: v_dual_fmac_f32 v19, v22, v13
        v_lshrrev_b32 v14, v5, v20
        v_lshlrev_b32 v20, v84, v20
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v20, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v28, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v28, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v28, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v28, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x33
        v_dual_fmac_f32 v16, v8, v23 :: v_dual_fmac_f32 v17, v23, v9
        v_dual_fmac_f32 v18, v12, v23 :: v_dual_fmac_f32 v19, v23, v13
        s_wait_loadcnt 0x32
        v_perm_b32_e64_dpp v21, v21, v21, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v21, v21, v21, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v21, s76, s77
        v_cndmask_b32 v11, v21, v10, s78
        v_cndmask_b32 v21, v10, v21, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v28, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v28, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v28, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v28, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x31
        v_dual_fmac_f32 v16, v8, v26 :: v_dual_fmac_f32 v17, v26, v9
        v_dual_fmac_f32 v18, v12, v26 :: v_dual_fmac_f32 v19, v26, v13
        v_lshrrev_b32 v14, v5, v21
        v_lshlrev_b32 v21, v84, v21
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v21, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v28, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v28, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v28, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v28, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x30
        v_dual_fmac_f32 v16, v8, v27 :: v_dual_fmac_f32 v17, v27, v9
        v_dual_fmac_f32 v18, v12, v27 :: v_dual_fmac_f32 v19, v27, v13
        v_lshlrev_b32 v29, 23, v29
        v_cmp_class_f32 vcc_lo, v29, 0x240
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, 0, s90, vcc_lo
        v_or_b32 v29, v29, v10
        s_wait_loadcnt 0x2f
        v_perm_b32_e64_dpp v24, v24, v24, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v24, v24, v24, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v24, s76, s77
        v_cndmask_b32 v11, v24, v10, s78
        v_cndmask_b32 v24, v10, v24, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v29, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v29, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v29, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v29, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2e
        v_dual_fmac_f32 v16, v8, v30 :: v_dual_fmac_f32 v17, v30, v9
        v_dual_fmac_f32 v18, v12, v30 :: v_dual_fmac_f32 v19, v30, v13
        v_lshrrev_b32 v14, v5, v24
        v_lshlrev_b32 v24, v84, v24
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v24, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v29, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v29, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v29, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v29, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2d
        v_dual_fmac_f32 v16, v8, v31 :: v_dual_fmac_f32 v17, v31, v9
        v_dual_fmac_f32 v18, v12, v31 :: v_dual_fmac_f32 v19, v31, v13
        s_wait_loadcnt 0x2c
        v_perm_b32_e64_dpp v25, v25, v25, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v25, v25, v25, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v25, s76, s77
        v_cndmask_b32 v11, v25, v10, s78
        v_cndmask_b32 v25, v10, v25, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v29, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v29, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v29, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v29, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2b
        v_dual_fmac_f32 v16, v8, v34 :: v_dual_fmac_f32 v17, v34, v9
        v_dual_fmac_f32 v18, v12, v34 :: v_dual_fmac_f32 v19, v34, v13
        v_lshrrev_b32 v14, v5, v25
        v_lshlrev_b32 v25, v84, v25
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v25, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v29, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v29, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v29, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v29, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2a
        v_dual_fmac_f32 v16, v8, v35 :: v_dual_fmac_f32 v17, v35, v9
        v_dual_fmac_f32 v18, v12, v35 :: v_dual_fmac_f32 v19, v35, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 4
        s_cbranch_scc1 .Lend39x0
        global_load_ubyte v28, v3, s[4:5] offset:544
        global_load_ubyte v29, v3, s[4:5] offset:612
        global_load_dword v20, v2, s[4:5] offset:544
        global_load_dword v22, v1, s[6:7] offset:4096
        global_load_dword v23, v1, s[6:7] offset:4224
        global_load_dword v21, v2, s[4:5] offset:578
        global_load_dword v26, v1, s[6:7] offset:4352
        global_load_dword v27, v1, s[6:7] offset:4480
        global_load_dword v24, v2, s[4:5] offset:612
        global_load_dword v30, v1, s[6:7] offset:4608
        global_load_dword v31, v1, s[6:7] offset:4736
        global_load_dword v25, v2, s[4:5] offset:646
        global_load_dword v34, v1, s[6:7] offset:4864
        global_load_dword v35, v1, s[6:7] offset:4992
.Lslot39x1:
        s_wait_loadcnt 0x36
        v_lshlrev_b32 v44, 23, v44
        v_cmp_class_f32 vcc_lo, v44, 0x240
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, 0, s90, vcc_lo
        v_or_b32 v44, v44, v10
        s_wait_loadcnt 0x35
        v_perm_b32_e64_dpp v36, v36, v36, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v36, v36, v36, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v36, s76, s77
        v_cndmask_b32 v11, v36, v10, s78
        v_cndmask_b32 v36, v10, v36, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x34
        v_dual_fmac_f32 v16, v8, v38 :: v_dual_fmac_f32 v17, v38, v9
        v_dual_fmac_f32 v18, v12, v38 :: v_dual_fmac_f32 v19, v38, v13
        v_lshrrev_b32 v14, v5, v36
        v_lshlrev_b32 v36, v84, v36
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v36, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x33
        v_dual_fmac_f32 v16, v8, v39 :: v_dual_fmac_f32 v17, v39, v9
        v_dual_fmac_f32 v18, v12, v39 :: v_dual_fmac_f32 v19, v39, v13
        s_wait_loadcnt 0x32
        v_perm_b32_e64_dpp v37, v37, v37, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v37, v37, v37, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v37, s76, s77
        v_cndmask_b32 v11, v37, v10, s78
        v_cndmask_b32 v37, v10, v37, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x31
        v_dual_fmac_f32 v16, v8, v42 :: v_dual_fmac_f32 v17, v42, v9
        v_dual_fmac_f32 v18, v12, v42 :: v_dual_fmac_f32 v19, v42, v13
        v_lshrrev_b32 v14, v5, v37
        v_lshlrev_b32 v37, v84, v37
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v37, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x30
        v_dual_fmac_f32 v16, v8, v43 :: v_dual_fmac_f32 v17, v43, v9
        v_dual_fmac_f32 v18, v12, v43 :: v_dual_fmac_f32 v19, v43, v13
        v_lshlrev_b32 v45, 23, v45
        v_cmp_class_f32 vcc_lo, v45, 0x240
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, 0, s90, vcc_lo
        v_or_b32 v45, v45, v10
        s_wait_loadcnt 0x2f
        v_perm_b32_e64_dpp v40, v40, v40, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v40, v40, v40, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v40, s76, s77
        v_cndmask_b32 v11, v40, v10, s78
        v_cndmask_b32 v40, v10, v40, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2e
        v_dual_fmac_f32 v16, v8, v46 :: v_dual_fmac_f32 v17, v46, v9
        v_dual_fmac_f32 v18, v12, v46 :: v_dual_fmac_f32 v19, v46, v13
        v_lshrrev_b32 v14, v5, v40
        v_lshlrev_b32 v40, v84, v40
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v40, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2d
        v_dual_fmac_f32 v16, v8, v47 :: v_dual_fmac_f32 v17, v47, v9
        v_dual_fmac_f32 v18, v12, v47 :: v_dual_fmac_f32 v19, v47, v13
        s_wait_loadcnt 0x2c
        v_perm_b32_e64_dpp v41, v41, v41, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v41, v41, v41, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v41, s76, s77
        v_cndmask_b32 v11, v41, v10, s78
        v_cndmask_b32 v41, v10, v41, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2b
        v_dual_fmac_f32 v16, v8, v50 :: v_dual_fmac_f32 v17, v50, v9
        v_dual_fmac_f32 v18, v12, v50 :: v_dual_fmac_f32 v19, v50, v13
        v_lshrrev_b32 v14, v5, v41
        v_lshlrev_b32 v41, v84, v41
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v41, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2a
        v_dual_fmac_f32 v16, v8, v51 :: v_dual_fmac_f32 v17, v51, v9
        v_dual_fmac_f32 v18, v12, v51 :: v_dual_fmac_f32 v19, v51, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 4
        s_cbranch_scc1 .Lend39x1
        global_load_ubyte v44, v3, s[4:5] offset:680
        global_load_ubyte v45, v3, s[4:5] offset:748
        global_load_dword v36, v2, s[4:5] offset:680
        global_load_dword v38, v1, s[6:7] offset:5120
        global_load_dword v39, v1, s[6:7] offset:5248
        global_load_dword v37, v2, s[4:5] offset:714
        global_load_dword v42, v1, s[6:7] offset:5376
        global_load_dword v43, v1, s[6:7] offset:5504
        global_load_dword v40, v2, s[4:5] offset:748
        global_load_dword v46, v1, s[6:7] offset:5632
        global_load_dword v47, v1, s[6:7] offset:5760
        global_load_dword v41, v2, s[4:5] offset:782
        global_load_dword v50, v1, s[6:7] offset:5888
        global_load_dword v51, v1, s[6:7] offset:6016
.Lslot39x2:
        s_wait_loadcnt 0x36
        v_lshlrev_b32 v60, 23, v60
        v_cmp_class_f32 vcc_lo, v60, 0x240
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, 0, s90, vcc_lo
        v_or_b32 v60, v60, v10
        s_wait_loadcnt 0x35
        v_perm_b32_e64_dpp v52, v52, v52, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v52, v52, v52, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v52, s76, s77
        v_cndmask_b32 v11, v52, v10, s78
        v_cndmask_b32 v52, v10, v52, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v60, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v60, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v60, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v60, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x34
        v_dual_fmac_f32 v16, v8, v54 :: v_dual_fmac_f32 v17, v54, v9
        v_dual_fmac_f32 v18, v12, v54 :: v_dual_fmac_f32 v19, v54, v13
        v_lshrrev_b32 v14, v5, v52
        v_lshlrev_b32 v52, v84, v52
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v52, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v60, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v60, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v60, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v60, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x33
        v_dual_fmac_f32 v16, v8, v55 :: v_dual_fmac_f32 v17, v55, v9
        v_dual_fmac_f32 v18, v12, v55 :: v_dual_fmac_f32 v19, v55, v13
        s_wait_loadcnt 0x32
        v_perm_b32_e64_dpp v53, v53, v53, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v53, v53, v53, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v53, s76, s77
        v_cndmask_b32 v11, v53, v10, s78
        v_cndmask_b32 v53, v10, v53, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v60, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v60, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v60, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v60, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x31
        v_dual_fmac_f32 v16, v8, v58 :: v_dual_fmac_f32 v17, v58, v9
        v_dual_fmac_f32 v18, v12, v58 :: v_dual_fmac_f32 v19, v58, v13
        v_lshrrev_b32 v14, v5, v53
        v_lshlrev_b32 v53, v84, v53
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v53, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v60, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v60, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v60, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v60, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x30
        v_dual_fmac_f32 v16, v8, v59 :: v_dual_fmac_f32 v17, v59, v9
        v_dual_fmac_f32 v18, v12, v59 :: v_dual_fmac_f32 v19, v59, v13
        v_lshlrev_b32 v61, 23, v61
        v_cmp_class_f32 vcc_lo, v61, 0x240
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, 0, s90, vcc_lo
        v_or_b32 v61, v61, v10
        s_wait_loadcnt 0x2f
        v_perm_b32_e64_dpp v56, v56, v56, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v56, v56, v56, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v56, s76, s77
        v_cndmask_b32 v11, v56, v10, s78
        v_cndmask_b32 v56, v10, v56, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v61, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v61, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v61, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v61, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2e
        v_dual_fmac_f32 v16, v8, v62 :: v_dual_fmac_f32 v17, v62, v9
        v_dual_fmac_f32 v18, v12, v62 :: v_dual_fmac_f32 v19, v62, v13
        v_lshrrev_b32 v14, v5, v56
        v_lshlrev_b32 v56, v84, v56
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v56, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v61, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v61, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v61, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v61, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2d
        v_dual_fmac_f32 v16, v8, v63 :: v_dual_fmac_f32 v17, v63, v9
        v_dual_fmac_f32 v18, v12, v63 :: v_dual_fmac_f32 v19, v63, v13
        s_wait_loadcnt 0x2c
        v_perm_b32_e64_dpp v57, v57, v57, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v57, v57, v57, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v57, s76, s77
        v_cndmask_b32 v11, v57, v10, s78
        v_cndmask_b32 v57, v10, v57, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v61, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v61, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v61, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v61, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2b
        v_dual_fmac_f32 v16, v8, v66 :: v_dual_fmac_f32 v17, v66, v9
        v_dual_fmac_f32 v18, v12, v66 :: v_dual_fmac_f32 v19, v66, v13
        v_lshrrev_b32 v14, v5, v57
        v_lshlrev_b32 v57, v84, v57
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v57, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v61, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v61, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v61, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v61, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2a
        v_dual_fmac_f32 v16, v8, v67 :: v_dual_fmac_f32 v17, v67, v9
        v_dual_fmac_f32 v18, v12, v67 :: v_dual_fmac_f32 v19, v67, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 4
        s_cbranch_scc1 .Lend39x2
        global_load_ubyte v60, v3, s[4:5] offset:816
        global_load_ubyte v61, v3, s[4:5] offset:884
        global_load_dword v52, v2, s[4:5] offset:816
        global_load_dword v54, v1, s[6:7] offset:6144
        global_load_dword v55, v1, s[6:7] offset:6272
        global_load_dword v53, v2, s[4:5] offset:850
        global_load_dword v58, v1, s[6:7] offset:6400
        global_load_dword v59, v1, s[6:7] offset:6528
        global_load_dword v56, v2, s[4:5] offset:884
        global_load_dword v62, v1, s[6:7] offset:6656
        global_load_dword v63, v1, s[6:7] offset:6784
        global_load_dword v57, v2, s[4:5] offset:918
        global_load_dword v66, v1, s[6:7] offset:6912
        global_load_dword v67, v1, s[6:7] offset:7040
.Lslot39x3:
        s_wait_loadcnt 0x36
        v_lshlrev_b32 v76, 23, v76
        v_cmp_class_f32 vcc_lo, v76, 0x240
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, 0, s90, vcc_lo
        v_or_b32 v76, v76, v10
        s_wait_loadcnt 0x35
        v_perm_b32_e64_dpp v68, v68, v68, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v68, v68, v68, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v68, s76, s77
        v_cndmask_b32 v11, v68, v10, s78
        v_cndmask_b32 v68, v10, v68, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x34
        v_dual_fmac_f32 v16, v8, v70 :: v_dual_fmac_f32 v17, v70, v9
        v_dual_fmac_f32 v18, v12, v70 :: v_dual_fmac_f32 v19, v70, v13
        v_lshrrev_b32 v14, v5, v68
        v_lshlrev_b32 v68, v84, v68
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v68, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x33
        v_dual_fmac_f32 v16, v8, v71 :: v_dual_fmac_f32 v17, v71, v9
        v_dual_fmac_f32 v18, v12, v71 :: v_dual_fmac_f32 v19, v71, v13
        s_wait_loadcnt 0x32
        v_perm_b32_e64_dpp v69, v69, v69, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v69, v69, v69, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v69, s76, s77
        v_cndmask_b32 v11, v69, v10, s78
        v_cndmask_b32 v69, v10, v69, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x31
        v_dual_fmac_f32 v16, v8, v74 :: v_dual_fmac_f32 v17, v74, v9
        v_dual_fmac_f32 v18, v12, v74 :: v_dual_fmac_f32 v19, v74, v13
        v_lshrrev_b32 v14, v5, v69
        v_lshlrev_b32 v69, v84, v69
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v69, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x30
        v_dual_fmac_f32 v16, v8, v75 :: v_dual_fmac_f32 v17, v75, v9
        v_dual_fmac_f32 v18, v12, v75 :: v_dual_fmac_f32 v19, v75, v13
        v_lshlrev_b32 v77, 23, v77
        v_cmp_class_f32 vcc_lo, v77, 0x240
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, 0, s90, vcc_lo
        v_or_b32 v77, v77, v10
        s_wait_loadcnt 0x2f
        v_perm_b32_e64_dpp v72, v72, v72, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v72, v72, v72, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v72, s76, s77
        v_cndmask_b32 v11, v72, v10, s78
        v_cndmask_b32 v72, v10, v72, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2e
        v_dual_fmac_f32 v16, v8, v78 :: v_dual_fmac_f32 v17, v78, v9
        v_dual_fmac_f32 v18, v12, v78 :: v_dual_fmac_f32 v19, v78, v13
        v_lshrrev_b32 v14, v5, v72
        v_lshlrev_b32 v72, v84, v72
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v72, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2d
        v_dual_fmac_f32 v16, v8, v79 :: v_dual_fmac_f32 v17, v79, v9
        v_dual_fmac_f32 v18, v12, v79 :: v_dual_fmac_f32 v19, v79, v13
        s_wait_loadcnt 0x2c
        v_perm_b32_e64_dpp v73, v73, v73, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v73, v73, v73, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v73, s76, s77
        v_cndmask_b32 v11, v73, v10, s78
        v_cndmask_b32 v73, v10, v73, s78
        v_lshrrev_b32 v14, v5, v11
        v_lshlrev_b32 v11, v84, v11
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v11, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2b
        v_dual_fmac_f32 v16, v8, v82 :: v_dual_fmac_f32 v17, v82, v9
        v_dual_fmac_f32 v18, v12, v82 :: v_dual_fmac_f32 v19, v82, v13
        v_lshrrev_b32 v14, v5, v73
        v_lshlrev_b32 v73, v84, v73
        v_and_b32 v14, s84, v14
        v_perm_b32 v14, s85, s86, v14
        v_and_or_b32 v14, v73, s87, v14
        v_perm_b32 v15, v14, v14, s89
        v_perm_b32 v14, v14, v14, s88
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2a
        v_dual_fmac_f32 v16, v8, v83 :: v_dual_fmac_f32 v17, v83, v9
        v_dual_fmac_f32 v18, v12, v83 :: v_dual_fmac_f32 v19, v83, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 4
        s_cbranch_scc1 .Lend39x3
        global_load_ubyte v76, v3, s[4:5] offset:952
        global_load_ubyte v77, v3, s[4:5] offset:1020
        global_load_dword v68, v2, s[4:5] offset:952
        global_load_dword v70, v1, s[6:7] offset:7168
        global_load_dword v71, v1, s[6:7] offset:7296
        global_load_dword v69, v2, s[4:5] offset:986
        global_load_dword v74, v1, s[6:7] offset:7424
        global_load_dword v75, v1, s[6:7] offset:7552
        global_load_dword v72, v2, s[4:5] offset:1020
        global_load_dword v78, v1, s[6:7] offset:7680
        global_load_dword v79, v1, s[6:7] offset:7808
        global_load_dword v73, v2, s[4:5] offset:1054
        global_load_dword v82, v1, s[6:7] offset:7936
        global_load_dword v83, v1, s[6:7] offset:8064
        v_add_u32 v1, 4096, v1
        v_add_u32 v2, 544, v2
        v_add_u32 v3, 544, v3
        s_branch .Lslot39x0
.Lend39x0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot39x1
.Lend39x1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot39x2
.Lend39x2:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot39x3
.Lend39x3:
.Lshort39:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot39x0
.Ltype8:
        s_mul_i32 s15, s10, 272
        s_mul_i32 s14, s15, s12
        s_lshl_b32 s14, s14, 2
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_and_b32 v10, 3, v0
        v_mul_u32_u24 v2, s15, v10
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s15, v3
        v_mul_u32_u24 v11, 34, v10
        v_add_u32 v3, v3, v11
        v_and_b32 v11, 28, v0
        v_add_u32 v2, v2, v11
        s_mov_b32 s84, 0x80808080
        s_mov_b32 s85, 0x64646464
        s_mov_b32 s86, 0x04010400
        s_mov_b32 s87, 0x04030402
        s_mov_b32 s88, 0xe480e480
        global_load_ushort v36, v3, s[4:5]
        global_load_ushort v37, v3, s[4:5] offset:136
        global_load_dword v20, v2, s[4:5] offset:2
        global_load_dword v22, v1, s[6:7]
        global_load_dword v21, v2, s[4:5] offset:36
        global_load_dword v23, v1, s[6:7] offset:128
        global_load_dword v24, v2, s[4:5] offset:70
        global_load_dword v26, v1, s[6:7] offset:256
        global_load_dword v25, v2, s[4:5] offset:104
        global_load_dword v27, v1, s[6:7] offset:384
        global_load_dword v28, v2, s[4:5] offset:138
        global_load_dword v30, v1, s[6:7] offset:512
        global_load_dword v29, v2, s[4:5] offset:172
        global_load_dword v31, v1, s[6:7] offset:640
        global_load_dword v32, v2, s[4:5] offset:206
        global_load_dword v34, v1, s[6:7] offset:768
        global_load_dword v33, v2, s[4:5] offset:240
        global_load_dword v35, v1, s[6:7] offset:896
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lshort8
        global_load_ushort v56, v3, s[4:5] offset:272
        global_load_ushort v57, v3, s[4:5] offset:408
        global_load_dword v40, v2, s[4:5] offset:274
        global_load_dword v42, v1, s[6:7] offset:1024
        global_load_dword v41, v2, s[4:5] offset:308
        global_load_dword v43, v1, s[6:7] offset:1152
        global_load_dword v44, v2, s[4:5] offset:342
        global_load_dword v46, v1, s[6:7] offset:1280
        global_load_dword v45, v2, s[4:5] offset:376
        global_load_dword v47, v1, s[6:7] offset:1408
        global_load_dword v48, v2, s[4:5] offset:410
        global_load_dword v50, v1, s[6:7] offset:1536
        global_load_dword v49, v2, s[4:5] offset:444
        global_load_dword v51, v1, s[6:7] offset:1664
        global_load_dword v52, v2, s[4:5] offset:478
        global_load_dword v54, v1, s[6:7] offset:1792
        global_load_dword v53, v2, s[4:5] offset:512
        global_load_dword v55, v1, s[6:7] offset:1920
        s_cmp_eq_u32 s10, 2
        s_cbranch_scc1 .Lshort8
        global_load_ushort v76, v3, s[4:5] offset:544
        global_load_ushort v77, v3, s[4:5] offset:680
        global_load_dword v60, v2, s[4:5] offset:546
        global_load_dword v62, v1, s[6:7] offset:2048
        global_load_dword v61, v2, s[4:5] offset:580
        global_load_dword v63, v1, s[6:7] offset:2176
        global_load_dword v64, v2, s[4:5] offset:614
        global_load_dword v66, v1, s[6:7] offset:2304
        global_load_dword v65, v2, s[4:5] offset:648
        global_load_dword v67, v1, s[6:7] offset:2432
        global_load_dword v68, v2, s[4:5] offset:682
        global_load_dword v70, v1, s[6:7] offset:2560
        global_load_dword v69, v2, s[4:5] offset:716
        global_load_dword v71, v1, s[6:7] offset:2688
        global_load_dword v72, v2, s[4:5] offset:750
        global_load_dword v74, v1, s[6:7] offset:2816
        global_load_dword v73, v2, s[4:5] offset:784
        global_load_dword v75, v1, s[6:7] offset:2944
.Lslot8x0:
        s_wait_loadcnt 0x34
        s_wait_loadcnt 0x33
        v_xor_b32 v20, s84, v20
        v_perm_b32_e64_dpp v20, v20, v20, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v20, v20, v20, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v20, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v20, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v36, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v36, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v36, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v36, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x32
        v_dual_fmac_f32 v16, v8, v22 :: v_dual_fmac_f32 v17, v22, v9
        v_dual_fmac_f32 v18, v12, v22 :: v_dual_fmac_f32 v19, v22, v13
        s_wait_loadcnt 0x31
        v_xor_b32 v21, s84, v21
        v_perm_b32_e64_dpp v21, v21, v21, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v21, v21, v21, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v21, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v21, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v36, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v36, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v36, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v36, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x30
        v_dual_fmac_f32 v16, v8, v23 :: v_dual_fmac_f32 v17, v23, v9
        v_dual_fmac_f32 v18, v12, v23 :: v_dual_fmac_f32 v19, v23, v13
        s_wait_loadcnt 0x2f
        v_xor_b32 v24, s84, v24
        v_perm_b32_e64_dpp v24, v24, v24, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v24, v24, v24, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v24, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v24, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v36, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v36, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v36, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v36, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2e
        v_dual_fmac_f32 v16, v8, v26 :: v_dual_fmac_f32 v17, v26, v9
        v_dual_fmac_f32 v18, v12, v26 :: v_dual_fmac_f32 v19, v26, v13
        s_wait_loadcnt 0x2d
        v_xor_b32 v25, s84, v25
        v_perm_b32_e64_dpp v25, v25, v25, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v25, v25, v25, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v25, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v25, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v36, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v36, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v36, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v36, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2c
        v_dual_fmac_f32 v16, v8, v27 :: v_dual_fmac_f32 v17, v27, v9
        v_dual_fmac_f32 v18, v12, v27 :: v_dual_fmac_f32 v19, v27, v13
        s_wait_loadcnt 0x2b
        v_xor_b32 v28, s84, v28
        v_perm_b32_e64_dpp v28, v28, v28, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v28, v28, v28, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v28, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v28, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v37, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2a
        v_dual_fmac_f32 v16, v8, v30 :: v_dual_fmac_f32 v17, v30, v9
        v_dual_fmac_f32 v18, v12, v30 :: v_dual_fmac_f32 v19, v30, v13
        s_wait_loadcnt 0x29
        v_xor_b32 v29, s84, v29
        v_perm_b32_e64_dpp v29, v29, v29, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v29, v29, v29, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v29, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v29, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v37, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x28
        v_dual_fmac_f32 v16, v8, v31 :: v_dual_fmac_f32 v17, v31, v9
        v_dual_fmac_f32 v18, v12, v31 :: v_dual_fmac_f32 v19, v31, v13
        s_wait_loadcnt 0x27
        v_xor_b32 v32, s84, v32
        v_perm_b32_e64_dpp v32, v32, v32, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v32, v32, v32, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v32, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v32, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v37, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x26
        v_dual_fmac_f32 v16, v8, v34 :: v_dual_fmac_f32 v17, v34, v9
        v_dual_fmac_f32 v18, v12, v34 :: v_dual_fmac_f32 v19, v34, v13
        s_wait_loadcnt 0x25
        v_xor_b32 v33, s84, v33
        v_perm_b32_e64_dpp v33, v33, v33, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v33, v33, v33, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v33, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v33, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v37, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v35 :: v_dual_fmac_f32 v17, v35, v9
        v_dual_fmac_f32 v18, v12, v35 :: v_dual_fmac_f32 v19, v35, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend8x0
        global_load_ushort v36, v3, s[4:5] offset:816
        global_load_ushort v37, v3, s[4:5] offset:952
        global_load_dword v20, v2, s[4:5] offset:818
        global_load_dword v22, v1, s[6:7] offset:3072
        global_load_dword v21, v2, s[4:5] offset:852
        global_load_dword v23, v1, s[6:7] offset:3200
        global_load_dword v24, v2, s[4:5] offset:886
        global_load_dword v26, v1, s[6:7] offset:3328
        global_load_dword v25, v2, s[4:5] offset:920
        global_load_dword v27, v1, s[6:7] offset:3456
        global_load_dword v28, v2, s[4:5] offset:954
        global_load_dword v30, v1, s[6:7] offset:3584
        global_load_dword v29, v2, s[4:5] offset:988
        global_load_dword v31, v1, s[6:7] offset:3712
        global_load_dword v32, v2, s[4:5] offset:1022
        global_load_dword v34, v1, s[6:7] offset:3840
        global_load_dword v33, v2, s[4:5] offset:1056
        global_load_dword v35, v1, s[6:7] offset:3968
.Lslot8x1:
        s_wait_loadcnt 0x34
        s_wait_loadcnt 0x33
        v_xor_b32 v40, s84, v40
        v_perm_b32_e64_dpp v40, v40, v40, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v40, v40, v40, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v40, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v40, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v56, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v56, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v56, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v56, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x32
        v_dual_fmac_f32 v16, v8, v42 :: v_dual_fmac_f32 v17, v42, v9
        v_dual_fmac_f32 v18, v12, v42 :: v_dual_fmac_f32 v19, v42, v13
        s_wait_loadcnt 0x31
        v_xor_b32 v41, s84, v41
        v_perm_b32_e64_dpp v41, v41, v41, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v41, v41, v41, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v41, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v41, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v56, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v56, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v56, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v56, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x30
        v_dual_fmac_f32 v16, v8, v43 :: v_dual_fmac_f32 v17, v43, v9
        v_dual_fmac_f32 v18, v12, v43 :: v_dual_fmac_f32 v19, v43, v13
        s_wait_loadcnt 0x2f
        v_xor_b32 v44, s84, v44
        v_perm_b32_e64_dpp v44, v44, v44, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v44, v44, v44, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v44, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v44, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v56, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v56, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v56, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v56, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2e
        v_dual_fmac_f32 v16, v8, v46 :: v_dual_fmac_f32 v17, v46, v9
        v_dual_fmac_f32 v18, v12, v46 :: v_dual_fmac_f32 v19, v46, v13
        s_wait_loadcnt 0x2d
        v_xor_b32 v45, s84, v45
        v_perm_b32_e64_dpp v45, v45, v45, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v45, v45, v45, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v45, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v45, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v56, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v56, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v56, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v56, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2c
        v_dual_fmac_f32 v16, v8, v47 :: v_dual_fmac_f32 v17, v47, v9
        v_dual_fmac_f32 v18, v12, v47 :: v_dual_fmac_f32 v19, v47, v13
        s_wait_loadcnt 0x2b
        v_xor_b32 v48, s84, v48
        v_perm_b32_e64_dpp v48, v48, v48, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v48, v48, v48, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v48, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v48, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v57, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2a
        v_dual_fmac_f32 v16, v8, v50 :: v_dual_fmac_f32 v17, v50, v9
        v_dual_fmac_f32 v18, v12, v50 :: v_dual_fmac_f32 v19, v50, v13
        s_wait_loadcnt 0x29
        v_xor_b32 v49, s84, v49
        v_perm_b32_e64_dpp v49, v49, v49, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v49, v49, v49, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v49, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v49, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v57, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x28
        v_dual_fmac_f32 v16, v8, v51 :: v_dual_fmac_f32 v17, v51, v9
        v_dual_fmac_f32 v18, v12, v51 :: v_dual_fmac_f32 v19, v51, v13
        s_wait_loadcnt 0x27
        v_xor_b32 v52, s84, v52
        v_perm_b32_e64_dpp v52, v52, v52, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v52, v52, v52, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v52, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v52, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v57, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x26
        v_dual_fmac_f32 v16, v8, v54 :: v_dual_fmac_f32 v17, v54, v9
        v_dual_fmac_f32 v18, v12, v54 :: v_dual_fmac_f32 v19, v54, v13
        s_wait_loadcnt 0x25
        v_xor_b32 v53, s84, v53
        v_perm_b32_e64_dpp v53, v53, v53, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v53, v53, v53, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v53, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v53, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v57, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v55 :: v_dual_fmac_f32 v17, v55, v9
        v_dual_fmac_f32 v18, v12, v55 :: v_dual_fmac_f32 v19, v55, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend8x1
        global_load_ushort v56, v3, s[4:5] offset:1088
        global_load_ushort v57, v3, s[4:5] offset:1224
        global_load_dword v40, v2, s[4:5] offset:1090
        global_load_dword v42, v1, s[6:7] offset:4096
        global_load_dword v41, v2, s[4:5] offset:1124
        global_load_dword v43, v1, s[6:7] offset:4224
        global_load_dword v44, v2, s[4:5] offset:1158
        global_load_dword v46, v1, s[6:7] offset:4352
        global_load_dword v45, v2, s[4:5] offset:1192
        global_load_dword v47, v1, s[6:7] offset:4480
        global_load_dword v48, v2, s[4:5] offset:1226
        global_load_dword v50, v1, s[6:7] offset:4608
        global_load_dword v49, v2, s[4:5] offset:1260
        global_load_dword v51, v1, s[6:7] offset:4736
        global_load_dword v52, v2, s[4:5] offset:1294
        global_load_dword v54, v1, s[6:7] offset:4864
        global_load_dword v53, v2, s[4:5] offset:1328
        global_load_dword v55, v1, s[6:7] offset:4992
.Lslot8x2:
        s_wait_loadcnt 0x34
        s_wait_loadcnt 0x33
        v_xor_b32 v60, s84, v60
        v_perm_b32_e64_dpp v60, v60, v60, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v60, v60, v60, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v60, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v60, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x32
        v_dual_fmac_f32 v16, v8, v62 :: v_dual_fmac_f32 v17, v62, v9
        v_dual_fmac_f32 v18, v12, v62 :: v_dual_fmac_f32 v19, v62, v13
        s_wait_loadcnt 0x31
        v_xor_b32 v61, s84, v61
        v_perm_b32_e64_dpp v61, v61, v61, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v61, v61, v61, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v61, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v61, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x30
        v_dual_fmac_f32 v16, v8, v63 :: v_dual_fmac_f32 v17, v63, v9
        v_dual_fmac_f32 v18, v12, v63 :: v_dual_fmac_f32 v19, v63, v13
        s_wait_loadcnt 0x2f
        v_xor_b32 v64, s84, v64
        v_perm_b32_e64_dpp v64, v64, v64, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v64, v64, v64, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v64, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v64, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2e
        v_dual_fmac_f32 v16, v8, v66 :: v_dual_fmac_f32 v17, v66, v9
        v_dual_fmac_f32 v18, v12, v66 :: v_dual_fmac_f32 v19, v66, v13
        s_wait_loadcnt 0x2d
        v_xor_b32 v65, s84, v65
        v_perm_b32_e64_dpp v65, v65, v65, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v65, v65, v65, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v65, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v65, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2c
        v_dual_fmac_f32 v16, v8, v67 :: v_dual_fmac_f32 v17, v67, v9
        v_dual_fmac_f32 v18, v12, v67 :: v_dual_fmac_f32 v19, v67, v13
        s_wait_loadcnt 0x2b
        v_xor_b32 v68, s84, v68
        v_perm_b32_e64_dpp v68, v68, v68, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v68, v68, v68, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v68, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v68, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2a
        v_dual_fmac_f32 v16, v8, v70 :: v_dual_fmac_f32 v17, v70, v9
        v_dual_fmac_f32 v18, v12, v70 :: v_dual_fmac_f32 v19, v70, v13
        s_wait_loadcnt 0x29
        v_xor_b32 v69, s84, v69
        v_perm_b32_e64_dpp v69, v69, v69, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v69, v69, v69, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v69, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v69, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x28
        v_dual_fmac_f32 v16, v8, v71 :: v_dual_fmac_f32 v17, v71, v9
        v_dual_fmac_f32 v18, v12, v71 :: v_dual_fmac_f32 v19, v71, v13
        s_wait_loadcnt 0x27
        v_xor_b32 v72, s84, v72
        v_perm_b32_e64_dpp v72, v72, v72, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v72, v72, v72, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v72, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v72, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x26
        v_dual_fmac_f32 v16, v8, v74 :: v_dual_fmac_f32 v17, v74, v9
        v_dual_fmac_f32 v18, v12, v74 :: v_dual_fmac_f32 v19, v74, v13
        s_wait_loadcnt 0x25
        v_xor_b32 v73, s84, v73
        v_perm_b32_e64_dpp v73, v73, v73, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v73, v73, v73, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, s85, v73, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v73, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[1,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v75 :: v_dual_fmac_f32 v17, v75, v9
        v_dual_fmac_f32 v18, v12, v75 :: v_dual_fmac_f32 v19, v75, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend8x2
        global_load_ushort v76, v3, s[4:5] offset:1360
        global_load_ushort v77, v3, s[4:5] offset:1496
        global_load_dword v60, v2, s[4:5] offset:1362
        global_load_dword v62, v1, s[6:7] offset:5120
        global_load_dword v61, v2, s[4:5] offset:1396
        global_load_dword v63, v1, s[6:7] offset:5248
        global_load_dword v64, v2, s[4:5] offset:1430
        global_load_dword v66, v1, s[6:7] offset:5376
        global_load_dword v65, v2, s[4:5] offset:1464
        global_load_dword v67, v1, s[6:7] offset:5504
        global_load_dword v68, v2, s[4:5] offset:1498
        global_load_dword v70, v1, s[6:7] offset:5632
        global_load_dword v69, v2, s[4:5] offset:1532
        global_load_dword v71, v1, s[6:7] offset:5760
        global_load_dword v72, v2, s[4:5] offset:1566
        global_load_dword v74, v1, s[6:7] offset:5888
        global_load_dword v73, v2, s[4:5] offset:1600
        global_load_dword v75, v1, s[6:7] offset:6016
        v_add_u32 v1, 3072, v1
        v_add_u32 v2, 816, v2
        v_add_u32 v3, 816, v3
        s_branch .Lslot8x0
.Lend8x0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot8x1
.Lend8x1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot8x2
.Lend8x2:
.Lshort8:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot8x0
.Ltype14:
        s_mul_i32 s15, s10, 210
        s_mul_i32 s14, s15, s12
        s_lshl_b32 s14, s14, 2
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_and_b32 v10, 3, v0
        v_mul_u32_u24 v2, s15, v10
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s15, v3
        v_mov_b32 v80, v3
        v_lshrrev_b32 v11, 4, v0
        v_lshl_add_u32 v11, v10, 1, v11
        v_add_u32 v3, v3, v11
        v_and_b32 v11, 28, v0
        v_add_u32 v2, v2, v11
        s_mov_b32 s84, 0x0f0f0f0f
        s_mov_b32 s85, 0x64646464
        s_mov_b32 s86, 0x04010400
        s_mov_b32 s87, 0x04030402
        s_mov_b32 s88, 0xe420e420
        s_mov_b32 s89, 0x3f3f3f3f
        global_load_sbyte v32, v3, s[4:5] offset:192
        global_load_sbyte v33, v3, s[4:5] offset:200
        global_load_ushort v36, v80, s[4:5] offset:208
        global_load_dword v28, v2, s[4:5] offset:128
        global_load_dword v20, v2, s[4:5]
        global_load_dword v21, v2, s[4:5] offset:32
        global_load_dword v22, v1, s[6:7]
        global_load_dword v23, v1, s[6:7] offset:128
        global_load_dword v26, v1, s[6:7] offset:256
        global_load_dword v27, v1, s[6:7] offset:384
        global_load_dword v29, v2, s[4:5] offset:160
        global_load_dword v24, v2, s[4:5] offset:64
        global_load_dword v25, v2, s[4:5] offset:96
        global_load_dword v30, v1, s[6:7] offset:512
        global_load_dword v31, v1, s[6:7] offset:640
        global_load_dword v34, v1, s[6:7] offset:768
        global_load_dword v35, v1, s[6:7] offset:896
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lshort14
        global_load_sbyte v52, v3, s[4:5] offset:402
        global_load_sbyte v53, v3, s[4:5] offset:410
        global_load_ushort v56, v80, s[4:5] offset:418
        global_load_dword v48, v2, s[4:5] offset:338
        global_load_dword v40, v2, s[4:5] offset:210
        global_load_dword v41, v2, s[4:5] offset:242
        global_load_dword v42, v1, s[6:7] offset:1024
        global_load_dword v43, v1, s[6:7] offset:1152
        global_load_dword v46, v1, s[6:7] offset:1280
        global_load_dword v47, v1, s[6:7] offset:1408
        global_load_dword v49, v2, s[4:5] offset:370
        global_load_dword v44, v2, s[4:5] offset:274
        global_load_dword v45, v2, s[4:5] offset:306
        global_load_dword v50, v1, s[6:7] offset:1536
        global_load_dword v51, v1, s[6:7] offset:1664
        global_load_dword v54, v1, s[6:7] offset:1792
        global_load_dword v55, v1, s[6:7] offset:1920
        s_cmp_eq_u32 s10, 2
        s_cbranch_scc1 .Lshort14
        global_load_sbyte v72, v3, s[4:5] offset:612
        global_load_sbyte v73, v3, s[4:5] offset:620
        global_load_ushort v76, v80, s[4:5] offset:628
        global_load_dword v68, v2, s[4:5] offset:548
        global_load_dword v60, v2, s[4:5] offset:420
        global_load_dword v61, v2, s[4:5] offset:452
        global_load_dword v62, v1, s[6:7] offset:2048
        global_load_dword v63, v1, s[6:7] offset:2176
        global_load_dword v66, v1, s[6:7] offset:2304
        global_load_dword v67, v1, s[6:7] offset:2432
        global_load_dword v69, v2, s[4:5] offset:580
        global_load_dword v64, v2, s[4:5] offset:484
        global_load_dword v65, v2, s[4:5] offset:516
        global_load_dword v70, v1, s[6:7] offset:2560
        global_load_dword v71, v1, s[6:7] offset:2688
        global_load_dword v74, v1, s[6:7] offset:2816
        global_load_dword v75, v1, s[6:7] offset:2944
.Lslot14x0:
        s_wait_loadcnt 0x30
        v_cvt_f32_i32 v32, v32
        v_fma_mix_f32 v32, v36, v32, v4 op_sel_hi:[1,0,0]
        v_cvt_f32_i32 v33, v33
        v_fma_mix_f32 v33, v36, v33, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x2f
        v_perm_b32_e64_dpp v28, v28, v28, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v28, v28, v28, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2e
        v_perm_b32_e64_dpp v20, v20, v20, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v20, v20, v20, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2d
        v_perm_b32_e64_dpp v21, v21, v21, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v21, v21, v21, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshlrev_b32 v10, 4, v28
        v_bfi_b32 v10, s84, v20, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v32, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v32, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v32, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v32, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2c
        v_dual_fmac_f32 v16, v8, v22 :: v_dual_fmac_f32 v17, v22, v9
        v_dual_fmac_f32 v18, v12, v22 :: v_dual_fmac_f32 v19, v22, v13
        v_lshlrev_b32 v10, 2, v28
        v_bfi_b32 v10, s84, v21, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v32, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v32, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v32, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v32, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2b
        v_dual_fmac_f32 v16, v8, v23 :: v_dual_fmac_f32 v17, v23, v9
        v_dual_fmac_f32 v18, v12, v23 :: v_dual_fmac_f32 v19, v23, v13
        v_lshrrev_b32 v11, 4, v20
        v_bfi_b32 v10, s84, v11, v28
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v32, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v32, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v32, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v32, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2a
        v_dual_fmac_f32 v16, v8, v26 :: v_dual_fmac_f32 v17, v26, v9
        v_dual_fmac_f32 v18, v12, v26 :: v_dual_fmac_f32 v19, v26, v13
        v_lshrrev_b32 v11, 4, v21
        v_lshrrev_b32 v10, 2, v28
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v32, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v32, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v32, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v32, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x29
        v_dual_fmac_f32 v16, v8, v27 :: v_dual_fmac_f32 v17, v27, v9
        v_dual_fmac_f32 v18, v12, v27 :: v_dual_fmac_f32 v19, v27, v13
        s_wait_loadcnt 0x28
        v_perm_b32_e64_dpp v29, v29, v29, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v29, v29, v29, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x27
        v_perm_b32_e64_dpp v24, v24, v24, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v24, v24, v24, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x26
        v_perm_b32_e64_dpp v25, v25, v25, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v25, v25, v25, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshlrev_b32 v10, 4, v29
        v_bfi_b32 v10, s84, v24, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v33, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v33, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v33, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v33, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x25
        v_dual_fmac_f32 v16, v8, v30 :: v_dual_fmac_f32 v17, v30, v9
        v_dual_fmac_f32 v18, v12, v30 :: v_dual_fmac_f32 v19, v30, v13
        v_lshlrev_b32 v10, 2, v29
        v_bfi_b32 v10, s84, v25, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v33, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v33, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v33, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v33, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v31 :: v_dual_fmac_f32 v17, v31, v9
        v_dual_fmac_f32 v18, v12, v31 :: v_dual_fmac_f32 v19, v31, v13
        v_lshrrev_b32 v11, 4, v24
        v_bfi_b32 v10, s84, v11, v29
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v33, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v33, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v33, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v33, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v34 :: v_dual_fmac_f32 v17, v34, v9
        v_dual_fmac_f32 v18, v12, v34 :: v_dual_fmac_f32 v19, v34, v13
        v_lshrrev_b32 v11, 4, v25
        v_lshrrev_b32 v10, 2, v29
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v33, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v33, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v33, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v33, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x22
        v_dual_fmac_f32 v16, v8, v35 :: v_dual_fmac_f32 v17, v35, v9
        v_dual_fmac_f32 v18, v12, v35 :: v_dual_fmac_f32 v19, v35, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend14x0
        global_load_sbyte v32, v3, s[4:5] offset:822
        global_load_sbyte v33, v3, s[4:5] offset:830
        global_load_ushort v36, v80, s[4:5] offset:838
        global_load_dword v28, v2, s[4:5] offset:758
        global_load_dword v20, v2, s[4:5] offset:630
        global_load_dword v21, v2, s[4:5] offset:662
        global_load_dword v22, v1, s[6:7] offset:3072
        global_load_dword v23, v1, s[6:7] offset:3200
        global_load_dword v26, v1, s[6:7] offset:3328
        global_load_dword v27, v1, s[6:7] offset:3456
        global_load_dword v29, v2, s[4:5] offset:790
        global_load_dword v24, v2, s[4:5] offset:694
        global_load_dword v25, v2, s[4:5] offset:726
        global_load_dword v30, v1, s[6:7] offset:3584
        global_load_dword v31, v1, s[6:7] offset:3712
        global_load_dword v34, v1, s[6:7] offset:3840
        global_load_dword v35, v1, s[6:7] offset:3968
.Lslot14x1:
        s_wait_loadcnt 0x30
        v_cvt_f32_i32 v52, v52
        v_fma_mix_f32 v52, v56, v52, v4 op_sel_hi:[1,0,0]
        v_cvt_f32_i32 v53, v53
        v_fma_mix_f32 v53, v56, v53, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x2f
        v_perm_b32_e64_dpp v48, v48, v48, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v48, v48, v48, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2e
        v_perm_b32_e64_dpp v40, v40, v40, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v40, v40, v40, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2d
        v_perm_b32_e64_dpp v41, v41, v41, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v41, v41, v41, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshlrev_b32 v10, 4, v48
        v_bfi_b32 v10, s84, v40, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v52, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v52, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v52, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v52, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2c
        v_dual_fmac_f32 v16, v8, v42 :: v_dual_fmac_f32 v17, v42, v9
        v_dual_fmac_f32 v18, v12, v42 :: v_dual_fmac_f32 v19, v42, v13
        v_lshlrev_b32 v10, 2, v48
        v_bfi_b32 v10, s84, v41, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v52, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v52, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v52, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v52, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2b
        v_dual_fmac_f32 v16, v8, v43 :: v_dual_fmac_f32 v17, v43, v9
        v_dual_fmac_f32 v18, v12, v43 :: v_dual_fmac_f32 v19, v43, v13
        v_lshrrev_b32 v11, 4, v40
        v_bfi_b32 v10, s84, v11, v48
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v52, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v52, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v52, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v52, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2a
        v_dual_fmac_f32 v16, v8, v46 :: v_dual_fmac_f32 v17, v46, v9
        v_dual_fmac_f32 v18, v12, v46 :: v_dual_fmac_f32 v19, v46, v13
        v_lshrrev_b32 v11, 4, v41
        v_lshrrev_b32 v10, 2, v48
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v52, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v52, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v52, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v52, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x29
        v_dual_fmac_f32 v16, v8, v47 :: v_dual_fmac_f32 v17, v47, v9
        v_dual_fmac_f32 v18, v12, v47 :: v_dual_fmac_f32 v19, v47, v13
        s_wait_loadcnt 0x28
        v_perm_b32_e64_dpp v49, v49, v49, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v49, v49, v49, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x27
        v_perm_b32_e64_dpp v44, v44, v44, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v44, v44, v44, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x26
        v_perm_b32_e64_dpp v45, v45, v45, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v45, v45, v45, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshlrev_b32 v10, 4, v49
        v_bfi_b32 v10, s84, v44, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v53, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v53, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v53, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v53, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x25
        v_dual_fmac_f32 v16, v8, v50 :: v_dual_fmac_f32 v17, v50, v9
        v_dual_fmac_f32 v18, v12, v50 :: v_dual_fmac_f32 v19, v50, v13
        v_lshlrev_b32 v10, 2, v49
        v_bfi_b32 v10, s84, v45, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v53, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v53, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v53, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v53, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v51 :: v_dual_fmac_f32 v17, v51, v9
        v_dual_fmac_f32 v18, v12, v51 :: v_dual_fmac_f32 v19, v51, v13
        v_lshrrev_b32 v11, 4, v44
        v_bfi_b32 v10, s84, v11, v49
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v53, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v53, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v53, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v53, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v54 :: v_dual_fmac_f32 v17, v54, v9
        v_dual_fmac_f32 v18, v12, v54 :: v_dual_fmac_f32 v19, v54, v13
        v_lshrrev_b32 v11, 4, v45
        v_lshrrev_b32 v10, 2, v49
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v53, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v53, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v53, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v53, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x22
        v_dual_fmac_f32 v16, v8, v55 :: v_dual_fmac_f32 v17, v55, v9
        v_dual_fmac_f32 v18, v12, v55 :: v_dual_fmac_f32 v19, v55, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend14x1
        global_load_sbyte v52, v3, s[4:5] offset:1032
        global_load_sbyte v53, v3, s[4:5] offset:1040
        global_load_ushort v56, v80, s[4:5] offset:1048
        global_load_dword v48, v2, s[4:5] offset:968
        global_load_dword v40, v2, s[4:5] offset:840
        global_load_dword v41, v2, s[4:5] offset:872
        global_load_dword v42, v1, s[6:7] offset:4096
        global_load_dword v43, v1, s[6:7] offset:4224
        global_load_dword v46, v1, s[6:7] offset:4352
        global_load_dword v47, v1, s[6:7] offset:4480
        global_load_dword v49, v2, s[4:5] offset:1000
        global_load_dword v44, v2, s[4:5] offset:904
        global_load_dword v45, v2, s[4:5] offset:936
        global_load_dword v50, v1, s[6:7] offset:4608
        global_load_dword v51, v1, s[6:7] offset:4736
        global_load_dword v54, v1, s[6:7] offset:4864
        global_load_dword v55, v1, s[6:7] offset:4992
.Lslot14x2:
        s_wait_loadcnt 0x30
        v_cvt_f32_i32 v72, v72
        v_fma_mix_f32 v72, v76, v72, v4 op_sel_hi:[1,0,0]
        v_cvt_f32_i32 v73, v73
        v_fma_mix_f32 v73, v76, v73, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x2f
        v_perm_b32_e64_dpp v68, v68, v68, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v68, v68, v68, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2e
        v_perm_b32_e64_dpp v60, v60, v60, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v60, v60, v60, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2d
        v_perm_b32_e64_dpp v61, v61, v61, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v61, v61, v61, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshlrev_b32 v10, 4, v68
        v_bfi_b32 v10, s84, v60, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2c
        v_dual_fmac_f32 v16, v8, v62 :: v_dual_fmac_f32 v17, v62, v9
        v_dual_fmac_f32 v18, v12, v62 :: v_dual_fmac_f32 v19, v62, v13
        v_lshlrev_b32 v10, 2, v68
        v_bfi_b32 v10, s84, v61, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2b
        v_dual_fmac_f32 v16, v8, v63 :: v_dual_fmac_f32 v17, v63, v9
        v_dual_fmac_f32 v18, v12, v63 :: v_dual_fmac_f32 v19, v63, v13
        v_lshrrev_b32 v11, 4, v60
        v_bfi_b32 v10, s84, v11, v68
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x2a
        v_dual_fmac_f32 v16, v8, v66 :: v_dual_fmac_f32 v17, v66, v9
        v_dual_fmac_f32 v18, v12, v66 :: v_dual_fmac_f32 v19, v66, v13
        v_lshrrev_b32 v11, 4, v61
        v_lshrrev_b32 v10, 2, v68
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x29
        v_dual_fmac_f32 v16, v8, v67 :: v_dual_fmac_f32 v17, v67, v9
        v_dual_fmac_f32 v18, v12, v67 :: v_dual_fmac_f32 v19, v67, v13
        s_wait_loadcnt 0x28
        v_perm_b32_e64_dpp v69, v69, v69, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v69, v69, v69, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x27
        v_perm_b32_e64_dpp v64, v64, v64, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v64, v64, v64, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x26
        v_perm_b32_e64_dpp v65, v65, v65, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v65, v65, v65, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshlrev_b32 v10, 4, v69
        v_bfi_b32 v10, s84, v64, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x25
        v_dual_fmac_f32 v16, v8, v70 :: v_dual_fmac_f32 v17, v70, v9
        v_dual_fmac_f32 v18, v12, v70 :: v_dual_fmac_f32 v19, v70, v13
        v_lshlrev_b32 v10, 2, v69
        v_bfi_b32 v10, s84, v65, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v71 :: v_dual_fmac_f32 v17, v71, v9
        v_dual_fmac_f32 v18, v12, v71 :: v_dual_fmac_f32 v19, v71, v13
        v_lshrrev_b32 v11, 4, v64
        v_bfi_b32 v10, s84, v11, v69
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v74 :: v_dual_fmac_f32 v17, v74, v9
        v_dual_fmac_f32 v18, v12, v74 :: v_dual_fmac_f32 v19, v74, v13
        v_lshrrev_b32 v11, 4, v65
        v_lshrrev_b32 v10, 2, v69
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s89, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x22
        v_dual_fmac_f32 v16, v8, v75 :: v_dual_fmac_f32 v17, v75, v9
        v_dual_fmac_f32 v18, v12, v75 :: v_dual_fmac_f32 v19, v75, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend14x2
        global_load_sbyte v72, v3, s[4:5] offset:1242
        global_load_sbyte v73, v3, s[4:5] offset:1250
        global_load_ushort v76, v80, s[4:5] offset:1258
        global_load_dword v68, v2, s[4:5] offset:1178
        global_load_dword v60, v2, s[4:5] offset:1050
        global_load_dword v61, v2, s[4:5] offset:1082
        global_load_dword v62, v1, s[6:7] offset:5120
        global_load_dword v63, v1, s[6:7] offset:5248
        global_load_dword v66, v1, s[6:7] offset:5376
        global_load_dword v67, v1, s[6:7] offset:5504
        global_load_dword v69, v2, s[4:5] offset:1210
        global_load_dword v64, v2, s[4:5] offset:1114
        global_load_dword v65, v2, s[4:5] offset:1146
        global_load_dword v70, v1, s[6:7] offset:5632
        global_load_dword v71, v1, s[6:7] offset:5760
        global_load_dword v74, v1, s[6:7] offset:5888
        global_load_dword v75, v1, s[6:7] offset:6016
        v_add_u32 v1, 3072, v1
        v_add_u32 v2, 630, v2
        v_add_u32 v3, 630, v3
        v_add_u32 v80, 630, v80
        s_branch .Lslot14x0
.Lend14x0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot14x1
.Lend14x1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot14x2
.Lend14x2:
.Lshort14:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot14x0
.Ltype13:
        s_mul_i32 s15, s10, 176
        s_mul_i32 s14, s15, s12
        s_lshl_b32 s14, s14, 2
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_and_b32 v10, 3, v0
        v_mul_u32_u24 v2, s15, v10
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s15, v3
        v_lshlrev_b32 v5, 3, v10
        v_and_b32 v11, 28, v0
        v_add_u32 v2, v2, v11
        s_mov_b32 s84, 0x0f0f0f0f
        s_mov_b32 s85, 0x64646464
        s_mov_b32 s86, 0x04010400
        s_mov_b32 s87, 0x04030402
        s_mov_b32 s88, 0xe400e400
        s_mov_b32 s89, 0x3f3f3f3f
        s_mov_b32 s90, 0x30303030
        s_mov_b32 s91, 0x1f1f1f1f
        global_load_dwordx4 v[36:39], v3, s[4:5]
        global_load_dword v28, v2, s[4:5] offset:16
        global_load_dword v20, v2, s[4:5] offset:48
        global_load_dword v22, v1, s[6:7]
        global_load_dword v23, v1, s[6:7] offset:128
        global_load_dword v21, v2, s[4:5] offset:80
        global_load_dword v26, v1, s[6:7] offset:256
        global_load_dword v27, v1, s[6:7] offset:384
        global_load_dword v24, v2, s[4:5] offset:112
        global_load_dword v30, v1, s[6:7] offset:512
        global_load_dword v31, v1, s[6:7] offset:640
        global_load_dword v25, v2, s[4:5] offset:144
        global_load_dword v34, v1, s[6:7] offset:768
        global_load_dword v35, v1, s[6:7] offset:896
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lshort13
        global_load_dwordx4 v[56:59], v3, s[4:5] offset:176
        global_load_dword v48, v2, s[4:5] offset:192
        global_load_dword v40, v2, s[4:5] offset:224
        global_load_dword v42, v1, s[6:7] offset:1024
        global_load_dword v43, v1, s[6:7] offset:1152
        global_load_dword v41, v2, s[4:5] offset:256
        global_load_dword v46, v1, s[6:7] offset:1280
        global_load_dword v47, v1, s[6:7] offset:1408
        global_load_dword v44, v2, s[4:5] offset:288
        global_load_dword v50, v1, s[6:7] offset:1536
        global_load_dword v51, v1, s[6:7] offset:1664
        global_load_dword v45, v2, s[4:5] offset:320
        global_load_dword v54, v1, s[6:7] offset:1792
        global_load_dword v55, v1, s[6:7] offset:1920
        s_cmp_eq_u32 s10, 2
        s_cbranch_scc1 .Lshort13
        global_load_dwordx4 v[76:79], v3, s[4:5] offset:352
        global_load_dword v68, v2, s[4:5] offset:368
        global_load_dword v60, v2, s[4:5] offset:400
        global_load_dword v62, v1, s[6:7] offset:2048
        global_load_dword v63, v1, s[6:7] offset:2176
        global_load_dword v61, v2, s[4:5] offset:432
        global_load_dword v66, v1, s[6:7] offset:2304
        global_load_dword v67, v1, s[6:7] offset:2432
        global_load_dword v64, v2, s[4:5] offset:464
        global_load_dword v70, v1, s[6:7] offset:2560
        global_load_dword v71, v1, s[6:7] offset:2688
        global_load_dword v65, v2, s[4:5] offset:496
        global_load_dword v74, v1, s[6:7] offset:2816
        global_load_dword v75, v1, s[6:7] offset:2944
.Lslot13x0:
        s_wait_loadcnt 0x29
        v_lshrrev_b32 v10, 2, v37
        v_lshrrev_b32 v11, 2, v38
        v_and_b32 v10, s90, v10
        v_and_b32 v11, s90, v11
        v_lshrrev_b32 v80, 4, v39
        v_and_or_b32 v39, v39, s84, v10
        v_and_or_b32 v80, v80, s84, v11
        v_and_b32 v37, s89, v37
        v_and_b32 v38, s89, v38
        v_lshrrev_b32 v37, v5, v37
        v_cvt_f32_ubyte0 v37, v37
        v_fma_mix_f32 v37, v36, v37, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v39, v5, v39
        v_cvt_f32_ubyte0 v39, v39
        v_fma_mix_f32 v39, v36, v39, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v38, v5, v38
        v_cvt_f32_ubyte0 v38, v38
        v_fma_mix_f32 v38, -v36, v38, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v80, v5, v80
        v_cvt_f32_ubyte0 v80, v80
        v_fma_mix_f32 v80, -v36, v80, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x28
        v_perm_b32_e64_dpp v28, v28, v28, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v28, v28, v28, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x27
        v_perm_b32_e64_dpp v20, v20, v20, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v20, v20, v20, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshlrev_b32 v10, 4, v28
        v_bfi_b32 v10, s84, v20, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v38 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v38 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v38 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v38 row_share:12 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v37, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x26
        v_dual_fmac_f32 v16, v8, v22 :: v_dual_fmac_f32 v17, v22, v9
        v_dual_fmac_f32 v18, v12, v22 :: v_dual_fmac_f32 v19, v22, v13
        v_lshrrev_b32 v11, 4, v20
        v_lshlrev_b32 v10, 3, v28
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v38 row_share:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v38 row_share:5 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v38 row_share:9 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v38 row_share:13 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v37, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x25
        v_dual_fmac_f32 v16, v8, v23 :: v_dual_fmac_f32 v17, v23, v9
        v_dual_fmac_f32 v18, v12, v23 :: v_dual_fmac_f32 v19, v23, v13
        s_wait_loadcnt 0x24
        v_perm_b32_e64_dpp v21, v21, v21, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v21, v21, v21, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshlrev_b32 v10, 2, v28
        v_bfi_b32 v10, s84, v21, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v38 row_share:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v38 row_share:6 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v38 row_share:10 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v38 row_share:14 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v37, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v26 :: v_dual_fmac_f32 v17, v26, v9
        v_dual_fmac_f32 v18, v12, v26 :: v_dual_fmac_f32 v19, v26, v13
        v_lshrrev_b32 v11, 4, v21
        v_lshlrev_b32 v10, 1, v28
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v38 row_share:3 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v38 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v38 row_share:11 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v38 row_share:15 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v37, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x22
        v_dual_fmac_f32 v16, v8, v27 :: v_dual_fmac_f32 v17, v27, v9
        v_dual_fmac_f32 v18, v12, v27 :: v_dual_fmac_f32 v19, v27, v13
        s_wait_loadcnt 0x21
        v_perm_b32_e64_dpp v24, v24, v24, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v24, v24, v24, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_bfi_b32 v10, s84, v24, v28
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:12 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v39, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v39, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v39, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v39, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v30 :: v_dual_fmac_f32 v17, v30, v9
        v_dual_fmac_f32 v18, v12, v30 :: v_dual_fmac_f32 v19, v30, v13
        v_lshrrev_b32 v11, 4, v24
        v_lshrrev_b32 v10, 1, v28
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:5 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:9 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:13 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v39, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v39, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v39, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v39, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1f
        v_dual_fmac_f32 v16, v8, v31 :: v_dual_fmac_f32 v17, v31, v9
        v_dual_fmac_f32 v18, v12, v31 :: v_dual_fmac_f32 v19, v31, v13
        s_wait_loadcnt 0x1e
        v_perm_b32_e64_dpp v25, v25, v25, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v25, v25, v25, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshrrev_b32 v10, 2, v28
        v_bfi_b32 v10, s84, v25, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:6 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:10 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:14 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v39, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v39, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v39, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v39, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1d
        v_dual_fmac_f32 v16, v8, v34 :: v_dual_fmac_f32 v17, v34, v9
        v_dual_fmac_f32 v18, v12, v34 :: v_dual_fmac_f32 v19, v34, v13
        v_lshrrev_b32 v11, 4, v25
        v_lshrrev_b32 v10, 3, v28
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:3 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:11 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:15 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v39, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v39, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v39, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v39, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1c
        v_dual_fmac_f32 v16, v8, v35 :: v_dual_fmac_f32 v17, v35, v9
        v_dual_fmac_f32 v18, v12, v35 :: v_dual_fmac_f32 v19, v35, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend13x0
        global_load_dwordx4 v[36:39], v3, s[4:5] offset:528
        global_load_dword v28, v2, s[4:5] offset:544
        global_load_dword v20, v2, s[4:5] offset:576
        global_load_dword v22, v1, s[6:7] offset:3072
        global_load_dword v23, v1, s[6:7] offset:3200
        global_load_dword v21, v2, s[4:5] offset:608
        global_load_dword v26, v1, s[6:7] offset:3328
        global_load_dword v27, v1, s[6:7] offset:3456
        global_load_dword v24, v2, s[4:5] offset:640
        global_load_dword v30, v1, s[6:7] offset:3584
        global_load_dword v31, v1, s[6:7] offset:3712
        global_load_dword v25, v2, s[4:5] offset:672
        global_load_dword v34, v1, s[6:7] offset:3840
        global_load_dword v35, v1, s[6:7] offset:3968
.Lslot13x1:
        s_wait_loadcnt 0x29
        v_lshrrev_b32 v10, 2, v57
        v_lshrrev_b32 v11, 2, v58
        v_and_b32 v10, s90, v10
        v_and_b32 v11, s90, v11
        v_lshrrev_b32 v80, 4, v59
        v_and_or_b32 v59, v59, s84, v10
        v_and_or_b32 v80, v80, s84, v11
        v_and_b32 v57, s89, v57
        v_and_b32 v58, s89, v58
        v_lshrrev_b32 v57, v5, v57
        v_cvt_f32_ubyte0 v57, v57
        v_fma_mix_f32 v57, v56, v57, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v59, v5, v59
        v_cvt_f32_ubyte0 v59, v59
        v_fma_mix_f32 v59, v56, v59, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v58, v5, v58
        v_cvt_f32_ubyte0 v58, v58
        v_fma_mix_f32 v58, -v56, v58, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v80, v5, v80
        v_cvt_f32_ubyte0 v80, v80
        v_fma_mix_f32 v80, -v56, v80, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x28
        v_perm_b32_e64_dpp v48, v48, v48, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v48, v48, v48, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x27
        v_perm_b32_e64_dpp v40, v40, v40, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v40, v40, v40, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshlrev_b32 v10, 4, v48
        v_bfi_b32 v10, s84, v40, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v58 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v58 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v58 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v58 row_share:12 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v57, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x26
        v_dual_fmac_f32 v16, v8, v42 :: v_dual_fmac_f32 v17, v42, v9
        v_dual_fmac_f32 v18, v12, v42 :: v_dual_fmac_f32 v19, v42, v13
        v_lshrrev_b32 v11, 4, v40
        v_lshlrev_b32 v10, 3, v48
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v58 row_share:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v58 row_share:5 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v58 row_share:9 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v58 row_share:13 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v57, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x25
        v_dual_fmac_f32 v16, v8, v43 :: v_dual_fmac_f32 v17, v43, v9
        v_dual_fmac_f32 v18, v12, v43 :: v_dual_fmac_f32 v19, v43, v13
        s_wait_loadcnt 0x24
        v_perm_b32_e64_dpp v41, v41, v41, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v41, v41, v41, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshlrev_b32 v10, 2, v48
        v_bfi_b32 v10, s84, v41, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v58 row_share:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v58 row_share:6 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v58 row_share:10 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v58 row_share:14 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v57, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v46 :: v_dual_fmac_f32 v17, v46, v9
        v_dual_fmac_f32 v18, v12, v46 :: v_dual_fmac_f32 v19, v46, v13
        v_lshrrev_b32 v11, 4, v41
        v_lshlrev_b32 v10, 1, v48
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v58 row_share:3 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v58 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v58 row_share:11 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v58 row_share:15 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v57, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x22
        v_dual_fmac_f32 v16, v8, v47 :: v_dual_fmac_f32 v17, v47, v9
        v_dual_fmac_f32 v18, v12, v47 :: v_dual_fmac_f32 v19, v47, v13
        s_wait_loadcnt 0x21
        v_perm_b32_e64_dpp v44, v44, v44, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v44, v44, v44, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_bfi_b32 v10, s84, v44, v48
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:12 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v59, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v59, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v59, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v59, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v50 :: v_dual_fmac_f32 v17, v50, v9
        v_dual_fmac_f32 v18, v12, v50 :: v_dual_fmac_f32 v19, v50, v13
        v_lshrrev_b32 v11, 4, v44
        v_lshrrev_b32 v10, 1, v48
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:5 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:9 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:13 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v59, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v59, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v59, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v59, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1f
        v_dual_fmac_f32 v16, v8, v51 :: v_dual_fmac_f32 v17, v51, v9
        v_dual_fmac_f32 v18, v12, v51 :: v_dual_fmac_f32 v19, v51, v13
        s_wait_loadcnt 0x1e
        v_perm_b32_e64_dpp v45, v45, v45, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v45, v45, v45, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshrrev_b32 v10, 2, v48
        v_bfi_b32 v10, s84, v45, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:6 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:10 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:14 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v59, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v59, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v59, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v59, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1d
        v_dual_fmac_f32 v16, v8, v54 :: v_dual_fmac_f32 v17, v54, v9
        v_dual_fmac_f32 v18, v12, v54 :: v_dual_fmac_f32 v19, v54, v13
        v_lshrrev_b32 v11, 4, v45
        v_lshrrev_b32 v10, 3, v48
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:3 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:11 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:15 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v59, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v59, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v59, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v59, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1c
        v_dual_fmac_f32 v16, v8, v55 :: v_dual_fmac_f32 v17, v55, v9
        v_dual_fmac_f32 v18, v12, v55 :: v_dual_fmac_f32 v19, v55, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend13x1
        global_load_dwordx4 v[56:59], v3, s[4:5] offset:704
        global_load_dword v48, v2, s[4:5] offset:720
        global_load_dword v40, v2, s[4:5] offset:752
        global_load_dword v42, v1, s[6:7] offset:4096
        global_load_dword v43, v1, s[6:7] offset:4224
        global_load_dword v41, v2, s[4:5] offset:784
        global_load_dword v46, v1, s[6:7] offset:4352
        global_load_dword v47, v1, s[6:7] offset:4480
        global_load_dword v44, v2, s[4:5] offset:816
        global_load_dword v50, v1, s[6:7] offset:4608
        global_load_dword v51, v1, s[6:7] offset:4736
        global_load_dword v45, v2, s[4:5] offset:848
        global_load_dword v54, v1, s[6:7] offset:4864
        global_load_dword v55, v1, s[6:7] offset:4992
.Lslot13x2:
        s_wait_loadcnt 0x29
        v_lshrrev_b32 v10, 2, v77
        v_lshrrev_b32 v11, 2, v78
        v_and_b32 v10, s90, v10
        v_and_b32 v11, s90, v11
        v_lshrrev_b32 v80, 4, v79
        v_and_or_b32 v79, v79, s84, v10
        v_and_or_b32 v80, v80, s84, v11
        v_and_b32 v77, s89, v77
        v_and_b32 v78, s89, v78
        v_lshrrev_b32 v77, v5, v77
        v_cvt_f32_ubyte0 v77, v77
        v_fma_mix_f32 v77, v76, v77, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v79, v5, v79
        v_cvt_f32_ubyte0 v79, v79
        v_fma_mix_f32 v79, v76, v79, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v78, v5, v78
        v_cvt_f32_ubyte0 v78, v78
        v_fma_mix_f32 v78, -v76, v78, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v80, v5, v80
        v_cvt_f32_ubyte0 v80, v80
        v_fma_mix_f32 v80, -v76, v80, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x28
        v_perm_b32_e64_dpp v68, v68, v68, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v68, v68, v68, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x27
        v_perm_b32_e64_dpp v60, v60, v60, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v60, v60, v60, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshlrev_b32 v10, 4, v68
        v_bfi_b32 v10, s84, v60, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v78 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v78 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v78 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v78 row_share:12 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v77, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x26
        v_dual_fmac_f32 v16, v8, v62 :: v_dual_fmac_f32 v17, v62, v9
        v_dual_fmac_f32 v18, v12, v62 :: v_dual_fmac_f32 v19, v62, v13
        v_lshrrev_b32 v11, 4, v60
        v_lshlrev_b32 v10, 3, v68
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v78 row_share:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v78 row_share:5 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v78 row_share:9 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v78 row_share:13 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v77, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x25
        v_dual_fmac_f32 v16, v8, v63 :: v_dual_fmac_f32 v17, v63, v9
        v_dual_fmac_f32 v18, v12, v63 :: v_dual_fmac_f32 v19, v63, v13
        s_wait_loadcnt 0x24
        v_perm_b32_e64_dpp v61, v61, v61, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v61, v61, v61, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshlrev_b32 v10, 2, v68
        v_bfi_b32 v10, s84, v61, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v78 row_share:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v78 row_share:10 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v78 row_share:14 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v77, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v66 :: v_dual_fmac_f32 v17, v66, v9
        v_dual_fmac_f32 v18, v12, v66 :: v_dual_fmac_f32 v19, v66, v13
        v_lshrrev_b32 v11, 4, v61
        v_lshlrev_b32 v10, 1, v68
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v78 row_share:3 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v78 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v78 row_share:11 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v78 row_share:15 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v77, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x22
        v_dual_fmac_f32 v16, v8, v67 :: v_dual_fmac_f32 v17, v67, v9
        v_dual_fmac_f32 v18, v12, v67 :: v_dual_fmac_f32 v19, v67, v13
        s_wait_loadcnt 0x21
        v_perm_b32_e64_dpp v64, v64, v64, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v64, v64, v64, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_bfi_b32 v10, s84, v64, v68
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:12 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v79, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v79, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v79, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v79, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v70 :: v_dual_fmac_f32 v17, v70, v9
        v_dual_fmac_f32 v18, v12, v70 :: v_dual_fmac_f32 v19, v70, v13
        v_lshrrev_b32 v11, 4, v64
        v_lshrrev_b32 v10, 1, v68
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:5 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:9 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:13 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v79, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v79, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v79, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v79, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1f
        v_dual_fmac_f32 v16, v8, v71 :: v_dual_fmac_f32 v17, v71, v9
        v_dual_fmac_f32 v18, v12, v71 :: v_dual_fmac_f32 v19, v71, v13
        s_wait_loadcnt 0x1e
        v_perm_b32_e64_dpp v65, v65, v65, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v65, v65, v65, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_lshrrev_b32 v10, 2, v68
        v_bfi_b32 v10, s84, v65, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:6 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:10 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:14 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v79, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v79, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v79, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v79, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1d
        v_dual_fmac_f32 v16, v8, v74 :: v_dual_fmac_f32 v17, v74, v9
        v_dual_fmac_f32 v18, v12, v74 :: v_dual_fmac_f32 v19, v74, v13
        v_lshrrev_b32 v11, 4, v65
        v_lshrrev_b32 v10, 3, v68
        v_bfi_b32 v10, s84, v11, v10
        v_and_b32 v10, s91, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:3 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:11 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:15 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v79, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v79, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v79, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v79, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1c
        v_dual_fmac_f32 v16, v8, v75 :: v_dual_fmac_f32 v17, v75, v9
        v_dual_fmac_f32 v18, v12, v75 :: v_dual_fmac_f32 v19, v75, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend13x2
        global_load_dwordx4 v[76:79], v3, s[4:5] offset:880
        global_load_dword v68, v2, s[4:5] offset:896
        global_load_dword v60, v2, s[4:5] offset:928
        global_load_dword v62, v1, s[6:7] offset:5120
        global_load_dword v63, v1, s[6:7] offset:5248
        global_load_dword v61, v2, s[4:5] offset:960
        global_load_dword v66, v1, s[6:7] offset:5376
        global_load_dword v67, v1, s[6:7] offset:5504
        global_load_dword v64, v2, s[4:5] offset:992
        global_load_dword v70, v1, s[6:7] offset:5632
        global_load_dword v71, v1, s[6:7] offset:5760
        global_load_dword v65, v2, s[4:5] offset:1024
        global_load_dword v74, v1, s[6:7] offset:5888
        global_load_dword v75, v1, s[6:7] offset:6016
        v_add_u32 v1, 3072, v1
        v_add_u32 v2, 528, v2
        v_add_u32 v3, 528, v3
        s_branch .Lslot13x0
.Lend13x0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot13x1
.Lend13x1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot13x2
.Lend13x2:
.Lshort13:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot13x0
.Ltype12:
        s_mul_i32 s15, s10, 144
        s_mul_i32 s14, s15, s12
        s_lshl_b32 s14, s14, 2
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_and_b32 v10, 3, v0
        v_mul_u32_u24 v2, s15, v10
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s15, v3
        v_lshlrev_b32 v5, 3, v10
        v_and_b32 v11, 28, v0
        v_add_u32 v2, v2, v11
        s_mov_b32 s84, 0x0f0f0f0f
        s_mov_b32 s85, 0x64646464
        s_mov_b32 s86, 0x04010400
        s_mov_b32 s87, 0x04030402
        s_mov_b32 s88, 0xe400e400
        s_mov_b32 s89, 0x3f3f3f3f
        s_mov_b32 s90, 0x30303030
        s_mov_b32 s91, 0x1f1f1f1f
        global_load_dwordx4 v[36:39], v3, s[4:5]
        global_load_dword v20, v2, s[4:5] offset:16
        global_load_dword v22, v1, s[6:7]
        global_load_dword v23, v1, s[6:7] offset:128
        global_load_dword v21, v2, s[4:5] offset:48
        global_load_dword v26, v1, s[6:7] offset:256
        global_load_dword v27, v1, s[6:7] offset:384
        global_load_dword v24, v2, s[4:5] offset:80
        global_load_dword v30, v1, s[6:7] offset:512
        global_load_dword v31, v1, s[6:7] offset:640
        global_load_dword v25, v2, s[4:5] offset:112
        global_load_dword v34, v1, s[6:7] offset:768
        global_load_dword v35, v1, s[6:7] offset:896
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lshort12
        global_load_dwordx4 v[56:59], v3, s[4:5] offset:144
        global_load_dword v40, v2, s[4:5] offset:160
        global_load_dword v42, v1, s[6:7] offset:1024
        global_load_dword v43, v1, s[6:7] offset:1152
        global_load_dword v41, v2, s[4:5] offset:192
        global_load_dword v46, v1, s[6:7] offset:1280
        global_load_dword v47, v1, s[6:7] offset:1408
        global_load_dword v44, v2, s[4:5] offset:224
        global_load_dword v50, v1, s[6:7] offset:1536
        global_load_dword v51, v1, s[6:7] offset:1664
        global_load_dword v45, v2, s[4:5] offset:256
        global_load_dword v54, v1, s[6:7] offset:1792
        global_load_dword v55, v1, s[6:7] offset:1920
        s_cmp_eq_u32 s10, 2
        s_cbranch_scc1 .Lshort12
        global_load_dwordx4 v[76:79], v3, s[4:5] offset:288
        global_load_dword v60, v2, s[4:5] offset:304
        global_load_dword v62, v1, s[6:7] offset:2048
        global_load_dword v63, v1, s[6:7] offset:2176
        global_load_dword v61, v2, s[4:5] offset:336
        global_load_dword v66, v1, s[6:7] offset:2304
        global_load_dword v67, v1, s[6:7] offset:2432
        global_load_dword v64, v2, s[4:5] offset:368
        global_load_dword v70, v1, s[6:7] offset:2560
        global_load_dword v71, v1, s[6:7] offset:2688
        global_load_dword v65, v2, s[4:5] offset:400
        global_load_dword v74, v1, s[6:7] offset:2816
        global_load_dword v75, v1, s[6:7] offset:2944
.Lslot12x0:
        s_wait_loadcnt 0x26
        v_lshrrev_b32 v10, 2, v37
        v_lshrrev_b32 v11, 2, v38
        v_and_b32 v10, s90, v10
        v_and_b32 v11, s90, v11
        v_lshrrev_b32 v80, 4, v39
        v_and_or_b32 v39, v39, s84, v10
        v_and_or_b32 v80, v80, s84, v11
        v_and_b32 v37, s89, v37
        v_and_b32 v38, s89, v38
        v_lshrrev_b32 v37, v5, v37
        v_cvt_f32_ubyte0 v37, v37
        v_fma_mix_f32 v37, v36, v37, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v39, v5, v39
        v_cvt_f32_ubyte0 v39, v39
        v_fma_mix_f32 v39, v36, v39, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v38, v5, v38
        v_cvt_f32_ubyte0 v38, v38
        v_fma_mix_f32 v38, -v36, v38, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v80, v5, v80
        v_cvt_f32_ubyte0 v80, v80
        v_fma_mix_f32 v80, -v36, v80, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x25
        v_perm_b32_e64_dpp v20, v20, v20, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v20, v20, v20, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_and_b32 v10, s84, v20
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v38 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v38 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v38 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v38 row_share:12 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v37, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v22 :: v_dual_fmac_f32 v17, v22, v9
        v_dual_fmac_f32 v18, v12, v22 :: v_dual_fmac_f32 v19, v22, v13
        v_lshrrev_b32 v10, 4, v20
        v_and_b32 v10, s84, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v38 row_share:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v38 row_share:5 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v38 row_share:9 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v38 row_share:13 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v37, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v23 :: v_dual_fmac_f32 v17, v23, v9
        v_dual_fmac_f32 v18, v12, v23 :: v_dual_fmac_f32 v19, v23, v13
        s_wait_loadcnt 0x22
        v_perm_b32_e64_dpp v21, v21, v21, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v21, v21, v21, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_and_b32 v10, s84, v21
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v38 row_share:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v38 row_share:6 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v38 row_share:10 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v38 row_share:14 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v37, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x21
        v_dual_fmac_f32 v16, v8, v26 :: v_dual_fmac_f32 v17, v26, v9
        v_dual_fmac_f32 v18, v12, v26 :: v_dual_fmac_f32 v19, v26, v13
        v_lshrrev_b32 v10, 4, v21
        v_and_b32 v10, s84, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v38 row_share:3 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v38 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v38 row_share:11 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v38 row_share:15 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v37, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v27 :: v_dual_fmac_f32 v17, v27, v9
        v_dual_fmac_f32 v18, v12, v27 :: v_dual_fmac_f32 v19, v27, v13
        s_wait_loadcnt 0x1f
        v_perm_b32_e64_dpp v24, v24, v24, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v24, v24, v24, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_and_b32 v10, s84, v24
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:12 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v39, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v39, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v39, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v39, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1e
        v_dual_fmac_f32 v16, v8, v30 :: v_dual_fmac_f32 v17, v30, v9
        v_dual_fmac_f32 v18, v12, v30 :: v_dual_fmac_f32 v19, v30, v13
        v_lshrrev_b32 v10, 4, v24
        v_and_b32 v10, s84, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:5 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:9 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:13 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v39, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v39, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v39, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v39, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1d
        v_dual_fmac_f32 v16, v8, v31 :: v_dual_fmac_f32 v17, v31, v9
        v_dual_fmac_f32 v18, v12, v31 :: v_dual_fmac_f32 v19, v31, v13
        s_wait_loadcnt 0x1c
        v_perm_b32_e64_dpp v25, v25, v25, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v25, v25, v25, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_and_b32 v10, s84, v25
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:6 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:10 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:14 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v39, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v39, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v39, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v39, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1b
        v_dual_fmac_f32 v16, v8, v34 :: v_dual_fmac_f32 v17, v34, v9
        v_dual_fmac_f32 v18, v12, v34 :: v_dual_fmac_f32 v19, v34, v13
        v_lshrrev_b32 v10, 4, v25
        v_and_b32 v10, s84, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:3 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:11 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:15 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v39, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v39, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v39, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v39, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1a
        v_dual_fmac_f32 v16, v8, v35 :: v_dual_fmac_f32 v17, v35, v9
        v_dual_fmac_f32 v18, v12, v35 :: v_dual_fmac_f32 v19, v35, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend12x0
        global_load_dwordx4 v[36:39], v3, s[4:5] offset:432
        global_load_dword v20, v2, s[4:5] offset:448
        global_load_dword v22, v1, s[6:7] offset:3072
        global_load_dword v23, v1, s[6:7] offset:3200
        global_load_dword v21, v2, s[4:5] offset:480
        global_load_dword v26, v1, s[6:7] offset:3328
        global_load_dword v27, v1, s[6:7] offset:3456
        global_load_dword v24, v2, s[4:5] offset:512
        global_load_dword v30, v1, s[6:7] offset:3584
        global_load_dword v31, v1, s[6:7] offset:3712
        global_load_dword v25, v2, s[4:5] offset:544
        global_load_dword v34, v1, s[6:7] offset:3840
        global_load_dword v35, v1, s[6:7] offset:3968
.Lslot12x1:
        s_wait_loadcnt 0x26
        v_lshrrev_b32 v10, 2, v57
        v_lshrrev_b32 v11, 2, v58
        v_and_b32 v10, s90, v10
        v_and_b32 v11, s90, v11
        v_lshrrev_b32 v80, 4, v59
        v_and_or_b32 v59, v59, s84, v10
        v_and_or_b32 v80, v80, s84, v11
        v_and_b32 v57, s89, v57
        v_and_b32 v58, s89, v58
        v_lshrrev_b32 v57, v5, v57
        v_cvt_f32_ubyte0 v57, v57
        v_fma_mix_f32 v57, v56, v57, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v59, v5, v59
        v_cvt_f32_ubyte0 v59, v59
        v_fma_mix_f32 v59, v56, v59, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v58, v5, v58
        v_cvt_f32_ubyte0 v58, v58
        v_fma_mix_f32 v58, -v56, v58, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v80, v5, v80
        v_cvt_f32_ubyte0 v80, v80
        v_fma_mix_f32 v80, -v56, v80, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x25
        v_perm_b32_e64_dpp v40, v40, v40, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v40, v40, v40, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_and_b32 v10, s84, v40
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v58 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v58 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v58 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v58 row_share:12 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v57, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v42 :: v_dual_fmac_f32 v17, v42, v9
        v_dual_fmac_f32 v18, v12, v42 :: v_dual_fmac_f32 v19, v42, v13
        v_lshrrev_b32 v10, 4, v40
        v_and_b32 v10, s84, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v58 row_share:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v58 row_share:5 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v58 row_share:9 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v58 row_share:13 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v57, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v43 :: v_dual_fmac_f32 v17, v43, v9
        v_dual_fmac_f32 v18, v12, v43 :: v_dual_fmac_f32 v19, v43, v13
        s_wait_loadcnt 0x22
        v_perm_b32_e64_dpp v41, v41, v41, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v41, v41, v41, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_and_b32 v10, s84, v41
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v58 row_share:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v58 row_share:6 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v58 row_share:10 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v58 row_share:14 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v57, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x21
        v_dual_fmac_f32 v16, v8, v46 :: v_dual_fmac_f32 v17, v46, v9
        v_dual_fmac_f32 v18, v12, v46 :: v_dual_fmac_f32 v19, v46, v13
        v_lshrrev_b32 v10, 4, v41
        v_and_b32 v10, s84, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v58 row_share:3 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v58 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v58 row_share:11 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v58 row_share:15 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v57, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v47 :: v_dual_fmac_f32 v17, v47, v9
        v_dual_fmac_f32 v18, v12, v47 :: v_dual_fmac_f32 v19, v47, v13
        s_wait_loadcnt 0x1f
        v_perm_b32_e64_dpp v44, v44, v44, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v44, v44, v44, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_and_b32 v10, s84, v44
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:12 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v59, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v59, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v59, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v59, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1e
        v_dual_fmac_f32 v16, v8, v50 :: v_dual_fmac_f32 v17, v50, v9
        v_dual_fmac_f32 v18, v12, v50 :: v_dual_fmac_f32 v19, v50, v13
        v_lshrrev_b32 v10, 4, v44
        v_and_b32 v10, s84, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:5 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:9 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:13 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v59, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v59, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v59, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v59, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1d
        v_dual_fmac_f32 v16, v8, v51 :: v_dual_fmac_f32 v17, v51, v9
        v_dual_fmac_f32 v18, v12, v51 :: v_dual_fmac_f32 v19, v51, v13
        s_wait_loadcnt 0x1c
        v_perm_b32_e64_dpp v45, v45, v45, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v45, v45, v45, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_and_b32 v10, s84, v45
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:6 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:10 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:14 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v59, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v59, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v59, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v59, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1b
        v_dual_fmac_f32 v16, v8, v54 :: v_dual_fmac_f32 v17, v54, v9
        v_dual_fmac_f32 v18, v12, v54 :: v_dual_fmac_f32 v19, v54, v13
        v_lshrrev_b32 v10, 4, v45
        v_and_b32 v10, s84, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:3 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:11 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:15 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v59, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v59, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v59, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v59, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1a
        v_dual_fmac_f32 v16, v8, v55 :: v_dual_fmac_f32 v17, v55, v9
        v_dual_fmac_f32 v18, v12, v55 :: v_dual_fmac_f32 v19, v55, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend12x1
        global_load_dwordx4 v[56:59], v3, s[4:5] offset:576
        global_load_dword v40, v2, s[4:5] offset:592
        global_load_dword v42, v1, s[6:7] offset:4096
        global_load_dword v43, v1, s[6:7] offset:4224
        global_load_dword v41, v2, s[4:5] offset:624
        global_load_dword v46, v1, s[6:7] offset:4352
        global_load_dword v47, v1, s[6:7] offset:4480
        global_load_dword v44, v2, s[4:5] offset:656
        global_load_dword v50, v1, s[6:7] offset:4608
        global_load_dword v51, v1, s[6:7] offset:4736
        global_load_dword v45, v2, s[4:5] offset:688
        global_load_dword v54, v1, s[6:7] offset:4864
        global_load_dword v55, v1, s[6:7] offset:4992
.Lslot12x2:
        s_wait_loadcnt 0x26
        v_lshrrev_b32 v10, 2, v77
        v_lshrrev_b32 v11, 2, v78
        v_and_b32 v10, s90, v10
        v_and_b32 v11, s90, v11
        v_lshrrev_b32 v80, 4, v79
        v_and_or_b32 v79, v79, s84, v10
        v_and_or_b32 v80, v80, s84, v11
        v_and_b32 v77, s89, v77
        v_and_b32 v78, s89, v78
        v_lshrrev_b32 v77, v5, v77
        v_cvt_f32_ubyte0 v77, v77
        v_fma_mix_f32 v77, v76, v77, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v79, v5, v79
        v_cvt_f32_ubyte0 v79, v79
        v_fma_mix_f32 v79, v76, v79, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v78, v5, v78
        v_cvt_f32_ubyte0 v78, v78
        v_fma_mix_f32 v78, -v76, v78, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_lshrrev_b32 v80, v5, v80
        v_cvt_f32_ubyte0 v80, v80
        v_fma_mix_f32 v80, -v76, v80, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x25
        v_perm_b32_e64_dpp v60, v60, v60, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v60, v60, v60, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_and_b32 v10, s84, v60
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v78 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v78 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v78 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v78 row_share:12 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v77, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v62 :: v_dual_fmac_f32 v17, v62, v9
        v_dual_fmac_f32 v18, v12, v62 :: v_dual_fmac_f32 v19, v62, v13
        v_lshrrev_b32 v10, 4, v60
        v_and_b32 v10, s84, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v78 row_share:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v78 row_share:5 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v78 row_share:9 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v78 row_share:13 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v77, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v63 :: v_dual_fmac_f32 v17, v63, v9
        v_dual_fmac_f32 v18, v12, v63 :: v_dual_fmac_f32 v19, v63, v13
        s_wait_loadcnt 0x22
        v_perm_b32_e64_dpp v61, v61, v61, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v61, v61, v61, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_and_b32 v10, s84, v61
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v78 row_share:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v78 row_share:10 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v78 row_share:14 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v77, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x21
        v_dual_fmac_f32 v16, v8, v66 :: v_dual_fmac_f32 v17, v66, v9
        v_dual_fmac_f32 v18, v12, v66 :: v_dual_fmac_f32 v19, v66, v13
        v_lshrrev_b32 v10, 4, v61
        v_and_b32 v10, s84, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v78 row_share:3 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v78 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v78 row_share:11 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v78 row_share:15 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v77, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v67 :: v_dual_fmac_f32 v17, v67, v9
        v_dual_fmac_f32 v18, v12, v67 :: v_dual_fmac_f32 v19, v67, v13
        s_wait_loadcnt 0x1f
        v_perm_b32_e64_dpp v64, v64, v64, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v64, v64, v64, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_and_b32 v10, s84, v64
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:12 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v79, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v79, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v79, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v79, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1e
        v_dual_fmac_f32 v16, v8, v70 :: v_dual_fmac_f32 v17, v70, v9
        v_dual_fmac_f32 v18, v12, v70 :: v_dual_fmac_f32 v19, v70, v13
        v_lshrrev_b32 v10, 4, v64
        v_and_b32 v10, s84, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:5 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:9 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:13 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v79, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v79, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v79, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v79, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1d
        v_dual_fmac_f32 v16, v8, v71 :: v_dual_fmac_f32 v17, v71, v9
        v_dual_fmac_f32 v18, v12, v71 :: v_dual_fmac_f32 v19, v71, v13
        s_wait_loadcnt 0x1c
        v_perm_b32_e64_dpp v65, v65, v65, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v65, v65, v65, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_and_b32 v10, s84, v65
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:6 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:10 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:14 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v79, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v79, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v79, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v79, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1b
        v_dual_fmac_f32 v16, v8, v74 :: v_dual_fmac_f32 v17, v74, v9
        v_dual_fmac_f32 v18, v12, v74 :: v_dual_fmac_f32 v19, v74, v13
        v_lshrrev_b32 v10, 4, v65
        v_and_b32 v10, s84, v10
        v_perm_b32 v14, s85, v10, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v10, s87
        v_pk_add_f16 v15, v15, s88
        v_mov_b32_dpp v8, v80 row_share:3 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v9, v80 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v12, v80 row_share:11 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v80 row_share:15 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v8, v79, v14, v8 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v79, v14, v9 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v79, v15, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v79, v15, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1a
        v_dual_fmac_f32 v16, v8, v75 :: v_dual_fmac_f32 v17, v75, v9
        v_dual_fmac_f32 v18, v12, v75 :: v_dual_fmac_f32 v19, v75, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend12x2
        global_load_dwordx4 v[76:79], v3, s[4:5] offset:720
        global_load_dword v60, v2, s[4:5] offset:736
        global_load_dword v62, v1, s[6:7] offset:5120
        global_load_dword v63, v1, s[6:7] offset:5248
        global_load_dword v61, v2, s[4:5] offset:768
        global_load_dword v66, v1, s[6:7] offset:5376
        global_load_dword v67, v1, s[6:7] offset:5504
        global_load_dword v64, v2, s[4:5] offset:800
        global_load_dword v70, v1, s[6:7] offset:5632
        global_load_dword v71, v1, s[6:7] offset:5760
        global_load_dword v65, v2, s[4:5] offset:832
        global_load_dword v74, v1, s[6:7] offset:5888
        global_load_dword v75, v1, s[6:7] offset:6016
        v_add_u32 v1, 3072, v1
        v_add_u32 v2, 432, v2
        v_add_u32 v3, 432, v3
        s_branch .Lslot12x0
.Lend12x0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot12x1
.Lend12x1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot12x2
.Lend12x2:
.Lshort12:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot12x0
.Ltype30:
        s_lshl_b32 s10, s10, 1
        s_mul_i32 s15, s10, 256
        s_mul_i32 s14, s15, s12
        s_lshl_b32 s14, s14, 2
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        s_mov_b32 s68, s4
        s_mov_b32 s69, s5
        s_add_u32 s70, s68, s15
        s_addc_u32 s71, s69, 0
        s_add_u32 s72, s70, s15
        s_addc_u32 s73, s71, 0
        s_add_u32 s74, s72, s15
        s_addc_u32 s75, s73, 0
        v_lshlrev_b32 v2, 1, v0
        global_load_ushort v28, v2, s[68:69]
        global_load_ushort v29, v2, s[70:71]
        global_load_ushort v30, v2, s[72:73]
        global_load_ushort v31, v2, s[74:75]
        global_load_dword v22, v1, s[6:7]
        global_load_ushort v32, v2, s[68:69] offset:64
        global_load_ushort v33, v2, s[70:71] offset:64
        global_load_ushort v34, v2, s[72:73] offset:64
        global_load_ushort v35, v2, s[74:75] offset:64
        global_load_dword v23, v1, s[6:7] offset:128
        global_load_ushort v36, v2, s[68:69] offset:128
        global_load_ushort v37, v2, s[70:71] offset:128
        global_load_ushort v38, v2, s[72:73] offset:128
        global_load_ushort v39, v2, s[74:75] offset:128
        global_load_dword v26, v1, s[6:7] offset:256
        global_load_ushort v40, v2, s[68:69] offset:192
        global_load_ushort v41, v2, s[70:71] offset:192
        global_load_ushort v42, v2, s[72:73] offset:192
        global_load_ushort v43, v2, s[74:75] offset:192
        global_load_dword v27, v1, s[6:7] offset:384
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lshort30
        global_load_ushort v52, v2, s[68:69] offset:256
        global_load_ushort v53, v2, s[70:71] offset:256
        global_load_ushort v54, v2, s[72:73] offset:256
        global_load_ushort v55, v2, s[74:75] offset:256
        global_load_dword v46, v1, s[6:7] offset:512
        global_load_ushort v56, v2, s[68:69] offset:320
        global_load_ushort v57, v2, s[70:71] offset:320
        global_load_ushort v58, v2, s[72:73] offset:320
        global_load_ushort v59, v2, s[74:75] offset:320
        global_load_dword v47, v1, s[6:7] offset:640
        global_load_ushort v60, v2, s[68:69] offset:384
        global_load_ushort v61, v2, s[70:71] offset:384
        global_load_ushort v62, v2, s[72:73] offset:384
        global_load_ushort v63, v2, s[74:75] offset:384
        global_load_dword v50, v1, s[6:7] offset:768
        global_load_ushort v64, v2, s[68:69] offset:448
        global_load_ushort v65, v2, s[70:71] offset:448
        global_load_ushort v66, v2, s[72:73] offset:448
        global_load_ushort v67, v2, s[74:75] offset:448
        global_load_dword v51, v1, s[6:7] offset:896
        s_cmp_eq_u32 s10, 2
        s_cbranch_scc1 .Lshort30
        global_load_ushort v76, v2, s[68:69] offset:512
        global_load_ushort v77, v2, s[70:71] offset:512
        global_load_ushort v78, v2, s[72:73] offset:512
        global_load_ushort v79, v2, s[74:75] offset:512
        global_load_dword v70, v1, s[6:7] offset:1024
        global_load_ushort v80, v2, s[68:69] offset:576
        global_load_ushort v81, v2, s[70:71] offset:576
        global_load_ushort v82, v2, s[72:73] offset:576
        global_load_ushort v83, v2, s[74:75] offset:576
        global_load_dword v71, v1, s[6:7] offset:1152
        global_load_ushort v84, v2, s[68:69] offset:640
        global_load_ushort v85, v2, s[70:71] offset:640
        global_load_ushort v86, v2, s[72:73] offset:640
        global_load_ushort v87, v2, s[74:75] offset:640
        global_load_dword v74, v1, s[6:7] offset:1280
        global_load_ushort v88, v2, s[68:69] offset:704
        global_load_ushort v89, v2, s[70:71] offset:704
        global_load_ushort v90, v2, s[72:73] offset:704
        global_load_ushort v91, v2, s[74:75] offset:704
        global_load_dword v75, v1, s[6:7] offset:1408
.Lslot30x0:
        s_wait_loadcnt 0x38
        s_wait_loadcnt 0x37
        v_lshlrev_b32 v28, 16, v28
        v_fmac_f32 v16, v28, v22
        v_lshlrev_b32 v29, 16, v29
        v_fmac_f32 v17, v29, v22
        v_lshlrev_b32 v30, 16, v30
        v_fmac_f32 v18, v30, v22
        v_lshlrev_b32 v31, 16, v31
        v_fmac_f32 v19, v31, v22
        s_wait_loadcnt 0x33
        s_wait_loadcnt 0x32
        v_lshlrev_b32 v32, 16, v32
        v_fmac_f32 v16, v32, v23
        v_lshlrev_b32 v33, 16, v33
        v_fmac_f32 v17, v33, v23
        v_lshlrev_b32 v34, 16, v34
        v_fmac_f32 v18, v34, v23
        v_lshlrev_b32 v35, 16, v35
        v_fmac_f32 v19, v35, v23
        s_wait_loadcnt 0x2e
        s_wait_loadcnt 0x2d
        v_lshlrev_b32 v36, 16, v36
        v_fmac_f32 v16, v36, v26
        v_lshlrev_b32 v37, 16, v37
        v_fmac_f32 v17, v37, v26
        v_lshlrev_b32 v38, 16, v38
        v_fmac_f32 v18, v38, v26
        v_lshlrev_b32 v39, 16, v39
        v_fmac_f32 v19, v39, v26
        s_wait_loadcnt 0x29
        s_wait_loadcnt 0x28
        v_lshlrev_b32 v40, 16, v40
        v_fmac_f32 v16, v40, v27
        v_lshlrev_b32 v41, 16, v41
        v_fmac_f32 v17, v41, v27
        v_lshlrev_b32 v42, 16, v42
        v_fmac_f32 v18, v42, v27
        v_lshlrev_b32 v43, 16, v43
        v_fmac_f32 v19, v43, v27
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend30x0
        global_load_ushort v28, v2, s[68:69] offset:768
        global_load_ushort v29, v2, s[70:71] offset:768
        global_load_ushort v30, v2, s[72:73] offset:768
        global_load_ushort v31, v2, s[74:75] offset:768
        global_load_dword v22, v1, s[6:7] offset:1536
        global_load_ushort v32, v2, s[68:69] offset:832
        global_load_ushort v33, v2, s[70:71] offset:832
        global_load_ushort v34, v2, s[72:73] offset:832
        global_load_ushort v35, v2, s[74:75] offset:832
        global_load_dword v23, v1, s[6:7] offset:1664
        global_load_ushort v36, v2, s[68:69] offset:896
        global_load_ushort v37, v2, s[70:71] offset:896
        global_load_ushort v38, v2, s[72:73] offset:896
        global_load_ushort v39, v2, s[74:75] offset:896
        global_load_dword v26, v1, s[6:7] offset:1792
        global_load_ushort v40, v2, s[68:69] offset:960
        global_load_ushort v41, v2, s[70:71] offset:960
        global_load_ushort v42, v2, s[72:73] offset:960
        global_load_ushort v43, v2, s[74:75] offset:960
        global_load_dword v27, v1, s[6:7] offset:1920
.Lslot30x1:
        s_wait_loadcnt 0x38
        s_wait_loadcnt 0x37
        v_lshlrev_b32 v52, 16, v52
        v_fmac_f32 v16, v52, v46
        v_lshlrev_b32 v53, 16, v53
        v_fmac_f32 v17, v53, v46
        v_lshlrev_b32 v54, 16, v54
        v_fmac_f32 v18, v54, v46
        v_lshlrev_b32 v55, 16, v55
        v_fmac_f32 v19, v55, v46
        s_wait_loadcnt 0x33
        s_wait_loadcnt 0x32
        v_lshlrev_b32 v56, 16, v56
        v_fmac_f32 v16, v56, v47
        v_lshlrev_b32 v57, 16, v57
        v_fmac_f32 v17, v57, v47
        v_lshlrev_b32 v58, 16, v58
        v_fmac_f32 v18, v58, v47
        v_lshlrev_b32 v59, 16, v59
        v_fmac_f32 v19, v59, v47
        s_wait_loadcnt 0x2e
        s_wait_loadcnt 0x2d
        v_lshlrev_b32 v60, 16, v60
        v_fmac_f32 v16, v60, v50
        v_lshlrev_b32 v61, 16, v61
        v_fmac_f32 v17, v61, v50
        v_lshlrev_b32 v62, 16, v62
        v_fmac_f32 v18, v62, v50
        v_lshlrev_b32 v63, 16, v63
        v_fmac_f32 v19, v63, v50
        s_wait_loadcnt 0x29
        s_wait_loadcnt 0x28
        v_lshlrev_b32 v64, 16, v64
        v_fmac_f32 v16, v64, v51
        v_lshlrev_b32 v65, 16, v65
        v_fmac_f32 v17, v65, v51
        v_lshlrev_b32 v66, 16, v66
        v_fmac_f32 v18, v66, v51
        v_lshlrev_b32 v67, 16, v67
        v_fmac_f32 v19, v67, v51
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend30x1
        global_load_ushort v52, v2, s[68:69] offset:1024
        global_load_ushort v53, v2, s[70:71] offset:1024
        global_load_ushort v54, v2, s[72:73] offset:1024
        global_load_ushort v55, v2, s[74:75] offset:1024
        global_load_dword v46, v1, s[6:7] offset:2048
        global_load_ushort v56, v2, s[68:69] offset:1088
        global_load_ushort v57, v2, s[70:71] offset:1088
        global_load_ushort v58, v2, s[72:73] offset:1088
        global_load_ushort v59, v2, s[74:75] offset:1088
        global_load_dword v47, v1, s[6:7] offset:2176
        global_load_ushort v60, v2, s[68:69] offset:1152
        global_load_ushort v61, v2, s[70:71] offset:1152
        global_load_ushort v62, v2, s[72:73] offset:1152
        global_load_ushort v63, v2, s[74:75] offset:1152
        global_load_dword v50, v1, s[6:7] offset:2304
        global_load_ushort v64, v2, s[68:69] offset:1216
        global_load_ushort v65, v2, s[70:71] offset:1216
        global_load_ushort v66, v2, s[72:73] offset:1216
        global_load_ushort v67, v2, s[74:75] offset:1216
        global_load_dword v51, v1, s[6:7] offset:2432
.Lslot30x2:
        s_wait_loadcnt 0x38
        s_wait_loadcnt 0x37
        v_lshlrev_b32 v76, 16, v76
        v_fmac_f32 v16, v76, v70
        v_lshlrev_b32 v77, 16, v77
        v_fmac_f32 v17, v77, v70
        v_lshlrev_b32 v78, 16, v78
        v_fmac_f32 v18, v78, v70
        v_lshlrev_b32 v79, 16, v79
        v_fmac_f32 v19, v79, v70
        s_wait_loadcnt 0x33
        s_wait_loadcnt 0x32
        v_lshlrev_b32 v80, 16, v80
        v_fmac_f32 v16, v80, v71
        v_lshlrev_b32 v81, 16, v81
        v_fmac_f32 v17, v81, v71
        v_lshlrev_b32 v82, 16, v82
        v_fmac_f32 v18, v82, v71
        v_lshlrev_b32 v83, 16, v83
        v_fmac_f32 v19, v83, v71
        s_wait_loadcnt 0x2e
        s_wait_loadcnt 0x2d
        v_lshlrev_b32 v84, 16, v84
        v_fmac_f32 v16, v84, v74
        v_lshlrev_b32 v85, 16, v85
        v_fmac_f32 v17, v85, v74
        v_lshlrev_b32 v86, 16, v86
        v_fmac_f32 v18, v86, v74
        v_lshlrev_b32 v87, 16, v87
        v_fmac_f32 v19, v87, v74
        s_wait_loadcnt 0x29
        s_wait_loadcnt 0x28
        v_lshlrev_b32 v88, 16, v88
        v_fmac_f32 v16, v88, v75
        v_lshlrev_b32 v89, 16, v89
        v_fmac_f32 v17, v89, v75
        v_lshlrev_b32 v90, 16, v90
        v_fmac_f32 v18, v90, v75
        v_lshlrev_b32 v91, 16, v91
        v_fmac_f32 v19, v91, v75
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend30x2
        global_load_ushort v76, v2, s[68:69] offset:1280
        global_load_ushort v77, v2, s[70:71] offset:1280
        global_load_ushort v78, v2, s[72:73] offset:1280
        global_load_ushort v79, v2, s[74:75] offset:1280
        global_load_dword v70, v1, s[6:7] offset:2560
        global_load_ushort v80, v2, s[68:69] offset:1344
        global_load_ushort v81, v2, s[70:71] offset:1344
        global_load_ushort v82, v2, s[72:73] offset:1344
        global_load_ushort v83, v2, s[74:75] offset:1344
        global_load_dword v71, v1, s[6:7] offset:2688
        global_load_ushort v84, v2, s[68:69] offset:1408
        global_load_ushort v85, v2, s[70:71] offset:1408
        global_load_ushort v86, v2, s[72:73] offset:1408
        global_load_ushort v87, v2, s[74:75] offset:1408
        global_load_dword v74, v1, s[6:7] offset:2816
        global_load_ushort v88, v2, s[68:69] offset:1472
        global_load_ushort v89, v2, s[70:71] offset:1472
        global_load_ushort v90, v2, s[72:73] offset:1472
        global_load_ushort v91, v2, s[74:75] offset:1472
        global_load_dword v75, v1, s[6:7] offset:2944
        v_add_u32 v1, 1536, v1
        v_add_u32 v2, 768, v2
        s_branch .Lslot30x0
.Lend30x0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot30x1
.Lend30x1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot30x2
.Lend30x2:
.Lshort30:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot30x0
.Ltype0:
        s_lshl_b32 s10, s10, 1
        s_mul_i32 s15, s10, 512
        s_mul_i32 s14, s15, s12
        s_lshl_b32 s14, s14, 2
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        s_mov_b32 s68, s4
        s_mov_b32 s69, s5
        s_add_u32 s70, s68, s15
        s_addc_u32 s71, s69, 0
        s_add_u32 s72, s70, s15
        s_addc_u32 s73, s71, 0
        s_add_u32 s74, s72, s15
        s_addc_u32 s75, s73, 0
        v_lshlrev_b32 v2, 2, v0
        global_load_dword v28, v2, s[68:69]
        global_load_dword v29, v2, s[70:71]
        global_load_dword v30, v2, s[72:73]
        global_load_dword v31, v2, s[74:75]
        global_load_dword v22, v1, s[6:7]
        global_load_dword v32, v2, s[68:69] offset:128
        global_load_dword v33, v2, s[70:71] offset:128
        global_load_dword v34, v2, s[72:73] offset:128
        global_load_dword v35, v2, s[74:75] offset:128
        global_load_dword v23, v1, s[6:7] offset:128
        global_load_dword v36, v2, s[68:69] offset:256
        global_load_dword v37, v2, s[70:71] offset:256
        global_load_dword v38, v2, s[72:73] offset:256
        global_load_dword v39, v2, s[74:75] offset:256
        global_load_dword v26, v1, s[6:7] offset:256
        global_load_dword v40, v2, s[68:69] offset:384
        global_load_dword v41, v2, s[70:71] offset:384
        global_load_dword v42, v2, s[72:73] offset:384
        global_load_dword v43, v2, s[74:75] offset:384
        global_load_dword v27, v1, s[6:7] offset:384
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lshort0
        global_load_dword v52, v2, s[68:69] offset:512
        global_load_dword v53, v2, s[70:71] offset:512
        global_load_dword v54, v2, s[72:73] offset:512
        global_load_dword v55, v2, s[74:75] offset:512
        global_load_dword v46, v1, s[6:7] offset:512
        global_load_dword v56, v2, s[68:69] offset:640
        global_load_dword v57, v2, s[70:71] offset:640
        global_load_dword v58, v2, s[72:73] offset:640
        global_load_dword v59, v2, s[74:75] offset:640
        global_load_dword v47, v1, s[6:7] offset:640
        global_load_dword v60, v2, s[68:69] offset:768
        global_load_dword v61, v2, s[70:71] offset:768
        global_load_dword v62, v2, s[72:73] offset:768
        global_load_dword v63, v2, s[74:75] offset:768
        global_load_dword v50, v1, s[6:7] offset:768
        global_load_dword v64, v2, s[68:69] offset:896
        global_load_dword v65, v2, s[70:71] offset:896
        global_load_dword v66, v2, s[72:73] offset:896
        global_load_dword v67, v2, s[74:75] offset:896
        global_load_dword v51, v1, s[6:7] offset:896
        s_cmp_eq_u32 s10, 2
        s_cbranch_scc1 .Lshort0
        global_load_dword v76, v2, s[68:69] offset:1024
        global_load_dword v77, v2, s[70:71] offset:1024
        global_load_dword v78, v2, s[72:73] offset:1024
        global_load_dword v79, v2, s[74:75] offset:1024
        global_load_dword v70, v1, s[6:7] offset:1024
        global_load_dword v80, v2, s[68:69] offset:1152
        global_load_dword v81, v2, s[70:71] offset:1152
        global_load_dword v82, v2, s[72:73] offset:1152
        global_load_dword v83, v2, s[74:75] offset:1152
        global_load_dword v71, v1, s[6:7] offset:1152
        global_load_dword v84, v2, s[68:69] offset:1280
        global_load_dword v85, v2, s[70:71] offset:1280
        global_load_dword v86, v2, s[72:73] offset:1280
        global_load_dword v87, v2, s[74:75] offset:1280
        global_load_dword v74, v1, s[6:7] offset:1280
        global_load_dword v88, v2, s[68:69] offset:1408
        global_load_dword v89, v2, s[70:71] offset:1408
        global_load_dword v90, v2, s[72:73] offset:1408
        global_load_dword v91, v2, s[74:75] offset:1408
        global_load_dword v75, v1, s[6:7] offset:1408
.Lslot0x0:
        s_wait_loadcnt 0x38
        s_wait_loadcnt 0x37
        v_fmac_f32 v16, v28, v22
        v_fmac_f32 v17, v29, v22
        v_fmac_f32 v18, v30, v22
        v_fmac_f32 v19, v31, v22
        s_wait_loadcnt 0x33
        s_wait_loadcnt 0x32
        v_fmac_f32 v16, v32, v23
        v_fmac_f32 v17, v33, v23
        v_fmac_f32 v18, v34, v23
        v_fmac_f32 v19, v35, v23
        s_wait_loadcnt 0x2e
        s_wait_loadcnt 0x2d
        v_fmac_f32 v16, v36, v26
        v_fmac_f32 v17, v37, v26
        v_fmac_f32 v18, v38, v26
        v_fmac_f32 v19, v39, v26
        s_wait_loadcnt 0x29
        s_wait_loadcnt 0x28
        v_fmac_f32 v16, v40, v27
        v_fmac_f32 v17, v41, v27
        v_fmac_f32 v18, v42, v27
        v_fmac_f32 v19, v43, v27
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend0x0
        global_load_dword v28, v2, s[68:69] offset:1536
        global_load_dword v29, v2, s[70:71] offset:1536
        global_load_dword v30, v2, s[72:73] offset:1536
        global_load_dword v31, v2, s[74:75] offset:1536
        global_load_dword v22, v1, s[6:7] offset:1536
        global_load_dword v32, v2, s[68:69] offset:1664
        global_load_dword v33, v2, s[70:71] offset:1664
        global_load_dword v34, v2, s[72:73] offset:1664
        global_load_dword v35, v2, s[74:75] offset:1664
        global_load_dword v23, v1, s[6:7] offset:1664
        global_load_dword v36, v2, s[68:69] offset:1792
        global_load_dword v37, v2, s[70:71] offset:1792
        global_load_dword v38, v2, s[72:73] offset:1792
        global_load_dword v39, v2, s[74:75] offset:1792
        global_load_dword v26, v1, s[6:7] offset:1792
        global_load_dword v40, v2, s[68:69] offset:1920
        global_load_dword v41, v2, s[70:71] offset:1920
        global_load_dword v42, v2, s[72:73] offset:1920
        global_load_dword v43, v2, s[74:75] offset:1920
        global_load_dword v27, v1, s[6:7] offset:1920
.Lslot0x1:
        s_wait_loadcnt 0x38
        s_wait_loadcnt 0x37
        v_fmac_f32 v16, v52, v46
        v_fmac_f32 v17, v53, v46
        v_fmac_f32 v18, v54, v46
        v_fmac_f32 v19, v55, v46
        s_wait_loadcnt 0x33
        s_wait_loadcnt 0x32
        v_fmac_f32 v16, v56, v47
        v_fmac_f32 v17, v57, v47
        v_fmac_f32 v18, v58, v47
        v_fmac_f32 v19, v59, v47
        s_wait_loadcnt 0x2e
        s_wait_loadcnt 0x2d
        v_fmac_f32 v16, v60, v50
        v_fmac_f32 v17, v61, v50
        v_fmac_f32 v18, v62, v50
        v_fmac_f32 v19, v63, v50
        s_wait_loadcnt 0x29
        s_wait_loadcnt 0x28
        v_fmac_f32 v16, v64, v51
        v_fmac_f32 v17, v65, v51
        v_fmac_f32 v18, v66, v51
        v_fmac_f32 v19, v67, v51
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend0x1
        global_load_dword v52, v2, s[68:69] offset:2048
        global_load_dword v53, v2, s[70:71] offset:2048
        global_load_dword v54, v2, s[72:73] offset:2048
        global_load_dword v55, v2, s[74:75] offset:2048
        global_load_dword v46, v1, s[6:7] offset:2048
        global_load_dword v56, v2, s[68:69] offset:2176
        global_load_dword v57, v2, s[70:71] offset:2176
        global_load_dword v58, v2, s[72:73] offset:2176
        global_load_dword v59, v2, s[74:75] offset:2176
        global_load_dword v47, v1, s[6:7] offset:2176
        global_load_dword v60, v2, s[68:69] offset:2304
        global_load_dword v61, v2, s[70:71] offset:2304
        global_load_dword v62, v2, s[72:73] offset:2304
        global_load_dword v63, v2, s[74:75] offset:2304
        global_load_dword v50, v1, s[6:7] offset:2304
        global_load_dword v64, v2, s[68:69] offset:2432
        global_load_dword v65, v2, s[70:71] offset:2432
        global_load_dword v66, v2, s[72:73] offset:2432
        global_load_dword v67, v2, s[74:75] offset:2432
        global_load_dword v51, v1, s[6:7] offset:2432
.Lslot0x2:
        s_wait_loadcnt 0x38
        s_wait_loadcnt 0x37
        v_fmac_f32 v16, v76, v70
        v_fmac_f32 v17, v77, v70
        v_fmac_f32 v18, v78, v70
        v_fmac_f32 v19, v79, v70
        s_wait_loadcnt 0x33
        s_wait_loadcnt 0x32
        v_fmac_f32 v16, v80, v71
        v_fmac_f32 v17, v81, v71
        v_fmac_f32 v18, v82, v71
        v_fmac_f32 v19, v83, v71
        s_wait_loadcnt 0x2e
        s_wait_loadcnt 0x2d
        v_fmac_f32 v16, v84, v74
        v_fmac_f32 v17, v85, v74
        v_fmac_f32 v18, v86, v74
        v_fmac_f32 v19, v87, v74
        s_wait_loadcnt 0x29
        s_wait_loadcnt 0x28
        v_fmac_f32 v16, v88, v75
        v_fmac_f32 v17, v89, v75
        v_fmac_f32 v18, v90, v75
        v_fmac_f32 v19, v91, v75
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend0x2
        global_load_dword v76, v2, s[68:69] offset:2560
        global_load_dword v77, v2, s[70:71] offset:2560
        global_load_dword v78, v2, s[72:73] offset:2560
        global_load_dword v79, v2, s[74:75] offset:2560
        global_load_dword v70, v1, s[6:7] offset:2560
        global_load_dword v80, v2, s[68:69] offset:2688
        global_load_dword v81, v2, s[70:71] offset:2688
        global_load_dword v82, v2, s[72:73] offset:2688
        global_load_dword v83, v2, s[74:75] offset:2688
        global_load_dword v71, v1, s[6:7] offset:2688
        global_load_dword v84, v2, s[68:69] offset:2816
        global_load_dword v85, v2, s[70:71] offset:2816
        global_load_dword v86, v2, s[72:73] offset:2816
        global_load_dword v87, v2, s[74:75] offset:2816
        global_load_dword v74, v1, s[6:7] offset:2816
        global_load_dword v88, v2, s[68:69] offset:2944
        global_load_dword v89, v2, s[70:71] offset:2944
        global_load_dword v90, v2, s[72:73] offset:2944
        global_load_dword v91, v2, s[74:75] offset:2944
        global_load_dword v75, v1, s[6:7] offset:2944
        v_add_u32 v1, 1536, v1
        v_add_u32 v2, 1536, v2
        s_branch .Lslot0x0
.Lend0x0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot0x1
.Lend0x1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot0x2
.Lend0x2:
.Lshort0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot0x0
.Lreduce:
        v_permlanex16_b32 v8, v16, s76, s77
        v_permlanex16_b32 v9, v17, s76, s77
        v_permlanex16_b32 v10, v18, s76, s77
        v_permlanex16_b32 v11, v19, s76, s77
        v_dual_add_f32 v16, v16, v8 :: v_dual_add_f32 v17, v17, v9
        v_dual_add_f32 v18, v18, v10 :: v_dual_add_f32 v19, v19, v11
        v_cndmask_b32 v16, v16, v18, s78
        v_add_f32_dpp v16, v16, v16 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v17, v17, v19, s78
        v_add_f32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v17, s81
        v_add_f32_dpp v16, v16, v16 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v16, v16, v16 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v16, v16, v16 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_cmp_eq_u32 s24, 0
        s_cbranch_scc1 .Lstore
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
        s_wait_alu 0xfffd
        v_cndmask_b32 v16, v11, v7, vcc_lo
        v_mul_f32 v16, 0x41800000, v16
        v_mul_f32 v16, v16, v16
.Lstore:
        v_lshrrev_b32 v1, 1, v0
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v1, v16, s[8:9]
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
