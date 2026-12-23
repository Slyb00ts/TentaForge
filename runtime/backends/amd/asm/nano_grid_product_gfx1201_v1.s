// =============================================================================
// File: nano_grid_product_gfx1201_v1.s
// Description: Nano matrix products of four matrix rows a wave over one token row and unmodified IQ3_S and IQ3_XXS blocks.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_grid_product_gfx1201_v1.s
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
        s_cmp_eq_u32 s11, 21
        s_cbranch_scc1 .Ltype21
        s_cmp_eq_u32 s11, 18
        s_cbranch_scc1 .Ltype18
        s_branch .Ldone
.Ltype21:
        s_mul_i32 s15, s10, 110
        s_mul_i32 s14, s15, s12
        s_lshl_b32 s14, s14, 2
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_and_b32 v10, 3, v0
        v_mul_u32_u24 v76, s15, v10
        v_lshrrev_b32 v11, 2, v0
        v_add_u32 v2, v76, v11
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s15, v3
        s_mov_b32 s84, 0x204081
        s_mov_b32 s85, 0x01010101
        s_mov_b32 s86, 0x4745423c
        s_mov_b32 s87, 0x4b4a4948
        s_mov_b32 s88, 0x05010400
        s_mov_b32 s89, 0x07030602
        s_mov_b32 s90, 0x07070707
        v_and_b32 v5, 28, v0
        v_mov_b32 v77, v11
        v_lshlrev_b32 v78, 2, v10
        s_mov_b32 s91, 0x80808080
        v_lshlrev_b32 v10, 4, v0
        global_load_dwordx4 v[20:23], v10, s[28:29] offset:4224
        global_load_dwordx4 v[24:27], v10, s[28:29] offset:4736
        global_load_dwordx4 v[28:31], v10, s[28:29] offset:5248
        global_load_dwordx4 v[32:35], v10, s[28:29] offset:5760
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshrrev_b32 v20, 1, v20
        v_and_b32 v20, s90, v20
        v_perm_b32 v36, s91, 0, v20
        v_perm_b32 v20, s87, s86, v20
        v_lshrrev_b32 v21, 1, v21
        v_and_b32 v21, s90, v21
        v_perm_b32 v37, s91, 0, v21
        v_perm_b32 v21, s87, s86, v21
        v_lshrrev_b32 v22, 1, v22
        v_and_b32 v22, s90, v22
        v_perm_b32 v38, s91, 0, v22
        v_perm_b32 v22, s87, s86, v22
        v_lshrrev_b32 v23, 1, v23
        v_and_b32 v23, s90, v23
        v_perm_b32 v39, s91, 0, v23
        v_perm_b32 v23, s87, s86, v23
        ds_store_b128 v10, v[20:23] offset:0
        ds_store_b128 v10, v[36:39] offset:2048
        v_lshrrev_b32 v24, 1, v24
        v_and_b32 v24, s90, v24
        v_perm_b32 v36, s91, 0, v24
        v_perm_b32 v24, s87, s86, v24
        v_lshrrev_b32 v25, 1, v25
        v_and_b32 v25, s90, v25
        v_perm_b32 v37, s91, 0, v25
        v_perm_b32 v25, s87, s86, v25
        v_lshrrev_b32 v26, 1, v26
        v_and_b32 v26, s90, v26
        v_perm_b32 v38, s91, 0, v26
        v_perm_b32 v26, s87, s86, v26
        v_lshrrev_b32 v27, 1, v27
        v_and_b32 v27, s90, v27
        v_perm_b32 v39, s91, 0, v27
        v_perm_b32 v27, s87, s86, v27
        ds_store_b128 v10, v[24:27] offset:512
        ds_store_b128 v10, v[36:39] offset:2560
        v_lshrrev_b32 v28, 1, v28
        v_and_b32 v28, s90, v28
        v_perm_b32 v36, s91, 0, v28
        v_perm_b32 v28, s87, s86, v28
        v_lshrrev_b32 v29, 1, v29
        v_and_b32 v29, s90, v29
        v_perm_b32 v37, s91, 0, v29
        v_perm_b32 v29, s87, s86, v29
        v_lshrrev_b32 v30, 1, v30
        v_and_b32 v30, s90, v30
        v_perm_b32 v38, s91, 0, v30
        v_perm_b32 v30, s87, s86, v30
        v_lshrrev_b32 v31, 1, v31
        v_and_b32 v31, s90, v31
        v_perm_b32 v39, s91, 0, v31
        v_perm_b32 v31, s87, s86, v31
        ds_store_b128 v10, v[28:31] offset:1024
        ds_store_b128 v10, v[36:39] offset:3072
        v_lshrrev_b32 v32, 1, v32
        v_and_b32 v32, s90, v32
        v_perm_b32 v36, s91, 0, v32
        v_perm_b32 v32, s87, s86, v32
        v_lshrrev_b32 v33, 1, v33
        v_and_b32 v33, s90, v33
        v_perm_b32 v37, s91, 0, v33
        v_perm_b32 v33, s87, s86, v33
        v_lshrrev_b32 v34, 1, v34
        v_and_b32 v34, s90, v34
        v_perm_b32 v38, s91, 0, v34
        v_perm_b32 v34, s87, s86, v34
        v_lshrrev_b32 v35, 1, v35
        v_and_b32 v35, s90, v35
        v_perm_b32 v39, s91, 0, v35
        v_perm_b32 v35, s87, s86, v35
        ds_store_b128 v10, v[32:35] offset:1536
        ds_store_b128 v10, v[36:39] offset:3584
        global_load_ushort v44, v3, s[4:5]
        global_load_dword v45, v3, s[4:5] offset:106
        global_load_dwordx2 v[46:47], v76, s[4:5] offset:66
        global_load_dwordx4 v[36:39], v76, s[4:5] offset:74
        global_load_ubyte v20, v2, s[4:5] offset:2
        global_load_dword v22, v1, s[6:7]
        global_load_ubyte v21, v2, s[4:5] offset:10
        global_load_dword v23, v1, s[6:7] offset:128
        global_load_ubyte v24, v2, s[4:5] offset:18
        global_load_dword v26, v1, s[6:7] offset:256
        global_load_ubyte v25, v2, s[4:5] offset:26
        global_load_dword v27, v1, s[6:7] offset:384
        global_load_dwordx4 v[40:43], v76, s[4:5] offset:90
        global_load_ubyte v28, v2, s[4:5] offset:34
        global_load_dword v30, v1, s[6:7] offset:512
        global_load_ubyte v29, v2, s[4:5] offset:42
        global_load_dword v31, v1, s[6:7] offset:640
        global_load_ubyte v32, v2, s[4:5] offset:50
        global_load_dword v34, v1, s[6:7] offset:768
        global_load_ubyte v33, v2, s[4:5] offset:58
        global_load_dword v35, v1, s[6:7] offset:896
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lshort21
        global_load_ushort v72, v3, s[4:5] offset:110
        global_load_dword v73, v3, s[4:5] offset:216
        global_load_dwordx2 v[74:75], v76, s[4:5] offset:176
        global_load_dwordx4 v[64:67], v76, s[4:5] offset:184
        global_load_ubyte v48, v2, s[4:5] offset:112
        global_load_dword v50, v1, s[6:7] offset:1024
        global_load_ubyte v49, v2, s[4:5] offset:120
        global_load_dword v51, v1, s[6:7] offset:1152
        global_load_ubyte v52, v2, s[4:5] offset:128
        global_load_dword v54, v1, s[6:7] offset:1280
        global_load_ubyte v53, v2, s[4:5] offset:136
        global_load_dword v55, v1, s[6:7] offset:1408
        global_load_dwordx4 v[68:71], v76, s[4:5] offset:200
        global_load_ubyte v56, v2, s[4:5] offset:144
        global_load_dword v58, v1, s[6:7] offset:1536
        global_load_ubyte v57, v2, s[4:5] offset:152
        global_load_dword v59, v1, s[6:7] offset:1664
        global_load_ubyte v60, v2, s[4:5] offset:160
        global_load_dword v62, v1, s[6:7] offset:1792
        global_load_ubyte v61, v2, s[4:5] offset:168
        global_load_dword v63, v1, s[6:7] offset:1920
.Lslot21x0:
        s_wait_loadcnt 0x27
        v_lshrrev_b32 v46, v77, v46
        v_lshrrev_b32 v47, v77, v47
        v_lshrrev_b32 v10, v78, v45
        v_bfe_u32 v45, v10, 16, 4
        v_and_b32 v10, 15, v10
        v_lshl_or_b32 v45, v45, 1, 1
        v_lshl_or_b32 v10, v10, 1, 1
        v_cvt_f32_u32 v45, v45
        v_cvt_f32_u32 v10, v10
        v_fma_mix_f32 v45, v44, v45, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v44, v44, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x25
        v_bfe_u32 v10, v46, 0, 1
        v_lshl_or_b32 v20, v10, 8, v20
        v_lshlrev_b32 v20, 2, v20
        ds_load_2addr_stride64_b32 v[80:81], v20 offset1:8
        s_wait_loadcnt 0x23
        v_bfe_u32 v10, v46, 8, 1
        v_lshl_or_b32 v21, v10, 8, v21
        v_lshlrev_b32 v21, 2, v21
        ds_load_2addr_stride64_b32 v[82:83], v21 offset1:8
        v_bfe_u32 v10, v36, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        s_wait_loadcnt 0x21
        v_bfe_u32 v10, v46, 16, 1
        v_lshl_or_b32 v24, v10, 8, v24
        v_lshlrev_b32 v24, 2, v24
        ds_load_2addr_stride64_b32 v[80:81], v24 offset1:8
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v22 :: v_dual_fmac_f32 v17, v22, v9
        v_dual_fmac_f32 v18, v12, v22 :: v_dual_fmac_f32 v19, v22, v13
        v_bfe_u32 v10, v37, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        s_wait_loadcnt 0x1f
        v_bfe_u32 v10, v46, 24, 1
        v_lshl_or_b32 v25, v10, 8, v25
        v_lshlrev_b32 v25, 2, v25
        ds_load_2addr_stride64_b32 v[82:83], v25 offset1:8
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v23 :: v_dual_fmac_f32 v17, v23, v9
        v_dual_fmac_f32 v18, v12, v23 :: v_dual_fmac_f32 v19, v23, v13
        v_bfe_u32 v10, v38, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        s_wait_loadcnt 0x1c
        v_bfe_u32 v10, v47, 0, 1
        v_lshl_or_b32 v28, v10, 8, v28
        v_lshlrev_b32 v28, 2, v28
        ds_load_2addr_stride64_b32 v[80:81], v28 offset1:8
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v26 :: v_dual_fmac_f32 v17, v26, v9
        v_dual_fmac_f32 v18, v12, v26 :: v_dual_fmac_f32 v19, v26, v13
        v_bfe_u32 v10, v39, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        s_wait_loadcnt 0x1a
        v_bfe_u32 v10, v47, 8, 1
        v_lshl_or_b32 v29, v10, 8, v29
        v_lshlrev_b32 v29, 2, v29
        ds_load_2addr_stride64_b32 v[82:83], v29 offset1:8
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v27 :: v_dual_fmac_f32 v17, v27, v9
        v_dual_fmac_f32 v18, v12, v27 :: v_dual_fmac_f32 v19, v27, v13
        v_bfe_u32 v10, v40, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        s_wait_loadcnt 0x18
        v_bfe_u32 v10, v47, 16, 1
        v_lshl_or_b32 v32, v10, 8, v32
        v_lshlrev_b32 v32, 2, v32
        ds_load_2addr_stride64_b32 v[80:81], v32 offset1:8
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v30 :: v_dual_fmac_f32 v17, v30, v9
        v_dual_fmac_f32 v18, v12, v30 :: v_dual_fmac_f32 v19, v30, v13
        v_bfe_u32 v10, v41, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        s_wait_loadcnt 0x16
        v_bfe_u32 v10, v47, 24, 1
        v_lshl_or_b32 v33, v10, 8, v33
        v_lshlrev_b32 v33, 2, v33
        ds_load_2addr_stride64_b32 v[82:83], v33 offset1:8
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v31 :: v_dual_fmac_f32 v17, v31, v9
        v_dual_fmac_f32 v18, v12, v31 :: v_dual_fmac_f32 v19, v31, v13
        v_bfe_u32 v10, v42, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v34 :: v_dual_fmac_f32 v17, v34, v9
        v_dual_fmac_f32 v18, v12, v34 :: v_dual_fmac_f32 v19, v34, v13
        v_bfe_u32 v10, v43, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x15
        v_dual_fmac_f32 v16, v8, v35 :: v_dual_fmac_f32 v17, v35, v9
        v_dual_fmac_f32 v18, v12, v35 :: v_dual_fmac_f32 v19, v35, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 2
        s_cbranch_scc1 .Lend21x0
        global_load_ushort v44, v3, s[4:5] offset:220
        global_load_dword v45, v3, s[4:5] offset:326
        global_load_dwordx2 v[46:47], v76, s[4:5] offset:286
        global_load_dwordx4 v[36:39], v76, s[4:5] offset:294
        global_load_ubyte v20, v2, s[4:5] offset:222
        global_load_dword v22, v1, s[6:7] offset:2048
        global_load_ubyte v21, v2, s[4:5] offset:230
        global_load_dword v23, v1, s[6:7] offset:2176
        global_load_ubyte v24, v2, s[4:5] offset:238
        global_load_dword v26, v1, s[6:7] offset:2304
        global_load_ubyte v25, v2, s[4:5] offset:246
        global_load_dword v27, v1, s[6:7] offset:2432
        global_load_dwordx4 v[40:43], v76, s[4:5] offset:310
        global_load_ubyte v28, v2, s[4:5] offset:254
        global_load_dword v30, v1, s[6:7] offset:2560
        global_load_ubyte v29, v2, s[4:5] offset:262
        global_load_dword v31, v1, s[6:7] offset:2688
        global_load_ubyte v32, v2, s[4:5] offset:270
        global_load_dword v34, v1, s[6:7] offset:2816
        global_load_ubyte v33, v2, s[4:5] offset:278
        global_load_dword v35, v1, s[6:7] offset:2944
.Lslot21x1:
        s_wait_loadcnt 0x27
        v_lshrrev_b32 v74, v77, v74
        v_lshrrev_b32 v75, v77, v75
        v_lshrrev_b32 v10, v78, v73
        v_bfe_u32 v73, v10, 16, 4
        v_and_b32 v10, 15, v10
        v_lshl_or_b32 v73, v73, 1, 1
        v_lshl_or_b32 v10, v10, 1, 1
        v_cvt_f32_u32 v73, v73
        v_cvt_f32_u32 v10, v10
        v_fma_mix_f32 v73, v72, v73, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v72, v72, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x25
        v_bfe_u32 v10, v74, 0, 1
        v_lshl_or_b32 v48, v10, 8, v48
        v_lshlrev_b32 v48, 2, v48
        ds_load_2addr_stride64_b32 v[80:81], v48 offset1:8
        s_wait_loadcnt 0x23
        v_bfe_u32 v10, v74, 8, 1
        v_lshl_or_b32 v49, v10, 8, v49
        v_lshlrev_b32 v49, 2, v49
        ds_load_2addr_stride64_b32 v[82:83], v49 offset1:8
        v_bfe_u32 v10, v64, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        s_wait_loadcnt 0x21
        v_bfe_u32 v10, v74, 16, 1
        v_lshl_or_b32 v52, v10, 8, v52
        v_lshlrev_b32 v52, 2, v52
        ds_load_2addr_stride64_b32 v[80:81], v52 offset1:8
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v50 :: v_dual_fmac_f32 v17, v50, v9
        v_dual_fmac_f32 v18, v12, v50 :: v_dual_fmac_f32 v19, v50, v13
        v_bfe_u32 v10, v65, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        s_wait_loadcnt 0x1f
        v_bfe_u32 v10, v74, 24, 1
        v_lshl_or_b32 v53, v10, 8, v53
        v_lshlrev_b32 v53, 2, v53
        ds_load_2addr_stride64_b32 v[82:83], v53 offset1:8
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v51 :: v_dual_fmac_f32 v17, v51, v9
        v_dual_fmac_f32 v18, v12, v51 :: v_dual_fmac_f32 v19, v51, v13
        v_bfe_u32 v10, v66, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        s_wait_loadcnt 0x1c
        v_bfe_u32 v10, v75, 0, 1
        v_lshl_or_b32 v56, v10, 8, v56
        v_lshlrev_b32 v56, 2, v56
        ds_load_2addr_stride64_b32 v[80:81], v56 offset1:8
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v54 :: v_dual_fmac_f32 v17, v54, v9
        v_dual_fmac_f32 v18, v12, v54 :: v_dual_fmac_f32 v19, v54, v13
        v_bfe_u32 v10, v67, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        s_wait_loadcnt 0x1a
        v_bfe_u32 v10, v75, 8, 1
        v_lshl_or_b32 v57, v10, 8, v57
        v_lshlrev_b32 v57, 2, v57
        ds_load_2addr_stride64_b32 v[82:83], v57 offset1:8
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v55 :: v_dual_fmac_f32 v17, v55, v9
        v_dual_fmac_f32 v18, v12, v55 :: v_dual_fmac_f32 v19, v55, v13
        v_bfe_u32 v10, v68, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        s_wait_loadcnt 0x18
        v_bfe_u32 v10, v75, 16, 1
        v_lshl_or_b32 v60, v10, 8, v60
        v_lshlrev_b32 v60, 2, v60
        ds_load_2addr_stride64_b32 v[80:81], v60 offset1:8
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v58 :: v_dual_fmac_f32 v17, v58, v9
        v_dual_fmac_f32 v18, v12, v58 :: v_dual_fmac_f32 v19, v58, v13
        v_bfe_u32 v10, v69, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        s_wait_loadcnt 0x16
        v_bfe_u32 v10, v75, 24, 1
        v_lshl_or_b32 v61, v10, 8, v61
        v_lshlrev_b32 v61, 2, v61
        ds_load_2addr_stride64_b32 v[82:83], v61 offset1:8
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v59 :: v_dual_fmac_f32 v17, v59, v9
        v_dual_fmac_f32 v18, v12, v59 :: v_dual_fmac_f32 v19, v59, v13
        v_bfe_u32 v10, v70, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v62 :: v_dual_fmac_f32 v17, v62, v9
        v_dual_fmac_f32 v18, v12, v62 :: v_dual_fmac_f32 v19, v62, v13
        v_bfe_u32 v10, v71, v5, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x15
        v_dual_fmac_f32 v16, v8, v63 :: v_dual_fmac_f32 v17, v63, v9
        v_dual_fmac_f32 v18, v12, v63 :: v_dual_fmac_f32 v19, v63, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 2
        s_cbranch_scc1 .Lend21x1
        global_load_ushort v72, v3, s[4:5] offset:330
        global_load_dword v73, v3, s[4:5] offset:436
        global_load_dwordx2 v[74:75], v76, s[4:5] offset:396
        global_load_dwordx4 v[64:67], v76, s[4:5] offset:404
        global_load_ubyte v48, v2, s[4:5] offset:332
        global_load_dword v50, v1, s[6:7] offset:3072
        global_load_ubyte v49, v2, s[4:5] offset:340
        global_load_dword v51, v1, s[6:7] offset:3200
        global_load_ubyte v52, v2, s[4:5] offset:348
        global_load_dword v54, v1, s[6:7] offset:3328
        global_load_ubyte v53, v2, s[4:5] offset:356
        global_load_dword v55, v1, s[6:7] offset:3456
        global_load_dwordx4 v[68:71], v76, s[4:5] offset:420
        global_load_ubyte v56, v2, s[4:5] offset:364
        global_load_dword v58, v1, s[6:7] offset:3584
        global_load_ubyte v57, v2, s[4:5] offset:372
        global_load_dword v59, v1, s[6:7] offset:3712
        global_load_ubyte v60, v2, s[4:5] offset:380
        global_load_dword v62, v1, s[6:7] offset:3840
        global_load_ubyte v61, v2, s[4:5] offset:388
        global_load_dword v63, v1, s[6:7] offset:3968
        v_add_u32 v1, 2048, v1
        v_add_u32 v2, 220, v2
        v_add_u32 v3, 220, v3
        v_add_u32 v76, 220, v76
        s_branch .Lslot21x0
.Lend21x0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot21x1
.Lend21x1:
.Lshort21:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot21x0
.Ltype18:
        s_mul_i32 s15, s10, 98
        s_mul_i32 s14, s15, s12
        s_lshl_b32 s14, s14, 2
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_and_b32 v10, 3, v0
        v_mul_u32_u24 v76, s15, v10
        v_lshrrev_b32 v11, 2, v0
        v_add_u32 v2, v76, v11
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s15, v3
        s_mov_b32 s84, 0x204081
        s_mov_b32 s85, 0x01010101
        s_mov_b32 s86, 0x4745423c
        s_mov_b32 s87, 0x4b4a4948
        s_mov_b32 s88, 0x05010400
        s_mov_b32 s89, 0x07030602
        s_mov_b32 s90, 0x07070707
        v_lshl_add_u32 v77, v10, 2, v3
        v_lshrrev_b32 v78, 3, v0
        v_mul_u32_u24 v78, 7, v78
        v_and_b32 v79, 4, v0
        s_mov_b32 s91, 0xc0808080
        v_lshlrev_b32 v10, 4, v0
        global_load_dwordx4 v[20:23], v10, s[28:29] offset:4224
        global_load_dwordx4 v[24:27], v10, s[28:29] offset:4736
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshrrev_b32 v20, 3, v20
        v_and_b32 v20, s90, v20
        v_perm_b32 v36, s91, 0, v20
        v_perm_b32 v20, s87, s86, v20
        v_lshrrev_b32 v21, 3, v21
        v_and_b32 v21, s90, v21
        v_perm_b32 v37, s91, 0, v21
        v_perm_b32 v21, s87, s86, v21
        v_lshrrev_b32 v22, 3, v22
        v_and_b32 v22, s90, v22
        v_perm_b32 v38, s91, 0, v22
        v_perm_b32 v22, s87, s86, v22
        v_lshrrev_b32 v23, 3, v23
        v_and_b32 v23, s90, v23
        v_perm_b32 v39, s91, 0, v23
        v_perm_b32 v23, s87, s86, v23
        ds_store_b128 v10, v[20:23] offset:0
        ds_store_b128 v10, v[36:39] offset:1024
        v_lshrrev_b32 v24, 3, v24
        v_and_b32 v24, s90, v24
        v_perm_b32 v36, s91, 0, v24
        v_perm_b32 v24, s87, s86, v24
        v_lshrrev_b32 v25, 3, v25
        v_and_b32 v25, s90, v25
        v_perm_b32 v37, s91, 0, v25
        v_perm_b32 v25, s87, s86, v25
        v_lshrrev_b32 v26, 3, v26
        v_and_b32 v26, s90, v26
        v_perm_b32 v38, s91, 0, v26
        v_perm_b32 v26, s87, s86, v26
        v_lshrrev_b32 v27, 3, v27
        v_and_b32 v27, s90, v27
        v_perm_b32 v39, s91, 0, v27
        v_perm_b32 v27, s87, s86, v27
        ds_store_b128 v10, v[24:27] offset:512
        ds_store_b128 v10, v[36:39] offset:1536
        global_load_ushort v44, v3, s[4:5]
        global_load_ubyte v45, v77, s[4:5] offset:69
        global_load_ubyte v46, v77, s[4:5] offset:85
        global_load_dwordx4 v[36:39], v76, s[4:5] offset:66
        global_load_ubyte v20, v2, s[4:5] offset:2
        global_load_dword v22, v1, s[6:7]
        global_load_ubyte v21, v2, s[4:5] offset:10
        global_load_dword v23, v1, s[6:7] offset:128
        global_load_ubyte v24, v2, s[4:5] offset:18
        global_load_dword v26, v1, s[6:7] offset:256
        global_load_ubyte v25, v2, s[4:5] offset:26
        global_load_dword v27, v1, s[6:7] offset:384
        global_load_dwordx4 v[40:43], v76, s[4:5] offset:82
        global_load_ubyte v28, v2, s[4:5] offset:34
        global_load_dword v30, v1, s[6:7] offset:512
        global_load_ubyte v29, v2, s[4:5] offset:42
        global_load_dword v31, v1, s[6:7] offset:640
        global_load_ubyte v32, v2, s[4:5] offset:50
        global_load_dword v34, v1, s[6:7] offset:768
        global_load_ubyte v33, v2, s[4:5] offset:58
        global_load_dword v35, v1, s[6:7] offset:896
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lshort18
        global_load_ushort v72, v3, s[4:5] offset:98
        global_load_ubyte v73, v77, s[4:5] offset:167
        global_load_ubyte v74, v77, s[4:5] offset:183
        global_load_dwordx4 v[64:67], v76, s[4:5] offset:164
        global_load_ubyte v48, v2, s[4:5] offset:100
        global_load_dword v50, v1, s[6:7] offset:1024
        global_load_ubyte v49, v2, s[4:5] offset:108
        global_load_dword v51, v1, s[6:7] offset:1152
        global_load_ubyte v52, v2, s[4:5] offset:116
        global_load_dword v54, v1, s[6:7] offset:1280
        global_load_ubyte v53, v2, s[4:5] offset:124
        global_load_dword v55, v1, s[6:7] offset:1408
        global_load_dwordx4 v[68:71], v76, s[4:5] offset:180
        global_load_ubyte v56, v2, s[4:5] offset:132
        global_load_dword v58, v1, s[6:7] offset:1536
        global_load_ubyte v57, v2, s[4:5] offset:140
        global_load_dword v59, v1, s[6:7] offset:1664
        global_load_ubyte v60, v2, s[4:5] offset:148
        global_load_dword v62, v1, s[6:7] offset:1792
        global_load_ubyte v61, v2, s[4:5] offset:156
        global_load_dword v63, v1, s[6:7] offset:1920
.Lslot18x0:
        s_wait_loadcnt 0x27
        v_lshrrev_b32 v10, 3, v45
        v_lshrrev_b32 v45, 3, v46
        v_or_b32 v10, 1, v10
        v_or_b32 v45, 1, v45
        v_cvt_f32_u32 v45, v45
        v_cvt_f32_u32 v10, v10
        v_fma_mix_f32 v45, v44, v45, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v44, v44, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x25
        v_lshlrev_b32 v20, 2, v20
        ds_load_2addr_stride64_b32 v[80:81], v20 offset1:4
        s_wait_loadcnt 0x23
        v_lshlrev_b32 v21, 2, v21
        ds_load_2addr_stride64_b32 v[82:83], v21 offset1:4
        v_bfe_u32 v10, v36, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        s_wait_loadcnt 0x21
        v_lshlrev_b32 v24, 2, v24
        ds_load_2addr_stride64_b32 v[80:81], v24 offset1:4
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v22 :: v_dual_fmac_f32 v17, v22, v9
        v_dual_fmac_f32 v18, v12, v22 :: v_dual_fmac_f32 v19, v22, v13
        v_bfe_u32 v10, v37, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        s_wait_loadcnt 0x1f
        v_lshlrev_b32 v25, 2, v25
        ds_load_2addr_stride64_b32 v[82:83], v25 offset1:4
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v23 :: v_dual_fmac_f32 v17, v23, v9
        v_dual_fmac_f32 v18, v12, v23 :: v_dual_fmac_f32 v19, v23, v13
        v_bfe_u32 v10, v38, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        s_wait_loadcnt 0x1c
        v_lshlrev_b32 v28, 2, v28
        ds_load_2addr_stride64_b32 v[80:81], v28 offset1:4
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v26 :: v_dual_fmac_f32 v17, v26, v9
        v_dual_fmac_f32 v18, v12, v26 :: v_dual_fmac_f32 v19, v26, v13
        v_bfe_u32 v10, v39, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        s_wait_loadcnt 0x1a
        v_lshlrev_b32 v29, 2, v29
        ds_load_2addr_stride64_b32 v[82:83], v29 offset1:4
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v27 :: v_dual_fmac_f32 v17, v27, v9
        v_dual_fmac_f32 v18, v12, v27 :: v_dual_fmac_f32 v19, v27, v13
        v_bfe_u32 v10, v40, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        s_wait_loadcnt 0x18
        v_lshlrev_b32 v32, 2, v32
        ds_load_2addr_stride64_b32 v[80:81], v32 offset1:4
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v30 :: v_dual_fmac_f32 v17, v30, v9
        v_dual_fmac_f32 v18, v12, v30 :: v_dual_fmac_f32 v19, v30, v13
        v_bfe_u32 v10, v41, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        s_wait_loadcnt 0x16
        v_lshlrev_b32 v33, 2, v33
        ds_load_2addr_stride64_b32 v[82:83], v33 offset1:4
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v31 :: v_dual_fmac_f32 v17, v31, v9
        v_dual_fmac_f32 v18, v12, v31 :: v_dual_fmac_f32 v19, v31, v13
        v_bfe_u32 v10, v42, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v34 :: v_dual_fmac_f32 v17, v34, v9
        v_dual_fmac_f32 v18, v12, v34 :: v_dual_fmac_f32 v19, v34, v13
        v_bfe_u32 v10, v43, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x15
        v_dual_fmac_f32 v16, v8, v35 :: v_dual_fmac_f32 v17, v35, v9
        v_dual_fmac_f32 v18, v12, v35 :: v_dual_fmac_f32 v19, v35, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 2
        s_cbranch_scc1 .Lend18x0
        global_load_ushort v44, v3, s[4:5] offset:196
        global_load_ubyte v45, v77, s[4:5] offset:265
        global_load_ubyte v46, v77, s[4:5] offset:281
        global_load_dwordx4 v[36:39], v76, s[4:5] offset:262
        global_load_ubyte v20, v2, s[4:5] offset:198
        global_load_dword v22, v1, s[6:7] offset:2048
        global_load_ubyte v21, v2, s[4:5] offset:206
        global_load_dword v23, v1, s[6:7] offset:2176
        global_load_ubyte v24, v2, s[4:5] offset:214
        global_load_dword v26, v1, s[6:7] offset:2304
        global_load_ubyte v25, v2, s[4:5] offset:222
        global_load_dword v27, v1, s[6:7] offset:2432
        global_load_dwordx4 v[40:43], v76, s[4:5] offset:278
        global_load_ubyte v28, v2, s[4:5] offset:230
        global_load_dword v30, v1, s[6:7] offset:2560
        global_load_ubyte v29, v2, s[4:5] offset:238
        global_load_dword v31, v1, s[6:7] offset:2688
        global_load_ubyte v32, v2, s[4:5] offset:246
        global_load_dword v34, v1, s[6:7] offset:2816
        global_load_ubyte v33, v2, s[4:5] offset:254
        global_load_dword v35, v1, s[6:7] offset:2944
.Lslot18x1:
        s_wait_loadcnt 0x27
        v_lshrrev_b32 v10, 3, v73
        v_lshrrev_b32 v73, 3, v74
        v_or_b32 v10, 1, v10
        v_or_b32 v73, 1, v73
        v_cvt_f32_u32 v73, v73
        v_cvt_f32_u32 v10, v10
        v_fma_mix_f32 v73, v72, v73, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v72, v72, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x25
        v_lshlrev_b32 v48, 2, v48
        ds_load_2addr_stride64_b32 v[80:81], v48 offset1:4
        s_wait_loadcnt 0x23
        v_lshlrev_b32 v49, 2, v49
        ds_load_2addr_stride64_b32 v[82:83], v49 offset1:4
        v_bfe_u32 v10, v64, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        s_wait_loadcnt 0x21
        v_lshlrev_b32 v52, 2, v52
        ds_load_2addr_stride64_b32 v[80:81], v52 offset1:4
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v50 :: v_dual_fmac_f32 v17, v50, v9
        v_dual_fmac_f32 v18, v12, v50 :: v_dual_fmac_f32 v19, v50, v13
        v_bfe_u32 v10, v65, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        s_wait_loadcnt 0x1f
        v_lshlrev_b32 v53, 2, v53
        ds_load_2addr_stride64_b32 v[82:83], v53 offset1:4
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v51 :: v_dual_fmac_f32 v17, v51, v9
        v_dual_fmac_f32 v18, v12, v51 :: v_dual_fmac_f32 v19, v51, v13
        v_bfe_u32 v10, v66, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        s_wait_loadcnt 0x1c
        v_lshlrev_b32 v56, 2, v56
        ds_load_2addr_stride64_b32 v[80:81], v56 offset1:4
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v54 :: v_dual_fmac_f32 v17, v54, v9
        v_dual_fmac_f32 v18, v12, v54 :: v_dual_fmac_f32 v19, v54, v13
        v_bfe_u32 v10, v67, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        s_wait_loadcnt 0x1a
        v_lshlrev_b32 v57, 2, v57
        ds_load_2addr_stride64_b32 v[82:83], v57 offset1:4
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v55 :: v_dual_fmac_f32 v17, v55, v9
        v_dual_fmac_f32 v18, v12, v55 :: v_dual_fmac_f32 v19, v55, v13
        v_bfe_u32 v10, v68, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        s_wait_loadcnt 0x18
        v_lshlrev_b32 v60, 2, v60
        ds_load_2addr_stride64_b32 v[80:81], v60 offset1:4
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v58 :: v_dual_fmac_f32 v17, v58, v9
        v_dual_fmac_f32 v18, v12, v58 :: v_dual_fmac_f32 v19, v58, v13
        v_bfe_u32 v10, v69, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        s_wait_loadcnt 0x16
        v_lshlrev_b32 v61, 2, v61
        ds_load_2addr_stride64_b32 v[82:83], v61 offset1:4
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v59 :: v_dual_fmac_f32 v17, v59, v9
        v_dual_fmac_f32 v18, v12, v59 :: v_dual_fmac_f32 v19, v59, v13
        v_bfe_u32 v10, v70, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshl_or_b32 v80, v10, 7, v80
        v_perm_b32_e64_dpp v80, v80, v80, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v80, v80, v80, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v81, v81, v81, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v80, v81, s88
        v_perm_b32 v15, v80, v81, s89
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v62 :: v_dual_fmac_f32 v17, v62, v9
        v_dual_fmac_f32 v18, v12, v62 :: v_dual_fmac_f32 v19, v62, v13
        v_bfe_u32 v10, v71, v78, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v79, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshl_or_b32 v82, v10, 7, v82
        v_perm_b32_e64_dpp v82, v82, v82, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v82, v82, v82, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v83, v83, v83, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v14, v82, v83, s88
        v_perm_b32 v15, v82, v83, s89
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x15
        v_dual_fmac_f32 v16, v8, v63 :: v_dual_fmac_f32 v17, v63, v9
        v_dual_fmac_f32 v18, v12, v63 :: v_dual_fmac_f32 v19, v63, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 2
        s_cbranch_scc1 .Lend18x1
        global_load_ushort v72, v3, s[4:5] offset:294
        global_load_ubyte v73, v77, s[4:5] offset:363
        global_load_ubyte v74, v77, s[4:5] offset:379
        global_load_dwordx4 v[64:67], v76, s[4:5] offset:360
        global_load_ubyte v48, v2, s[4:5] offset:296
        global_load_dword v50, v1, s[6:7] offset:3072
        global_load_ubyte v49, v2, s[4:5] offset:304
        global_load_dword v51, v1, s[6:7] offset:3200
        global_load_ubyte v52, v2, s[4:5] offset:312
        global_load_dword v54, v1, s[6:7] offset:3328
        global_load_ubyte v53, v2, s[4:5] offset:320
        global_load_dword v55, v1, s[6:7] offset:3456
        global_load_dwordx4 v[68:71], v76, s[4:5] offset:376
        global_load_ubyte v56, v2, s[4:5] offset:328
        global_load_dword v58, v1, s[6:7] offset:3584
        global_load_ubyte v57, v2, s[4:5] offset:336
        global_load_dword v59, v1, s[6:7] offset:3712
        global_load_ubyte v60, v2, s[4:5] offset:344
        global_load_dword v62, v1, s[6:7] offset:3840
        global_load_ubyte v61, v2, s[4:5] offset:352
        global_load_dword v63, v1, s[6:7] offset:3968
        v_add_u32 v1, 2048, v1
        v_add_u32 v2, 196, v2
        v_add_u32 v3, 196, v3
        v_add_u32 v76, 196, v76
        v_add_u32 v77, 196, v77
        s_branch .Lslot18x0
.Lend18x0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot18x1
.Lend18x1:
.Lshort18:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot18x0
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
