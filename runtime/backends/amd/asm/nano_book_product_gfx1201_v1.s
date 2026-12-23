// =============================================================================
// File: nano_book_product_gfx1201_v1.s
// Description: Nano matrix products of four matrix rows a wave over one token row and unmodified IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S and IQ4_XS blocks.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_book_product_gfx1201_v1.s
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
        s_cmp_eq_u32 s11, 16
        s_cbranch_scc1 .Ltype16
        s_cmp_eq_u32 s11, 17
        s_cbranch_scc1 .Ltype17
        s_cmp_eq_u32 s11, 22
        s_cbranch_scc1 .Ltype22
        s_cmp_eq_u32 s11, 19
        s_cbranch_scc1 .Ltype19
        s_cmp_eq_u32 s11, 23
        s_cbranch_scc1 .Ltype23
        s_branch .Ldone
.Ltype16:
        s_mul_i32 s15, s10, 66
        s_mul_i32 s14, s15, s12
        s_lshl_b32 s14, s14, 2
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_and_b32 v10, 3, v0
        v_mul_u32_u24 v2, s15, v10
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s15, v3
        v_lshrrev_b32 v11, 3, v0
        v_and_b32 v14, 4, v0
        v_lshlrev_b32 v5, 3, v11
        v_lshrrev_b32 v107, 1, v14
        s_mov_b32 s84, 0x810204
        s_mov_b32 s85, 0x04040404
        s_mov_b32 s86, 0x03030303
        s_mov_b32 s88, 0x05010400
        s_mov_b32 s89, 0x07030602
        v_lshl_add_u32 v104, v10, 3, v3
        v_mul_u32_u24 v105, 7, v11
        v_mov_b32 v106, v14
        s_mov_b32 s91, 0x00c5c2bc
        s_mov_b32 s92, 0x0045423c
        s_mov_b32 s93, 0x00604000
        s_mov_b32 s94, 0x00604000
        v_lshlrev_b32 v10, 4, v0
        global_load_dwordx4 v[20:23], v10, s[28:29]
        global_load_dwordx4 v[24:27], v10, s[28:29] offset:512
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        ds_store_b128 v10, v[20:23] offset:0
        ds_store_b128 v10, v[24:27] offset:512
        global_load_ushort v44, v3, s[4:5]
        global_load_ubyte v45, v104, s[4:5] offset:9
        global_load_ubyte v46, v104, s[4:5] offset:41
        global_load_dwordx2 v[20:21], v2, s[4:5] offset:2
        global_load_dword v22, v1, s[6:7]
        global_load_dwordx2 v[24:25], v2, s[4:5] offset:10
        global_load_dword v23, v1, s[6:7] offset:128
        global_load_dwordx2 v[28:29], v2, s[4:5] offset:18
        global_load_dword v26, v1, s[6:7] offset:256
        global_load_dwordx2 v[32:33], v2, s[4:5] offset:26
        global_load_dword v27, v1, s[6:7] offset:384
        global_load_dwordx2 v[36:37], v2, s[4:5] offset:34
        global_load_dword v30, v1, s[6:7] offset:512
        global_load_dwordx2 v[38:39], v2, s[4:5] offset:42
        global_load_dword v31, v1, s[6:7] offset:640
        global_load_dwordx2 v[40:41], v2, s[4:5] offset:50
        global_load_dword v34, v1, s[6:7] offset:768
        global_load_dwordx2 v[42:43], v2, s[4:5] offset:58
        global_load_dword v35, v1, s[6:7] offset:896
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lshort16
        global_load_ushort v72, v3, s[4:5] offset:66
        global_load_ubyte v73, v104, s[4:5] offset:75
        global_load_ubyte v74, v104, s[4:5] offset:107
        global_load_dwordx2 v[48:49], v2, s[4:5] offset:68
        global_load_dword v50, v1, s[6:7] offset:1024
        global_load_dwordx2 v[52:53], v2, s[4:5] offset:76
        global_load_dword v51, v1, s[6:7] offset:1152
        global_load_dwordx2 v[56:57], v2, s[4:5] offset:84
        global_load_dword v54, v1, s[6:7] offset:1280
        global_load_dwordx2 v[60:61], v2, s[4:5] offset:92
        global_load_dword v55, v1, s[6:7] offset:1408
        global_load_dwordx2 v[64:65], v2, s[4:5] offset:100
        global_load_dword v58, v1, s[6:7] offset:1536
        global_load_dwordx2 v[66:67], v2, s[4:5] offset:108
        global_load_dword v59, v1, s[6:7] offset:1664
        global_load_dwordx2 v[68:69], v2, s[4:5] offset:116
        global_load_dword v62, v1, s[6:7] offset:1792
        global_load_dwordx2 v[70:71], v2, s[4:5] offset:124
        global_load_dword v63, v1, s[6:7] offset:1920
        s_cmp_eq_u32 s10, 2
        s_cbranch_scc1 .Lshort16
        global_load_ushort v100, v3, s[4:5] offset:132
        global_load_ubyte v101, v104, s[4:5] offset:141
        global_load_ubyte v102, v104, s[4:5] offset:173
        global_load_dwordx2 v[76:77], v2, s[4:5] offset:134
        global_load_dword v78, v1, s[6:7] offset:2048
        global_load_dwordx2 v[80:81], v2, s[4:5] offset:142
        global_load_dword v79, v1, s[6:7] offset:2176
        global_load_dwordx2 v[84:85], v2, s[4:5] offset:150
        global_load_dword v82, v1, s[6:7] offset:2304
        global_load_dwordx2 v[88:89], v2, s[4:5] offset:158
        global_load_dword v83, v1, s[6:7] offset:2432
        global_load_dwordx2 v[92:93], v2, s[4:5] offset:166
        global_load_dword v86, v1, s[6:7] offset:2560
        global_load_dwordx2 v[94:95], v2, s[4:5] offset:174
        global_load_dword v87, v1, s[6:7] offset:2688
        global_load_dwordx2 v[96:97], v2, s[4:5] offset:182
        global_load_dword v90, v1, s[6:7] offset:2816
        global_load_dwordx2 v[98:99], v2, s[4:5] offset:190
        global_load_dword v91, v1, s[6:7] offset:2944
.Lslot16x0:
        s_wait_loadcnt 0x36
        v_lshrrev_b32 v10, 3, v45
        v_or_b32 v10, 1, v10
        v_lshrrev_b32 v45, 3, v46
        v_or_b32 v45, 1, v45
        v_cvt_f32_i32 v45, v45
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v45, v44, v45, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v44, v44, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x35
        v_bfe_u32 v20, v20, v5, 8
        v_lshlrev_b32 v20, 2, v20
        ds_load_b32 v111, v20
        s_wait_loadcnt 0x33
        v_bfe_u32 v24, v24, v5, 8
        v_lshlrev_b32 v24, 2, v24
        ds_load_b32 v113, v24
        v_bfe_u32 v10, v21, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v111, v107, v111
        v_and_or_b32 v111, v111, s86, v10
        v_perm_b32_e64_dpp v111, v111, v111, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v111, v111, v111, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v111
        v_perm_b32 v11, s93, s94, v111
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x31
        v_bfe_u32 v28, v28, v5, 8
        v_lshlrev_b32 v28, 2, v28
        ds_load_b32 v111, v28
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v22 :: v_dual_fmac_f32 v17, v22, v9
        v_dual_fmac_f32 v18, v12, v22 :: v_dual_fmac_f32 v19, v22, v13
        v_bfe_u32 v10, v25, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v113, v107, v113
        v_and_or_b32 v113, v113, s86, v10
        v_perm_b32_e64_dpp v113, v113, v113, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v113, v113, v113, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v113
        v_perm_b32 v11, s93, s94, v113
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2f
        v_bfe_u32 v32, v32, v5, 8
        v_lshlrev_b32 v32, 2, v32
        ds_load_b32 v113, v32
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v23 :: v_dual_fmac_f32 v17, v23, v9
        v_dual_fmac_f32 v18, v12, v23 :: v_dual_fmac_f32 v19, v23, v13
        v_bfe_u32 v10, v29, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v111, v107, v111
        v_and_or_b32 v111, v111, s86, v10
        v_perm_b32_e64_dpp v111, v111, v111, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v111, v111, v111, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v111
        v_perm_b32 v11, s93, s94, v111
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2d
        v_bfe_u32 v36, v36, v5, 8
        v_lshlrev_b32 v36, 2, v36
        ds_load_b32 v111, v36
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v26 :: v_dual_fmac_f32 v17, v26, v9
        v_dual_fmac_f32 v18, v12, v26 :: v_dual_fmac_f32 v19, v26, v13
        v_bfe_u32 v10, v33, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v113, v107, v113
        v_and_or_b32 v113, v113, s86, v10
        v_perm_b32_e64_dpp v113, v113, v113, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v113, v113, v113, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v113
        v_perm_b32 v11, s93, s94, v113
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2b
        v_bfe_u32 v38, v38, v5, 8
        v_lshlrev_b32 v38, 2, v38
        ds_load_b32 v113, v38
        v_fma_mix_f32_e64_dpp v8, v44, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v44, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v44, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v44, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v27 :: v_dual_fmac_f32 v17, v27, v9
        v_dual_fmac_f32 v18, v12, v27 :: v_dual_fmac_f32 v19, v27, v13
        v_bfe_u32 v10, v37, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v111, v107, v111
        v_and_or_b32 v111, v111, s86, v10
        v_perm_b32_e64_dpp v111, v111, v111, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v111, v111, v111, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v111
        v_perm_b32 v11, s93, s94, v111
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x29
        v_bfe_u32 v40, v40, v5, 8
        v_lshlrev_b32 v40, 2, v40
        ds_load_b32 v111, v40
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v30 :: v_dual_fmac_f32 v17, v30, v9
        v_dual_fmac_f32 v18, v12, v30 :: v_dual_fmac_f32 v19, v30, v13
        v_bfe_u32 v10, v39, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v113, v107, v113
        v_and_or_b32 v113, v113, s86, v10
        v_perm_b32_e64_dpp v113, v113, v113, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v113, v113, v113, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v113
        v_perm_b32 v11, s93, s94, v113
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x27
        v_bfe_u32 v42, v42, v5, 8
        v_lshlrev_b32 v42, 2, v42
        ds_load_b32 v113, v42
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v31 :: v_dual_fmac_f32 v17, v31, v9
        v_dual_fmac_f32 v18, v12, v31 :: v_dual_fmac_f32 v19, v31, v13
        v_bfe_u32 v10, v41, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v111, v107, v111
        v_and_or_b32 v111, v111, s86, v10
        v_perm_b32_e64_dpp v111, v111, v111, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v111, v111, v111, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v111
        v_perm_b32 v11, s93, s94, v111
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v34 :: v_dual_fmac_f32 v17, v34, v9
        v_dual_fmac_f32 v18, v12, v34 :: v_dual_fmac_f32 v19, v34, v13
        v_bfe_u32 v10, v43, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshrrev_b32 v113, v107, v113
        v_and_or_b32 v113, v113, s86, v10
        v_perm_b32_e64_dpp v113, v113, v113, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v113, v113, v113, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v113
        v_perm_b32 v11, s93, s94, v113
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v45, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v45, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v45, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v45, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x26
        v_dual_fmac_f32 v16, v8, v35 :: v_dual_fmac_f32 v17, v35, v9
        v_dual_fmac_f32 v18, v12, v35 :: v_dual_fmac_f32 v19, v35, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend16x0
        global_load_ushort v44, v3, s[4:5] offset:198
        global_load_ubyte v45, v104, s[4:5] offset:207
        global_load_ubyte v46, v104, s[4:5] offset:239
        global_load_dwordx2 v[20:21], v2, s[4:5] offset:200
        global_load_dword v22, v1, s[6:7] offset:3072
        global_load_dwordx2 v[24:25], v2, s[4:5] offset:208
        global_load_dword v23, v1, s[6:7] offset:3200
        global_load_dwordx2 v[28:29], v2, s[4:5] offset:216
        global_load_dword v26, v1, s[6:7] offset:3328
        global_load_dwordx2 v[32:33], v2, s[4:5] offset:224
        global_load_dword v27, v1, s[6:7] offset:3456
        global_load_dwordx2 v[36:37], v2, s[4:5] offset:232
        global_load_dword v30, v1, s[6:7] offset:3584
        global_load_dwordx2 v[38:39], v2, s[4:5] offset:240
        global_load_dword v31, v1, s[6:7] offset:3712
        global_load_dwordx2 v[40:41], v2, s[4:5] offset:248
        global_load_dword v34, v1, s[6:7] offset:3840
        global_load_dwordx2 v[42:43], v2, s[4:5] offset:256
        global_load_dword v35, v1, s[6:7] offset:3968
.Lslot16x1:
        s_wait_loadcnt 0x36
        v_lshrrev_b32 v10, 3, v73
        v_or_b32 v10, 1, v10
        v_lshrrev_b32 v73, 3, v74
        v_or_b32 v73, 1, v73
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v73, v72, v73, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v72, v72, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x35
        v_bfe_u32 v48, v48, v5, 8
        v_lshlrev_b32 v48, 2, v48
        ds_load_b32 v111, v48
        s_wait_loadcnt 0x33
        v_bfe_u32 v52, v52, v5, 8
        v_lshlrev_b32 v52, 2, v52
        ds_load_b32 v113, v52
        v_bfe_u32 v10, v49, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v111, v107, v111
        v_and_or_b32 v111, v111, s86, v10
        v_perm_b32_e64_dpp v111, v111, v111, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v111, v111, v111, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v111
        v_perm_b32 v11, s93, s94, v111
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x31
        v_bfe_u32 v56, v56, v5, 8
        v_lshlrev_b32 v56, 2, v56
        ds_load_b32 v111, v56
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v50 :: v_dual_fmac_f32 v17, v50, v9
        v_dual_fmac_f32 v18, v12, v50 :: v_dual_fmac_f32 v19, v50, v13
        v_bfe_u32 v10, v53, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v113, v107, v113
        v_and_or_b32 v113, v113, s86, v10
        v_perm_b32_e64_dpp v113, v113, v113, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v113, v113, v113, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v113
        v_perm_b32 v11, s93, s94, v113
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2f
        v_bfe_u32 v60, v60, v5, 8
        v_lshlrev_b32 v60, 2, v60
        ds_load_b32 v113, v60
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v51 :: v_dual_fmac_f32 v17, v51, v9
        v_dual_fmac_f32 v18, v12, v51 :: v_dual_fmac_f32 v19, v51, v13
        v_bfe_u32 v10, v57, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v111, v107, v111
        v_and_or_b32 v111, v111, s86, v10
        v_perm_b32_e64_dpp v111, v111, v111, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v111, v111, v111, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v111
        v_perm_b32 v11, s93, s94, v111
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2d
        v_bfe_u32 v64, v64, v5, 8
        v_lshlrev_b32 v64, 2, v64
        ds_load_b32 v111, v64
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v54 :: v_dual_fmac_f32 v17, v54, v9
        v_dual_fmac_f32 v18, v12, v54 :: v_dual_fmac_f32 v19, v54, v13
        v_bfe_u32 v10, v61, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v113, v107, v113
        v_and_or_b32 v113, v113, s86, v10
        v_perm_b32_e64_dpp v113, v113, v113, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v113, v113, v113, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v113
        v_perm_b32 v11, s93, s94, v113
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2b
        v_bfe_u32 v66, v66, v5, 8
        v_lshlrev_b32 v66, 2, v66
        ds_load_b32 v113, v66
        v_fma_mix_f32_e64_dpp v8, v72, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v72, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v72, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v72, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v55 :: v_dual_fmac_f32 v17, v55, v9
        v_dual_fmac_f32 v18, v12, v55 :: v_dual_fmac_f32 v19, v55, v13
        v_bfe_u32 v10, v65, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v111, v107, v111
        v_and_or_b32 v111, v111, s86, v10
        v_perm_b32_e64_dpp v111, v111, v111, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v111, v111, v111, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v111
        v_perm_b32 v11, s93, s94, v111
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x29
        v_bfe_u32 v68, v68, v5, 8
        v_lshlrev_b32 v68, 2, v68
        ds_load_b32 v111, v68
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v58 :: v_dual_fmac_f32 v17, v58, v9
        v_dual_fmac_f32 v18, v12, v58 :: v_dual_fmac_f32 v19, v58, v13
        v_bfe_u32 v10, v67, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v113, v107, v113
        v_and_or_b32 v113, v113, s86, v10
        v_perm_b32_e64_dpp v113, v113, v113, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v113, v113, v113, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v113
        v_perm_b32 v11, s93, s94, v113
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x27
        v_bfe_u32 v70, v70, v5, 8
        v_lshlrev_b32 v70, 2, v70
        ds_load_b32 v113, v70
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v59 :: v_dual_fmac_f32 v17, v59, v9
        v_dual_fmac_f32 v18, v12, v59 :: v_dual_fmac_f32 v19, v59, v13
        v_bfe_u32 v10, v69, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v111, v107, v111
        v_and_or_b32 v111, v111, s86, v10
        v_perm_b32_e64_dpp v111, v111, v111, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v111, v111, v111, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v111
        v_perm_b32 v11, s93, s94, v111
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v62 :: v_dual_fmac_f32 v17, v62, v9
        v_dual_fmac_f32 v18, v12, v62 :: v_dual_fmac_f32 v19, v62, v13
        v_bfe_u32 v10, v71, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshrrev_b32 v113, v107, v113
        v_and_or_b32 v113, v113, s86, v10
        v_perm_b32_e64_dpp v113, v113, v113, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v113, v113, v113, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v113
        v_perm_b32 v11, s93, s94, v113
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v73, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v73, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v73, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v73, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x26
        v_dual_fmac_f32 v16, v8, v63 :: v_dual_fmac_f32 v17, v63, v9
        v_dual_fmac_f32 v18, v12, v63 :: v_dual_fmac_f32 v19, v63, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend16x1
        global_load_ushort v72, v3, s[4:5] offset:264
        global_load_ubyte v73, v104, s[4:5] offset:273
        global_load_ubyte v74, v104, s[4:5] offset:305
        global_load_dwordx2 v[48:49], v2, s[4:5] offset:266
        global_load_dword v50, v1, s[6:7] offset:4096
        global_load_dwordx2 v[52:53], v2, s[4:5] offset:274
        global_load_dword v51, v1, s[6:7] offset:4224
        global_load_dwordx2 v[56:57], v2, s[4:5] offset:282
        global_load_dword v54, v1, s[6:7] offset:4352
        global_load_dwordx2 v[60:61], v2, s[4:5] offset:290
        global_load_dword v55, v1, s[6:7] offset:4480
        global_load_dwordx2 v[64:65], v2, s[4:5] offset:298
        global_load_dword v58, v1, s[6:7] offset:4608
        global_load_dwordx2 v[66:67], v2, s[4:5] offset:306
        global_load_dword v59, v1, s[6:7] offset:4736
        global_load_dwordx2 v[68:69], v2, s[4:5] offset:314
        global_load_dword v62, v1, s[6:7] offset:4864
        global_load_dwordx2 v[70:71], v2, s[4:5] offset:322
        global_load_dword v63, v1, s[6:7] offset:4992
.Lslot16x2:
        s_wait_loadcnt 0x36
        v_lshrrev_b32 v10, 3, v101
        v_or_b32 v10, 1, v10
        v_lshrrev_b32 v101, 3, v102
        v_or_b32 v101, 1, v101
        v_cvt_f32_i32 v101, v101
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v101, v100, v101, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v100, v100, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x35
        v_bfe_u32 v76, v76, v5, 8
        v_lshlrev_b32 v76, 2, v76
        ds_load_b32 v111, v76
        s_wait_loadcnt 0x33
        v_bfe_u32 v80, v80, v5, 8
        v_lshlrev_b32 v80, 2, v80
        ds_load_b32 v113, v80
        v_bfe_u32 v10, v77, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v111, v107, v111
        v_and_or_b32 v111, v111, s86, v10
        v_perm_b32_e64_dpp v111, v111, v111, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v111, v111, v111, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v111
        v_perm_b32 v11, s93, s94, v111
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x31
        v_bfe_u32 v84, v84, v5, 8
        v_lshlrev_b32 v84, 2, v84
        ds_load_b32 v111, v84
        v_fma_mix_f32_e64_dpp v8, v100, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v100, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v100, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v100, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v78 :: v_dual_fmac_f32 v17, v78, v9
        v_dual_fmac_f32 v18, v12, v78 :: v_dual_fmac_f32 v19, v78, v13
        v_bfe_u32 v10, v81, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v113, v107, v113
        v_and_or_b32 v113, v113, s86, v10
        v_perm_b32_e64_dpp v113, v113, v113, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v113, v113, v113, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v113
        v_perm_b32 v11, s93, s94, v113
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2f
        v_bfe_u32 v88, v88, v5, 8
        v_lshlrev_b32 v88, 2, v88
        ds_load_b32 v113, v88
        v_fma_mix_f32_e64_dpp v8, v100, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v100, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v100, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v100, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v79 :: v_dual_fmac_f32 v17, v79, v9
        v_dual_fmac_f32 v18, v12, v79 :: v_dual_fmac_f32 v19, v79, v13
        v_bfe_u32 v10, v85, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v111, v107, v111
        v_and_or_b32 v111, v111, s86, v10
        v_perm_b32_e64_dpp v111, v111, v111, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v111, v111, v111, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v111
        v_perm_b32 v11, s93, s94, v111
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2d
        v_bfe_u32 v92, v92, v5, 8
        v_lshlrev_b32 v92, 2, v92
        ds_load_b32 v111, v92
        v_fma_mix_f32_e64_dpp v8, v100, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v100, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v100, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v100, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v82 :: v_dual_fmac_f32 v17, v82, v9
        v_dual_fmac_f32 v18, v12, v82 :: v_dual_fmac_f32 v19, v82, v13
        v_bfe_u32 v10, v89, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v113, v107, v113
        v_and_or_b32 v113, v113, s86, v10
        v_perm_b32_e64_dpp v113, v113, v113, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v113, v113, v113, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v113
        v_perm_b32 v11, s93, s94, v113
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2b
        v_bfe_u32 v94, v94, v5, 8
        v_lshlrev_b32 v94, 2, v94
        ds_load_b32 v113, v94
        v_fma_mix_f32_e64_dpp v8, v100, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v100, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v100, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v100, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v83 :: v_dual_fmac_f32 v17, v83, v9
        v_dual_fmac_f32 v18, v12, v83 :: v_dual_fmac_f32 v19, v83, v13
        v_bfe_u32 v10, v93, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v111, v107, v111
        v_and_or_b32 v111, v111, s86, v10
        v_perm_b32_e64_dpp v111, v111, v111, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v111, v111, v111, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v111
        v_perm_b32 v11, s93, s94, v111
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x29
        v_bfe_u32 v96, v96, v5, 8
        v_lshlrev_b32 v96, 2, v96
        ds_load_b32 v111, v96
        v_fma_mix_f32_e64_dpp v8, v101, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v101, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v101, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v101, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v86 :: v_dual_fmac_f32 v17, v86, v9
        v_dual_fmac_f32 v18, v12, v86 :: v_dual_fmac_f32 v19, v86, v13
        v_bfe_u32 v10, v95, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v113, v107, v113
        v_and_or_b32 v113, v113, s86, v10
        v_perm_b32_e64_dpp v113, v113, v113, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v113, v113, v113, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v113
        v_perm_b32 v11, s93, s94, v113
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x27
        v_bfe_u32 v98, v98, v5, 8
        v_lshlrev_b32 v98, 2, v98
        ds_load_b32 v113, v98
        v_fma_mix_f32_e64_dpp v8, v101, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v101, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v101, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v101, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v87 :: v_dual_fmac_f32 v17, v87, v9
        v_dual_fmac_f32 v18, v12, v87 :: v_dual_fmac_f32 v19, v87, v13
        v_bfe_u32 v10, v97, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v111, v107, v111
        v_and_or_b32 v111, v111, s86, v10
        v_perm_b32_e64_dpp v111, v111, v111, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v111, v111, v111, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v111
        v_perm_b32 v11, s93, s94, v111
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v101, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v101, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v101, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v101, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v90 :: v_dual_fmac_f32 v17, v90, v9
        v_dual_fmac_f32 v18, v12, v90 :: v_dual_fmac_f32 v19, v90, v13
        v_bfe_u32 v10, v99, v105, 7
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v106, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshrrev_b32 v113, v107, v113
        v_and_or_b32 v113, v113, s86, v10
        v_perm_b32_e64_dpp v113, v113, v113, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v113, v113, v113, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v113
        v_perm_b32 v11, s93, s94, v113
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v101, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v101, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v101, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v101, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x26
        v_dual_fmac_f32 v16, v8, v91 :: v_dual_fmac_f32 v17, v91, v9
        v_dual_fmac_f32 v18, v12, v91 :: v_dual_fmac_f32 v19, v91, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend16x2
        global_load_ushort v100, v3, s[4:5] offset:330
        global_load_ubyte v101, v104, s[4:5] offset:339
        global_load_ubyte v102, v104, s[4:5] offset:371
        global_load_dwordx2 v[76:77], v2, s[4:5] offset:332
        global_load_dword v78, v1, s[6:7] offset:5120
        global_load_dwordx2 v[80:81], v2, s[4:5] offset:340
        global_load_dword v79, v1, s[6:7] offset:5248
        global_load_dwordx2 v[84:85], v2, s[4:5] offset:348
        global_load_dword v82, v1, s[6:7] offset:5376
        global_load_dwordx2 v[88:89], v2, s[4:5] offset:356
        global_load_dword v83, v1, s[6:7] offset:5504
        global_load_dwordx2 v[92:93], v2, s[4:5] offset:364
        global_load_dword v86, v1, s[6:7] offset:5632
        global_load_dwordx2 v[94:95], v2, s[4:5] offset:372
        global_load_dword v87, v1, s[6:7] offset:5760
        global_load_dwordx2 v[96:97], v2, s[4:5] offset:380
        global_load_dword v90, v1, s[6:7] offset:5888
        global_load_dwordx2 v[98:99], v2, s[4:5] offset:388
        global_load_dword v91, v1, s[6:7] offset:6016
        v_add_u32 v1, 3072, v1
        v_add_u32 v2, 198, v2
        v_add_u32 v3, 198, v3
        v_add_u32 v104, 198, v104
        s_branch .Lslot16x0
.Lend16x0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot16x1
.Lend16x1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot16x2
.Lend16x2:
.Lshort16:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot16x0
.Ltype17:
        s_mul_i32 s15, s10, 74
        s_mul_i32 s14, s15, s12
        s_lshl_b32 s14, s14, 2
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_and_b32 v10, 3, v0
        v_mul_u32_u24 v2, s15, v10
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s15, v3
        v_lshrrev_b32 v11, 3, v0
        v_and_b32 v14, 4, v0
        v_lshlrev_b32 v5, 3, v11
        v_lshrrev_b32 v83, 1, v14
        s_mov_b32 s84, 0x810204
        s_mov_b32 s85, 0x04040404
        s_mov_b32 s86, 0x03030303
        s_mov_b32 s88, 0x05010400
        s_mov_b32 s89, 0x07030602
        v_lshrrev_b32 v15, 4, v0
        v_lshl_add_u32 v15, v10, 1, v15
        v_lshlrev_b32 v86, 2, v15
        v_lshl_add_u32 v2, v11, 1, v2
        v_mov_b32 v82, v14
        s_mov_b32 s90, 0x7fc
        s_mov_b32 s91, 0x00c5c2bc
        s_mov_b32 s92, 0x0045423c
        s_mov_b32 s93, 0x00604000
        s_mov_b32 s94, 0x00604000
        v_lshlrev_b32 v10, 4, v0
        global_load_dwordx4 v[20:23], v10, s[28:29]
        global_load_dwordx4 v[24:27], v10, s[28:29] offset:512
        global_load_dwordx4 v[28:31], v10, s[28:29] offset:1024
        global_load_dwordx4 v[32:35], v10, s[28:29] offset:1536
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        ds_store_b128 v10, v[20:23] offset:0
        ds_store_b128 v10, v[24:27] offset:512
        ds_store_b128 v10, v[28:31] offset:1024
        ds_store_b128 v10, v[32:35] offset:1536
        global_load_ushort v36, v3, s[4:5]
        global_load_dwordx2 v[37:38], v3, s[4:5] offset:66
        global_load_ushort v20, v2, s[4:5] offset:2
        global_load_dword v22, v1, s[6:7]
        global_load_ushort v21, v2, s[4:5] offset:10
        global_load_dword v23, v1, s[6:7] offset:128
        global_load_ushort v24, v2, s[4:5] offset:18
        global_load_dword v26, v1, s[6:7] offset:256
        global_load_ushort v25, v2, s[4:5] offset:26
        global_load_dword v27, v1, s[6:7] offset:384
        global_load_ushort v28, v2, s[4:5] offset:34
        global_load_dword v30, v1, s[6:7] offset:512
        global_load_ushort v29, v2, s[4:5] offset:42
        global_load_dword v31, v1, s[6:7] offset:640
        global_load_ushort v32, v2, s[4:5] offset:50
        global_load_dword v34, v1, s[6:7] offset:768
        global_load_ushort v33, v2, s[4:5] offset:58
        global_load_dword v35, v1, s[6:7] offset:896
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lshort17
        global_load_ushort v56, v3, s[4:5] offset:74
        global_load_dwordx2 v[57:58], v3, s[4:5] offset:140
        global_load_ushort v40, v2, s[4:5] offset:76
        global_load_dword v42, v1, s[6:7] offset:1024
        global_load_ushort v41, v2, s[4:5] offset:84
        global_load_dword v43, v1, s[6:7] offset:1152
        global_load_ushort v44, v2, s[4:5] offset:92
        global_load_dword v46, v1, s[6:7] offset:1280
        global_load_ushort v45, v2, s[4:5] offset:100
        global_load_dword v47, v1, s[6:7] offset:1408
        global_load_ushort v48, v2, s[4:5] offset:108
        global_load_dword v50, v1, s[6:7] offset:1536
        global_load_ushort v49, v2, s[4:5] offset:116
        global_load_dword v51, v1, s[6:7] offset:1664
        global_load_ushort v52, v2, s[4:5] offset:124
        global_load_dword v54, v1, s[6:7] offset:1792
        global_load_ushort v53, v2, s[4:5] offset:132
        global_load_dword v55, v1, s[6:7] offset:1920
        s_cmp_eq_u32 s10, 2
        s_cbranch_scc1 .Lshort17
        global_load_ushort v76, v3, s[4:5] offset:148
        global_load_dwordx2 v[77:78], v3, s[4:5] offset:214
        global_load_ushort v60, v2, s[4:5] offset:150
        global_load_dword v62, v1, s[6:7] offset:2048
        global_load_ushort v61, v2, s[4:5] offset:158
        global_load_dword v63, v1, s[6:7] offset:2176
        global_load_ushort v64, v2, s[4:5] offset:166
        global_load_dword v66, v1, s[6:7] offset:2304
        global_load_ushort v65, v2, s[4:5] offset:174
        global_load_dword v67, v1, s[6:7] offset:2432
        global_load_ushort v68, v2, s[4:5] offset:182
        global_load_dword v70, v1, s[6:7] offset:2560
        global_load_ushort v69, v2, s[4:5] offset:190
        global_load_dword v71, v1, s[6:7] offset:2688
        global_load_ushort v72, v2, s[4:5] offset:198
        global_load_dword v74, v1, s[6:7] offset:2816
        global_load_ushort v73, v2, s[4:5] offset:206
        global_load_dword v75, v1, s[6:7] offset:2944
.Lslot17x0:
        s_wait_loadcnt 0x34
        v_bfe_u32 v10, v37, v86, 4
        v_lshl_or_b32 v10, v10, 1, 1
        v_bfe_u32 v37, v38, v86, 4
        v_lshl_or_b32 v37, v37, 1, 1
        v_cvt_f32_i32 v37, v37
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v37, v36, v37, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v36, v36, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x33
        v_lshlrev_b32 v88, 2, v20
        v_and_b32 v88, s90, v88
        ds_load_b32 v87, v88
        s_wait_loadcnt 0x31
        v_lshlrev_b32 v90, 2, v21
        v_and_b32 v90, s90, v90
        ds_load_b32 v89, v90
        v_lshrrev_b32 v10, 9, v20
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v87, v83, v87
        v_and_or_b32 v87, v87, s86, v10
        v_perm_b32_e64_dpp v87, v87, v87, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v87, v87, v87, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v87
        v_perm_b32 v11, s93, s94, v87
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2f
        v_lshlrev_b32 v88, 2, v24
        v_and_b32 v88, s90, v88
        ds_load_b32 v87, v88
        v_fma_mix_f32_e64_dpp v8, v36, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v36, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v36, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v36, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v22 :: v_dual_fmac_f32 v17, v22, v9
        v_dual_fmac_f32 v18, v12, v22 :: v_dual_fmac_f32 v19, v22, v13
        v_lshrrev_b32 v10, 9, v21
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v89, v83, v89
        v_and_or_b32 v89, v89, s86, v10
        v_perm_b32_e64_dpp v89, v89, v89, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v89, v89, v89, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v89
        v_perm_b32 v11, s93, s94, v89
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2d
        v_lshlrev_b32 v90, 2, v25
        v_and_b32 v90, s90, v90
        ds_load_b32 v89, v90
        v_fma_mix_f32_e64_dpp v8, v36, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v36, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v36, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v36, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v23 :: v_dual_fmac_f32 v17, v23, v9
        v_dual_fmac_f32 v18, v12, v23 :: v_dual_fmac_f32 v19, v23, v13
        v_lshrrev_b32 v10, 9, v24
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v87, v83, v87
        v_and_or_b32 v87, v87, s86, v10
        v_perm_b32_e64_dpp v87, v87, v87, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v87, v87, v87, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v87
        v_perm_b32 v11, s93, s94, v87
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2b
        v_lshlrev_b32 v88, 2, v28
        v_and_b32 v88, s90, v88
        ds_load_b32 v87, v88
        v_fma_mix_f32_e64_dpp v8, v36, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v36, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v36, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v36, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v26 :: v_dual_fmac_f32 v17, v26, v9
        v_dual_fmac_f32 v18, v12, v26 :: v_dual_fmac_f32 v19, v26, v13
        v_lshrrev_b32 v10, 9, v25
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v89, v83, v89
        v_and_or_b32 v89, v89, s86, v10
        v_perm_b32_e64_dpp v89, v89, v89, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v89, v89, v89, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v89
        v_perm_b32 v11, s93, s94, v89
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x29
        v_lshlrev_b32 v90, 2, v29
        v_and_b32 v90, s90, v90
        ds_load_b32 v89, v90
        v_fma_mix_f32_e64_dpp v8, v36, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v36, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v36, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v36, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v27 :: v_dual_fmac_f32 v17, v27, v9
        v_dual_fmac_f32 v18, v12, v27 :: v_dual_fmac_f32 v19, v27, v13
        v_lshrrev_b32 v10, 9, v28
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v87, v83, v87
        v_and_or_b32 v87, v87, s86, v10
        v_perm_b32_e64_dpp v87, v87, v87, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v87, v87, v87, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v87
        v_perm_b32 v11, s93, s94, v87
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x27
        v_lshlrev_b32 v88, 2, v32
        v_and_b32 v88, s90, v88
        ds_load_b32 v87, v88
        v_fma_mix_f32_e64_dpp v8, v37, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v30 :: v_dual_fmac_f32 v17, v30, v9
        v_dual_fmac_f32 v18, v12, v30 :: v_dual_fmac_f32 v19, v30, v13
        v_lshrrev_b32 v10, 9, v29
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v89, v83, v89
        v_and_or_b32 v89, v89, s86, v10
        v_perm_b32_e64_dpp v89, v89, v89, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v89, v89, v89, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v89
        v_perm_b32 v11, s93, s94, v89
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x25
        v_lshlrev_b32 v90, 2, v33
        v_and_b32 v90, s90, v90
        ds_load_b32 v89, v90
        v_fma_mix_f32_e64_dpp v8, v37, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v31 :: v_dual_fmac_f32 v17, v31, v9
        v_dual_fmac_f32 v18, v12, v31 :: v_dual_fmac_f32 v19, v31, v13
        v_lshrrev_b32 v10, 9, v32
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v87, v83, v87
        v_and_or_b32 v87, v87, s86, v10
        v_perm_b32_e64_dpp v87, v87, v87, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v87, v87, v87, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v87
        v_perm_b32 v11, s93, s94, v87
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v37, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v34 :: v_dual_fmac_f32 v17, v34, v9
        v_dual_fmac_f32 v18, v12, v34 :: v_dual_fmac_f32 v19, v34, v13
        v_lshrrev_b32 v10, 9, v33
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshrrev_b32 v89, v83, v89
        v_and_or_b32 v89, v89, s86, v10
        v_perm_b32_e64_dpp v89, v89, v89, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v89, v89, v89, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v89
        v_perm_b32 v11, s93, s94, v89
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v37, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v35 :: v_dual_fmac_f32 v17, v35, v9
        v_dual_fmac_f32 v18, v12, v35 :: v_dual_fmac_f32 v19, v35, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend17x0
        global_load_ushort v36, v3, s[4:5] offset:222
        global_load_dwordx2 v[37:38], v3, s[4:5] offset:288
        global_load_ushort v20, v2, s[4:5] offset:224
        global_load_dword v22, v1, s[6:7] offset:3072
        global_load_ushort v21, v2, s[4:5] offset:232
        global_load_dword v23, v1, s[6:7] offset:3200
        global_load_ushort v24, v2, s[4:5] offset:240
        global_load_dword v26, v1, s[6:7] offset:3328
        global_load_ushort v25, v2, s[4:5] offset:248
        global_load_dword v27, v1, s[6:7] offset:3456
        global_load_ushort v28, v2, s[4:5] offset:256
        global_load_dword v30, v1, s[6:7] offset:3584
        global_load_ushort v29, v2, s[4:5] offset:264
        global_load_dword v31, v1, s[6:7] offset:3712
        global_load_ushort v32, v2, s[4:5] offset:272
        global_load_dword v34, v1, s[6:7] offset:3840
        global_load_ushort v33, v2, s[4:5] offset:280
        global_load_dword v35, v1, s[6:7] offset:3968
.Lslot17x1:
        s_wait_loadcnt 0x34
        v_bfe_u32 v10, v57, v86, 4
        v_lshl_or_b32 v10, v10, 1, 1
        v_bfe_u32 v57, v58, v86, 4
        v_lshl_or_b32 v57, v57, 1, 1
        v_cvt_f32_i32 v57, v57
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v57, v56, v57, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v56, v56, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x33
        v_lshlrev_b32 v88, 2, v40
        v_and_b32 v88, s90, v88
        ds_load_b32 v87, v88
        s_wait_loadcnt 0x31
        v_lshlrev_b32 v90, 2, v41
        v_and_b32 v90, s90, v90
        ds_load_b32 v89, v90
        v_lshrrev_b32 v10, 9, v40
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v87, v83, v87
        v_and_or_b32 v87, v87, s86, v10
        v_perm_b32_e64_dpp v87, v87, v87, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v87, v87, v87, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v87
        v_perm_b32 v11, s93, s94, v87
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2f
        v_lshlrev_b32 v88, 2, v44
        v_and_b32 v88, s90, v88
        ds_load_b32 v87, v88
        v_fma_mix_f32_e64_dpp v8, v56, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v56, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v56, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v56, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v42 :: v_dual_fmac_f32 v17, v42, v9
        v_dual_fmac_f32 v18, v12, v42 :: v_dual_fmac_f32 v19, v42, v13
        v_lshrrev_b32 v10, 9, v41
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v89, v83, v89
        v_and_or_b32 v89, v89, s86, v10
        v_perm_b32_e64_dpp v89, v89, v89, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v89, v89, v89, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v89
        v_perm_b32 v11, s93, s94, v89
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2d
        v_lshlrev_b32 v90, 2, v45
        v_and_b32 v90, s90, v90
        ds_load_b32 v89, v90
        v_fma_mix_f32_e64_dpp v8, v56, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v56, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v56, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v56, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v43 :: v_dual_fmac_f32 v17, v43, v9
        v_dual_fmac_f32 v18, v12, v43 :: v_dual_fmac_f32 v19, v43, v13
        v_lshrrev_b32 v10, 9, v44
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v87, v83, v87
        v_and_or_b32 v87, v87, s86, v10
        v_perm_b32_e64_dpp v87, v87, v87, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v87, v87, v87, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v87
        v_perm_b32 v11, s93, s94, v87
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2b
        v_lshlrev_b32 v88, 2, v48
        v_and_b32 v88, s90, v88
        ds_load_b32 v87, v88
        v_fma_mix_f32_e64_dpp v8, v56, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v56, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v56, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v56, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v46 :: v_dual_fmac_f32 v17, v46, v9
        v_dual_fmac_f32 v18, v12, v46 :: v_dual_fmac_f32 v19, v46, v13
        v_lshrrev_b32 v10, 9, v45
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v89, v83, v89
        v_and_or_b32 v89, v89, s86, v10
        v_perm_b32_e64_dpp v89, v89, v89, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v89, v89, v89, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v89
        v_perm_b32 v11, s93, s94, v89
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x29
        v_lshlrev_b32 v90, 2, v49
        v_and_b32 v90, s90, v90
        ds_load_b32 v89, v90
        v_fma_mix_f32_e64_dpp v8, v56, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v56, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v56, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v56, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v47 :: v_dual_fmac_f32 v17, v47, v9
        v_dual_fmac_f32 v18, v12, v47 :: v_dual_fmac_f32 v19, v47, v13
        v_lshrrev_b32 v10, 9, v48
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v87, v83, v87
        v_and_or_b32 v87, v87, s86, v10
        v_perm_b32_e64_dpp v87, v87, v87, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v87, v87, v87, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v87
        v_perm_b32 v11, s93, s94, v87
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x27
        v_lshlrev_b32 v88, 2, v52
        v_and_b32 v88, s90, v88
        ds_load_b32 v87, v88
        v_fma_mix_f32_e64_dpp v8, v57, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v50 :: v_dual_fmac_f32 v17, v50, v9
        v_dual_fmac_f32 v18, v12, v50 :: v_dual_fmac_f32 v19, v50, v13
        v_lshrrev_b32 v10, 9, v49
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v89, v83, v89
        v_and_or_b32 v89, v89, s86, v10
        v_perm_b32_e64_dpp v89, v89, v89, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v89, v89, v89, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v89
        v_perm_b32 v11, s93, s94, v89
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x25
        v_lshlrev_b32 v90, 2, v53
        v_and_b32 v90, s90, v90
        ds_load_b32 v89, v90
        v_fma_mix_f32_e64_dpp v8, v57, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v51 :: v_dual_fmac_f32 v17, v51, v9
        v_dual_fmac_f32 v18, v12, v51 :: v_dual_fmac_f32 v19, v51, v13
        v_lshrrev_b32 v10, 9, v52
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v87, v83, v87
        v_and_or_b32 v87, v87, s86, v10
        v_perm_b32_e64_dpp v87, v87, v87, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v87, v87, v87, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v87
        v_perm_b32 v11, s93, s94, v87
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v57, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v54 :: v_dual_fmac_f32 v17, v54, v9
        v_dual_fmac_f32 v18, v12, v54 :: v_dual_fmac_f32 v19, v54, v13
        v_lshrrev_b32 v10, 9, v53
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshrrev_b32 v89, v83, v89
        v_and_or_b32 v89, v89, s86, v10
        v_perm_b32_e64_dpp v89, v89, v89, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v89, v89, v89, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v89
        v_perm_b32 v11, s93, s94, v89
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v57, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v55 :: v_dual_fmac_f32 v17, v55, v9
        v_dual_fmac_f32 v18, v12, v55 :: v_dual_fmac_f32 v19, v55, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend17x1
        global_load_ushort v56, v3, s[4:5] offset:296
        global_load_dwordx2 v[57:58], v3, s[4:5] offset:362
        global_load_ushort v40, v2, s[4:5] offset:298
        global_load_dword v42, v1, s[6:7] offset:4096
        global_load_ushort v41, v2, s[4:5] offset:306
        global_load_dword v43, v1, s[6:7] offset:4224
        global_load_ushort v44, v2, s[4:5] offset:314
        global_load_dword v46, v1, s[6:7] offset:4352
        global_load_ushort v45, v2, s[4:5] offset:322
        global_load_dword v47, v1, s[6:7] offset:4480
        global_load_ushort v48, v2, s[4:5] offset:330
        global_load_dword v50, v1, s[6:7] offset:4608
        global_load_ushort v49, v2, s[4:5] offset:338
        global_load_dword v51, v1, s[6:7] offset:4736
        global_load_ushort v52, v2, s[4:5] offset:346
        global_load_dword v54, v1, s[6:7] offset:4864
        global_load_ushort v53, v2, s[4:5] offset:354
        global_load_dword v55, v1, s[6:7] offset:4992
.Lslot17x2:
        s_wait_loadcnt 0x34
        v_bfe_u32 v10, v77, v86, 4
        v_lshl_or_b32 v10, v10, 1, 1
        v_bfe_u32 v77, v78, v86, 4
        v_lshl_or_b32 v77, v77, 1, 1
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v77, v76, v77, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v76, v76, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x33
        v_lshlrev_b32 v88, 2, v60
        v_and_b32 v88, s90, v88
        ds_load_b32 v87, v88
        s_wait_loadcnt 0x31
        v_lshlrev_b32 v90, 2, v61
        v_and_b32 v90, s90, v90
        ds_load_b32 v89, v90
        v_lshrrev_b32 v10, 9, v60
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v87, v83, v87
        v_and_or_b32 v87, v87, s86, v10
        v_perm_b32_e64_dpp v87, v87, v87, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v87, v87, v87, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v87
        v_perm_b32 v11, s93, s94, v87
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2f
        v_lshlrev_b32 v88, 2, v64
        v_and_b32 v88, s90, v88
        ds_load_b32 v87, v88
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v62 :: v_dual_fmac_f32 v17, v62, v9
        v_dual_fmac_f32 v18, v12, v62 :: v_dual_fmac_f32 v19, v62, v13
        v_lshrrev_b32 v10, 9, v61
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v89, v83, v89
        v_and_or_b32 v89, v89, s86, v10
        v_perm_b32_e64_dpp v89, v89, v89, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v89, v89, v89, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v89
        v_perm_b32 v11, s93, s94, v89
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2d
        v_lshlrev_b32 v90, 2, v65
        v_and_b32 v90, s90, v90
        ds_load_b32 v89, v90
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v63 :: v_dual_fmac_f32 v17, v63, v9
        v_dual_fmac_f32 v18, v12, v63 :: v_dual_fmac_f32 v19, v63, v13
        v_lshrrev_b32 v10, 9, v64
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v87, v83, v87
        v_and_or_b32 v87, v87, s86, v10
        v_perm_b32_e64_dpp v87, v87, v87, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v87, v87, v87, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v87
        v_perm_b32 v11, s93, s94, v87
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2b
        v_lshlrev_b32 v88, 2, v68
        v_and_b32 v88, s90, v88
        ds_load_b32 v87, v88
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v66 :: v_dual_fmac_f32 v17, v66, v9
        v_dual_fmac_f32 v18, v12, v66 :: v_dual_fmac_f32 v19, v66, v13
        v_lshrrev_b32 v10, 9, v65
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v89, v83, v89
        v_and_or_b32 v89, v89, s86, v10
        v_perm_b32_e64_dpp v89, v89, v89, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v89, v89, v89, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v89
        v_perm_b32 v11, s93, s94, v89
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x29
        v_lshlrev_b32 v90, 2, v69
        v_and_b32 v90, s90, v90
        ds_load_b32 v89, v90
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v67 :: v_dual_fmac_f32 v17, v67, v9
        v_dual_fmac_f32 v18, v12, v67 :: v_dual_fmac_f32 v19, v67, v13
        v_lshrrev_b32 v10, 9, v68
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v87, v83, v87
        v_and_or_b32 v87, v87, s86, v10
        v_perm_b32_e64_dpp v87, v87, v87, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v87, v87, v87, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v87
        v_perm_b32 v11, s93, s94, v87
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x27
        v_lshlrev_b32 v88, 2, v72
        v_and_b32 v88, s90, v88
        ds_load_b32 v87, v88
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v70 :: v_dual_fmac_f32 v17, v70, v9
        v_dual_fmac_f32 v18, v12, v70 :: v_dual_fmac_f32 v19, v70, v13
        v_lshrrev_b32 v10, 9, v69
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v89, v83, v89
        v_and_or_b32 v89, v89, s86, v10
        v_perm_b32_e64_dpp v89, v89, v89, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v89, v89, v89, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v89
        v_perm_b32 v11, s93, s94, v89
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x25
        v_lshlrev_b32 v90, 2, v73
        v_and_b32 v90, s90, v90
        ds_load_b32 v89, v90
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v71 :: v_dual_fmac_f32 v17, v71, v9
        v_dual_fmac_f32 v18, v12, v71 :: v_dual_fmac_f32 v19, v71, v13
        v_lshrrev_b32 v10, 9, v72
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v87, v83, v87
        v_and_or_b32 v87, v87, s86, v10
        v_perm_b32_e64_dpp v87, v87, v87, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v87, v87, v87, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v87
        v_perm_b32 v11, s93, s94, v87
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v74 :: v_dual_fmac_f32 v17, v74, v9
        v_dual_fmac_f32 v18, v12, v74 :: v_dual_fmac_f32 v19, v74, v13
        v_lshrrev_b32 v10, 9, v73
        v_bcnt_u32_b32 v11, v10, 0
        v_lshl_or_b32 v10, v11, 7, v10
        v_bfe_u32 v10, v10, v82, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshrrev_b32 v89, v83, v89
        v_and_or_b32 v89, v89, s86, v10
        v_perm_b32_e64_dpp v89, v89, v89, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v89, v89, v89, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v89
        v_perm_b32 v11, s93, s94, v89
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v75 :: v_dual_fmac_f32 v17, v75, v9
        v_dual_fmac_f32 v18, v12, v75 :: v_dual_fmac_f32 v19, v75, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend17x2
        global_load_ushort v76, v3, s[4:5] offset:370
        global_load_dwordx2 v[77:78], v3, s[4:5] offset:436
        global_load_ushort v60, v2, s[4:5] offset:372
        global_load_dword v62, v1, s[6:7] offset:5120
        global_load_ushort v61, v2, s[4:5] offset:380
        global_load_dword v63, v1, s[6:7] offset:5248
        global_load_ushort v64, v2, s[4:5] offset:388
        global_load_dword v66, v1, s[6:7] offset:5376
        global_load_ushort v65, v2, s[4:5] offset:396
        global_load_dword v67, v1, s[6:7] offset:5504
        global_load_ushort v68, v2, s[4:5] offset:404
        global_load_dword v70, v1, s[6:7] offset:5632
        global_load_ushort v69, v2, s[4:5] offset:412
        global_load_dword v71, v1, s[6:7] offset:5760
        global_load_ushort v72, v2, s[4:5] offset:420
        global_load_dword v74, v1, s[6:7] offset:5888
        global_load_ushort v73, v2, s[4:5] offset:428
        global_load_dword v75, v1, s[6:7] offset:6016
        v_add_u32 v1, 3072, v1
        v_add_u32 v2, 222, v2
        v_add_u32 v3, 222, v3
        s_branch .Lslot17x0
.Lend17x0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot17x1
.Lend17x1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot17x2
.Lend17x2:
.Lshort17:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot17x0
.Ltype22:
        s_mul_i32 s15, s10, 82
        s_mul_i32 s14, s15, s12
        s_lshl_b32 s14, s14, 2
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_and_b32 v10, 3, v0
        v_mul_u32_u24 v2, s15, v10
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s15, v3
        v_lshrrev_b32 v11, 3, v0
        v_and_b32 v14, 4, v0
        v_lshlrev_b32 v5, 3, v11
        v_lshrrev_b32 v119, 1, v14
        s_mov_b32 s84, 0x810204
        s_mov_b32 s85, 0x04040404
        s_mov_b32 s86, 0x03030303
        s_mov_b32 s88, 0x05010400
        s_mov_b32 s89, 0x07030602
        v_lshrrev_b32 v15, 4, v0
        v_lshl_add_u32 v15, v10, 1, v15
        v_lshlrev_b32 v122, 2, v15
        v_or_b32 v117, v5, v14
        v_lshlrev_b32 v120, 1, v11
        s_mov_b32 s91, 0x00c5c2bc
        s_mov_b32 s92, 0x0045423c
        s_mov_b32 s93, 0x00604000
        s_mov_b32 s94, 0x00604000
        v_lshlrev_b32 v10, 4, v0
        global_load_dwordx4 v[20:23], v10, s[28:29]
        global_load_dwordx4 v[24:27], v10, s[28:29] offset:512
        global_load_dwordx4 v[28:31], v10, s[28:29] offset:1024
        global_load_dwordx4 v[32:35], v10, s[28:29] offset:1536
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        ds_store_b128 v10, v[20:23] offset:0
        ds_store_b128 v10, v[24:27] offset:512
        ds_store_b128 v10, v[28:31] offset:1024
        ds_store_b128 v10, v[32:35] offset:1536
        global_load_ushort v46, v3, s[4:5]
        global_load_dwordx2 v[47:48], v3, s[4:5] offset:74
        global_load_dwordx2 v[44:45], v2, s[4:5] offset:66
        global_load_dwordx4 v[36:39], v2, s[4:5] offset:34
        global_load_dwordx4 v[40:43], v2, s[4:5] offset:50
        global_load_dwordx2 v[20:21], v2, s[4:5] offset:2
        global_load_dword v22, v1, s[6:7]
        global_load_dword v23, v1, s[6:7] offset:128
        global_load_dwordx2 v[24:25], v2, s[4:5] offset:10
        global_load_dword v26, v1, s[6:7] offset:256
        global_load_dword v27, v1, s[6:7] offset:384
        global_load_dwordx2 v[28:29], v2, s[4:5] offset:18
        global_load_dword v30, v1, s[6:7] offset:512
        global_load_dword v31, v1, s[6:7] offset:640
        global_load_dwordx2 v[32:33], v2, s[4:5] offset:26
        global_load_dword v34, v1, s[6:7] offset:768
        global_load_dword v35, v1, s[6:7] offset:896
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lshort22
        global_load_ushort v78, v3, s[4:5] offset:82
        global_load_dwordx2 v[79:80], v3, s[4:5] offset:156
        global_load_dwordx2 v[76:77], v2, s[4:5] offset:148
        global_load_dwordx4 v[68:71], v2, s[4:5] offset:116
        global_load_dwordx4 v[72:75], v2, s[4:5] offset:132
        global_load_dwordx2 v[52:53], v2, s[4:5] offset:84
        global_load_dword v54, v1, s[6:7] offset:1024
        global_load_dword v55, v1, s[6:7] offset:1152
        global_load_dwordx2 v[56:57], v2, s[4:5] offset:92
        global_load_dword v58, v1, s[6:7] offset:1280
        global_load_dword v59, v1, s[6:7] offset:1408
        global_load_dwordx2 v[60:61], v2, s[4:5] offset:100
        global_load_dword v62, v1, s[6:7] offset:1536
        global_load_dword v63, v1, s[6:7] offset:1664
        global_load_dwordx2 v[64:65], v2, s[4:5] offset:108
        global_load_dword v66, v1, s[6:7] offset:1792
        global_load_dword v67, v1, s[6:7] offset:1920
        s_cmp_eq_u32 s10, 2
        s_cbranch_scc1 .Lshort22
        global_load_ushort v110, v3, s[4:5] offset:164
        global_load_dwordx2 v[111:112], v3, s[4:5] offset:238
        global_load_dwordx2 v[108:109], v2, s[4:5] offset:230
        global_load_dwordx4 v[100:103], v2, s[4:5] offset:198
        global_load_dwordx4 v[104:107], v2, s[4:5] offset:214
        global_load_dwordx2 v[84:85], v2, s[4:5] offset:166
        global_load_dword v86, v1, s[6:7] offset:2048
        global_load_dword v87, v1, s[6:7] offset:2176
        global_load_dwordx2 v[88:89], v2, s[4:5] offset:174
        global_load_dword v90, v1, s[6:7] offset:2304
        global_load_dword v91, v1, s[6:7] offset:2432
        global_load_dwordx2 v[92:93], v2, s[4:5] offset:182
        global_load_dword v94, v1, s[6:7] offset:2560
        global_load_dword v95, v1, s[6:7] offset:2688
        global_load_dwordx2 v[96:97], v2, s[4:5] offset:190
        global_load_dword v98, v1, s[6:7] offset:2816
        global_load_dword v99, v1, s[6:7] offset:2944
.Lslot22x0:
        s_wait_loadcnt 0x2e
        v_bfe_u32 v10, v47, v122, 4
        v_lshl_or_b32 v10, v10, 1, 1
        v_bfe_u32 v47, v48, v122, 4
        v_lshl_or_b32 v47, v47, 1, 1
        v_cvt_f32_i32 v47, v47
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v47, v46, v47, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v46, v46, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x2d
        v_lshrrev_b32 v44, v120, v44
        v_bfe_u32 v20, v20, v5, 8
        v_bfe_u32 v10, v44, 0, 1
        v_lshl_or_b32 v20, v10, 8, v20
        v_bfe_u32 v124, v44, 1, 1
        v_lshl_add_u32 v124, v124, 2, v119
        v_lshlrev_b32 v20, 2, v20
        ds_load_b32 v123, v20
        v_bfe_u32 v21, v21, v5, 8
        v_bfe_u32 v10, v44, 8, 1
        v_lshl_or_b32 v21, v10, 8, v21
        v_bfe_u32 v126, v44, 9, 1
        v_lshl_add_u32 v126, v126, 2, v119
        v_lshlrev_b32 v21, 2, v21
        ds_load_b32 v125, v21
        v_bfe_u32 v10, v36, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v123, v124, v123
        v_and_or_b32 v123, v123, s86, v10
        v_perm_b32_e64_dpp v123, v123, v123, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v123, v123, v123, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v123
        v_perm_b32 v11, s93, s94, v123
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2a
        v_bfe_u32 v24, v24, v5, 8
        v_bfe_u32 v10, v44, 16, 1
        v_lshl_or_b32 v24, v10, 8, v24
        v_bfe_u32 v124, v44, 17, 1
        v_lshl_add_u32 v124, v124, 2, v119
        v_lshlrev_b32 v24, 2, v24
        ds_load_b32 v123, v24
        v_fma_mix_f32_e64_dpp v8, v46, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v46, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v46, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v46, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v22 :: v_dual_fmac_f32 v17, v22, v9
        v_dual_fmac_f32 v18, v12, v22 :: v_dual_fmac_f32 v19, v22, v13
        v_bfe_u32 v10, v37, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v125, v126, v125
        v_and_or_b32 v125, v125, s86, v10
        v_perm_b32_e64_dpp v125, v125, v125, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v125, v125, v125, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v125
        v_perm_b32 v11, s93, s94, v125
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v25, v25, v5, 8
        v_bfe_u32 v10, v44, 24, 1
        v_lshl_or_b32 v25, v10, 8, v25
        v_bfe_u32 v126, v44, 25, 1
        v_lshl_add_u32 v126, v126, 2, v119
        v_lshlrev_b32 v25, 2, v25
        ds_load_b32 v125, v25
        v_fma_mix_f32_e64_dpp v8, v46, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v46, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v46, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v46, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v23 :: v_dual_fmac_f32 v17, v23, v9
        v_dual_fmac_f32 v18, v12, v23 :: v_dual_fmac_f32 v19, v23, v13
        v_bfe_u32 v10, v38, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v123, v124, v123
        v_and_or_b32 v123, v123, s86, v10
        v_perm_b32_e64_dpp v123, v123, v123, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v123, v123, v123, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v123
        v_perm_b32 v11, s93, s94, v123
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x27
        v_lshrrev_b32 v45, v120, v45
        v_bfe_u32 v28, v28, v5, 8
        v_bfe_u32 v10, v45, 0, 1
        v_lshl_or_b32 v28, v10, 8, v28
        v_bfe_u32 v124, v45, 1, 1
        v_lshl_add_u32 v124, v124, 2, v119
        v_lshlrev_b32 v28, 2, v28
        ds_load_b32 v123, v28
        v_fma_mix_f32_e64_dpp v8, v46, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v46, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v46, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v46, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v26 :: v_dual_fmac_f32 v17, v26, v9
        v_dual_fmac_f32 v18, v12, v26 :: v_dual_fmac_f32 v19, v26, v13
        v_bfe_u32 v10, v39, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v125, v126, v125
        v_and_or_b32 v125, v125, s86, v10
        v_perm_b32_e64_dpp v125, v125, v125, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v125, v125, v125, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v125
        v_perm_b32 v11, s93, s94, v125
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v29, v29, v5, 8
        v_bfe_u32 v10, v45, 8, 1
        v_lshl_or_b32 v29, v10, 8, v29
        v_bfe_u32 v126, v45, 9, 1
        v_lshl_add_u32 v126, v126, 2, v119
        v_lshlrev_b32 v29, 2, v29
        ds_load_b32 v125, v29
        v_fma_mix_f32_e64_dpp v8, v46, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v46, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v46, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v46, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v27 :: v_dual_fmac_f32 v17, v27, v9
        v_dual_fmac_f32 v18, v12, v27 :: v_dual_fmac_f32 v19, v27, v13
        v_bfe_u32 v10, v40, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v123, v124, v123
        v_and_or_b32 v123, v123, s86, v10
        v_perm_b32_e64_dpp v123, v123, v123, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v123, v123, v123, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v123
        v_perm_b32 v11, s93, s94, v123
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x24
        v_bfe_u32 v32, v32, v5, 8
        v_bfe_u32 v10, v45, 16, 1
        v_lshl_or_b32 v32, v10, 8, v32
        v_bfe_u32 v124, v45, 17, 1
        v_lshl_add_u32 v124, v124, 2, v119
        v_lshlrev_b32 v32, 2, v32
        ds_load_b32 v123, v32
        v_fma_mix_f32_e64_dpp v8, v47, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v47, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v47, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v47, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v30 :: v_dual_fmac_f32 v17, v30, v9
        v_dual_fmac_f32 v18, v12, v30 :: v_dual_fmac_f32 v19, v30, v13
        v_bfe_u32 v10, v41, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v125, v126, v125
        v_and_or_b32 v125, v125, s86, v10
        v_perm_b32_e64_dpp v125, v125, v125, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v125, v125, v125, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v125
        v_perm_b32 v11, s93, s94, v125
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v33, v33, v5, 8
        v_bfe_u32 v10, v45, 24, 1
        v_lshl_or_b32 v33, v10, 8, v33
        v_bfe_u32 v126, v45, 25, 1
        v_lshl_add_u32 v126, v126, 2, v119
        v_lshlrev_b32 v33, 2, v33
        ds_load_b32 v125, v33
        v_fma_mix_f32_e64_dpp v8, v47, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v47, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v47, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v47, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v31 :: v_dual_fmac_f32 v17, v31, v9
        v_dual_fmac_f32 v18, v12, v31 :: v_dual_fmac_f32 v19, v31, v13
        v_bfe_u32 v10, v42, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v123, v124, v123
        v_and_or_b32 v123, v123, s86, v10
        v_perm_b32_e64_dpp v123, v123, v123, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v123, v123, v123, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v123
        v_perm_b32 v11, s93, s94, v123
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v47, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v47, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v47, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v47, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v34 :: v_dual_fmac_f32 v17, v34, v9
        v_dual_fmac_f32 v18, v12, v34 :: v_dual_fmac_f32 v19, v34, v13
        v_bfe_u32 v10, v43, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshrrev_b32 v125, v126, v125
        v_and_or_b32 v125, v125, s86, v10
        v_perm_b32_e64_dpp v125, v125, v125, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v125, v125, v125, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v125
        v_perm_b32 v11, s93, s94, v125
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v47, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v47, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v47, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v47, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x22
        v_dual_fmac_f32 v16, v8, v35 :: v_dual_fmac_f32 v17, v35, v9
        v_dual_fmac_f32 v18, v12, v35 :: v_dual_fmac_f32 v19, v35, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend22x0
        global_load_ushort v46, v3, s[4:5] offset:246
        global_load_dwordx2 v[47:48], v3, s[4:5] offset:320
        global_load_dwordx2 v[44:45], v2, s[4:5] offset:312
        global_load_dwordx4 v[36:39], v2, s[4:5] offset:280
        global_load_dwordx4 v[40:43], v2, s[4:5] offset:296
        global_load_dwordx2 v[20:21], v2, s[4:5] offset:248
        global_load_dword v22, v1, s[6:7] offset:3072
        global_load_dword v23, v1, s[6:7] offset:3200
        global_load_dwordx2 v[24:25], v2, s[4:5] offset:256
        global_load_dword v26, v1, s[6:7] offset:3328
        global_load_dword v27, v1, s[6:7] offset:3456
        global_load_dwordx2 v[28:29], v2, s[4:5] offset:264
        global_load_dword v30, v1, s[6:7] offset:3584
        global_load_dword v31, v1, s[6:7] offset:3712
        global_load_dwordx2 v[32:33], v2, s[4:5] offset:272
        global_load_dword v34, v1, s[6:7] offset:3840
        global_load_dword v35, v1, s[6:7] offset:3968
.Lslot22x1:
        s_wait_loadcnt 0x2e
        v_bfe_u32 v10, v79, v122, 4
        v_lshl_or_b32 v10, v10, 1, 1
        v_bfe_u32 v79, v80, v122, 4
        v_lshl_or_b32 v79, v79, 1, 1
        v_cvt_f32_i32 v79, v79
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v79, v78, v79, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v78, v78, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x2d
        v_lshrrev_b32 v76, v120, v76
        v_bfe_u32 v52, v52, v5, 8
        v_bfe_u32 v10, v76, 0, 1
        v_lshl_or_b32 v52, v10, 8, v52
        v_bfe_u32 v124, v76, 1, 1
        v_lshl_add_u32 v124, v124, 2, v119
        v_lshlrev_b32 v52, 2, v52
        ds_load_b32 v123, v52
        v_bfe_u32 v53, v53, v5, 8
        v_bfe_u32 v10, v76, 8, 1
        v_lshl_or_b32 v53, v10, 8, v53
        v_bfe_u32 v126, v76, 9, 1
        v_lshl_add_u32 v126, v126, 2, v119
        v_lshlrev_b32 v53, 2, v53
        ds_load_b32 v125, v53
        v_bfe_u32 v10, v68, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v123, v124, v123
        v_and_or_b32 v123, v123, s86, v10
        v_perm_b32_e64_dpp v123, v123, v123, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v123, v123, v123, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v123
        v_perm_b32 v11, s93, s94, v123
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2a
        v_bfe_u32 v56, v56, v5, 8
        v_bfe_u32 v10, v76, 16, 1
        v_lshl_or_b32 v56, v10, 8, v56
        v_bfe_u32 v124, v76, 17, 1
        v_lshl_add_u32 v124, v124, 2, v119
        v_lshlrev_b32 v56, 2, v56
        ds_load_b32 v123, v56
        v_fma_mix_f32_e64_dpp v8, v78, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v78, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v78, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v78, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v54 :: v_dual_fmac_f32 v17, v54, v9
        v_dual_fmac_f32 v18, v12, v54 :: v_dual_fmac_f32 v19, v54, v13
        v_bfe_u32 v10, v69, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v125, v126, v125
        v_and_or_b32 v125, v125, s86, v10
        v_perm_b32_e64_dpp v125, v125, v125, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v125, v125, v125, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v125
        v_perm_b32 v11, s93, s94, v125
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v57, v57, v5, 8
        v_bfe_u32 v10, v76, 24, 1
        v_lshl_or_b32 v57, v10, 8, v57
        v_bfe_u32 v126, v76, 25, 1
        v_lshl_add_u32 v126, v126, 2, v119
        v_lshlrev_b32 v57, 2, v57
        ds_load_b32 v125, v57
        v_fma_mix_f32_e64_dpp v8, v78, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v78, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v78, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v78, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v55 :: v_dual_fmac_f32 v17, v55, v9
        v_dual_fmac_f32 v18, v12, v55 :: v_dual_fmac_f32 v19, v55, v13
        v_bfe_u32 v10, v70, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v123, v124, v123
        v_and_or_b32 v123, v123, s86, v10
        v_perm_b32_e64_dpp v123, v123, v123, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v123, v123, v123, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v123
        v_perm_b32 v11, s93, s94, v123
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x27
        v_lshrrev_b32 v77, v120, v77
        v_bfe_u32 v60, v60, v5, 8
        v_bfe_u32 v10, v77, 0, 1
        v_lshl_or_b32 v60, v10, 8, v60
        v_bfe_u32 v124, v77, 1, 1
        v_lshl_add_u32 v124, v124, 2, v119
        v_lshlrev_b32 v60, 2, v60
        ds_load_b32 v123, v60
        v_fma_mix_f32_e64_dpp v8, v78, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v78, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v78, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v78, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v58 :: v_dual_fmac_f32 v17, v58, v9
        v_dual_fmac_f32 v18, v12, v58 :: v_dual_fmac_f32 v19, v58, v13
        v_bfe_u32 v10, v71, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v125, v126, v125
        v_and_or_b32 v125, v125, s86, v10
        v_perm_b32_e64_dpp v125, v125, v125, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v125, v125, v125, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v125
        v_perm_b32 v11, s93, s94, v125
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v61, v61, v5, 8
        v_bfe_u32 v10, v77, 8, 1
        v_lshl_or_b32 v61, v10, 8, v61
        v_bfe_u32 v126, v77, 9, 1
        v_lshl_add_u32 v126, v126, 2, v119
        v_lshlrev_b32 v61, 2, v61
        ds_load_b32 v125, v61
        v_fma_mix_f32_e64_dpp v8, v78, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v78, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v78, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v78, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v59 :: v_dual_fmac_f32 v17, v59, v9
        v_dual_fmac_f32 v18, v12, v59 :: v_dual_fmac_f32 v19, v59, v13
        v_bfe_u32 v10, v72, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v123, v124, v123
        v_and_or_b32 v123, v123, s86, v10
        v_perm_b32_e64_dpp v123, v123, v123, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v123, v123, v123, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v123
        v_perm_b32 v11, s93, s94, v123
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x24
        v_bfe_u32 v64, v64, v5, 8
        v_bfe_u32 v10, v77, 16, 1
        v_lshl_or_b32 v64, v10, 8, v64
        v_bfe_u32 v124, v77, 17, 1
        v_lshl_add_u32 v124, v124, 2, v119
        v_lshlrev_b32 v64, 2, v64
        ds_load_b32 v123, v64
        v_fma_mix_f32_e64_dpp v8, v79, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v79, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v79, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v79, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v62 :: v_dual_fmac_f32 v17, v62, v9
        v_dual_fmac_f32 v18, v12, v62 :: v_dual_fmac_f32 v19, v62, v13
        v_bfe_u32 v10, v73, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v125, v126, v125
        v_and_or_b32 v125, v125, s86, v10
        v_perm_b32_e64_dpp v125, v125, v125, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v125, v125, v125, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v125
        v_perm_b32 v11, s93, s94, v125
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v65, v65, v5, 8
        v_bfe_u32 v10, v77, 24, 1
        v_lshl_or_b32 v65, v10, 8, v65
        v_bfe_u32 v126, v77, 25, 1
        v_lshl_add_u32 v126, v126, 2, v119
        v_lshlrev_b32 v65, 2, v65
        ds_load_b32 v125, v65
        v_fma_mix_f32_e64_dpp v8, v79, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v79, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v79, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v79, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v63 :: v_dual_fmac_f32 v17, v63, v9
        v_dual_fmac_f32 v18, v12, v63 :: v_dual_fmac_f32 v19, v63, v13
        v_bfe_u32 v10, v74, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v123, v124, v123
        v_and_or_b32 v123, v123, s86, v10
        v_perm_b32_e64_dpp v123, v123, v123, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v123, v123, v123, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v123
        v_perm_b32 v11, s93, s94, v123
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v79, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v79, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v79, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v79, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v66 :: v_dual_fmac_f32 v17, v66, v9
        v_dual_fmac_f32 v18, v12, v66 :: v_dual_fmac_f32 v19, v66, v13
        v_bfe_u32 v10, v75, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshrrev_b32 v125, v126, v125
        v_and_or_b32 v125, v125, s86, v10
        v_perm_b32_e64_dpp v125, v125, v125, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v125, v125, v125, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v125
        v_perm_b32 v11, s93, s94, v125
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v79, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v79, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v79, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v79, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x22
        v_dual_fmac_f32 v16, v8, v67 :: v_dual_fmac_f32 v17, v67, v9
        v_dual_fmac_f32 v18, v12, v67 :: v_dual_fmac_f32 v19, v67, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend22x1
        global_load_ushort v78, v3, s[4:5] offset:328
        global_load_dwordx2 v[79:80], v3, s[4:5] offset:402
        global_load_dwordx2 v[76:77], v2, s[4:5] offset:394
        global_load_dwordx4 v[68:71], v2, s[4:5] offset:362
        global_load_dwordx4 v[72:75], v2, s[4:5] offset:378
        global_load_dwordx2 v[52:53], v2, s[4:5] offset:330
        global_load_dword v54, v1, s[6:7] offset:4096
        global_load_dword v55, v1, s[6:7] offset:4224
        global_load_dwordx2 v[56:57], v2, s[4:5] offset:338
        global_load_dword v58, v1, s[6:7] offset:4352
        global_load_dword v59, v1, s[6:7] offset:4480
        global_load_dwordx2 v[60:61], v2, s[4:5] offset:346
        global_load_dword v62, v1, s[6:7] offset:4608
        global_load_dword v63, v1, s[6:7] offset:4736
        global_load_dwordx2 v[64:65], v2, s[4:5] offset:354
        global_load_dword v66, v1, s[6:7] offset:4864
        global_load_dword v67, v1, s[6:7] offset:4992
.Lslot22x2:
        s_wait_loadcnt 0x2e
        v_bfe_u32 v10, v111, v122, 4
        v_lshl_or_b32 v10, v10, 1, 1
        v_bfe_u32 v111, v112, v122, 4
        v_lshl_or_b32 v111, v111, 1, 1
        v_cvt_f32_i32 v111, v111
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v111, v110, v111, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v110, v110, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x2d
        v_lshrrev_b32 v108, v120, v108
        v_bfe_u32 v84, v84, v5, 8
        v_bfe_u32 v10, v108, 0, 1
        v_lshl_or_b32 v84, v10, 8, v84
        v_bfe_u32 v124, v108, 1, 1
        v_lshl_add_u32 v124, v124, 2, v119
        v_lshlrev_b32 v84, 2, v84
        ds_load_b32 v123, v84
        v_bfe_u32 v85, v85, v5, 8
        v_bfe_u32 v10, v108, 8, 1
        v_lshl_or_b32 v85, v10, 8, v85
        v_bfe_u32 v126, v108, 9, 1
        v_lshl_add_u32 v126, v126, 2, v119
        v_lshlrev_b32 v85, 2, v85
        ds_load_b32 v125, v85
        v_bfe_u32 v10, v100, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v123, v124, v123
        v_and_or_b32 v123, v123, s86, v10
        v_perm_b32_e64_dpp v123, v123, v123, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v123, v123, v123, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v123
        v_perm_b32 v11, s93, s94, v123
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x2a
        v_bfe_u32 v88, v88, v5, 8
        v_bfe_u32 v10, v108, 16, 1
        v_lshl_or_b32 v88, v10, 8, v88
        v_bfe_u32 v124, v108, 17, 1
        v_lshl_add_u32 v124, v124, 2, v119
        v_lshlrev_b32 v88, 2, v88
        ds_load_b32 v123, v88
        v_fma_mix_f32_e64_dpp v8, v110, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v110, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v110, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v110, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v86 :: v_dual_fmac_f32 v17, v86, v9
        v_dual_fmac_f32 v18, v12, v86 :: v_dual_fmac_f32 v19, v86, v13
        v_bfe_u32 v10, v101, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v125, v126, v125
        v_and_or_b32 v125, v125, s86, v10
        v_perm_b32_e64_dpp v125, v125, v125, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v125, v125, v125, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v125
        v_perm_b32 v11, s93, s94, v125
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v89, v89, v5, 8
        v_bfe_u32 v10, v108, 24, 1
        v_lshl_or_b32 v89, v10, 8, v89
        v_bfe_u32 v126, v108, 25, 1
        v_lshl_add_u32 v126, v126, 2, v119
        v_lshlrev_b32 v89, 2, v89
        ds_load_b32 v125, v89
        v_fma_mix_f32_e64_dpp v8, v110, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v110, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v110, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v110, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v87 :: v_dual_fmac_f32 v17, v87, v9
        v_dual_fmac_f32 v18, v12, v87 :: v_dual_fmac_f32 v19, v87, v13
        v_bfe_u32 v10, v102, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v123, v124, v123
        v_and_or_b32 v123, v123, s86, v10
        v_perm_b32_e64_dpp v123, v123, v123, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v123, v123, v123, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v123
        v_perm_b32 v11, s93, s94, v123
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x27
        v_lshrrev_b32 v109, v120, v109
        v_bfe_u32 v92, v92, v5, 8
        v_bfe_u32 v10, v109, 0, 1
        v_lshl_or_b32 v92, v10, 8, v92
        v_bfe_u32 v124, v109, 1, 1
        v_lshl_add_u32 v124, v124, 2, v119
        v_lshlrev_b32 v92, 2, v92
        ds_load_b32 v123, v92
        v_fma_mix_f32_e64_dpp v8, v110, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v110, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v110, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v110, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v90 :: v_dual_fmac_f32 v17, v90, v9
        v_dual_fmac_f32 v18, v12, v90 :: v_dual_fmac_f32 v19, v90, v13
        v_bfe_u32 v10, v103, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v125, v126, v125
        v_and_or_b32 v125, v125, s86, v10
        v_perm_b32_e64_dpp v125, v125, v125, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v125, v125, v125, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v125
        v_perm_b32 v11, s93, s94, v125
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v93, v93, v5, 8
        v_bfe_u32 v10, v109, 8, 1
        v_lshl_or_b32 v93, v10, 8, v93
        v_bfe_u32 v126, v109, 9, 1
        v_lshl_add_u32 v126, v126, 2, v119
        v_lshlrev_b32 v93, 2, v93
        ds_load_b32 v125, v93
        v_fma_mix_f32_e64_dpp v8, v110, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v110, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v110, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v110, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v91 :: v_dual_fmac_f32 v17, v91, v9
        v_dual_fmac_f32 v18, v12, v91 :: v_dual_fmac_f32 v19, v91, v13
        v_bfe_u32 v10, v104, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v123, v124, v123
        v_and_or_b32 v123, v123, s86, v10
        v_perm_b32_e64_dpp v123, v123, v123, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v123, v123, v123, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v123
        v_perm_b32 v11, s93, s94, v123
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x24
        v_bfe_u32 v96, v96, v5, 8
        v_bfe_u32 v10, v109, 16, 1
        v_lshl_or_b32 v96, v10, 8, v96
        v_bfe_u32 v124, v109, 17, 1
        v_lshl_add_u32 v124, v124, 2, v119
        v_lshlrev_b32 v96, 2, v96
        ds_load_b32 v123, v96
        v_fma_mix_f32_e64_dpp v8, v111, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v111, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v111, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v111, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v94 :: v_dual_fmac_f32 v17, v94, v9
        v_dual_fmac_f32 v18, v12, v94 :: v_dual_fmac_f32 v19, v94, v13
        v_bfe_u32 v10, v105, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v125, v126, v125
        v_and_or_b32 v125, v125, s86, v10
        v_perm_b32_e64_dpp v125, v125, v125, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v125, v125, v125, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v125
        v_perm_b32 v11, s93, s94, v125
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v97, v97, v5, 8
        v_bfe_u32 v10, v109, 24, 1
        v_lshl_or_b32 v97, v10, 8, v97
        v_bfe_u32 v126, v109, 25, 1
        v_lshl_add_u32 v126, v126, 2, v119
        v_lshlrev_b32 v97, 2, v97
        ds_load_b32 v125, v97
        v_fma_mix_f32_e64_dpp v8, v111, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v111, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v111, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v111, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v95 :: v_dual_fmac_f32 v17, v95, v9
        v_dual_fmac_f32 v18, v12, v95 :: v_dual_fmac_f32 v19, v95, v13
        v_bfe_u32 v10, v106, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v123, v124, v123
        v_and_or_b32 v123, v123, s86, v10
        v_perm_b32_e64_dpp v123, v123, v123, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v123, v123, v123, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v123
        v_perm_b32 v11, s93, s94, v123
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v111, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v111, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v111, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v111, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v98 :: v_dual_fmac_f32 v17, v98, v9
        v_dual_fmac_f32 v18, v12, v98 :: v_dual_fmac_f32 v19, v98, v13
        v_bfe_u32 v10, v107, v117, 4
        v_mul_u32_u24 v10, s84, v10
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshrrev_b32 v125, v126, v125
        v_and_or_b32 v125, v125, s86, v10
        v_perm_b32_e64_dpp v125, v125, v125, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v125, v125, v125, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v125
        v_perm_b32 v11, s93, s94, v125
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v111, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v111, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v111, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v111, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x22
        v_dual_fmac_f32 v16, v8, v99 :: v_dual_fmac_f32 v17, v99, v9
        v_dual_fmac_f32 v18, v12, v99 :: v_dual_fmac_f32 v19, v99, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend22x2
        global_load_ushort v110, v3, s[4:5] offset:410
        global_load_dwordx2 v[111:112], v3, s[4:5] offset:484
        global_load_dwordx2 v[108:109], v2, s[4:5] offset:476
        global_load_dwordx4 v[100:103], v2, s[4:5] offset:444
        global_load_dwordx4 v[104:107], v2, s[4:5] offset:460
        global_load_dwordx2 v[84:85], v2, s[4:5] offset:412
        global_load_dword v86, v1, s[6:7] offset:5120
        global_load_dword v87, v1, s[6:7] offset:5248
        global_load_dwordx2 v[88:89], v2, s[4:5] offset:420
        global_load_dword v90, v1, s[6:7] offset:5376
        global_load_dword v91, v1, s[6:7] offset:5504
        global_load_dwordx2 v[92:93], v2, s[4:5] offset:428
        global_load_dword v94, v1, s[6:7] offset:5632
        global_load_dword v95, v1, s[6:7] offset:5760
        global_load_dwordx2 v[96:97], v2, s[4:5] offset:436
        global_load_dword v98, v1, s[6:7] offset:5888
        global_load_dword v99, v1, s[6:7] offset:6016
        v_add_u32 v1, 3072, v1
        v_add_u32 v2, 246, v2
        v_add_u32 v3, 246, v3
        s_branch .Lslot22x0
.Lend22x0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot22x1
.Lend22x1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot22x2
.Lend22x2:
.Lshort22:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot22x0
.Ltype19:
        s_mul_i32 s15, s10, 50
        s_mul_i32 s14, s15, s12
        s_lshl_b32 s14, s14, 2
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_and_b32 v10, 3, v0
        v_mul_u32_u24 v2, s15, v10
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s15, v3
        v_lshrrev_b32 v11, 3, v0
        v_and_b32 v14, 4, v0
        v_lshlrev_b32 v5, 3, v11
        v_lshrrev_b32 v95, 1, v14
        s_mov_b32 s84, 0x810204
        s_mov_b32 s85, 0x04040404
        s_mov_b32 s86, 0x03030303
        s_mov_b32 s88, 0x05010400
        s_mov_b32 s89, 0x07030602
        v_lshl_add_u32 v92, v10, 1, v3
        v_mul_u32_u24 v96, 3, v11
        v_add_u32 v97, 16, v96
        s_mov_b32 s90, 0xffc
        s_mov_b32 s91, 0x003bb0bc
        s_mov_b32 s92, 0x003c30bb
        s_mov_b32 s93, 0x00000080
        s_mov_b32 s94, 0x00800000
        v_lshlrev_b32 v10, 4, v0
        global_load_dwordx4 v[20:23], v10, s[28:29]
        global_load_dwordx4 v[24:27], v10, s[28:29] offset:512
        global_load_dwordx4 v[28:31], v10, s[28:29] offset:1024
        global_load_dwordx4 v[32:35], v10, s[28:29] offset:1536
        global_load_dwordx4 v[36:39], v10, s[28:29] offset:2048
        global_load_dwordx4 v[40:43], v10, s[28:29] offset:2560
        global_load_dwordx4 v[44:47], v10, s[28:29] offset:3072
        global_load_dwordx4 v[48:51], v10, s[28:29] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        ds_store_b128 v10, v[20:23] offset:0
        ds_store_b128 v10, v[24:27] offset:512
        ds_store_b128 v10, v[28:31] offset:1024
        ds_store_b128 v10, v[32:35] offset:1536
        ds_store_b128 v10, v[36:39] offset:2048
        ds_store_b128 v10, v[40:43] offset:2560
        ds_store_b128 v10, v[44:47] offset:3072
        ds_store_b128 v10, v[48:51] offset:3584
        global_load_ushort v40, v3, s[4:5]
        global_load_ushort v41, v92, s[4:5] offset:34
        global_load_ushort v42, v92, s[4:5] offset:42
        global_load_dwordx4 v[36:39], v2, s[4:5] offset:34
        global_load_dwordx2 v[20:21], v2, s[4:5] offset:2
        global_load_dword v22, v1, s[6:7]
        global_load_dword v23, v1, s[6:7] offset:128
        global_load_dwordx2 v[24:25], v2, s[4:5] offset:10
        global_load_dword v26, v1, s[6:7] offset:256
        global_load_dword v27, v1, s[6:7] offset:384
        global_load_dwordx2 v[28:29], v2, s[4:5] offset:18
        global_load_dword v30, v1, s[6:7] offset:512
        global_load_dword v31, v1, s[6:7] offset:640
        global_load_dwordx2 v[32:33], v2, s[4:5] offset:26
        global_load_dword v34, v1, s[6:7] offset:768
        global_load_dword v35, v1, s[6:7] offset:896
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lshort19
        global_load_ushort v64, v3, s[4:5] offset:50
        global_load_ushort v65, v92, s[4:5] offset:84
        global_load_ushort v66, v92, s[4:5] offset:92
        global_load_dwordx4 v[60:63], v2, s[4:5] offset:84
        global_load_dwordx2 v[44:45], v2, s[4:5] offset:52
        global_load_dword v46, v1, s[6:7] offset:1024
        global_load_dword v47, v1, s[6:7] offset:1152
        global_load_dwordx2 v[48:49], v2, s[4:5] offset:60
        global_load_dword v50, v1, s[6:7] offset:1280
        global_load_dword v51, v1, s[6:7] offset:1408
        global_load_dwordx2 v[52:53], v2, s[4:5] offset:68
        global_load_dword v54, v1, s[6:7] offset:1536
        global_load_dword v55, v1, s[6:7] offset:1664
        global_load_dwordx2 v[56:57], v2, s[4:5] offset:76
        global_load_dword v58, v1, s[6:7] offset:1792
        global_load_dword v59, v1, s[6:7] offset:1920
        s_cmp_eq_u32 s10, 2
        s_cbranch_scc1 .Lshort19
        global_load_ushort v88, v3, s[4:5] offset:100
        global_load_ushort v89, v92, s[4:5] offset:134
        global_load_ushort v90, v92, s[4:5] offset:142
        global_load_dwordx4 v[84:87], v2, s[4:5] offset:134
        global_load_dwordx2 v[68:69], v2, s[4:5] offset:102
        global_load_dword v70, v1, s[6:7] offset:2048
        global_load_dword v71, v1, s[6:7] offset:2176
        global_load_dwordx2 v[72:73], v2, s[4:5] offset:110
        global_load_dword v74, v1, s[6:7] offset:2304
        global_load_dword v75, v1, s[6:7] offset:2432
        global_load_dwordx2 v[76:77], v2, s[4:5] offset:118
        global_load_dword v78, v1, s[6:7] offset:2560
        global_load_dword v79, v1, s[6:7] offset:2688
        global_load_dwordx2 v[80:81], v2, s[4:5] offset:126
        global_load_dword v82, v1, s[6:7] offset:2816
        global_load_dword v83, v1, s[6:7] offset:2944
.Lslot19x0:
        s_wait_loadcnt 0x2c
        v_bfe_u32 v10, v41, 12, 3
        v_lshl_or_b32 v10, v10, 1, 1
        v_bfe_u32 v41, v42, 12, 3
        v_lshl_or_b32 v41, v41, 1, 1
        v_cvt_f32_i32 v41, v41
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v41, v40, v41, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v40, v40, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x2b
        v_bfe_u32 v20, v20, v5, 8
        v_bfe_u32 v10, v36, v96, 3
        v_lshl_or_b32 v20, v10, 8, v20
        v_and_b32 v10, 4, v10
        v_add_u32 v100, v10, v95
        v_lshlrev_b32 v20, 2, v20
        v_and_b32 v20, s90, v20
        ds_load_b32 v99, v20
        v_bfe_u32 v21, v21, v5, 8
        v_bfe_u32 v10, v36, v97, 3
        v_lshl_or_b32 v21, v10, 8, v21
        v_and_b32 v10, 4, v10
        v_add_u32 v102, v10, v95
        v_lshlrev_b32 v21, 2, v21
        v_and_b32 v21, s90, v21
        ds_load_b32 v101, v21
        v_bfe_i32 v10, v36, 15, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v99, v100, v99
        v_and_or_b32 v99, v99, s86, v10
        v_perm_b32_e64_dpp v99, v99, v99, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v99, v99, v99, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v99
        v_perm_b32 v11, s93, s94, v99
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x28
        v_bfe_u32 v24, v24, v5, 8
        v_bfe_u32 v10, v37, v96, 3
        v_lshl_or_b32 v24, v10, 8, v24
        v_and_b32 v10, 4, v10
        v_add_u32 v100, v10, v95
        v_lshlrev_b32 v24, 2, v24
        v_and_b32 v24, s90, v24
        ds_load_b32 v99, v24
        v_fma_mix_f32_e64_dpp v8, v40, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v40, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v40, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v40, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v22 :: v_dual_fmac_f32 v17, v22, v9
        v_dual_fmac_f32 v18, v12, v22 :: v_dual_fmac_f32 v19, v22, v13
        v_bfe_i32 v10, v36, 31, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v101, v102, v101
        v_and_or_b32 v101, v101, s86, v10
        v_perm_b32_e64_dpp v101, v101, v101, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v101, v101, v101, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v101
        v_perm_b32 v11, s93, s94, v101
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v25, v25, v5, 8
        v_bfe_u32 v10, v37, v97, 3
        v_lshl_or_b32 v25, v10, 8, v25
        v_and_b32 v10, 4, v10
        v_add_u32 v102, v10, v95
        v_lshlrev_b32 v25, 2, v25
        v_and_b32 v25, s90, v25
        ds_load_b32 v101, v25
        v_fma_mix_f32_e64_dpp v8, v40, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v40, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v40, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v40, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v23 :: v_dual_fmac_f32 v17, v23, v9
        v_dual_fmac_f32 v18, v12, v23 :: v_dual_fmac_f32 v19, v23, v13
        v_bfe_i32 v10, v37, 15, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v99, v100, v99
        v_and_or_b32 v99, v99, s86, v10
        v_perm_b32_e64_dpp v99, v99, v99, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v99, v99, v99, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v99
        v_perm_b32 v11, s93, s94, v99
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x25
        v_bfe_u32 v28, v28, v5, 8
        v_bfe_u32 v10, v38, v96, 3
        v_lshl_or_b32 v28, v10, 8, v28
        v_and_b32 v10, 4, v10
        v_add_u32 v100, v10, v95
        v_lshlrev_b32 v28, 2, v28
        v_and_b32 v28, s90, v28
        ds_load_b32 v99, v28
        v_fma_mix_f32_e64_dpp v8, v40, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v40, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v40, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v40, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v26 :: v_dual_fmac_f32 v17, v26, v9
        v_dual_fmac_f32 v18, v12, v26 :: v_dual_fmac_f32 v19, v26, v13
        v_bfe_i32 v10, v37, 31, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v101, v102, v101
        v_and_or_b32 v101, v101, s86, v10
        v_perm_b32_e64_dpp v101, v101, v101, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v101, v101, v101, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v101
        v_perm_b32 v11, s93, s94, v101
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v29, v29, v5, 8
        v_bfe_u32 v10, v38, v97, 3
        v_lshl_or_b32 v29, v10, 8, v29
        v_and_b32 v10, 4, v10
        v_add_u32 v102, v10, v95
        v_lshlrev_b32 v29, 2, v29
        v_and_b32 v29, s90, v29
        ds_load_b32 v101, v29
        v_fma_mix_f32_e64_dpp v8, v40, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v40, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v40, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v40, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v27 :: v_dual_fmac_f32 v17, v27, v9
        v_dual_fmac_f32 v18, v12, v27 :: v_dual_fmac_f32 v19, v27, v13
        v_bfe_i32 v10, v38, 15, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v99, v100, v99
        v_and_or_b32 v99, v99, s86, v10
        v_perm_b32_e64_dpp v99, v99, v99, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v99, v99, v99, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v99
        v_perm_b32 v11, s93, s94, v99
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x22
        v_bfe_u32 v32, v32, v5, 8
        v_bfe_u32 v10, v39, v96, 3
        v_lshl_or_b32 v32, v10, 8, v32
        v_and_b32 v10, 4, v10
        v_add_u32 v100, v10, v95
        v_lshlrev_b32 v32, 2, v32
        v_and_b32 v32, s90, v32
        ds_load_b32 v99, v32
        v_fma_mix_f32_e64_dpp v8, v41, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v41, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v41, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v41, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v30 :: v_dual_fmac_f32 v17, v30, v9
        v_dual_fmac_f32 v18, v12, v30 :: v_dual_fmac_f32 v19, v30, v13
        v_bfe_i32 v10, v38, 31, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v101, v102, v101
        v_and_or_b32 v101, v101, s86, v10
        v_perm_b32_e64_dpp v101, v101, v101, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v101, v101, v101, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v101
        v_perm_b32 v11, s93, s94, v101
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v33, v33, v5, 8
        v_bfe_u32 v10, v39, v97, 3
        v_lshl_or_b32 v33, v10, 8, v33
        v_and_b32 v10, 4, v10
        v_add_u32 v102, v10, v95
        v_lshlrev_b32 v33, 2, v33
        v_and_b32 v33, s90, v33
        ds_load_b32 v101, v33
        v_fma_mix_f32_e64_dpp v8, v41, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v41, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v41, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v41, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v31 :: v_dual_fmac_f32 v17, v31, v9
        v_dual_fmac_f32 v18, v12, v31 :: v_dual_fmac_f32 v19, v31, v13
        v_bfe_i32 v10, v39, 15, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v99, v100, v99
        v_and_or_b32 v99, v99, s86, v10
        v_perm_b32_e64_dpp v99, v99, v99, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v99, v99, v99, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v99
        v_perm_b32 v11, s93, s94, v99
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v41, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v41, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v41, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v41, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x21
        v_dual_fmac_f32 v16, v8, v34 :: v_dual_fmac_f32 v17, v34, v9
        v_dual_fmac_f32 v18, v12, v34 :: v_dual_fmac_f32 v19, v34, v13
        v_bfe_i32 v10, v39, 31, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshrrev_b32 v101, v102, v101
        v_and_or_b32 v101, v101, s86, v10
        v_perm_b32_e64_dpp v101, v101, v101, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v101, v101, v101, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v101
        v_perm_b32 v11, s93, s94, v101
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v41, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v41, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v41, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v41, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v35 :: v_dual_fmac_f32 v17, v35, v9
        v_dual_fmac_f32 v18, v12, v35 :: v_dual_fmac_f32 v19, v35, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend19x0
        global_load_ushort v40, v3, s[4:5] offset:150
        global_load_ushort v41, v92, s[4:5] offset:184
        global_load_ushort v42, v92, s[4:5] offset:192
        global_load_dwordx4 v[36:39], v2, s[4:5] offset:184
        global_load_dwordx2 v[20:21], v2, s[4:5] offset:152
        global_load_dword v22, v1, s[6:7] offset:3072
        global_load_dword v23, v1, s[6:7] offset:3200
        global_load_dwordx2 v[24:25], v2, s[4:5] offset:160
        global_load_dword v26, v1, s[6:7] offset:3328
        global_load_dword v27, v1, s[6:7] offset:3456
        global_load_dwordx2 v[28:29], v2, s[4:5] offset:168
        global_load_dword v30, v1, s[6:7] offset:3584
        global_load_dword v31, v1, s[6:7] offset:3712
        global_load_dwordx2 v[32:33], v2, s[4:5] offset:176
        global_load_dword v34, v1, s[6:7] offset:3840
        global_load_dword v35, v1, s[6:7] offset:3968
.Lslot19x1:
        s_wait_loadcnt 0x2c
        v_bfe_u32 v10, v65, 12, 3
        v_lshl_or_b32 v10, v10, 1, 1
        v_bfe_u32 v65, v66, 12, 3
        v_lshl_or_b32 v65, v65, 1, 1
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v65, v64, v65, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v64, v64, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x2b
        v_bfe_u32 v44, v44, v5, 8
        v_bfe_u32 v10, v60, v96, 3
        v_lshl_or_b32 v44, v10, 8, v44
        v_and_b32 v10, 4, v10
        v_add_u32 v100, v10, v95
        v_lshlrev_b32 v44, 2, v44
        v_and_b32 v44, s90, v44
        ds_load_b32 v99, v44
        v_bfe_u32 v45, v45, v5, 8
        v_bfe_u32 v10, v60, v97, 3
        v_lshl_or_b32 v45, v10, 8, v45
        v_and_b32 v10, 4, v10
        v_add_u32 v102, v10, v95
        v_lshlrev_b32 v45, 2, v45
        v_and_b32 v45, s90, v45
        ds_load_b32 v101, v45
        v_bfe_i32 v10, v60, 15, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v99, v100, v99
        v_and_or_b32 v99, v99, s86, v10
        v_perm_b32_e64_dpp v99, v99, v99, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v99, v99, v99, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v99
        v_perm_b32 v11, s93, s94, v99
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x28
        v_bfe_u32 v48, v48, v5, 8
        v_bfe_u32 v10, v61, v96, 3
        v_lshl_or_b32 v48, v10, 8, v48
        v_and_b32 v10, 4, v10
        v_add_u32 v100, v10, v95
        v_lshlrev_b32 v48, 2, v48
        v_and_b32 v48, s90, v48
        ds_load_b32 v99, v48
        v_fma_mix_f32_e64_dpp v8, v64, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v64, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v64, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v64, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v46 :: v_dual_fmac_f32 v17, v46, v9
        v_dual_fmac_f32 v18, v12, v46 :: v_dual_fmac_f32 v19, v46, v13
        v_bfe_i32 v10, v60, 31, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v101, v102, v101
        v_and_or_b32 v101, v101, s86, v10
        v_perm_b32_e64_dpp v101, v101, v101, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v101, v101, v101, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v101
        v_perm_b32 v11, s93, s94, v101
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v49, v49, v5, 8
        v_bfe_u32 v10, v61, v97, 3
        v_lshl_or_b32 v49, v10, 8, v49
        v_and_b32 v10, 4, v10
        v_add_u32 v102, v10, v95
        v_lshlrev_b32 v49, 2, v49
        v_and_b32 v49, s90, v49
        ds_load_b32 v101, v49
        v_fma_mix_f32_e64_dpp v8, v64, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v64, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v64, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v64, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v47 :: v_dual_fmac_f32 v17, v47, v9
        v_dual_fmac_f32 v18, v12, v47 :: v_dual_fmac_f32 v19, v47, v13
        v_bfe_i32 v10, v61, 15, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v99, v100, v99
        v_and_or_b32 v99, v99, s86, v10
        v_perm_b32_e64_dpp v99, v99, v99, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v99, v99, v99, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v99
        v_perm_b32 v11, s93, s94, v99
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x25
        v_bfe_u32 v52, v52, v5, 8
        v_bfe_u32 v10, v62, v96, 3
        v_lshl_or_b32 v52, v10, 8, v52
        v_and_b32 v10, 4, v10
        v_add_u32 v100, v10, v95
        v_lshlrev_b32 v52, 2, v52
        v_and_b32 v52, s90, v52
        ds_load_b32 v99, v52
        v_fma_mix_f32_e64_dpp v8, v64, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v64, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v64, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v64, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v50 :: v_dual_fmac_f32 v17, v50, v9
        v_dual_fmac_f32 v18, v12, v50 :: v_dual_fmac_f32 v19, v50, v13
        v_bfe_i32 v10, v61, 31, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v101, v102, v101
        v_and_or_b32 v101, v101, s86, v10
        v_perm_b32_e64_dpp v101, v101, v101, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v101, v101, v101, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v101
        v_perm_b32 v11, s93, s94, v101
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v53, v53, v5, 8
        v_bfe_u32 v10, v62, v97, 3
        v_lshl_or_b32 v53, v10, 8, v53
        v_and_b32 v10, 4, v10
        v_add_u32 v102, v10, v95
        v_lshlrev_b32 v53, 2, v53
        v_and_b32 v53, s90, v53
        ds_load_b32 v101, v53
        v_fma_mix_f32_e64_dpp v8, v64, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v64, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v64, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v64, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v51 :: v_dual_fmac_f32 v17, v51, v9
        v_dual_fmac_f32 v18, v12, v51 :: v_dual_fmac_f32 v19, v51, v13
        v_bfe_i32 v10, v62, 15, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v99, v100, v99
        v_and_or_b32 v99, v99, s86, v10
        v_perm_b32_e64_dpp v99, v99, v99, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v99, v99, v99, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v99
        v_perm_b32 v11, s93, s94, v99
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x22
        v_bfe_u32 v56, v56, v5, 8
        v_bfe_u32 v10, v63, v96, 3
        v_lshl_or_b32 v56, v10, 8, v56
        v_and_b32 v10, 4, v10
        v_add_u32 v100, v10, v95
        v_lshlrev_b32 v56, 2, v56
        v_and_b32 v56, s90, v56
        ds_load_b32 v99, v56
        v_fma_mix_f32_e64_dpp v8, v65, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v65, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v65, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v65, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v54 :: v_dual_fmac_f32 v17, v54, v9
        v_dual_fmac_f32 v18, v12, v54 :: v_dual_fmac_f32 v19, v54, v13
        v_bfe_i32 v10, v62, 31, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v101, v102, v101
        v_and_or_b32 v101, v101, s86, v10
        v_perm_b32_e64_dpp v101, v101, v101, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v101, v101, v101, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v101
        v_perm_b32 v11, s93, s94, v101
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v57, v57, v5, 8
        v_bfe_u32 v10, v63, v97, 3
        v_lshl_or_b32 v57, v10, 8, v57
        v_and_b32 v10, 4, v10
        v_add_u32 v102, v10, v95
        v_lshlrev_b32 v57, 2, v57
        v_and_b32 v57, s90, v57
        ds_load_b32 v101, v57
        v_fma_mix_f32_e64_dpp v8, v65, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v65, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v65, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v65, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v55 :: v_dual_fmac_f32 v17, v55, v9
        v_dual_fmac_f32 v18, v12, v55 :: v_dual_fmac_f32 v19, v55, v13
        v_bfe_i32 v10, v63, 15, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v99, v100, v99
        v_and_or_b32 v99, v99, s86, v10
        v_perm_b32_e64_dpp v99, v99, v99, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v99, v99, v99, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v99
        v_perm_b32 v11, s93, s94, v99
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v65, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v65, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v65, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v65, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x21
        v_dual_fmac_f32 v16, v8, v58 :: v_dual_fmac_f32 v17, v58, v9
        v_dual_fmac_f32 v18, v12, v58 :: v_dual_fmac_f32 v19, v58, v13
        v_bfe_i32 v10, v63, 31, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshrrev_b32 v101, v102, v101
        v_and_or_b32 v101, v101, s86, v10
        v_perm_b32_e64_dpp v101, v101, v101, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v101, v101, v101, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v101
        v_perm_b32 v11, s93, s94, v101
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v65, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v65, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v65, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v65, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v59 :: v_dual_fmac_f32 v17, v59, v9
        v_dual_fmac_f32 v18, v12, v59 :: v_dual_fmac_f32 v19, v59, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend19x1
        global_load_ushort v64, v3, s[4:5] offset:200
        global_load_ushort v65, v92, s[4:5] offset:234
        global_load_ushort v66, v92, s[4:5] offset:242
        global_load_dwordx4 v[60:63], v2, s[4:5] offset:234
        global_load_dwordx2 v[44:45], v2, s[4:5] offset:202
        global_load_dword v46, v1, s[6:7] offset:4096
        global_load_dword v47, v1, s[6:7] offset:4224
        global_load_dwordx2 v[48:49], v2, s[4:5] offset:210
        global_load_dword v50, v1, s[6:7] offset:4352
        global_load_dword v51, v1, s[6:7] offset:4480
        global_load_dwordx2 v[52:53], v2, s[4:5] offset:218
        global_load_dword v54, v1, s[6:7] offset:4608
        global_load_dword v55, v1, s[6:7] offset:4736
        global_load_dwordx2 v[56:57], v2, s[4:5] offset:226
        global_load_dword v58, v1, s[6:7] offset:4864
        global_load_dword v59, v1, s[6:7] offset:4992
.Lslot19x2:
        s_wait_loadcnt 0x2c
        v_bfe_u32 v10, v89, 12, 3
        v_lshl_or_b32 v10, v10, 1, 1
        v_bfe_u32 v89, v90, 12, 3
        v_lshl_or_b32 v89, v89, 1, 1
        v_cvt_f32_i32 v89, v89
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v89, v88, v89, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v88, v88, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x2b
        v_bfe_u32 v68, v68, v5, 8
        v_bfe_u32 v10, v84, v96, 3
        v_lshl_or_b32 v68, v10, 8, v68
        v_and_b32 v10, 4, v10
        v_add_u32 v100, v10, v95
        v_lshlrev_b32 v68, 2, v68
        v_and_b32 v68, s90, v68
        ds_load_b32 v99, v68
        v_bfe_u32 v69, v69, v5, 8
        v_bfe_u32 v10, v84, v97, 3
        v_lshl_or_b32 v69, v10, 8, v69
        v_and_b32 v10, 4, v10
        v_add_u32 v102, v10, v95
        v_lshlrev_b32 v69, 2, v69
        v_and_b32 v69, s90, v69
        ds_load_b32 v101, v69
        v_bfe_i32 v10, v84, 15, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v99, v100, v99
        v_and_or_b32 v99, v99, s86, v10
        v_perm_b32_e64_dpp v99, v99, v99, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v99, v99, v99, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v99
        v_perm_b32 v11, s93, s94, v99
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x28
        v_bfe_u32 v72, v72, v5, 8
        v_bfe_u32 v10, v85, v96, 3
        v_lshl_or_b32 v72, v10, 8, v72
        v_and_b32 v10, 4, v10
        v_add_u32 v100, v10, v95
        v_lshlrev_b32 v72, 2, v72
        v_and_b32 v72, s90, v72
        ds_load_b32 v99, v72
        v_fma_mix_f32_e64_dpp v8, v88, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v88, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v88, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v88, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v70 :: v_dual_fmac_f32 v17, v70, v9
        v_dual_fmac_f32 v18, v12, v70 :: v_dual_fmac_f32 v19, v70, v13
        v_bfe_i32 v10, v84, 31, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v101, v102, v101
        v_and_or_b32 v101, v101, s86, v10
        v_perm_b32_e64_dpp v101, v101, v101, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v101, v101, v101, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v101
        v_perm_b32 v11, s93, s94, v101
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v73, v73, v5, 8
        v_bfe_u32 v10, v85, v97, 3
        v_lshl_or_b32 v73, v10, 8, v73
        v_and_b32 v10, 4, v10
        v_add_u32 v102, v10, v95
        v_lshlrev_b32 v73, 2, v73
        v_and_b32 v73, s90, v73
        ds_load_b32 v101, v73
        v_fma_mix_f32_e64_dpp v8, v88, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v88, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v88, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v88, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v71 :: v_dual_fmac_f32 v17, v71, v9
        v_dual_fmac_f32 v18, v12, v71 :: v_dual_fmac_f32 v19, v71, v13
        v_bfe_i32 v10, v85, 15, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v99, v100, v99
        v_and_or_b32 v99, v99, s86, v10
        v_perm_b32_e64_dpp v99, v99, v99, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v99, v99, v99, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v99
        v_perm_b32 v11, s93, s94, v99
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x25
        v_bfe_u32 v76, v76, v5, 8
        v_bfe_u32 v10, v86, v96, 3
        v_lshl_or_b32 v76, v10, 8, v76
        v_and_b32 v10, 4, v10
        v_add_u32 v100, v10, v95
        v_lshlrev_b32 v76, 2, v76
        v_and_b32 v76, s90, v76
        ds_load_b32 v99, v76
        v_fma_mix_f32_e64_dpp v8, v88, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v88, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v88, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v88, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v74 :: v_dual_fmac_f32 v17, v74, v9
        v_dual_fmac_f32 v18, v12, v74 :: v_dual_fmac_f32 v19, v74, v13
        v_bfe_i32 v10, v85, 31, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v101, v102, v101
        v_and_or_b32 v101, v101, s86, v10
        v_perm_b32_e64_dpp v101, v101, v101, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v101, v101, v101, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v101
        v_perm_b32 v11, s93, s94, v101
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v77, v77, v5, 8
        v_bfe_u32 v10, v86, v97, 3
        v_lshl_or_b32 v77, v10, 8, v77
        v_and_b32 v10, 4, v10
        v_add_u32 v102, v10, v95
        v_lshlrev_b32 v77, 2, v77
        v_and_b32 v77, s90, v77
        ds_load_b32 v101, v77
        v_fma_mix_f32_e64_dpp v8, v88, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v88, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v88, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v88, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v75 :: v_dual_fmac_f32 v17, v75, v9
        v_dual_fmac_f32 v18, v12, v75 :: v_dual_fmac_f32 v19, v75, v13
        v_bfe_i32 v10, v86, 15, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v99, v100, v99
        v_and_or_b32 v99, v99, s86, v10
        v_perm_b32_e64_dpp v99, v99, v99, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v99, v99, v99, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v99
        v_perm_b32 v11, s93, s94, v99
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        s_wait_loadcnt 0x22
        v_bfe_u32 v80, v80, v5, 8
        v_bfe_u32 v10, v87, v96, 3
        v_lshl_or_b32 v80, v10, 8, v80
        v_and_b32 v10, 4, v10
        v_add_u32 v100, v10, v95
        v_lshlrev_b32 v80, 2, v80
        v_and_b32 v80, s90, v80
        ds_load_b32 v99, v80
        v_fma_mix_f32_e64_dpp v8, v89, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v89, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v89, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v89, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v78 :: v_dual_fmac_f32 v17, v78, v9
        v_dual_fmac_f32 v18, v12, v78 :: v_dual_fmac_f32 v19, v78, v13
        v_bfe_i32 v10, v86, 31, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v101, v102, v101
        v_and_or_b32 v101, v101, s86, v10
        v_perm_b32_e64_dpp v101, v101, v101, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v101, v101, v101, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v101
        v_perm_b32 v11, s93, s94, v101
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_bfe_u32 v81, v81, v5, 8
        v_bfe_u32 v10, v87, v97, 3
        v_lshl_or_b32 v81, v10, 8, v81
        v_and_b32 v10, 4, v10
        v_add_u32 v102, v10, v95
        v_lshlrev_b32 v81, 2, v81
        v_and_b32 v81, s90, v81
        ds_load_b32 v101, v81
        v_fma_mix_f32_e64_dpp v8, v89, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v89, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v89, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v89, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v8, v79 :: v_dual_fmac_f32 v17, v79, v9
        v_dual_fmac_f32 v18, v12, v79 :: v_dual_fmac_f32 v19, v79, v13
        v_bfe_i32 v10, v87, 15, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x1
        v_lshrrev_b32 v99, v100, v99
        v_and_or_b32 v99, v99, s86, v10
        v_perm_b32_e64_dpp v99, v99, v99, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v99, v99, v99, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v99
        v_perm_b32 v11, s93, s94, v99
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v89, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v89, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v89, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v89, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x21
        v_dual_fmac_f32 v16, v8, v82 :: v_dual_fmac_f32 v17, v82, v9
        v_dual_fmac_f32 v18, v12, v82 :: v_dual_fmac_f32 v19, v82, v13
        v_bfe_i32 v10, v87, 31, 1
        v_and_b32 v10, s85, v10
        s_wait_dscnt 0x0
        v_lshrrev_b32 v101, v102, v101
        v_and_or_b32 v101, v101, s86, v10
        v_perm_b32_e64_dpp v101, v101, v101, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v101, v101, v101, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v10, s91, s92, v101
        v_perm_b32 v11, s93, s94, v101
        v_perm_b32 v14, v10, v11, s88
        v_perm_b32 v15, v10, v11, s89
        v_fma_mix_f32_e64_dpp v8, v89, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v89, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v89, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v89, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v83 :: v_dual_fmac_f32 v17, v83, v9
        v_dual_fmac_f32 v18, v12, v83 :: v_dual_fmac_f32 v19, v83, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend19x2
        global_load_ushort v88, v3, s[4:5] offset:250
        global_load_ushort v89, v92, s[4:5] offset:284
        global_load_ushort v90, v92, s[4:5] offset:292
        global_load_dwordx4 v[84:87], v2, s[4:5] offset:284
        global_load_dwordx2 v[68:69], v2, s[4:5] offset:252
        global_load_dword v70, v1, s[6:7] offset:5120
        global_load_dword v71, v1, s[6:7] offset:5248
        global_load_dwordx2 v[72:73], v2, s[4:5] offset:260
        global_load_dword v74, v1, s[6:7] offset:5376
        global_load_dword v75, v1, s[6:7] offset:5504
        global_load_dwordx2 v[76:77], v2, s[4:5] offset:268
        global_load_dword v78, v1, s[6:7] offset:5632
        global_load_dword v79, v1, s[6:7] offset:5760
        global_load_dwordx2 v[80:81], v2, s[4:5] offset:276
        global_load_dword v82, v1, s[6:7] offset:5888
        global_load_dword v83, v1, s[6:7] offset:6016
        v_add_u32 v1, 3072, v1
        v_add_u32 v2, 150, v2
        v_add_u32 v3, 150, v3
        v_add_u32 v92, 150, v92
        s_branch .Lslot19x0
.Lend19x0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot19x1
.Lend19x1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot19x2
.Lend19x2:
.Lshort19:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot19x0
.Ltype23:
        s_mul_i32 s15, s10, 136
        s_mul_i32 s14, s15, s12
        s_lshl_b32 s14, s14, 2
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_and_b32 v10, 3, v0
        v_mul_u32_u24 v2, s15, v10
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s15, v3
        v_lshrrev_b32 v11, 3, v0
        v_and_b32 v14, 4, v0
        v_and_b32 v11, 12, v0
        v_and_b32 v15, 16, v0
        v_add3_u32 v2, v2, v11, v15
        v_lshrrev_b32 v5, 2, v15
        v_lshlrev_b32 v86, 2, v10
        v_lshlrev_b32 v83, 1, v10
        s_mov_b32 s84, 0x0f0f0f0f
        s_mov_b32 s85, 0x64646464
        s_mov_b32 s86, 0x04010400
        s_mov_b32 s87, 0x04030402
        s_mov_b32 s88, 0xe480e480
        s_mov_b32 s89, 0x08080808
        s_mov_b32 s90, 0x3f2d18fe
        s_mov_b32 s91, 0x8995a24f
        s_mov_b32 s92, 0x59668d81
        s_mov_b32 s93, 0x0e263ab5
        global_load_dwordx2 v[36:37], v3, s[4:5]
        global_load_dword v20, v2, s[4:5] offset:8
        global_load_dword v22, v1, s[6:7]
        global_load_dword v23, v1, s[6:7] offset:128
        global_load_dword v21, v2, s[4:5] offset:40
        global_load_dword v26, v1, s[6:7] offset:256
        global_load_dword v27, v1, s[6:7] offset:384
        global_load_dword v24, v2, s[4:5] offset:72
        global_load_dword v30, v1, s[6:7] offset:512
        global_load_dword v31, v1, s[6:7] offset:640
        global_load_dword v25, v2, s[4:5] offset:104
        global_load_dword v34, v1, s[6:7] offset:768
        global_load_dword v35, v1, s[6:7] offset:896
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lshort23
        global_load_dwordx2 v[56:57], v3, s[4:5] offset:136
        global_load_dword v40, v2, s[4:5] offset:144
        global_load_dword v42, v1, s[6:7] offset:1024
        global_load_dword v43, v1, s[6:7] offset:1152
        global_load_dword v41, v2, s[4:5] offset:176
        global_load_dword v46, v1, s[6:7] offset:1280
        global_load_dword v47, v1, s[6:7] offset:1408
        global_load_dword v44, v2, s[4:5] offset:208
        global_load_dword v50, v1, s[6:7] offset:1536
        global_load_dword v51, v1, s[6:7] offset:1664
        global_load_dword v45, v2, s[4:5] offset:240
        global_load_dword v54, v1, s[6:7] offset:1792
        global_load_dword v55, v1, s[6:7] offset:1920
        s_cmp_eq_u32 s10, 2
        s_cbranch_scc1 .Lshort23
        global_load_dwordx2 v[76:77], v3, s[4:5] offset:272
        global_load_dword v60, v2, s[4:5] offset:280
        global_load_dword v62, v1, s[6:7] offset:2048
        global_load_dword v63, v1, s[6:7] offset:2176
        global_load_dword v61, v2, s[4:5] offset:312
        global_load_dword v66, v1, s[6:7] offset:2304
        global_load_dword v67, v1, s[6:7] offset:2432
        global_load_dword v64, v2, s[4:5] offset:344
        global_load_dword v70, v1, s[6:7] offset:2560
        global_load_dword v71, v1, s[6:7] offset:2688
        global_load_dword v65, v2, s[4:5] offset:376
        global_load_dword v74, v1, s[6:7] offset:2816
        global_load_dword v75, v1, s[6:7] offset:2944
.Lslot23x0:
        s_wait_loadcnt 0x26
        v_lshrrev_b32 v11, v86, v37
        v_lshrrev_b32 v10, v83, v36
        v_bfe_u32 v14, v10, 16, 2
        v_bfe_u32 v15, v10, 24, 2
        v_and_b32 v10, 15, v11
        v_bfe_u32 v37, v11, 16, 4
        v_lshl_or_b32 v10, v14, 4, v10
        v_lshl_or_b32 v37, v15, 4, v37
        v_subrev_u32 v10, 32, v10
        v_subrev_u32 v37, 32, v37
        v_cvt_f32_i32 v37, v37
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v37, v36, v37, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v36, v36, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x25
        v_perm_b32_e64_dpp v20, v20, v20, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v20, v20, v20, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v20, s76, s77
        v_cndmask_b32 v11, v20, v10, s78
        v_cndmask_b32 v20, v10, v20, s78
        v_lshrrev_b32 v88, v5, v11
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v36, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v36, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v36, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v36, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v22 :: v_dual_fmac_f32 v17, v22, v9
        v_dual_fmac_f32 v18, v12, v22 :: v_dual_fmac_f32 v19, v22, v13
        v_lshrrev_b32 v88, v5, v20
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v36, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v36, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v36, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v36, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v23 :: v_dual_fmac_f32 v17, v23, v9
        v_dual_fmac_f32 v18, v12, v23 :: v_dual_fmac_f32 v19, v23, v13
        s_wait_loadcnt 0x22
        v_perm_b32_e64_dpp v21, v21, v21, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v21, v21, v21, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v21, s76, s77
        v_cndmask_b32 v11, v21, v10, s78
        v_cndmask_b32 v21, v10, v21, s78
        v_lshrrev_b32 v88, v5, v11
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v36, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v36, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v36, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v36, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x21
        v_dual_fmac_f32 v16, v8, v26 :: v_dual_fmac_f32 v17, v26, v9
        v_dual_fmac_f32 v18, v12, v26 :: v_dual_fmac_f32 v19, v26, v13
        v_lshrrev_b32 v88, v5, v21
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v36, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v36, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v36, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v36, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v27 :: v_dual_fmac_f32 v17, v27, v9
        v_dual_fmac_f32 v18, v12, v27 :: v_dual_fmac_f32 v19, v27, v13
        s_wait_loadcnt 0x1f
        v_perm_b32_e64_dpp v24, v24, v24, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v24, v24, v24, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v24, s76, s77
        v_cndmask_b32 v11, v24, v10, s78
        v_cndmask_b32 v24, v10, v24, s78
        v_lshrrev_b32 v88, v5, v11
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v37, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1e
        v_dual_fmac_f32 v16, v8, v30 :: v_dual_fmac_f32 v17, v30, v9
        v_dual_fmac_f32 v18, v12, v30 :: v_dual_fmac_f32 v19, v30, v13
        v_lshrrev_b32 v88, v5, v24
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v37, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1d
        v_dual_fmac_f32 v16, v8, v31 :: v_dual_fmac_f32 v17, v31, v9
        v_dual_fmac_f32 v18, v12, v31 :: v_dual_fmac_f32 v19, v31, v13
        s_wait_loadcnt 0x1c
        v_perm_b32_e64_dpp v25, v25, v25, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v25, v25, v25, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v25, s76, s77
        v_cndmask_b32 v11, v25, v10, s78
        v_cndmask_b32 v25, v10, v25, s78
        v_lshrrev_b32 v88, v5, v11
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v37, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1b
        v_dual_fmac_f32 v16, v8, v34 :: v_dual_fmac_f32 v17, v34, v9
        v_dual_fmac_f32 v18, v12, v34 :: v_dual_fmac_f32 v19, v34, v13
        v_lshrrev_b32 v88, v5, v25
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v37, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v37, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v37, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v37, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1a
        v_dual_fmac_f32 v16, v8, v35 :: v_dual_fmac_f32 v17, v35, v9
        v_dual_fmac_f32 v18, v12, v35 :: v_dual_fmac_f32 v19, v35, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend23x0
        global_load_dwordx2 v[36:37], v3, s[4:5] offset:408
        global_load_dword v20, v2, s[4:5] offset:416
        global_load_dword v22, v1, s[6:7] offset:3072
        global_load_dword v23, v1, s[6:7] offset:3200
        global_load_dword v21, v2, s[4:5] offset:448
        global_load_dword v26, v1, s[6:7] offset:3328
        global_load_dword v27, v1, s[6:7] offset:3456
        global_load_dword v24, v2, s[4:5] offset:480
        global_load_dword v30, v1, s[6:7] offset:3584
        global_load_dword v31, v1, s[6:7] offset:3712
        global_load_dword v25, v2, s[4:5] offset:512
        global_load_dword v34, v1, s[6:7] offset:3840
        global_load_dword v35, v1, s[6:7] offset:3968
.Lslot23x1:
        s_wait_loadcnt 0x26
        v_lshrrev_b32 v11, v86, v57
        v_lshrrev_b32 v10, v83, v56
        v_bfe_u32 v14, v10, 16, 2
        v_bfe_u32 v15, v10, 24, 2
        v_and_b32 v10, 15, v11
        v_bfe_u32 v57, v11, 16, 4
        v_lshl_or_b32 v10, v14, 4, v10
        v_lshl_or_b32 v57, v15, 4, v57
        v_subrev_u32 v10, 32, v10
        v_subrev_u32 v57, 32, v57
        v_cvt_f32_i32 v57, v57
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v57, v56, v57, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v56, v56, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x25
        v_perm_b32_e64_dpp v40, v40, v40, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v40, v40, v40, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v40, s76, s77
        v_cndmask_b32 v11, v40, v10, s78
        v_cndmask_b32 v40, v10, v40, s78
        v_lshrrev_b32 v88, v5, v11
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v56, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v56, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v56, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v56, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v42 :: v_dual_fmac_f32 v17, v42, v9
        v_dual_fmac_f32 v18, v12, v42 :: v_dual_fmac_f32 v19, v42, v13
        v_lshrrev_b32 v88, v5, v40
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v56, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v56, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v56, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v56, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v43 :: v_dual_fmac_f32 v17, v43, v9
        v_dual_fmac_f32 v18, v12, v43 :: v_dual_fmac_f32 v19, v43, v13
        s_wait_loadcnt 0x22
        v_perm_b32_e64_dpp v41, v41, v41, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v41, v41, v41, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v41, s76, s77
        v_cndmask_b32 v11, v41, v10, s78
        v_cndmask_b32 v41, v10, v41, s78
        v_lshrrev_b32 v88, v5, v11
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v56, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v56, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v56, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v56, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x21
        v_dual_fmac_f32 v16, v8, v46 :: v_dual_fmac_f32 v17, v46, v9
        v_dual_fmac_f32 v18, v12, v46 :: v_dual_fmac_f32 v19, v46, v13
        v_lshrrev_b32 v88, v5, v41
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v56, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v56, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v56, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v56, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v47 :: v_dual_fmac_f32 v17, v47, v9
        v_dual_fmac_f32 v18, v12, v47 :: v_dual_fmac_f32 v19, v47, v13
        s_wait_loadcnt 0x1f
        v_perm_b32_e64_dpp v44, v44, v44, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v44, v44, v44, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v44, s76, s77
        v_cndmask_b32 v11, v44, v10, s78
        v_cndmask_b32 v44, v10, v44, s78
        v_lshrrev_b32 v88, v5, v11
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v57, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1e
        v_dual_fmac_f32 v16, v8, v50 :: v_dual_fmac_f32 v17, v50, v9
        v_dual_fmac_f32 v18, v12, v50 :: v_dual_fmac_f32 v19, v50, v13
        v_lshrrev_b32 v88, v5, v44
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v57, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1d
        v_dual_fmac_f32 v16, v8, v51 :: v_dual_fmac_f32 v17, v51, v9
        v_dual_fmac_f32 v18, v12, v51 :: v_dual_fmac_f32 v19, v51, v13
        s_wait_loadcnt 0x1c
        v_perm_b32_e64_dpp v45, v45, v45, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v45, v45, v45, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v45, s76, s77
        v_cndmask_b32 v11, v45, v10, s78
        v_cndmask_b32 v45, v10, v45, s78
        v_lshrrev_b32 v88, v5, v11
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v57, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1b
        v_dual_fmac_f32 v16, v8, v54 :: v_dual_fmac_f32 v17, v54, v9
        v_dual_fmac_f32 v18, v12, v54 :: v_dual_fmac_f32 v19, v54, v13
        v_lshrrev_b32 v88, v5, v45
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v57, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v57, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v57, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v57, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1a
        v_dual_fmac_f32 v16, v8, v55 :: v_dual_fmac_f32 v17, v55, v9
        v_dual_fmac_f32 v18, v12, v55 :: v_dual_fmac_f32 v19, v55, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend23x1
        global_load_dwordx2 v[56:57], v3, s[4:5] offset:544
        global_load_dword v40, v2, s[4:5] offset:552
        global_load_dword v42, v1, s[6:7] offset:4096
        global_load_dword v43, v1, s[6:7] offset:4224
        global_load_dword v41, v2, s[4:5] offset:584
        global_load_dword v46, v1, s[6:7] offset:4352
        global_load_dword v47, v1, s[6:7] offset:4480
        global_load_dword v44, v2, s[4:5] offset:616
        global_load_dword v50, v1, s[6:7] offset:4608
        global_load_dword v51, v1, s[6:7] offset:4736
        global_load_dword v45, v2, s[4:5] offset:648
        global_load_dword v54, v1, s[6:7] offset:4864
        global_load_dword v55, v1, s[6:7] offset:4992
.Lslot23x2:
        s_wait_loadcnt 0x26
        v_lshrrev_b32 v11, v86, v77
        v_lshrrev_b32 v10, v83, v76
        v_bfe_u32 v14, v10, 16, 2
        v_bfe_u32 v15, v10, 24, 2
        v_and_b32 v10, 15, v11
        v_bfe_u32 v77, v11, 16, 4
        v_lshl_or_b32 v10, v14, 4, v10
        v_lshl_or_b32 v77, v15, 4, v77
        v_subrev_u32 v10, 32, v10
        v_subrev_u32 v77, 32, v77
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v10, v10
        v_fma_mix_f32 v77, v76, v77, v4 op_sel_hi:[1,0,0]
        v_fma_mix_f32 v76, v76, v10, v4 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x25
        v_perm_b32_e64_dpp v60, v60, v60, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v60, v60, v60, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v60, s76, s77
        v_cndmask_b32 v11, v60, v10, s78
        v_cndmask_b32 v60, v10, v60, s78
        v_lshrrev_b32 v88, v5, v11
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v8, v62 :: v_dual_fmac_f32 v17, v62, v9
        v_dual_fmac_f32 v18, v12, v62 :: v_dual_fmac_f32 v19, v62, v13
        v_lshrrev_b32 v88, v5, v60
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x23
        v_dual_fmac_f32 v16, v8, v63 :: v_dual_fmac_f32 v17, v63, v9
        v_dual_fmac_f32 v18, v12, v63 :: v_dual_fmac_f32 v19, v63, v13
        s_wait_loadcnt 0x22
        v_perm_b32_e64_dpp v61, v61, v61, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v61, v61, v61, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v61, s76, s77
        v_cndmask_b32 v11, v61, v10, s78
        v_cndmask_b32 v61, v10, v61, s78
        v_lshrrev_b32 v88, v5, v11
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x21
        v_dual_fmac_f32 v16, v8, v66 :: v_dual_fmac_f32 v17, v66, v9
        v_dual_fmac_f32 v18, v12, v66 :: v_dual_fmac_f32 v19, v66, v13
        v_lshrrev_b32 v88, v5, v61
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v76, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v76, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v76, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v76, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v67 :: v_dual_fmac_f32 v17, v67, v9
        v_dual_fmac_f32 v18, v12, v67 :: v_dual_fmac_f32 v19, v67, v13
        s_wait_loadcnt 0x1f
        v_perm_b32_e64_dpp v64, v64, v64, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v64, v64, v64, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v64, s76, s77
        v_cndmask_b32 v11, v64, v10, s78
        v_cndmask_b32 v64, v10, v64, s78
        v_lshrrev_b32 v88, v5, v11
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:0 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:4 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:8 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:12 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1e
        v_dual_fmac_f32 v16, v8, v70 :: v_dual_fmac_f32 v17, v70, v9
        v_dual_fmac_f32 v18, v12, v70 :: v_dual_fmac_f32 v19, v70, v13
        v_lshrrev_b32 v88, v5, v64
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:1 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:5 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:9 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1d
        v_dual_fmac_f32 v16, v8, v71 :: v_dual_fmac_f32 v17, v71, v9
        v_dual_fmac_f32 v18, v12, v71 :: v_dual_fmac_f32 v19, v71, v13
        s_wait_loadcnt 0x1c
        v_perm_b32_e64_dpp v65, v65, v65, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32_e64_dpp v65, v65, v65, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v10, v65, s76, s77
        v_cndmask_b32 v11, v65, v10, s78
        v_cndmask_b32 v65, v10, v65, s78
        v_lshrrev_b32 v88, v5, v11
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:2 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:6 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:10 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1b
        v_dual_fmac_f32 v16, v8, v74 :: v_dual_fmac_f32 v17, v74, v9
        v_dual_fmac_f32 v18, v12, v74 :: v_dual_fmac_f32 v19, v74, v13
        v_lshrrev_b32 v88, v5, v65
        v_and_b32 v88, s84, v88
        v_perm_b32 v87, s91, s90, v88
        v_xor_b32 v88, s89, v88
        v_perm_b32 v88, s93, s92, v88
        v_xor_b32 v88, v88, v87
        v_perm_b32 v14, s85, v88, s86
        v_pk_add_f16 v14, v14, s88
        v_perm_b32 v15, s85, v88, s87
        v_pk_add_f16 v15, v15, s88
        v_fma_mix_f32_e64_dpp v8, v77, v14, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:3 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v9, v77, v14, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:7 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v12, v77, v15, v4 op_sel:[0,0,0] op_sel_hi:[0,1,0] row_share:11 row_mask:0xf bank_mask:0xf
        v_fma_mix_f32_e64_dpp v13, v77, v15, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0] row_share:15 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x1a
        v_dual_fmac_f32 v16, v8, v75 :: v_dual_fmac_f32 v17, v75, v9
        v_dual_fmac_f32 v18, v12, v75 :: v_dual_fmac_f32 v19, v75, v13
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lend23x2
        global_load_dwordx2 v[76:77], v3, s[4:5] offset:680
        global_load_dword v60, v2, s[4:5] offset:688
        global_load_dword v62, v1, s[6:7] offset:5120
        global_load_dword v63, v1, s[6:7] offset:5248
        global_load_dword v61, v2, s[4:5] offset:720
        global_load_dword v66, v1, s[6:7] offset:5376
        global_load_dword v67, v1, s[6:7] offset:5504
        global_load_dword v64, v2, s[4:5] offset:752
        global_load_dword v70, v1, s[6:7] offset:5632
        global_load_dword v71, v1, s[6:7] offset:5760
        global_load_dword v65, v2, s[4:5] offset:784
        global_load_dword v74, v1, s[6:7] offset:5888
        global_load_dword v75, v1, s[6:7] offset:6016
        v_add_u32 v1, 3072, v1
        v_add_u32 v2, 408, v2
        v_add_u32 v3, 408, v3
        s_branch .Lslot23x0
.Lend23x0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot23x1
.Lend23x1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot23x2
.Lend23x2:
.Lshort23:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lslot23x0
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
