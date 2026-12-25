// =============================================================================
// File: stream_product_bf16_gfx1201_v1.s
// Description: Project-owned gfx1201 BF16 matrix product over f32 rows (Flash-Next stream engine, TF-P02-138 F3b): one wave an output row over tiles of four tokens, each lane's eight-element steps in ascending k by fused multiply-adds, the 32 lane partials added in lane order; a row's bits are its own in any batch.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj stream_product_bf16_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] y, s[6:7] W, s[8:9] x, s10 O, s11 K, s12 T, s13 x stride, s14 y stride,
        // s15 token groups, s16 their magic
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dword s16, s[0:1], 0x30
        s_wait_kmcnt 0x0
        s_mov_b32 s17, ttmp9
        s_mul_hi_u32 s18, s17, s16
        s_mul_i32 s19, s18, s15
        s_sub_u32 s19, s17, s19
        s_cmp_ge_u32 s19, s15
        s_cbranch_scc0 .Lp_split
        s_add_u32 s18, s18, 1
        s_sub_u32 s19, s19, s15
.Lp_split:
        v_lshrrev_b32 v9, 5, v0
        v_readfirstlane_b32 s20, v9
        v_and_b32 v1, 31, v0
        s_lshl_b32 s21, s18, 3
        s_add_u32 s21, s21, s20
        s_cmp_ge_u32 s21, s10
        s_cbranch_scc1 .Lp_end
        // the weight row's base: W + 2 o K
        s_mul_i32 s24, s21, s11
        s_mul_hi_u32 s25, s21, s11
        s_add_u32 s24, s24, s24
        s_addc_u32 s25, s25, s25
        s_add_u32 s24, s24, s6
        s_addc_u32 s25, s25, s7
        s_lshr_b32 s26, s11, 8
        s_lshl_b32 s22, s19, 4
        s_mov_b32 s23, s22
        s_sub_u32 s28, s12, 1
        // this wave's corner of the local memory, and its lanes' slots in it
        s_lshl_b32 s29, s20, 9
        v_lshlrev_b32 v7, 2, v1
        v_add_u32 v7, s29, v7
        v_lshlrev_b32 v8, 7, v1
        v_add_u32 v8, s29, v8
.Lp_sub:
        s_cmp_ge_u32 s23, s12
        s_cbranch_scc1 .Lp_end
        v_lshlrev_b32 v2, 4, v1
        v_lshlrev_b32 v9, 5, v1
        // token 0 of the sub-tile, the last token standing in past T
        s_add_u32 s30, s23, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_mul_i32 s30, s30, s13
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 2
        s_wait_alu 0xfffe
        v_add_u32 v3, s30, v9
        v_mov_b32 v10, 0
        // token 1 of the sub-tile, the last token standing in past T
        s_add_u32 s30, s23, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_mul_i32 s30, s30, s13
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 2
        s_wait_alu 0xfffe
        v_add_u32 v4, s30, v9
        v_mov_b32 v11, 0
        // token 2 of the sub-tile, the last token standing in past T
        s_add_u32 s30, s23, 2
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_mul_i32 s30, s30, s13
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 2
        s_wait_alu 0xfffe
        v_add_u32 v5, s30, v9
        v_mov_b32 v12, 0
        // token 3 of the sub-tile, the last token standing in past T
        s_add_u32 s30, s23, 3
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_mul_i32 s30, s30, s13
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 2
        s_wait_alu 0xfffe
        v_add_u32 v6, s30, v9
        v_mov_b32 v13, 0
        s_mov_b32 s27, 0
        // two steps in flight while two remain (their products added in step order), then one
.Lp_step:
        s_add_u32 s30, s27, 2
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s30, s26
        s_cbranch_scc1 .Lp_single
        global_load_dwordx4 v[20:23], v2, s[24:25] offset:0
        global_load_dwordx4 v[24:27], v3, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v3, s[8:9] offset:16
        global_load_dwordx4 v[32:35], v4, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v4, s[8:9] offset:16
        global_load_dwordx4 v[40:43], v5, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v5, s[8:9] offset:16
        global_load_dwordx4 v[48:51], v6, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v6, s[8:9] offset:16
        global_load_dwordx4 v[64:67], v2, s[24:25] offset:512
        global_load_dwordx4 v[68:71], v3, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v3, s[8:9] offset:1040
        global_load_dwordx4 v[76:79], v4, s[8:9] offset:1024
        global_load_dwordx4 v[80:83], v4, s[8:9] offset:1040
        global_load_dwordx4 v[84:87], v5, s[8:9] offset:1024
        global_load_dwordx4 v[88:91], v5, s[8:9] offset:1040
        global_load_dwordx4 v[92:95], v6, s[8:9] offset:1024
        global_load_dwordx4 v[96:99], v6, s[8:9] offset:1040
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v56, 16, v20
        v_and_b32 v57, 0xffff0000, v20
        v_lshlrev_b32 v58, 16, v21
        v_and_b32 v59, 0xffff0000, v21
        v_lshlrev_b32 v60, 16, v22
        v_and_b32 v61, 0xffff0000, v22
        v_lshlrev_b32 v62, 16, v23
        v_and_b32 v63, 0xffff0000, v23
        v_fmac_f32 v10, v56, v24
        v_fmac_f32 v10, v57, v25
        v_fmac_f32 v10, v58, v26
        v_fmac_f32 v10, v59, v27
        v_fmac_f32 v10, v60, v28
        v_fmac_f32 v10, v61, v29
        v_fmac_f32 v10, v62, v30
        v_fmac_f32 v10, v63, v31
        v_fmac_f32 v11, v56, v32
        v_fmac_f32 v11, v57, v33
        v_fmac_f32 v11, v58, v34
        v_fmac_f32 v11, v59, v35
        v_fmac_f32 v11, v60, v36
        v_fmac_f32 v11, v61, v37
        v_fmac_f32 v11, v62, v38
        v_fmac_f32 v11, v63, v39
        v_fmac_f32 v12, v56, v40
        v_fmac_f32 v12, v57, v41
        v_fmac_f32 v12, v58, v42
        v_fmac_f32 v12, v59, v43
        v_fmac_f32 v12, v60, v44
        v_fmac_f32 v12, v61, v45
        v_fmac_f32 v12, v62, v46
        v_fmac_f32 v12, v63, v47
        v_fmac_f32 v13, v56, v48
        v_fmac_f32 v13, v57, v49
        v_fmac_f32 v13, v58, v50
        v_fmac_f32 v13, v59, v51
        v_fmac_f32 v13, v60, v52
        v_fmac_f32 v13, v61, v53
        v_fmac_f32 v13, v62, v54
        v_fmac_f32 v13, v63, v55
        v_lshlrev_b32 v56, 16, v64
        v_and_b32 v57, 0xffff0000, v64
        v_lshlrev_b32 v58, 16, v65
        v_and_b32 v59, 0xffff0000, v65
        v_lshlrev_b32 v60, 16, v66
        v_and_b32 v61, 0xffff0000, v66
        v_lshlrev_b32 v62, 16, v67
        v_and_b32 v63, 0xffff0000, v67
        v_fmac_f32 v10, v56, v68
        v_fmac_f32 v10, v57, v69
        v_fmac_f32 v10, v58, v70
        v_fmac_f32 v10, v59, v71
        v_fmac_f32 v10, v60, v72
        v_fmac_f32 v10, v61, v73
        v_fmac_f32 v10, v62, v74
        v_fmac_f32 v10, v63, v75
        v_fmac_f32 v11, v56, v76
        v_fmac_f32 v11, v57, v77
        v_fmac_f32 v11, v58, v78
        v_fmac_f32 v11, v59, v79
        v_fmac_f32 v11, v60, v80
        v_fmac_f32 v11, v61, v81
        v_fmac_f32 v11, v62, v82
        v_fmac_f32 v11, v63, v83
        v_fmac_f32 v12, v56, v84
        v_fmac_f32 v12, v57, v85
        v_fmac_f32 v12, v58, v86
        v_fmac_f32 v12, v59, v87
        v_fmac_f32 v12, v60, v88
        v_fmac_f32 v12, v61, v89
        v_fmac_f32 v12, v62, v90
        v_fmac_f32 v12, v63, v91
        v_fmac_f32 v13, v56, v92
        v_fmac_f32 v13, v57, v93
        v_fmac_f32 v13, v58, v94
        v_fmac_f32 v13, v59, v95
        v_fmac_f32 v13, v60, v96
        v_fmac_f32 v13, v61, v97
        v_fmac_f32 v13, v62, v98
        v_fmac_f32 v13, v63, v99
        v_add_u32 v2, 1024, v2
        v_add_u32 v3, 2048, v3
        v_add_u32 v4, 2048, v4
        v_add_u32 v5, 2048, v5
        v_add_u32 v6, 2048, v6
        s_add_u32 s27, s27, 2
        s_branch .Lp_step
.Lp_single:
        s_cmp_lt_u32 s27, s26
        s_cbranch_scc0 .Lp_reduce
        global_load_dwordx4 v[20:23], v2, s[24:25]
        global_load_dwordx4 v[24:27], v3, s[8:9]
        global_load_dwordx4 v[28:31], v3, s[8:9] offset:16
        global_load_dwordx4 v[32:35], v4, s[8:9]
        global_load_dwordx4 v[36:39], v4, s[8:9] offset:16
        global_load_dwordx4 v[40:43], v5, s[8:9]
        global_load_dwordx4 v[44:47], v5, s[8:9] offset:16
        global_load_dwordx4 v[48:51], v6, s[8:9]
        global_load_dwordx4 v[52:55], v6, s[8:9] offset:16
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v56, 16, v20
        v_and_b32 v57, 0xffff0000, v20
        v_lshlrev_b32 v58, 16, v21
        v_and_b32 v59, 0xffff0000, v21
        v_lshlrev_b32 v60, 16, v22
        v_and_b32 v61, 0xffff0000, v22
        v_lshlrev_b32 v62, 16, v23
        v_and_b32 v63, 0xffff0000, v23
        v_fmac_f32 v10, v56, v24
        v_fmac_f32 v10, v57, v25
        v_fmac_f32 v10, v58, v26
        v_fmac_f32 v10, v59, v27
        v_fmac_f32 v10, v60, v28
        v_fmac_f32 v10, v61, v29
        v_fmac_f32 v10, v62, v30
        v_fmac_f32 v10, v63, v31
        v_fmac_f32 v11, v56, v32
        v_fmac_f32 v11, v57, v33
        v_fmac_f32 v11, v58, v34
        v_fmac_f32 v11, v59, v35
        v_fmac_f32 v11, v60, v36
        v_fmac_f32 v11, v61, v37
        v_fmac_f32 v11, v62, v38
        v_fmac_f32 v11, v63, v39
        v_fmac_f32 v12, v56, v40
        v_fmac_f32 v12, v57, v41
        v_fmac_f32 v12, v58, v42
        v_fmac_f32 v12, v59, v43
        v_fmac_f32 v12, v60, v44
        v_fmac_f32 v12, v61, v45
        v_fmac_f32 v12, v62, v46
        v_fmac_f32 v12, v63, v47
        v_fmac_f32 v13, v56, v48
        v_fmac_f32 v13, v57, v49
        v_fmac_f32 v13, v58, v50
        v_fmac_f32 v13, v59, v51
        v_fmac_f32 v13, v60, v52
        v_fmac_f32 v13, v61, v53
        v_fmac_f32 v13, v62, v54
        v_fmac_f32 v13, v63, v55
        v_add_u32 v2, 512, v2
        v_add_u32 v3, 1024, v3
        v_add_u32 v4, 1024, v4
        v_add_u32 v5, 1024, v5
        v_add_u32 v6, 1024, v6
        s_add_u32 s27, s27, 1
        s_branch .Lp_single
.Lp_reduce:
        // each token's lane partials, then lane j adds token j's 32 in lane order
        ds_store_b32 v7, v10 offset:0
        ds_store_b32 v7, v11 offset:128
        ds_store_b32 v7, v12 offset:256
        ds_store_b32 v7, v13 offset:384
        s_wait_dscnt 0x0
        v_cmp_gt_u32 vcc_lo, 4, v1
        s_and_saveexec_b32 s31, vcc_lo
        ds_load_b128 v[24:27], v8 offset:0
        ds_load_b128 v[28:31], v8 offset:16
        ds_load_b128 v[32:35], v8 offset:32
        ds_load_b128 v[36:39], v8 offset:48
        ds_load_b128 v[40:43], v8 offset:64
        ds_load_b128 v[44:47], v8 offset:80
        ds_load_b128 v[48:51], v8 offset:96
        ds_load_b128 v[52:55], v8 offset:112
        s_wait_dscnt 0x0
        v_mov_b32 v14, 0
        v_add_f32 v14, v14, v24
        v_add_f32 v14, v14, v25
        v_add_f32 v14, v14, v26
        v_add_f32 v14, v14, v27
        v_add_f32 v14, v14, v28
        v_add_f32 v14, v14, v29
        v_add_f32 v14, v14, v30
        v_add_f32 v14, v14, v31
        v_add_f32 v14, v14, v32
        v_add_f32 v14, v14, v33
        v_add_f32 v14, v14, v34
        v_add_f32 v14, v14, v35
        v_add_f32 v14, v14, v36
        v_add_f32 v14, v14, v37
        v_add_f32 v14, v14, v38
        v_add_f32 v14, v14, v39
        v_add_f32 v14, v14, v40
        v_add_f32 v14, v14, v41
        v_add_f32 v14, v14, v42
        v_add_f32 v14, v14, v43
        v_add_f32 v14, v14, v44
        v_add_f32 v14, v14, v45
        v_add_f32 v14, v14, v46
        v_add_f32 v14, v14, v47
        v_add_f32 v14, v14, v48
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32 v14, v14, v52
        v_add_f32 v14, v14, v53
        v_add_f32 v14, v14, v54
        v_add_f32 v14, v14, v55
        v_add_u32 v9, s23, v1
        v_cmp_gt_u32 vcc_lo, s12, v9
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_mul_lo_u32 v9, s14, v9
        v_add_u32 v9, s21, v9
        v_lshlrev_b32 v9, 2, v9
        global_store_dword v9, v14, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s31
        s_add_u32 s23, s23, 4
        s_add_u32 s30, s22, 16
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s23, s30
        s_cbranch_scc1 .Lp_sub
.Lp_end:
        s_endpgm
