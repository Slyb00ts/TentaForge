// =============================================================================
// File: nano_int16_mxfp4_live_gfx1201_v1.s
// Description: MXFP4 rows by the live columns of up to four Q16B32 token rows on the integer matrix unit, stored as FP32 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_int16_mxfp4_live_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_mov_b32 s60, 0x4b400000
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s24, ttmp9, s13
        s_cmp_eq_u32 s12, 1
        s_cselect_b32 s24, ttmp9, s24
        s_mul_i32 s25, s24, s12
        s_sub_u32 s25, ttmp9, s25
        s_cmp_eq_u32 s14, 0
        s_cselect_b32 s26, s24, s25
        s_cselect_b32 s27, s25, s24
        s_lshl_b32 s28, s26, 5
        s_add_u32 s10, s10, s28
        s_addc_u32 s11, s11, 0
        s_load_dwordx8 s[44:51], s[10:11], 0x0
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s49, 0
        s_cbranch_scc1 .Ldone
        s_lshl_b32 s28, s27, 5
        s_add_u32 s4, s4, s44
        s_addc_u32 s5, s5, s45
        s_add_u32 s4, s4, s28
        s_addc_u32 s5, s5, 0
        s_mul_i32 s30, s15, 1088
        s_mul_hi_u32 s31, s48, s30
        s_mul_i32 s41, s48, s30
        s_add_u32 s6, s6, s41
        s_addc_u32 s7, s7, s31
        s_lshl_b32 s28, s27, 8
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, s47
        s_add_u32 s8, s8, s28
        s_addc_u32 s9, s9, 0
        s_mov_b32 s61, 0x0f0f0f0f
        s_mov_b32 s62, 0x08080808
        s_mov_b32 s64, 0x030201ff
        s_mov_b32 s63, 0xf3f7f904
        s_mov_b32 s66, 0x0201ff00
        s_mov_b32 s65, 0x0b0705fc
        s_mov_b32 s100, 0x06040200
        s_mov_b32 s101, 0x07050301
        v_mov_b32 v8, s60
        v_mov_b32 v9, s60
        v_mov_b32 v10, s60
        v_mov_b32 v11, s60
        v_mov_b32 v12, s60
        v_mov_b32 v13, s60
        v_mov_b32 v14, s60
        v_mov_b32 v15, s60
        s_mul_i32 s28, s51, 4224
        s_add_u32 s18, s18, s28
        s_addc_u32 s19, s19, 0
        s_load_dwordx16 s[68:83], s[18:19], 4096
        s_load_dwordx16 s[84:99], s[18:19], 4160
        v_lshlrev_b32 v6, 4, v0
        global_load_dwordx4 v[64:67], v6, s[18:19] offset:0
        global_load_dwordx4 v[68:71], v6, s[18:19] offset:512
        global_load_dwordx4 v[72:75], v6, s[18:19] offset:1024
        global_load_dwordx4 v[76:79], v6, s[18:19] offset:1536
        global_load_dwordx4 v[80:83], v6, s[18:19] offset:2048
        global_load_dwordx4 v[84:87], v6, s[18:19] offset:2560
        global_load_dwordx4 v[88:91], v6, s[18:19] offset:3072
        global_load_dwordx4 v[92:95], v6, s[18:19] offset:3584
        s_wait_loadcnt 0x0
        s_wait_kmcnt 0x0
        ds_store_b128 v6, v[64:67] offset:0
        ds_store_b128 v6, v[68:71] offset:512
        ds_store_b128 v6, v[72:75] offset:1024
        ds_store_b128 v6, v[76:79] offset:1536
        ds_store_b128 v6, v[80:83] offset:2048
        ds_store_b128 v6, v[84:87] offset:2560
        ds_store_b128 v6, v[88:91] offset:3072
        ds_store_b128 v6, v[92:95] offset:3584
        v_and_b32 v7, 15, v0
        v_lshrrev_b32 v5, 4, v0
        v_mul_u32_u24 v1, 12288, v5
        v_lshl_add_u32 v1, v7, 1, v1
        v_mul_u32_u24 v2, 768, v5
        s_lshl_b32 s28, s27, 5
        s_add_u32 s28, s28, 1572864
        v_lshl_add_u32 v2, v7, 2, v2
        v_add_nc_u32 v2, s28, v2
        s_mov_b32 s58, 0x43800000
        s_mov_b32 s102, 0x76543210
        s_mov_b32 s103, 0xfedcba98
        v_mul_u32_u24 v7, 1088, v5
        s_lshl_b32 s28, s50, 2
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s28, v7
        s_lshl_b32 s28, s50, 4
        v_and_b32 v3, 3, v0
        v_lshl_add_u32 v7, v3, 4, v7
        v_bfe_u32 v3, v0, 2, 1
        v_lshl_add_u32 v3, v3, 9, v7
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s28, v3
        v_add_nc_u32 v3, 64, v3
        v_lshlrev_b32 v5, 3, v5
        v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0
        v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v19, 0
        v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v21, 0
        v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v23, 0
        v_dual_mov_b32 v24, 0 :: v_dual_mov_b32 v25, 0
        v_dual_mov_b32 v26, 0 :: v_dual_mov_b32 v27, 0
        v_dual_mov_b32 v28, 0 :: v_dual_mov_b32 v29, 0
        v_dual_mov_b32 v30, 0 :: v_dual_mov_b32 v31, 0
        // the lanes without a token of their block hold zeros
        v_dual_mov_b32 v96, 0 :: v_dual_mov_b32 v97, 0
        s_mov_b32 s52, 8
        v_dual_mov_b32 v108, 0 :: v_dual_mov_b32 v109, 0
        s_mov_b32 s53, 8
        v_dual_mov_b32 v120, 0 :: v_dual_mov_b32 v121, 0
        s_mov_b32 s54, 8
        v_dual_mov_b32 v132, 0 :: v_dual_mov_b32 v133, 0
        s_mov_b32 s55, 8
        v_dual_mov_b32 v144, 0 :: v_dual_mov_b32 v145, 0
        s_mov_b32 s56, 8
        v_dual_mov_b32 v156, 0 :: v_dual_mov_b32 v157, 0
        s_mov_b32 s57, 8
        // s20 the pair of blocks, s21 its step and s22 its steps, of what is asked for next
        s_mov_b32 s20, -1
        s_mov_b32 s21, 0
        s_mov_b32 s22, 0
        s_wait_dscnt 0
.Lturn:
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s22
        s_cbranch_scc1 .Lfound0
.Lseek0:
        s_add_u32 s20, s20, 1
        s_cmp_ge_u32 s20, 64
        s_cbranch_scc1 .Lover0
        s_lshl_b32 s38, s20, 1
        s_lshr_b32 m0, s38, 2
        s_lshl_b32 s36, s38, 3
        s_movrels_b32 s22, s68
        s_wait_alu 0xfffe
        s_lshr_b32 s22, s22, s36
        s_bfe_u32 s36, s22, 0x80008
        s_and_b32 s22, s22, 0xff
        s_wait_alu 0xfffe
        s_max_u32 s22, s22, s36
        s_cmp_eq_u32 s22, 0
        s_cbranch_scc1 .Lseek0
        s_mov_b32 s21, 0
.Lfound0:
        s_cmp_eq_u32 s21, 0
        s_cselect_b32 s59, 3, 1
        s_add_u32 s36, s21, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, s22
        s_cselect_b32 s36, 4, 0
        s_wait_alu 0xfffe
        s_or_b32 s59, s59, s36
        s_mov_b32 s37, -1
        s_branch .Lasked0
.Lover0:
        s_mov_b32 s59, 0
        s_mov_b32 s37, 0
        s_mov_b32 s21, 0
        s_mov_b32 s22, 0
.Lasked0:
        s_lshl_b32 s36, s20, 4
        s_lshl_b32 s38, s21, 10
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s38
        s_wait_alu 0xfffe
        v_add_nc_u32 v6, s36, v5
        ds_load_b64 v[160:161], v6
        s_cmp_eq_u32 s52, 0
        s_cbranch_scc1 .Lstore
        s_bitcmp1_b32 s52, 3
        s_cbranch_scc1 .Lask0
        s_wait_loadcnt 0x34
        v_and_b32 v72, s61, v92
        v_and_b32 v73, s61, v93
        v_and_b32 v74, s61, v94
        v_and_b32 v75, s61, v95
        v_lshrrev_b32 v92, 4, v92
        v_lshrrev_b32 v93, 4, v93
        v_lshrrev_b32 v94, 4, v94
        v_lshrrev_b32 v95, 4, v95
        v_and_b32 v76, s61, v92
        v_and_b32 v77, s61, v93
        v_and_b32 v78, s61, v94
        v_and_b32 v79, s61, v95
        v_perm_b32 v64, s63, s64, v72
        v_perm_b32 v65, s63, s64, v73
        v_perm_b32 v66, s63, s64, v74
        v_perm_b32 v67, s63, s64, v75
        v_perm_b32 v68, s63, s64, v76
        v_perm_b32 v69, s63, s64, v77
        v_perm_b32 v70, s63, s64, v78
        v_perm_b32 v71, s63, s64, v79
        v_xor_b32 v72, s62, v72
        v_xor_b32 v73, s62, v73
        v_xor_b32 v74, s62, v74
        v_xor_b32 v75, s62, v75
        v_xor_b32 v76, s62, v76
        v_xor_b32 v77, s62, v77
        v_xor_b32 v78, s62, v78
        v_xor_b32 v79, s62, v79
        v_perm_b32 v72, s65, s66, v72
        v_perm_b32 v73, s65, s66, v73
        v_perm_b32 v74, s65, s66, v74
        v_perm_b32 v75, s65, s66, v75
        v_perm_b32 v76, s65, s66, v76
        v_perm_b32 v77, s65, s66, v77
        v_perm_b32 v78, s65, s66, v78
        v_perm_b32 v79, s65, s66, v79
        v_xor_b32 v72, v72, v64
        v_xor_b32 v73, v73, v65
        v_xor_b32 v74, v74, v66
        v_xor_b32 v75, v75, v67
        v_xor_b32 v76, v76, v68
        v_xor_b32 v77, v77, v69
        v_xor_b32 v78, v78, v70
        v_xor_b32 v79, v79, v71
        v_perm_b32 v64, v73, v72, s100
        v_perm_b32 v65, v75, v74, s100
        v_perm_b32 v66, v77, v76, s100
        v_perm_b32 v67, v79, v78, s100
        v_perm_b32 v68, v73, v72, s101
        v_perm_b32 v69, v75, v74, s101
        v_perm_b32 v70, v77, v76, s101
        v_perm_b32 v71, v79, v78, s101
        s_bitcmp1_b32 s52, 1
        s_cbranch_scc0 .Lmore0
        v_wmma_i32_16x16x16_iu8 v[32:39], v[96:97], v[64:65], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[96:97], v[66:67], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[96:97], v[68:69], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[96:97], v[70:71], v[8:15] neg_lo:[1,1,0]
        s_branch .Ldots0
.Lmore0:
        v_wmma_i32_16x16x16_iu8 v[32:39], v[96:97], v[64:65], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[96:97], v[66:67], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[96:97], v[68:69], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[96:97], v[70:71], v[56:63] neg_lo:[1,1,0]
.Ldots0:
        s_bitcmp1_b32 s52, 2
        s_cbranch_scc0 .Lask0
        v_xor_b32 v98, 0x80808080, v98
        v_bfe_i32 v80, v98, 0, 8
        v_bfe_i32 v81, v98, 8, 8
        v_bfe_i32 v82, v98, 16, 8
        v_bfe_i32 v83, v98, 24, 8
        v_ldexp_f32 v80, 1.0, v80
        v_ldexp_f32 v81, 1.0, v81
        v_ldexp_f32 v82, 1.0, v82
        v_ldexp_f32 v83, 1.0, v83
        v_permlanex16_b32 v84, v80, s102, s103
        v_permlanex16_b32 v85, v81, s102, s103
        v_permlanex16_b32 v86, v82, s102, s103
        v_permlanex16_b32 v87, v83, s102, s103
        s_cmp_gt_u32 s49, 2
        s_cbranch_scc1 .Lfour0
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v48, s60, v48 :: v_dual_subrev_f32 v49, s60, v49
        v_dual_subrev_f32 v56, s60, v56 :: v_dual_subrev_f32 v57, s60, v57
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v52, s60, v52 :: v_dual_subrev_f32 v53, s60, v53
        v_dual_subrev_f32 v60, s60, v60 :: v_dual_subrev_f32 v61, s60, v61
        v_dual_fmac_f32 v36, s58, v32 :: v_dual_fmac_f32 v37, s58, v33
        v_dual_fmac_f32 v44, s58, v40 :: v_dual_fmac_f32 v45, s58, v41
        v_dual_fmac_f32 v52, s58, v48 :: v_dual_fmac_f32 v53, s58, v49
        v_dual_fmac_f32 v60, s58, v56 :: v_dual_fmac_f32 v61, s58, v57
        v_dual_mul_f32 v36, v88, v36 :: v_dual_mul_f32 v37, v89, v37
        v_dual_mul_f32 v44, v88, v44 :: v_dual_mul_f32 v45, v89, v45
        v_dual_mul_f32 v52, v88, v52 :: v_dual_mul_f32 v53, v89, v53
        v_dual_mul_f32 v60, v88, v60 :: v_dual_mul_f32 v61, v89, v61
        v_permlanex16_b32 v32, v36, s102, s103
        v_permlanex16_b32 v33, v37, s102, s103
        v_permlanex16_b32 v40, v44, s102, s103
        v_permlanex16_b32 v41, v45, s102, s103
        v_permlanex16_b32 v48, v52, s102, s103
        v_permlanex16_b32 v49, v53, s102, s103
        v_permlanex16_b32 v56, v60, s102, s103
        v_permlanex16_b32 v57, v61, s102, s103
        v_dual_fmac_f32 v16, v36, v80 :: v_dual_fmac_f32 v17, v37, v80
        v_dual_fmac_f32 v20, v44, v81 :: v_dual_fmac_f32 v21, v45, v81
        v_dual_fmac_f32 v24, v52, v82 :: v_dual_fmac_f32 v25, v53, v82
        v_dual_fmac_f32 v28, v60, v83 :: v_dual_fmac_f32 v29, v61, v83
        v_dual_fmac_f32 v16, v32, v84 :: v_dual_fmac_f32 v17, v33, v84
        v_dual_fmac_f32 v20, v40, v85 :: v_dual_fmac_f32 v21, v41, v85
        v_dual_fmac_f32 v24, v48, v86 :: v_dual_fmac_f32 v25, v49, v86
        v_dual_fmac_f32 v28, v56, v87 :: v_dual_fmac_f32 v29, v57, v87
        s_branch .Lask0
.Lfour0:
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v48, s60, v48 :: v_dual_subrev_f32 v49, s60, v49
        v_dual_subrev_f32 v50, s60, v50 :: v_dual_subrev_f32 v51, s60, v51
        v_dual_subrev_f32 v56, s60, v56 :: v_dual_subrev_f32 v57, s60, v57
        v_dual_subrev_f32 v58, s60, v58 :: v_dual_subrev_f32 v59, s60, v59
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_subrev_f32 v52, s60, v52 :: v_dual_subrev_f32 v53, s60, v53
        v_dual_subrev_f32 v54, s60, v54 :: v_dual_subrev_f32 v55, s60, v55
        v_dual_subrev_f32 v60, s60, v60 :: v_dual_subrev_f32 v61, s60, v61
        v_dual_subrev_f32 v62, s60, v62 :: v_dual_subrev_f32 v63, s60, v63
        v_dual_fmac_f32 v36, s58, v32 :: v_dual_fmac_f32 v37, s58, v33
        v_dual_fmac_f32 v38, s58, v34 :: v_dual_fmac_f32 v39, s58, v35
        v_dual_fmac_f32 v44, s58, v40 :: v_dual_fmac_f32 v45, s58, v41
        v_dual_fmac_f32 v46, s58, v42 :: v_dual_fmac_f32 v47, s58, v43
        v_dual_fmac_f32 v52, s58, v48 :: v_dual_fmac_f32 v53, s58, v49
        v_dual_fmac_f32 v54, s58, v50 :: v_dual_fmac_f32 v55, s58, v51
        v_dual_fmac_f32 v60, s58, v56 :: v_dual_fmac_f32 v61, s58, v57
        v_dual_fmac_f32 v62, s58, v58 :: v_dual_fmac_f32 v63, s58, v59
        v_dual_mul_f32 v36, v88, v36 :: v_dual_mul_f32 v37, v89, v37
        v_dual_mul_f32 v38, v90, v38 :: v_dual_mul_f32 v39, v91, v39
        v_dual_mul_f32 v44, v88, v44 :: v_dual_mul_f32 v45, v89, v45
        v_dual_mul_f32 v46, v90, v46 :: v_dual_mul_f32 v47, v91, v47
        v_dual_mul_f32 v52, v88, v52 :: v_dual_mul_f32 v53, v89, v53
        v_dual_mul_f32 v54, v90, v54 :: v_dual_mul_f32 v55, v91, v55
        v_dual_mul_f32 v60, v88, v60 :: v_dual_mul_f32 v61, v89, v61
        v_dual_mul_f32 v62, v90, v62 :: v_dual_mul_f32 v63, v91, v63
        v_permlanex16_b32 v32, v36, s102, s103
        v_permlanex16_b32 v33, v37, s102, s103
        v_permlanex16_b32 v34, v38, s102, s103
        v_permlanex16_b32 v35, v39, s102, s103
        v_permlanex16_b32 v40, v44, s102, s103
        v_permlanex16_b32 v41, v45, s102, s103
        v_permlanex16_b32 v42, v46, s102, s103
        v_permlanex16_b32 v43, v47, s102, s103
        v_permlanex16_b32 v48, v52, s102, s103
        v_permlanex16_b32 v49, v53, s102, s103
        v_permlanex16_b32 v50, v54, s102, s103
        v_permlanex16_b32 v51, v55, s102, s103
        v_permlanex16_b32 v56, v60, s102, s103
        v_permlanex16_b32 v57, v61, s102, s103
        v_permlanex16_b32 v58, v62, s102, s103
        v_permlanex16_b32 v59, v63, s102, s103
        v_dual_fmac_f32 v16, v36, v80 :: v_dual_fmac_f32 v17, v37, v80
        v_dual_fmac_f32 v18, v38, v80 :: v_dual_fmac_f32 v19, v39, v80
        v_dual_fmac_f32 v20, v44, v81 :: v_dual_fmac_f32 v21, v45, v81
        v_dual_fmac_f32 v22, v46, v81 :: v_dual_fmac_f32 v23, v47, v81
        v_dual_fmac_f32 v24, v52, v82 :: v_dual_fmac_f32 v25, v53, v82
        v_dual_fmac_f32 v26, v54, v82 :: v_dual_fmac_f32 v27, v55, v82
        v_dual_fmac_f32 v28, v60, v83 :: v_dual_fmac_f32 v29, v61, v83
        v_dual_fmac_f32 v30, v62, v83 :: v_dual_fmac_f32 v31, v63, v83
        v_dual_fmac_f32 v16, v32, v84 :: v_dual_fmac_f32 v17, v33, v84
        v_dual_fmac_f32 v18, v34, v84 :: v_dual_fmac_f32 v19, v35, v84
        v_dual_fmac_f32 v20, v40, v85 :: v_dual_fmac_f32 v21, v41, v85
        v_dual_fmac_f32 v22, v42, v85 :: v_dual_fmac_f32 v23, v43, v85
        v_dual_fmac_f32 v24, v48, v86 :: v_dual_fmac_f32 v25, v49, v86
        v_dual_fmac_f32 v26, v50, v86 :: v_dual_fmac_f32 v27, v51, v86
        v_dual_fmac_f32 v28, v56, v87 :: v_dual_fmac_f32 v29, v57, v87
        v_dual_fmac_f32 v30, v58, v87 :: v_dual_fmac_f32 v31, v59, v87
.Lask0:
        s_mov_b32 s52, s59
        s_mul_i32 s36, s20, 24576
        s_wait_alu 0xfffe
        s_add_u32 s30, s4, s36
        s_addc_u32 s31, s5, 0
        s_mul_i32 s36, s20, 2176
        s_wait_alu 0xfffe
        s_add_u32 s32, s6, s36
        s_addc_u32 s33, s7, 0
        s_and_b32 s36, s21, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s36, s36, 8
        s_lshr_b32 s38, s21, 1
        s_lshl_b32 s38, s38, 3
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s38
        s_wait_alu 0xfffe
        s_add_u32 s34, s32, s36
        s_addc_u32 s35, s33, 0
        s_wait_dscnt 0
        s_mov_b32 exec_lo, s37
        v_dot4_u32_u8 v72, v160, 48, v1
        v_dot4_u32_u8 v73, v160, 0x00003000, v1
        v_dot4_u32_u8 v74, v160, 0x00300000, v1
        v_dot4_u32_u8 v75, v160, 0x30000000, v1
        v_dot4_u32_u8 v76, v161, 48, v1
        v_dot4_u32_u8 v77, v161, 0x00003000, v1
        v_dot4_u32_u8 v78, v161, 0x00300000, v1
        v_dot4_u32_u8 v79, v161, 0x30000000, v1
        global_load_d16_b16 v92, v72, s[30:31]
        global_load_d16_hi_b16 v92, v73, s[30:31]
        global_load_d16_b16 v93, v74, s[30:31]
        global_load_d16_hi_b16 v93, v75, s[30:31]
        global_load_d16_b16 v94, v76, s[30:31]
        global_load_d16_hi_b16 v94, v77, s[30:31]
        global_load_d16_b16 v95, v78, s[30:31]
        global_load_d16_hi_b16 v95, v79, s[30:31]
        s_mul_i32 s36, s20, 1536
        s_wait_alu 0xfffe
        v_add_nc_u32 v72, s36, v2
        global_load_dwordx4 v[88:91], v4, s[32:33]
        global_load_dword v98, v72, s[4:5]
        s_and_b32 exec_lo, s37, 0xff0000ff
        global_load_dwordx2 v[96:97], v3, s[34:35]
        s_mov_b32 exec_lo, -1
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s22
        s_cbranch_scc1 .Lfound1
.Lseek1:
        s_add_u32 s20, s20, 1
        s_cmp_ge_u32 s20, 64
        s_cbranch_scc1 .Lover1
        s_lshl_b32 s38, s20, 1
        s_lshr_b32 m0, s38, 2
        s_lshl_b32 s36, s38, 3
        s_movrels_b32 s22, s68
        s_wait_alu 0xfffe
        s_lshr_b32 s22, s22, s36
        s_bfe_u32 s36, s22, 0x80008
        s_and_b32 s22, s22, 0xff
        s_wait_alu 0xfffe
        s_max_u32 s22, s22, s36
        s_cmp_eq_u32 s22, 0
        s_cbranch_scc1 .Lseek1
        s_mov_b32 s21, 0
.Lfound1:
        s_cmp_eq_u32 s21, 0
        s_cselect_b32 s59, 3, 1
        s_add_u32 s36, s21, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, s22
        s_cselect_b32 s36, 4, 0
        s_wait_alu 0xfffe
        s_or_b32 s59, s59, s36
        s_mov_b32 s37, -1
        s_branch .Lasked1
.Lover1:
        s_mov_b32 s59, 0
        s_mov_b32 s37, 0
        s_mov_b32 s21, 0
        s_mov_b32 s22, 0
.Lasked1:
        s_lshl_b32 s36, s20, 4
        s_lshl_b32 s38, s21, 10
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s38
        s_wait_alu 0xfffe
        v_add_nc_u32 v6, s36, v5
        ds_load_b64 v[160:161], v6
        s_cmp_eq_u32 s53, 0
        s_cbranch_scc1 .Lstore
        s_bitcmp1_b32 s53, 3
        s_cbranch_scc1 .Lask1
        s_wait_loadcnt 0x34
        v_and_b32 v72, s61, v104
        v_and_b32 v73, s61, v105
        v_and_b32 v74, s61, v106
        v_and_b32 v75, s61, v107
        v_lshrrev_b32 v104, 4, v104
        v_lshrrev_b32 v105, 4, v105
        v_lshrrev_b32 v106, 4, v106
        v_lshrrev_b32 v107, 4, v107
        v_and_b32 v76, s61, v104
        v_and_b32 v77, s61, v105
        v_and_b32 v78, s61, v106
        v_and_b32 v79, s61, v107
        v_perm_b32 v64, s63, s64, v72
        v_perm_b32 v65, s63, s64, v73
        v_perm_b32 v66, s63, s64, v74
        v_perm_b32 v67, s63, s64, v75
        v_perm_b32 v68, s63, s64, v76
        v_perm_b32 v69, s63, s64, v77
        v_perm_b32 v70, s63, s64, v78
        v_perm_b32 v71, s63, s64, v79
        v_xor_b32 v72, s62, v72
        v_xor_b32 v73, s62, v73
        v_xor_b32 v74, s62, v74
        v_xor_b32 v75, s62, v75
        v_xor_b32 v76, s62, v76
        v_xor_b32 v77, s62, v77
        v_xor_b32 v78, s62, v78
        v_xor_b32 v79, s62, v79
        v_perm_b32 v72, s65, s66, v72
        v_perm_b32 v73, s65, s66, v73
        v_perm_b32 v74, s65, s66, v74
        v_perm_b32 v75, s65, s66, v75
        v_perm_b32 v76, s65, s66, v76
        v_perm_b32 v77, s65, s66, v77
        v_perm_b32 v78, s65, s66, v78
        v_perm_b32 v79, s65, s66, v79
        v_xor_b32 v72, v72, v64
        v_xor_b32 v73, v73, v65
        v_xor_b32 v74, v74, v66
        v_xor_b32 v75, v75, v67
        v_xor_b32 v76, v76, v68
        v_xor_b32 v77, v77, v69
        v_xor_b32 v78, v78, v70
        v_xor_b32 v79, v79, v71
        v_perm_b32 v64, v73, v72, s100
        v_perm_b32 v65, v75, v74, s100
        v_perm_b32 v66, v77, v76, s100
        v_perm_b32 v67, v79, v78, s100
        v_perm_b32 v68, v73, v72, s101
        v_perm_b32 v69, v75, v74, s101
        v_perm_b32 v70, v77, v76, s101
        v_perm_b32 v71, v79, v78, s101
        s_bitcmp1_b32 s53, 1
        s_cbranch_scc0 .Lmore1
        v_wmma_i32_16x16x16_iu8 v[32:39], v[108:109], v[64:65], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[108:109], v[66:67], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[108:109], v[68:69], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[108:109], v[70:71], v[8:15] neg_lo:[1,1,0]
        s_branch .Ldots1
.Lmore1:
        v_wmma_i32_16x16x16_iu8 v[32:39], v[108:109], v[64:65], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[108:109], v[66:67], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[108:109], v[68:69], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[108:109], v[70:71], v[56:63] neg_lo:[1,1,0]
.Ldots1:
        s_bitcmp1_b32 s53, 2
        s_cbranch_scc0 .Lask1
        v_xor_b32 v110, 0x80808080, v110
        v_bfe_i32 v80, v110, 0, 8
        v_bfe_i32 v81, v110, 8, 8
        v_bfe_i32 v82, v110, 16, 8
        v_bfe_i32 v83, v110, 24, 8
        v_ldexp_f32 v80, 1.0, v80
        v_ldexp_f32 v81, 1.0, v81
        v_ldexp_f32 v82, 1.0, v82
        v_ldexp_f32 v83, 1.0, v83
        v_permlanex16_b32 v84, v80, s102, s103
        v_permlanex16_b32 v85, v81, s102, s103
        v_permlanex16_b32 v86, v82, s102, s103
        v_permlanex16_b32 v87, v83, s102, s103
        s_cmp_gt_u32 s49, 2
        s_cbranch_scc1 .Lfour1
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v48, s60, v48 :: v_dual_subrev_f32 v49, s60, v49
        v_dual_subrev_f32 v56, s60, v56 :: v_dual_subrev_f32 v57, s60, v57
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v52, s60, v52 :: v_dual_subrev_f32 v53, s60, v53
        v_dual_subrev_f32 v60, s60, v60 :: v_dual_subrev_f32 v61, s60, v61
        v_dual_fmac_f32 v36, s58, v32 :: v_dual_fmac_f32 v37, s58, v33
        v_dual_fmac_f32 v44, s58, v40 :: v_dual_fmac_f32 v45, s58, v41
        v_dual_fmac_f32 v52, s58, v48 :: v_dual_fmac_f32 v53, s58, v49
        v_dual_fmac_f32 v60, s58, v56 :: v_dual_fmac_f32 v61, s58, v57
        v_dual_mul_f32 v36, v100, v36 :: v_dual_mul_f32 v37, v101, v37
        v_dual_mul_f32 v44, v100, v44 :: v_dual_mul_f32 v45, v101, v45
        v_dual_mul_f32 v52, v100, v52 :: v_dual_mul_f32 v53, v101, v53
        v_dual_mul_f32 v60, v100, v60 :: v_dual_mul_f32 v61, v101, v61
        v_permlanex16_b32 v32, v36, s102, s103
        v_permlanex16_b32 v33, v37, s102, s103
        v_permlanex16_b32 v40, v44, s102, s103
        v_permlanex16_b32 v41, v45, s102, s103
        v_permlanex16_b32 v48, v52, s102, s103
        v_permlanex16_b32 v49, v53, s102, s103
        v_permlanex16_b32 v56, v60, s102, s103
        v_permlanex16_b32 v57, v61, s102, s103
        v_dual_fmac_f32 v16, v36, v80 :: v_dual_fmac_f32 v17, v37, v80
        v_dual_fmac_f32 v20, v44, v81 :: v_dual_fmac_f32 v21, v45, v81
        v_dual_fmac_f32 v24, v52, v82 :: v_dual_fmac_f32 v25, v53, v82
        v_dual_fmac_f32 v28, v60, v83 :: v_dual_fmac_f32 v29, v61, v83
        v_dual_fmac_f32 v16, v32, v84 :: v_dual_fmac_f32 v17, v33, v84
        v_dual_fmac_f32 v20, v40, v85 :: v_dual_fmac_f32 v21, v41, v85
        v_dual_fmac_f32 v24, v48, v86 :: v_dual_fmac_f32 v25, v49, v86
        v_dual_fmac_f32 v28, v56, v87 :: v_dual_fmac_f32 v29, v57, v87
        s_branch .Lask1
.Lfour1:
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v48, s60, v48 :: v_dual_subrev_f32 v49, s60, v49
        v_dual_subrev_f32 v50, s60, v50 :: v_dual_subrev_f32 v51, s60, v51
        v_dual_subrev_f32 v56, s60, v56 :: v_dual_subrev_f32 v57, s60, v57
        v_dual_subrev_f32 v58, s60, v58 :: v_dual_subrev_f32 v59, s60, v59
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_subrev_f32 v52, s60, v52 :: v_dual_subrev_f32 v53, s60, v53
        v_dual_subrev_f32 v54, s60, v54 :: v_dual_subrev_f32 v55, s60, v55
        v_dual_subrev_f32 v60, s60, v60 :: v_dual_subrev_f32 v61, s60, v61
        v_dual_subrev_f32 v62, s60, v62 :: v_dual_subrev_f32 v63, s60, v63
        v_dual_fmac_f32 v36, s58, v32 :: v_dual_fmac_f32 v37, s58, v33
        v_dual_fmac_f32 v38, s58, v34 :: v_dual_fmac_f32 v39, s58, v35
        v_dual_fmac_f32 v44, s58, v40 :: v_dual_fmac_f32 v45, s58, v41
        v_dual_fmac_f32 v46, s58, v42 :: v_dual_fmac_f32 v47, s58, v43
        v_dual_fmac_f32 v52, s58, v48 :: v_dual_fmac_f32 v53, s58, v49
        v_dual_fmac_f32 v54, s58, v50 :: v_dual_fmac_f32 v55, s58, v51
        v_dual_fmac_f32 v60, s58, v56 :: v_dual_fmac_f32 v61, s58, v57
        v_dual_fmac_f32 v62, s58, v58 :: v_dual_fmac_f32 v63, s58, v59
        v_dual_mul_f32 v36, v100, v36 :: v_dual_mul_f32 v37, v101, v37
        v_dual_mul_f32 v38, v102, v38 :: v_dual_mul_f32 v39, v103, v39
        v_dual_mul_f32 v44, v100, v44 :: v_dual_mul_f32 v45, v101, v45
        v_dual_mul_f32 v46, v102, v46 :: v_dual_mul_f32 v47, v103, v47
        v_dual_mul_f32 v52, v100, v52 :: v_dual_mul_f32 v53, v101, v53
        v_dual_mul_f32 v54, v102, v54 :: v_dual_mul_f32 v55, v103, v55
        v_dual_mul_f32 v60, v100, v60 :: v_dual_mul_f32 v61, v101, v61
        v_dual_mul_f32 v62, v102, v62 :: v_dual_mul_f32 v63, v103, v63
        v_permlanex16_b32 v32, v36, s102, s103
        v_permlanex16_b32 v33, v37, s102, s103
        v_permlanex16_b32 v34, v38, s102, s103
        v_permlanex16_b32 v35, v39, s102, s103
        v_permlanex16_b32 v40, v44, s102, s103
        v_permlanex16_b32 v41, v45, s102, s103
        v_permlanex16_b32 v42, v46, s102, s103
        v_permlanex16_b32 v43, v47, s102, s103
        v_permlanex16_b32 v48, v52, s102, s103
        v_permlanex16_b32 v49, v53, s102, s103
        v_permlanex16_b32 v50, v54, s102, s103
        v_permlanex16_b32 v51, v55, s102, s103
        v_permlanex16_b32 v56, v60, s102, s103
        v_permlanex16_b32 v57, v61, s102, s103
        v_permlanex16_b32 v58, v62, s102, s103
        v_permlanex16_b32 v59, v63, s102, s103
        v_dual_fmac_f32 v16, v36, v80 :: v_dual_fmac_f32 v17, v37, v80
        v_dual_fmac_f32 v18, v38, v80 :: v_dual_fmac_f32 v19, v39, v80
        v_dual_fmac_f32 v20, v44, v81 :: v_dual_fmac_f32 v21, v45, v81
        v_dual_fmac_f32 v22, v46, v81 :: v_dual_fmac_f32 v23, v47, v81
        v_dual_fmac_f32 v24, v52, v82 :: v_dual_fmac_f32 v25, v53, v82
        v_dual_fmac_f32 v26, v54, v82 :: v_dual_fmac_f32 v27, v55, v82
        v_dual_fmac_f32 v28, v60, v83 :: v_dual_fmac_f32 v29, v61, v83
        v_dual_fmac_f32 v30, v62, v83 :: v_dual_fmac_f32 v31, v63, v83
        v_dual_fmac_f32 v16, v32, v84 :: v_dual_fmac_f32 v17, v33, v84
        v_dual_fmac_f32 v18, v34, v84 :: v_dual_fmac_f32 v19, v35, v84
        v_dual_fmac_f32 v20, v40, v85 :: v_dual_fmac_f32 v21, v41, v85
        v_dual_fmac_f32 v22, v42, v85 :: v_dual_fmac_f32 v23, v43, v85
        v_dual_fmac_f32 v24, v48, v86 :: v_dual_fmac_f32 v25, v49, v86
        v_dual_fmac_f32 v26, v50, v86 :: v_dual_fmac_f32 v27, v51, v86
        v_dual_fmac_f32 v28, v56, v87 :: v_dual_fmac_f32 v29, v57, v87
        v_dual_fmac_f32 v30, v58, v87 :: v_dual_fmac_f32 v31, v59, v87
.Lask1:
        s_mov_b32 s53, s59
        s_mul_i32 s36, s20, 24576
        s_wait_alu 0xfffe
        s_add_u32 s30, s4, s36
        s_addc_u32 s31, s5, 0
        s_mul_i32 s36, s20, 2176
        s_wait_alu 0xfffe
        s_add_u32 s32, s6, s36
        s_addc_u32 s33, s7, 0
        s_and_b32 s36, s21, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s36, s36, 8
        s_lshr_b32 s38, s21, 1
        s_lshl_b32 s38, s38, 3
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s38
        s_wait_alu 0xfffe
        s_add_u32 s34, s32, s36
        s_addc_u32 s35, s33, 0
        s_wait_dscnt 0
        s_mov_b32 exec_lo, s37
        v_dot4_u32_u8 v72, v160, 48, v1
        v_dot4_u32_u8 v73, v160, 0x00003000, v1
        v_dot4_u32_u8 v74, v160, 0x00300000, v1
        v_dot4_u32_u8 v75, v160, 0x30000000, v1
        v_dot4_u32_u8 v76, v161, 48, v1
        v_dot4_u32_u8 v77, v161, 0x00003000, v1
        v_dot4_u32_u8 v78, v161, 0x00300000, v1
        v_dot4_u32_u8 v79, v161, 0x30000000, v1
        global_load_d16_b16 v104, v72, s[30:31]
        global_load_d16_hi_b16 v104, v73, s[30:31]
        global_load_d16_b16 v105, v74, s[30:31]
        global_load_d16_hi_b16 v105, v75, s[30:31]
        global_load_d16_b16 v106, v76, s[30:31]
        global_load_d16_hi_b16 v106, v77, s[30:31]
        global_load_d16_b16 v107, v78, s[30:31]
        global_load_d16_hi_b16 v107, v79, s[30:31]
        s_mul_i32 s36, s20, 1536
        s_wait_alu 0xfffe
        v_add_nc_u32 v72, s36, v2
        global_load_dwordx4 v[100:103], v4, s[32:33]
        global_load_dword v110, v72, s[4:5]
        s_and_b32 exec_lo, s37, 0xff0000ff
        global_load_dwordx2 v[108:109], v3, s[34:35]
        s_mov_b32 exec_lo, -1
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s22
        s_cbranch_scc1 .Lfound2
.Lseek2:
        s_add_u32 s20, s20, 1
        s_cmp_ge_u32 s20, 64
        s_cbranch_scc1 .Lover2
        s_lshl_b32 s38, s20, 1
        s_lshr_b32 m0, s38, 2
        s_lshl_b32 s36, s38, 3
        s_movrels_b32 s22, s68
        s_wait_alu 0xfffe
        s_lshr_b32 s22, s22, s36
        s_bfe_u32 s36, s22, 0x80008
        s_and_b32 s22, s22, 0xff
        s_wait_alu 0xfffe
        s_max_u32 s22, s22, s36
        s_cmp_eq_u32 s22, 0
        s_cbranch_scc1 .Lseek2
        s_mov_b32 s21, 0
.Lfound2:
        s_cmp_eq_u32 s21, 0
        s_cselect_b32 s59, 3, 1
        s_add_u32 s36, s21, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, s22
        s_cselect_b32 s36, 4, 0
        s_wait_alu 0xfffe
        s_or_b32 s59, s59, s36
        s_mov_b32 s37, -1
        s_branch .Lasked2
.Lover2:
        s_mov_b32 s59, 0
        s_mov_b32 s37, 0
        s_mov_b32 s21, 0
        s_mov_b32 s22, 0
.Lasked2:
        s_lshl_b32 s36, s20, 4
        s_lshl_b32 s38, s21, 10
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s38
        s_wait_alu 0xfffe
        v_add_nc_u32 v6, s36, v5
        ds_load_b64 v[160:161], v6
        s_cmp_eq_u32 s54, 0
        s_cbranch_scc1 .Lstore
        s_bitcmp1_b32 s54, 3
        s_cbranch_scc1 .Lask2
        s_wait_loadcnt 0x34
        v_and_b32 v72, s61, v116
        v_and_b32 v73, s61, v117
        v_and_b32 v74, s61, v118
        v_and_b32 v75, s61, v119
        v_lshrrev_b32 v116, 4, v116
        v_lshrrev_b32 v117, 4, v117
        v_lshrrev_b32 v118, 4, v118
        v_lshrrev_b32 v119, 4, v119
        v_and_b32 v76, s61, v116
        v_and_b32 v77, s61, v117
        v_and_b32 v78, s61, v118
        v_and_b32 v79, s61, v119
        v_perm_b32 v64, s63, s64, v72
        v_perm_b32 v65, s63, s64, v73
        v_perm_b32 v66, s63, s64, v74
        v_perm_b32 v67, s63, s64, v75
        v_perm_b32 v68, s63, s64, v76
        v_perm_b32 v69, s63, s64, v77
        v_perm_b32 v70, s63, s64, v78
        v_perm_b32 v71, s63, s64, v79
        v_xor_b32 v72, s62, v72
        v_xor_b32 v73, s62, v73
        v_xor_b32 v74, s62, v74
        v_xor_b32 v75, s62, v75
        v_xor_b32 v76, s62, v76
        v_xor_b32 v77, s62, v77
        v_xor_b32 v78, s62, v78
        v_xor_b32 v79, s62, v79
        v_perm_b32 v72, s65, s66, v72
        v_perm_b32 v73, s65, s66, v73
        v_perm_b32 v74, s65, s66, v74
        v_perm_b32 v75, s65, s66, v75
        v_perm_b32 v76, s65, s66, v76
        v_perm_b32 v77, s65, s66, v77
        v_perm_b32 v78, s65, s66, v78
        v_perm_b32 v79, s65, s66, v79
        v_xor_b32 v72, v72, v64
        v_xor_b32 v73, v73, v65
        v_xor_b32 v74, v74, v66
        v_xor_b32 v75, v75, v67
        v_xor_b32 v76, v76, v68
        v_xor_b32 v77, v77, v69
        v_xor_b32 v78, v78, v70
        v_xor_b32 v79, v79, v71
        v_perm_b32 v64, v73, v72, s100
        v_perm_b32 v65, v75, v74, s100
        v_perm_b32 v66, v77, v76, s100
        v_perm_b32 v67, v79, v78, s100
        v_perm_b32 v68, v73, v72, s101
        v_perm_b32 v69, v75, v74, s101
        v_perm_b32 v70, v77, v76, s101
        v_perm_b32 v71, v79, v78, s101
        s_bitcmp1_b32 s54, 1
        s_cbranch_scc0 .Lmore2
        v_wmma_i32_16x16x16_iu8 v[32:39], v[120:121], v[64:65], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[120:121], v[66:67], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[120:121], v[68:69], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[120:121], v[70:71], v[8:15] neg_lo:[1,1,0]
        s_branch .Ldots2
.Lmore2:
        v_wmma_i32_16x16x16_iu8 v[32:39], v[120:121], v[64:65], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[120:121], v[66:67], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[120:121], v[68:69], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[120:121], v[70:71], v[56:63] neg_lo:[1,1,0]
.Ldots2:
        s_bitcmp1_b32 s54, 2
        s_cbranch_scc0 .Lask2
        v_xor_b32 v122, 0x80808080, v122
        v_bfe_i32 v80, v122, 0, 8
        v_bfe_i32 v81, v122, 8, 8
        v_bfe_i32 v82, v122, 16, 8
        v_bfe_i32 v83, v122, 24, 8
        v_ldexp_f32 v80, 1.0, v80
        v_ldexp_f32 v81, 1.0, v81
        v_ldexp_f32 v82, 1.0, v82
        v_ldexp_f32 v83, 1.0, v83
        v_permlanex16_b32 v84, v80, s102, s103
        v_permlanex16_b32 v85, v81, s102, s103
        v_permlanex16_b32 v86, v82, s102, s103
        v_permlanex16_b32 v87, v83, s102, s103
        s_cmp_gt_u32 s49, 2
        s_cbranch_scc1 .Lfour2
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v48, s60, v48 :: v_dual_subrev_f32 v49, s60, v49
        v_dual_subrev_f32 v56, s60, v56 :: v_dual_subrev_f32 v57, s60, v57
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v52, s60, v52 :: v_dual_subrev_f32 v53, s60, v53
        v_dual_subrev_f32 v60, s60, v60 :: v_dual_subrev_f32 v61, s60, v61
        v_dual_fmac_f32 v36, s58, v32 :: v_dual_fmac_f32 v37, s58, v33
        v_dual_fmac_f32 v44, s58, v40 :: v_dual_fmac_f32 v45, s58, v41
        v_dual_fmac_f32 v52, s58, v48 :: v_dual_fmac_f32 v53, s58, v49
        v_dual_fmac_f32 v60, s58, v56 :: v_dual_fmac_f32 v61, s58, v57
        v_dual_mul_f32 v36, v112, v36 :: v_dual_mul_f32 v37, v113, v37
        v_dual_mul_f32 v44, v112, v44 :: v_dual_mul_f32 v45, v113, v45
        v_dual_mul_f32 v52, v112, v52 :: v_dual_mul_f32 v53, v113, v53
        v_dual_mul_f32 v60, v112, v60 :: v_dual_mul_f32 v61, v113, v61
        v_permlanex16_b32 v32, v36, s102, s103
        v_permlanex16_b32 v33, v37, s102, s103
        v_permlanex16_b32 v40, v44, s102, s103
        v_permlanex16_b32 v41, v45, s102, s103
        v_permlanex16_b32 v48, v52, s102, s103
        v_permlanex16_b32 v49, v53, s102, s103
        v_permlanex16_b32 v56, v60, s102, s103
        v_permlanex16_b32 v57, v61, s102, s103
        v_dual_fmac_f32 v16, v36, v80 :: v_dual_fmac_f32 v17, v37, v80
        v_dual_fmac_f32 v20, v44, v81 :: v_dual_fmac_f32 v21, v45, v81
        v_dual_fmac_f32 v24, v52, v82 :: v_dual_fmac_f32 v25, v53, v82
        v_dual_fmac_f32 v28, v60, v83 :: v_dual_fmac_f32 v29, v61, v83
        v_dual_fmac_f32 v16, v32, v84 :: v_dual_fmac_f32 v17, v33, v84
        v_dual_fmac_f32 v20, v40, v85 :: v_dual_fmac_f32 v21, v41, v85
        v_dual_fmac_f32 v24, v48, v86 :: v_dual_fmac_f32 v25, v49, v86
        v_dual_fmac_f32 v28, v56, v87 :: v_dual_fmac_f32 v29, v57, v87
        s_branch .Lask2
.Lfour2:
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v48, s60, v48 :: v_dual_subrev_f32 v49, s60, v49
        v_dual_subrev_f32 v50, s60, v50 :: v_dual_subrev_f32 v51, s60, v51
        v_dual_subrev_f32 v56, s60, v56 :: v_dual_subrev_f32 v57, s60, v57
        v_dual_subrev_f32 v58, s60, v58 :: v_dual_subrev_f32 v59, s60, v59
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_subrev_f32 v52, s60, v52 :: v_dual_subrev_f32 v53, s60, v53
        v_dual_subrev_f32 v54, s60, v54 :: v_dual_subrev_f32 v55, s60, v55
        v_dual_subrev_f32 v60, s60, v60 :: v_dual_subrev_f32 v61, s60, v61
        v_dual_subrev_f32 v62, s60, v62 :: v_dual_subrev_f32 v63, s60, v63
        v_dual_fmac_f32 v36, s58, v32 :: v_dual_fmac_f32 v37, s58, v33
        v_dual_fmac_f32 v38, s58, v34 :: v_dual_fmac_f32 v39, s58, v35
        v_dual_fmac_f32 v44, s58, v40 :: v_dual_fmac_f32 v45, s58, v41
        v_dual_fmac_f32 v46, s58, v42 :: v_dual_fmac_f32 v47, s58, v43
        v_dual_fmac_f32 v52, s58, v48 :: v_dual_fmac_f32 v53, s58, v49
        v_dual_fmac_f32 v54, s58, v50 :: v_dual_fmac_f32 v55, s58, v51
        v_dual_fmac_f32 v60, s58, v56 :: v_dual_fmac_f32 v61, s58, v57
        v_dual_fmac_f32 v62, s58, v58 :: v_dual_fmac_f32 v63, s58, v59
        v_dual_mul_f32 v36, v112, v36 :: v_dual_mul_f32 v37, v113, v37
        v_dual_mul_f32 v38, v114, v38 :: v_dual_mul_f32 v39, v115, v39
        v_dual_mul_f32 v44, v112, v44 :: v_dual_mul_f32 v45, v113, v45
        v_dual_mul_f32 v46, v114, v46 :: v_dual_mul_f32 v47, v115, v47
        v_dual_mul_f32 v52, v112, v52 :: v_dual_mul_f32 v53, v113, v53
        v_dual_mul_f32 v54, v114, v54 :: v_dual_mul_f32 v55, v115, v55
        v_dual_mul_f32 v60, v112, v60 :: v_dual_mul_f32 v61, v113, v61
        v_dual_mul_f32 v62, v114, v62 :: v_dual_mul_f32 v63, v115, v63
        v_permlanex16_b32 v32, v36, s102, s103
        v_permlanex16_b32 v33, v37, s102, s103
        v_permlanex16_b32 v34, v38, s102, s103
        v_permlanex16_b32 v35, v39, s102, s103
        v_permlanex16_b32 v40, v44, s102, s103
        v_permlanex16_b32 v41, v45, s102, s103
        v_permlanex16_b32 v42, v46, s102, s103
        v_permlanex16_b32 v43, v47, s102, s103
        v_permlanex16_b32 v48, v52, s102, s103
        v_permlanex16_b32 v49, v53, s102, s103
        v_permlanex16_b32 v50, v54, s102, s103
        v_permlanex16_b32 v51, v55, s102, s103
        v_permlanex16_b32 v56, v60, s102, s103
        v_permlanex16_b32 v57, v61, s102, s103
        v_permlanex16_b32 v58, v62, s102, s103
        v_permlanex16_b32 v59, v63, s102, s103
        v_dual_fmac_f32 v16, v36, v80 :: v_dual_fmac_f32 v17, v37, v80
        v_dual_fmac_f32 v18, v38, v80 :: v_dual_fmac_f32 v19, v39, v80
        v_dual_fmac_f32 v20, v44, v81 :: v_dual_fmac_f32 v21, v45, v81
        v_dual_fmac_f32 v22, v46, v81 :: v_dual_fmac_f32 v23, v47, v81
        v_dual_fmac_f32 v24, v52, v82 :: v_dual_fmac_f32 v25, v53, v82
        v_dual_fmac_f32 v26, v54, v82 :: v_dual_fmac_f32 v27, v55, v82
        v_dual_fmac_f32 v28, v60, v83 :: v_dual_fmac_f32 v29, v61, v83
        v_dual_fmac_f32 v30, v62, v83 :: v_dual_fmac_f32 v31, v63, v83
        v_dual_fmac_f32 v16, v32, v84 :: v_dual_fmac_f32 v17, v33, v84
        v_dual_fmac_f32 v18, v34, v84 :: v_dual_fmac_f32 v19, v35, v84
        v_dual_fmac_f32 v20, v40, v85 :: v_dual_fmac_f32 v21, v41, v85
        v_dual_fmac_f32 v22, v42, v85 :: v_dual_fmac_f32 v23, v43, v85
        v_dual_fmac_f32 v24, v48, v86 :: v_dual_fmac_f32 v25, v49, v86
        v_dual_fmac_f32 v26, v50, v86 :: v_dual_fmac_f32 v27, v51, v86
        v_dual_fmac_f32 v28, v56, v87 :: v_dual_fmac_f32 v29, v57, v87
        v_dual_fmac_f32 v30, v58, v87 :: v_dual_fmac_f32 v31, v59, v87
.Lask2:
        s_mov_b32 s54, s59
        s_mul_i32 s36, s20, 24576
        s_wait_alu 0xfffe
        s_add_u32 s30, s4, s36
        s_addc_u32 s31, s5, 0
        s_mul_i32 s36, s20, 2176
        s_wait_alu 0xfffe
        s_add_u32 s32, s6, s36
        s_addc_u32 s33, s7, 0
        s_and_b32 s36, s21, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s36, s36, 8
        s_lshr_b32 s38, s21, 1
        s_lshl_b32 s38, s38, 3
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s38
        s_wait_alu 0xfffe
        s_add_u32 s34, s32, s36
        s_addc_u32 s35, s33, 0
        s_wait_dscnt 0
        s_mov_b32 exec_lo, s37
        v_dot4_u32_u8 v72, v160, 48, v1
        v_dot4_u32_u8 v73, v160, 0x00003000, v1
        v_dot4_u32_u8 v74, v160, 0x00300000, v1
        v_dot4_u32_u8 v75, v160, 0x30000000, v1
        v_dot4_u32_u8 v76, v161, 48, v1
        v_dot4_u32_u8 v77, v161, 0x00003000, v1
        v_dot4_u32_u8 v78, v161, 0x00300000, v1
        v_dot4_u32_u8 v79, v161, 0x30000000, v1
        global_load_d16_b16 v116, v72, s[30:31]
        global_load_d16_hi_b16 v116, v73, s[30:31]
        global_load_d16_b16 v117, v74, s[30:31]
        global_load_d16_hi_b16 v117, v75, s[30:31]
        global_load_d16_b16 v118, v76, s[30:31]
        global_load_d16_hi_b16 v118, v77, s[30:31]
        global_load_d16_b16 v119, v78, s[30:31]
        global_load_d16_hi_b16 v119, v79, s[30:31]
        s_mul_i32 s36, s20, 1536
        s_wait_alu 0xfffe
        v_add_nc_u32 v72, s36, v2
        global_load_dwordx4 v[112:115], v4, s[32:33]
        global_load_dword v122, v72, s[4:5]
        s_and_b32 exec_lo, s37, 0xff0000ff
        global_load_dwordx2 v[120:121], v3, s[34:35]
        s_mov_b32 exec_lo, -1
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s22
        s_cbranch_scc1 .Lfound3
.Lseek3:
        s_add_u32 s20, s20, 1
        s_cmp_ge_u32 s20, 64
        s_cbranch_scc1 .Lover3
        s_lshl_b32 s38, s20, 1
        s_lshr_b32 m0, s38, 2
        s_lshl_b32 s36, s38, 3
        s_movrels_b32 s22, s68
        s_wait_alu 0xfffe
        s_lshr_b32 s22, s22, s36
        s_bfe_u32 s36, s22, 0x80008
        s_and_b32 s22, s22, 0xff
        s_wait_alu 0xfffe
        s_max_u32 s22, s22, s36
        s_cmp_eq_u32 s22, 0
        s_cbranch_scc1 .Lseek3
        s_mov_b32 s21, 0
.Lfound3:
        s_cmp_eq_u32 s21, 0
        s_cselect_b32 s59, 3, 1
        s_add_u32 s36, s21, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, s22
        s_cselect_b32 s36, 4, 0
        s_wait_alu 0xfffe
        s_or_b32 s59, s59, s36
        s_mov_b32 s37, -1
        s_branch .Lasked3
.Lover3:
        s_mov_b32 s59, 0
        s_mov_b32 s37, 0
        s_mov_b32 s21, 0
        s_mov_b32 s22, 0
.Lasked3:
        s_lshl_b32 s36, s20, 4
        s_lshl_b32 s38, s21, 10
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s38
        s_wait_alu 0xfffe
        v_add_nc_u32 v6, s36, v5
        ds_load_b64 v[160:161], v6
        s_cmp_eq_u32 s55, 0
        s_cbranch_scc1 .Lstore
        s_bitcmp1_b32 s55, 3
        s_cbranch_scc1 .Lask3
        s_wait_loadcnt 0x34
        v_and_b32 v72, s61, v128
        v_and_b32 v73, s61, v129
        v_and_b32 v74, s61, v130
        v_and_b32 v75, s61, v131
        v_lshrrev_b32 v128, 4, v128
        v_lshrrev_b32 v129, 4, v129
        v_lshrrev_b32 v130, 4, v130
        v_lshrrev_b32 v131, 4, v131
        v_and_b32 v76, s61, v128
        v_and_b32 v77, s61, v129
        v_and_b32 v78, s61, v130
        v_and_b32 v79, s61, v131
        v_perm_b32 v64, s63, s64, v72
        v_perm_b32 v65, s63, s64, v73
        v_perm_b32 v66, s63, s64, v74
        v_perm_b32 v67, s63, s64, v75
        v_perm_b32 v68, s63, s64, v76
        v_perm_b32 v69, s63, s64, v77
        v_perm_b32 v70, s63, s64, v78
        v_perm_b32 v71, s63, s64, v79
        v_xor_b32 v72, s62, v72
        v_xor_b32 v73, s62, v73
        v_xor_b32 v74, s62, v74
        v_xor_b32 v75, s62, v75
        v_xor_b32 v76, s62, v76
        v_xor_b32 v77, s62, v77
        v_xor_b32 v78, s62, v78
        v_xor_b32 v79, s62, v79
        v_perm_b32 v72, s65, s66, v72
        v_perm_b32 v73, s65, s66, v73
        v_perm_b32 v74, s65, s66, v74
        v_perm_b32 v75, s65, s66, v75
        v_perm_b32 v76, s65, s66, v76
        v_perm_b32 v77, s65, s66, v77
        v_perm_b32 v78, s65, s66, v78
        v_perm_b32 v79, s65, s66, v79
        v_xor_b32 v72, v72, v64
        v_xor_b32 v73, v73, v65
        v_xor_b32 v74, v74, v66
        v_xor_b32 v75, v75, v67
        v_xor_b32 v76, v76, v68
        v_xor_b32 v77, v77, v69
        v_xor_b32 v78, v78, v70
        v_xor_b32 v79, v79, v71
        v_perm_b32 v64, v73, v72, s100
        v_perm_b32 v65, v75, v74, s100
        v_perm_b32 v66, v77, v76, s100
        v_perm_b32 v67, v79, v78, s100
        v_perm_b32 v68, v73, v72, s101
        v_perm_b32 v69, v75, v74, s101
        v_perm_b32 v70, v77, v76, s101
        v_perm_b32 v71, v79, v78, s101
        s_bitcmp1_b32 s55, 1
        s_cbranch_scc0 .Lmore3
        v_wmma_i32_16x16x16_iu8 v[32:39], v[132:133], v[64:65], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[132:133], v[66:67], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[132:133], v[68:69], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[132:133], v[70:71], v[8:15] neg_lo:[1,1,0]
        s_branch .Ldots3
.Lmore3:
        v_wmma_i32_16x16x16_iu8 v[32:39], v[132:133], v[64:65], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[132:133], v[66:67], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[132:133], v[68:69], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[132:133], v[70:71], v[56:63] neg_lo:[1,1,0]
.Ldots3:
        s_bitcmp1_b32 s55, 2
        s_cbranch_scc0 .Lask3
        v_xor_b32 v134, 0x80808080, v134
        v_bfe_i32 v80, v134, 0, 8
        v_bfe_i32 v81, v134, 8, 8
        v_bfe_i32 v82, v134, 16, 8
        v_bfe_i32 v83, v134, 24, 8
        v_ldexp_f32 v80, 1.0, v80
        v_ldexp_f32 v81, 1.0, v81
        v_ldexp_f32 v82, 1.0, v82
        v_ldexp_f32 v83, 1.0, v83
        v_permlanex16_b32 v84, v80, s102, s103
        v_permlanex16_b32 v85, v81, s102, s103
        v_permlanex16_b32 v86, v82, s102, s103
        v_permlanex16_b32 v87, v83, s102, s103
        s_cmp_gt_u32 s49, 2
        s_cbranch_scc1 .Lfour3
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v48, s60, v48 :: v_dual_subrev_f32 v49, s60, v49
        v_dual_subrev_f32 v56, s60, v56 :: v_dual_subrev_f32 v57, s60, v57
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v52, s60, v52 :: v_dual_subrev_f32 v53, s60, v53
        v_dual_subrev_f32 v60, s60, v60 :: v_dual_subrev_f32 v61, s60, v61
        v_dual_fmac_f32 v36, s58, v32 :: v_dual_fmac_f32 v37, s58, v33
        v_dual_fmac_f32 v44, s58, v40 :: v_dual_fmac_f32 v45, s58, v41
        v_dual_fmac_f32 v52, s58, v48 :: v_dual_fmac_f32 v53, s58, v49
        v_dual_fmac_f32 v60, s58, v56 :: v_dual_fmac_f32 v61, s58, v57
        v_dual_mul_f32 v36, v124, v36 :: v_dual_mul_f32 v37, v125, v37
        v_dual_mul_f32 v44, v124, v44 :: v_dual_mul_f32 v45, v125, v45
        v_dual_mul_f32 v52, v124, v52 :: v_dual_mul_f32 v53, v125, v53
        v_dual_mul_f32 v60, v124, v60 :: v_dual_mul_f32 v61, v125, v61
        v_permlanex16_b32 v32, v36, s102, s103
        v_permlanex16_b32 v33, v37, s102, s103
        v_permlanex16_b32 v40, v44, s102, s103
        v_permlanex16_b32 v41, v45, s102, s103
        v_permlanex16_b32 v48, v52, s102, s103
        v_permlanex16_b32 v49, v53, s102, s103
        v_permlanex16_b32 v56, v60, s102, s103
        v_permlanex16_b32 v57, v61, s102, s103
        v_dual_fmac_f32 v16, v36, v80 :: v_dual_fmac_f32 v17, v37, v80
        v_dual_fmac_f32 v20, v44, v81 :: v_dual_fmac_f32 v21, v45, v81
        v_dual_fmac_f32 v24, v52, v82 :: v_dual_fmac_f32 v25, v53, v82
        v_dual_fmac_f32 v28, v60, v83 :: v_dual_fmac_f32 v29, v61, v83
        v_dual_fmac_f32 v16, v32, v84 :: v_dual_fmac_f32 v17, v33, v84
        v_dual_fmac_f32 v20, v40, v85 :: v_dual_fmac_f32 v21, v41, v85
        v_dual_fmac_f32 v24, v48, v86 :: v_dual_fmac_f32 v25, v49, v86
        v_dual_fmac_f32 v28, v56, v87 :: v_dual_fmac_f32 v29, v57, v87
        s_branch .Lask3
.Lfour3:
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v48, s60, v48 :: v_dual_subrev_f32 v49, s60, v49
        v_dual_subrev_f32 v50, s60, v50 :: v_dual_subrev_f32 v51, s60, v51
        v_dual_subrev_f32 v56, s60, v56 :: v_dual_subrev_f32 v57, s60, v57
        v_dual_subrev_f32 v58, s60, v58 :: v_dual_subrev_f32 v59, s60, v59
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_subrev_f32 v52, s60, v52 :: v_dual_subrev_f32 v53, s60, v53
        v_dual_subrev_f32 v54, s60, v54 :: v_dual_subrev_f32 v55, s60, v55
        v_dual_subrev_f32 v60, s60, v60 :: v_dual_subrev_f32 v61, s60, v61
        v_dual_subrev_f32 v62, s60, v62 :: v_dual_subrev_f32 v63, s60, v63
        v_dual_fmac_f32 v36, s58, v32 :: v_dual_fmac_f32 v37, s58, v33
        v_dual_fmac_f32 v38, s58, v34 :: v_dual_fmac_f32 v39, s58, v35
        v_dual_fmac_f32 v44, s58, v40 :: v_dual_fmac_f32 v45, s58, v41
        v_dual_fmac_f32 v46, s58, v42 :: v_dual_fmac_f32 v47, s58, v43
        v_dual_fmac_f32 v52, s58, v48 :: v_dual_fmac_f32 v53, s58, v49
        v_dual_fmac_f32 v54, s58, v50 :: v_dual_fmac_f32 v55, s58, v51
        v_dual_fmac_f32 v60, s58, v56 :: v_dual_fmac_f32 v61, s58, v57
        v_dual_fmac_f32 v62, s58, v58 :: v_dual_fmac_f32 v63, s58, v59
        v_dual_mul_f32 v36, v124, v36 :: v_dual_mul_f32 v37, v125, v37
        v_dual_mul_f32 v38, v126, v38 :: v_dual_mul_f32 v39, v127, v39
        v_dual_mul_f32 v44, v124, v44 :: v_dual_mul_f32 v45, v125, v45
        v_dual_mul_f32 v46, v126, v46 :: v_dual_mul_f32 v47, v127, v47
        v_dual_mul_f32 v52, v124, v52 :: v_dual_mul_f32 v53, v125, v53
        v_dual_mul_f32 v54, v126, v54 :: v_dual_mul_f32 v55, v127, v55
        v_dual_mul_f32 v60, v124, v60 :: v_dual_mul_f32 v61, v125, v61
        v_dual_mul_f32 v62, v126, v62 :: v_dual_mul_f32 v63, v127, v63
        v_permlanex16_b32 v32, v36, s102, s103
        v_permlanex16_b32 v33, v37, s102, s103
        v_permlanex16_b32 v34, v38, s102, s103
        v_permlanex16_b32 v35, v39, s102, s103
        v_permlanex16_b32 v40, v44, s102, s103
        v_permlanex16_b32 v41, v45, s102, s103
        v_permlanex16_b32 v42, v46, s102, s103
        v_permlanex16_b32 v43, v47, s102, s103
        v_permlanex16_b32 v48, v52, s102, s103
        v_permlanex16_b32 v49, v53, s102, s103
        v_permlanex16_b32 v50, v54, s102, s103
        v_permlanex16_b32 v51, v55, s102, s103
        v_permlanex16_b32 v56, v60, s102, s103
        v_permlanex16_b32 v57, v61, s102, s103
        v_permlanex16_b32 v58, v62, s102, s103
        v_permlanex16_b32 v59, v63, s102, s103
        v_dual_fmac_f32 v16, v36, v80 :: v_dual_fmac_f32 v17, v37, v80
        v_dual_fmac_f32 v18, v38, v80 :: v_dual_fmac_f32 v19, v39, v80
        v_dual_fmac_f32 v20, v44, v81 :: v_dual_fmac_f32 v21, v45, v81
        v_dual_fmac_f32 v22, v46, v81 :: v_dual_fmac_f32 v23, v47, v81
        v_dual_fmac_f32 v24, v52, v82 :: v_dual_fmac_f32 v25, v53, v82
        v_dual_fmac_f32 v26, v54, v82 :: v_dual_fmac_f32 v27, v55, v82
        v_dual_fmac_f32 v28, v60, v83 :: v_dual_fmac_f32 v29, v61, v83
        v_dual_fmac_f32 v30, v62, v83 :: v_dual_fmac_f32 v31, v63, v83
        v_dual_fmac_f32 v16, v32, v84 :: v_dual_fmac_f32 v17, v33, v84
        v_dual_fmac_f32 v18, v34, v84 :: v_dual_fmac_f32 v19, v35, v84
        v_dual_fmac_f32 v20, v40, v85 :: v_dual_fmac_f32 v21, v41, v85
        v_dual_fmac_f32 v22, v42, v85 :: v_dual_fmac_f32 v23, v43, v85
        v_dual_fmac_f32 v24, v48, v86 :: v_dual_fmac_f32 v25, v49, v86
        v_dual_fmac_f32 v26, v50, v86 :: v_dual_fmac_f32 v27, v51, v86
        v_dual_fmac_f32 v28, v56, v87 :: v_dual_fmac_f32 v29, v57, v87
        v_dual_fmac_f32 v30, v58, v87 :: v_dual_fmac_f32 v31, v59, v87
.Lask3:
        s_mov_b32 s55, s59
        s_mul_i32 s36, s20, 24576
        s_wait_alu 0xfffe
        s_add_u32 s30, s4, s36
        s_addc_u32 s31, s5, 0
        s_mul_i32 s36, s20, 2176
        s_wait_alu 0xfffe
        s_add_u32 s32, s6, s36
        s_addc_u32 s33, s7, 0
        s_and_b32 s36, s21, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s36, s36, 8
        s_lshr_b32 s38, s21, 1
        s_lshl_b32 s38, s38, 3
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s38
        s_wait_alu 0xfffe
        s_add_u32 s34, s32, s36
        s_addc_u32 s35, s33, 0
        s_wait_dscnt 0
        s_mov_b32 exec_lo, s37
        v_dot4_u32_u8 v72, v160, 48, v1
        v_dot4_u32_u8 v73, v160, 0x00003000, v1
        v_dot4_u32_u8 v74, v160, 0x00300000, v1
        v_dot4_u32_u8 v75, v160, 0x30000000, v1
        v_dot4_u32_u8 v76, v161, 48, v1
        v_dot4_u32_u8 v77, v161, 0x00003000, v1
        v_dot4_u32_u8 v78, v161, 0x00300000, v1
        v_dot4_u32_u8 v79, v161, 0x30000000, v1
        global_load_d16_b16 v128, v72, s[30:31]
        global_load_d16_hi_b16 v128, v73, s[30:31]
        global_load_d16_b16 v129, v74, s[30:31]
        global_load_d16_hi_b16 v129, v75, s[30:31]
        global_load_d16_b16 v130, v76, s[30:31]
        global_load_d16_hi_b16 v130, v77, s[30:31]
        global_load_d16_b16 v131, v78, s[30:31]
        global_load_d16_hi_b16 v131, v79, s[30:31]
        s_mul_i32 s36, s20, 1536
        s_wait_alu 0xfffe
        v_add_nc_u32 v72, s36, v2
        global_load_dwordx4 v[124:127], v4, s[32:33]
        global_load_dword v134, v72, s[4:5]
        s_and_b32 exec_lo, s37, 0xff0000ff
        global_load_dwordx2 v[132:133], v3, s[34:35]
        s_mov_b32 exec_lo, -1
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s22
        s_cbranch_scc1 .Lfound4
.Lseek4:
        s_add_u32 s20, s20, 1
        s_cmp_ge_u32 s20, 64
        s_cbranch_scc1 .Lover4
        s_lshl_b32 s38, s20, 1
        s_lshr_b32 m0, s38, 2
        s_lshl_b32 s36, s38, 3
        s_movrels_b32 s22, s68
        s_wait_alu 0xfffe
        s_lshr_b32 s22, s22, s36
        s_bfe_u32 s36, s22, 0x80008
        s_and_b32 s22, s22, 0xff
        s_wait_alu 0xfffe
        s_max_u32 s22, s22, s36
        s_cmp_eq_u32 s22, 0
        s_cbranch_scc1 .Lseek4
        s_mov_b32 s21, 0
.Lfound4:
        s_cmp_eq_u32 s21, 0
        s_cselect_b32 s59, 3, 1
        s_add_u32 s36, s21, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, s22
        s_cselect_b32 s36, 4, 0
        s_wait_alu 0xfffe
        s_or_b32 s59, s59, s36
        s_mov_b32 s37, -1
        s_branch .Lasked4
.Lover4:
        s_mov_b32 s59, 0
        s_mov_b32 s37, 0
        s_mov_b32 s21, 0
        s_mov_b32 s22, 0
.Lasked4:
        s_lshl_b32 s36, s20, 4
        s_lshl_b32 s38, s21, 10
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s38
        s_wait_alu 0xfffe
        v_add_nc_u32 v6, s36, v5
        ds_load_b64 v[160:161], v6
        s_cmp_eq_u32 s56, 0
        s_cbranch_scc1 .Lstore
        s_bitcmp1_b32 s56, 3
        s_cbranch_scc1 .Lask4
        s_wait_loadcnt 0x34
        v_and_b32 v72, s61, v140
        v_and_b32 v73, s61, v141
        v_and_b32 v74, s61, v142
        v_and_b32 v75, s61, v143
        v_lshrrev_b32 v140, 4, v140
        v_lshrrev_b32 v141, 4, v141
        v_lshrrev_b32 v142, 4, v142
        v_lshrrev_b32 v143, 4, v143
        v_and_b32 v76, s61, v140
        v_and_b32 v77, s61, v141
        v_and_b32 v78, s61, v142
        v_and_b32 v79, s61, v143
        v_perm_b32 v64, s63, s64, v72
        v_perm_b32 v65, s63, s64, v73
        v_perm_b32 v66, s63, s64, v74
        v_perm_b32 v67, s63, s64, v75
        v_perm_b32 v68, s63, s64, v76
        v_perm_b32 v69, s63, s64, v77
        v_perm_b32 v70, s63, s64, v78
        v_perm_b32 v71, s63, s64, v79
        v_xor_b32 v72, s62, v72
        v_xor_b32 v73, s62, v73
        v_xor_b32 v74, s62, v74
        v_xor_b32 v75, s62, v75
        v_xor_b32 v76, s62, v76
        v_xor_b32 v77, s62, v77
        v_xor_b32 v78, s62, v78
        v_xor_b32 v79, s62, v79
        v_perm_b32 v72, s65, s66, v72
        v_perm_b32 v73, s65, s66, v73
        v_perm_b32 v74, s65, s66, v74
        v_perm_b32 v75, s65, s66, v75
        v_perm_b32 v76, s65, s66, v76
        v_perm_b32 v77, s65, s66, v77
        v_perm_b32 v78, s65, s66, v78
        v_perm_b32 v79, s65, s66, v79
        v_xor_b32 v72, v72, v64
        v_xor_b32 v73, v73, v65
        v_xor_b32 v74, v74, v66
        v_xor_b32 v75, v75, v67
        v_xor_b32 v76, v76, v68
        v_xor_b32 v77, v77, v69
        v_xor_b32 v78, v78, v70
        v_xor_b32 v79, v79, v71
        v_perm_b32 v64, v73, v72, s100
        v_perm_b32 v65, v75, v74, s100
        v_perm_b32 v66, v77, v76, s100
        v_perm_b32 v67, v79, v78, s100
        v_perm_b32 v68, v73, v72, s101
        v_perm_b32 v69, v75, v74, s101
        v_perm_b32 v70, v77, v76, s101
        v_perm_b32 v71, v79, v78, s101
        s_bitcmp1_b32 s56, 1
        s_cbranch_scc0 .Lmore4
        v_wmma_i32_16x16x16_iu8 v[32:39], v[144:145], v[64:65], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[144:145], v[66:67], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[144:145], v[68:69], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[144:145], v[70:71], v[8:15] neg_lo:[1,1,0]
        s_branch .Ldots4
.Lmore4:
        v_wmma_i32_16x16x16_iu8 v[32:39], v[144:145], v[64:65], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[144:145], v[66:67], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[144:145], v[68:69], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[144:145], v[70:71], v[56:63] neg_lo:[1,1,0]
.Ldots4:
        s_bitcmp1_b32 s56, 2
        s_cbranch_scc0 .Lask4
        v_xor_b32 v146, 0x80808080, v146
        v_bfe_i32 v80, v146, 0, 8
        v_bfe_i32 v81, v146, 8, 8
        v_bfe_i32 v82, v146, 16, 8
        v_bfe_i32 v83, v146, 24, 8
        v_ldexp_f32 v80, 1.0, v80
        v_ldexp_f32 v81, 1.0, v81
        v_ldexp_f32 v82, 1.0, v82
        v_ldexp_f32 v83, 1.0, v83
        v_permlanex16_b32 v84, v80, s102, s103
        v_permlanex16_b32 v85, v81, s102, s103
        v_permlanex16_b32 v86, v82, s102, s103
        v_permlanex16_b32 v87, v83, s102, s103
        s_cmp_gt_u32 s49, 2
        s_cbranch_scc1 .Lfour4
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v48, s60, v48 :: v_dual_subrev_f32 v49, s60, v49
        v_dual_subrev_f32 v56, s60, v56 :: v_dual_subrev_f32 v57, s60, v57
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v52, s60, v52 :: v_dual_subrev_f32 v53, s60, v53
        v_dual_subrev_f32 v60, s60, v60 :: v_dual_subrev_f32 v61, s60, v61
        v_dual_fmac_f32 v36, s58, v32 :: v_dual_fmac_f32 v37, s58, v33
        v_dual_fmac_f32 v44, s58, v40 :: v_dual_fmac_f32 v45, s58, v41
        v_dual_fmac_f32 v52, s58, v48 :: v_dual_fmac_f32 v53, s58, v49
        v_dual_fmac_f32 v60, s58, v56 :: v_dual_fmac_f32 v61, s58, v57
        v_dual_mul_f32 v36, v136, v36 :: v_dual_mul_f32 v37, v137, v37
        v_dual_mul_f32 v44, v136, v44 :: v_dual_mul_f32 v45, v137, v45
        v_dual_mul_f32 v52, v136, v52 :: v_dual_mul_f32 v53, v137, v53
        v_dual_mul_f32 v60, v136, v60 :: v_dual_mul_f32 v61, v137, v61
        v_permlanex16_b32 v32, v36, s102, s103
        v_permlanex16_b32 v33, v37, s102, s103
        v_permlanex16_b32 v40, v44, s102, s103
        v_permlanex16_b32 v41, v45, s102, s103
        v_permlanex16_b32 v48, v52, s102, s103
        v_permlanex16_b32 v49, v53, s102, s103
        v_permlanex16_b32 v56, v60, s102, s103
        v_permlanex16_b32 v57, v61, s102, s103
        v_dual_fmac_f32 v16, v36, v80 :: v_dual_fmac_f32 v17, v37, v80
        v_dual_fmac_f32 v20, v44, v81 :: v_dual_fmac_f32 v21, v45, v81
        v_dual_fmac_f32 v24, v52, v82 :: v_dual_fmac_f32 v25, v53, v82
        v_dual_fmac_f32 v28, v60, v83 :: v_dual_fmac_f32 v29, v61, v83
        v_dual_fmac_f32 v16, v32, v84 :: v_dual_fmac_f32 v17, v33, v84
        v_dual_fmac_f32 v20, v40, v85 :: v_dual_fmac_f32 v21, v41, v85
        v_dual_fmac_f32 v24, v48, v86 :: v_dual_fmac_f32 v25, v49, v86
        v_dual_fmac_f32 v28, v56, v87 :: v_dual_fmac_f32 v29, v57, v87
        s_branch .Lask4
.Lfour4:
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v48, s60, v48 :: v_dual_subrev_f32 v49, s60, v49
        v_dual_subrev_f32 v50, s60, v50 :: v_dual_subrev_f32 v51, s60, v51
        v_dual_subrev_f32 v56, s60, v56 :: v_dual_subrev_f32 v57, s60, v57
        v_dual_subrev_f32 v58, s60, v58 :: v_dual_subrev_f32 v59, s60, v59
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_subrev_f32 v52, s60, v52 :: v_dual_subrev_f32 v53, s60, v53
        v_dual_subrev_f32 v54, s60, v54 :: v_dual_subrev_f32 v55, s60, v55
        v_dual_subrev_f32 v60, s60, v60 :: v_dual_subrev_f32 v61, s60, v61
        v_dual_subrev_f32 v62, s60, v62 :: v_dual_subrev_f32 v63, s60, v63
        v_dual_fmac_f32 v36, s58, v32 :: v_dual_fmac_f32 v37, s58, v33
        v_dual_fmac_f32 v38, s58, v34 :: v_dual_fmac_f32 v39, s58, v35
        v_dual_fmac_f32 v44, s58, v40 :: v_dual_fmac_f32 v45, s58, v41
        v_dual_fmac_f32 v46, s58, v42 :: v_dual_fmac_f32 v47, s58, v43
        v_dual_fmac_f32 v52, s58, v48 :: v_dual_fmac_f32 v53, s58, v49
        v_dual_fmac_f32 v54, s58, v50 :: v_dual_fmac_f32 v55, s58, v51
        v_dual_fmac_f32 v60, s58, v56 :: v_dual_fmac_f32 v61, s58, v57
        v_dual_fmac_f32 v62, s58, v58 :: v_dual_fmac_f32 v63, s58, v59
        v_dual_mul_f32 v36, v136, v36 :: v_dual_mul_f32 v37, v137, v37
        v_dual_mul_f32 v38, v138, v38 :: v_dual_mul_f32 v39, v139, v39
        v_dual_mul_f32 v44, v136, v44 :: v_dual_mul_f32 v45, v137, v45
        v_dual_mul_f32 v46, v138, v46 :: v_dual_mul_f32 v47, v139, v47
        v_dual_mul_f32 v52, v136, v52 :: v_dual_mul_f32 v53, v137, v53
        v_dual_mul_f32 v54, v138, v54 :: v_dual_mul_f32 v55, v139, v55
        v_dual_mul_f32 v60, v136, v60 :: v_dual_mul_f32 v61, v137, v61
        v_dual_mul_f32 v62, v138, v62 :: v_dual_mul_f32 v63, v139, v63
        v_permlanex16_b32 v32, v36, s102, s103
        v_permlanex16_b32 v33, v37, s102, s103
        v_permlanex16_b32 v34, v38, s102, s103
        v_permlanex16_b32 v35, v39, s102, s103
        v_permlanex16_b32 v40, v44, s102, s103
        v_permlanex16_b32 v41, v45, s102, s103
        v_permlanex16_b32 v42, v46, s102, s103
        v_permlanex16_b32 v43, v47, s102, s103
        v_permlanex16_b32 v48, v52, s102, s103
        v_permlanex16_b32 v49, v53, s102, s103
        v_permlanex16_b32 v50, v54, s102, s103
        v_permlanex16_b32 v51, v55, s102, s103
        v_permlanex16_b32 v56, v60, s102, s103
        v_permlanex16_b32 v57, v61, s102, s103
        v_permlanex16_b32 v58, v62, s102, s103
        v_permlanex16_b32 v59, v63, s102, s103
        v_dual_fmac_f32 v16, v36, v80 :: v_dual_fmac_f32 v17, v37, v80
        v_dual_fmac_f32 v18, v38, v80 :: v_dual_fmac_f32 v19, v39, v80
        v_dual_fmac_f32 v20, v44, v81 :: v_dual_fmac_f32 v21, v45, v81
        v_dual_fmac_f32 v22, v46, v81 :: v_dual_fmac_f32 v23, v47, v81
        v_dual_fmac_f32 v24, v52, v82 :: v_dual_fmac_f32 v25, v53, v82
        v_dual_fmac_f32 v26, v54, v82 :: v_dual_fmac_f32 v27, v55, v82
        v_dual_fmac_f32 v28, v60, v83 :: v_dual_fmac_f32 v29, v61, v83
        v_dual_fmac_f32 v30, v62, v83 :: v_dual_fmac_f32 v31, v63, v83
        v_dual_fmac_f32 v16, v32, v84 :: v_dual_fmac_f32 v17, v33, v84
        v_dual_fmac_f32 v18, v34, v84 :: v_dual_fmac_f32 v19, v35, v84
        v_dual_fmac_f32 v20, v40, v85 :: v_dual_fmac_f32 v21, v41, v85
        v_dual_fmac_f32 v22, v42, v85 :: v_dual_fmac_f32 v23, v43, v85
        v_dual_fmac_f32 v24, v48, v86 :: v_dual_fmac_f32 v25, v49, v86
        v_dual_fmac_f32 v26, v50, v86 :: v_dual_fmac_f32 v27, v51, v86
        v_dual_fmac_f32 v28, v56, v87 :: v_dual_fmac_f32 v29, v57, v87
        v_dual_fmac_f32 v30, v58, v87 :: v_dual_fmac_f32 v31, v59, v87
.Lask4:
        s_mov_b32 s56, s59
        s_mul_i32 s36, s20, 24576
        s_wait_alu 0xfffe
        s_add_u32 s30, s4, s36
        s_addc_u32 s31, s5, 0
        s_mul_i32 s36, s20, 2176
        s_wait_alu 0xfffe
        s_add_u32 s32, s6, s36
        s_addc_u32 s33, s7, 0
        s_and_b32 s36, s21, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s36, s36, 8
        s_lshr_b32 s38, s21, 1
        s_lshl_b32 s38, s38, 3
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s38
        s_wait_alu 0xfffe
        s_add_u32 s34, s32, s36
        s_addc_u32 s35, s33, 0
        s_wait_dscnt 0
        s_mov_b32 exec_lo, s37
        v_dot4_u32_u8 v72, v160, 48, v1
        v_dot4_u32_u8 v73, v160, 0x00003000, v1
        v_dot4_u32_u8 v74, v160, 0x00300000, v1
        v_dot4_u32_u8 v75, v160, 0x30000000, v1
        v_dot4_u32_u8 v76, v161, 48, v1
        v_dot4_u32_u8 v77, v161, 0x00003000, v1
        v_dot4_u32_u8 v78, v161, 0x00300000, v1
        v_dot4_u32_u8 v79, v161, 0x30000000, v1
        global_load_d16_b16 v140, v72, s[30:31]
        global_load_d16_hi_b16 v140, v73, s[30:31]
        global_load_d16_b16 v141, v74, s[30:31]
        global_load_d16_hi_b16 v141, v75, s[30:31]
        global_load_d16_b16 v142, v76, s[30:31]
        global_load_d16_hi_b16 v142, v77, s[30:31]
        global_load_d16_b16 v143, v78, s[30:31]
        global_load_d16_hi_b16 v143, v79, s[30:31]
        s_mul_i32 s36, s20, 1536
        s_wait_alu 0xfffe
        v_add_nc_u32 v72, s36, v2
        global_load_dwordx4 v[136:139], v4, s[32:33]
        global_load_dword v146, v72, s[4:5]
        s_and_b32 exec_lo, s37, 0xff0000ff
        global_load_dwordx2 v[144:145], v3, s[34:35]
        s_mov_b32 exec_lo, -1
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s22
        s_cbranch_scc1 .Lfound5
.Lseek5:
        s_add_u32 s20, s20, 1
        s_cmp_ge_u32 s20, 64
        s_cbranch_scc1 .Lover5
        s_lshl_b32 s38, s20, 1
        s_lshr_b32 m0, s38, 2
        s_lshl_b32 s36, s38, 3
        s_movrels_b32 s22, s68
        s_wait_alu 0xfffe
        s_lshr_b32 s22, s22, s36
        s_bfe_u32 s36, s22, 0x80008
        s_and_b32 s22, s22, 0xff
        s_wait_alu 0xfffe
        s_max_u32 s22, s22, s36
        s_cmp_eq_u32 s22, 0
        s_cbranch_scc1 .Lseek5
        s_mov_b32 s21, 0
.Lfound5:
        s_cmp_eq_u32 s21, 0
        s_cselect_b32 s59, 3, 1
        s_add_u32 s36, s21, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, s22
        s_cselect_b32 s36, 4, 0
        s_wait_alu 0xfffe
        s_or_b32 s59, s59, s36
        s_mov_b32 s37, -1
        s_branch .Lasked5
.Lover5:
        s_mov_b32 s59, 0
        s_mov_b32 s37, 0
        s_mov_b32 s21, 0
        s_mov_b32 s22, 0
.Lasked5:
        s_lshl_b32 s36, s20, 4
        s_lshl_b32 s38, s21, 10
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s38
        s_wait_alu 0xfffe
        v_add_nc_u32 v6, s36, v5
        ds_load_b64 v[160:161], v6
        s_cmp_eq_u32 s57, 0
        s_cbranch_scc1 .Lstore
        s_bitcmp1_b32 s57, 3
        s_cbranch_scc1 .Lask5
        s_wait_loadcnt 0x34
        v_and_b32 v72, s61, v152
        v_and_b32 v73, s61, v153
        v_and_b32 v74, s61, v154
        v_and_b32 v75, s61, v155
        v_lshrrev_b32 v152, 4, v152
        v_lshrrev_b32 v153, 4, v153
        v_lshrrev_b32 v154, 4, v154
        v_lshrrev_b32 v155, 4, v155
        v_and_b32 v76, s61, v152
        v_and_b32 v77, s61, v153
        v_and_b32 v78, s61, v154
        v_and_b32 v79, s61, v155
        v_perm_b32 v64, s63, s64, v72
        v_perm_b32 v65, s63, s64, v73
        v_perm_b32 v66, s63, s64, v74
        v_perm_b32 v67, s63, s64, v75
        v_perm_b32 v68, s63, s64, v76
        v_perm_b32 v69, s63, s64, v77
        v_perm_b32 v70, s63, s64, v78
        v_perm_b32 v71, s63, s64, v79
        v_xor_b32 v72, s62, v72
        v_xor_b32 v73, s62, v73
        v_xor_b32 v74, s62, v74
        v_xor_b32 v75, s62, v75
        v_xor_b32 v76, s62, v76
        v_xor_b32 v77, s62, v77
        v_xor_b32 v78, s62, v78
        v_xor_b32 v79, s62, v79
        v_perm_b32 v72, s65, s66, v72
        v_perm_b32 v73, s65, s66, v73
        v_perm_b32 v74, s65, s66, v74
        v_perm_b32 v75, s65, s66, v75
        v_perm_b32 v76, s65, s66, v76
        v_perm_b32 v77, s65, s66, v77
        v_perm_b32 v78, s65, s66, v78
        v_perm_b32 v79, s65, s66, v79
        v_xor_b32 v72, v72, v64
        v_xor_b32 v73, v73, v65
        v_xor_b32 v74, v74, v66
        v_xor_b32 v75, v75, v67
        v_xor_b32 v76, v76, v68
        v_xor_b32 v77, v77, v69
        v_xor_b32 v78, v78, v70
        v_xor_b32 v79, v79, v71
        v_perm_b32 v64, v73, v72, s100
        v_perm_b32 v65, v75, v74, s100
        v_perm_b32 v66, v77, v76, s100
        v_perm_b32 v67, v79, v78, s100
        v_perm_b32 v68, v73, v72, s101
        v_perm_b32 v69, v75, v74, s101
        v_perm_b32 v70, v77, v76, s101
        v_perm_b32 v71, v79, v78, s101
        s_bitcmp1_b32 s57, 1
        s_cbranch_scc0 .Lmore5
        v_wmma_i32_16x16x16_iu8 v[32:39], v[156:157], v[64:65], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[156:157], v[66:67], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[156:157], v[68:69], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[156:157], v[70:71], v[8:15] neg_lo:[1,1,0]
        s_branch .Ldots5
.Lmore5:
        v_wmma_i32_16x16x16_iu8 v[32:39], v[156:157], v[64:65], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[156:157], v[66:67], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[156:157], v[68:69], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[156:157], v[70:71], v[56:63] neg_lo:[1,1,0]
.Ldots5:
        s_bitcmp1_b32 s57, 2
        s_cbranch_scc0 .Lask5
        v_xor_b32 v158, 0x80808080, v158
        v_bfe_i32 v80, v158, 0, 8
        v_bfe_i32 v81, v158, 8, 8
        v_bfe_i32 v82, v158, 16, 8
        v_bfe_i32 v83, v158, 24, 8
        v_ldexp_f32 v80, 1.0, v80
        v_ldexp_f32 v81, 1.0, v81
        v_ldexp_f32 v82, 1.0, v82
        v_ldexp_f32 v83, 1.0, v83
        v_permlanex16_b32 v84, v80, s102, s103
        v_permlanex16_b32 v85, v81, s102, s103
        v_permlanex16_b32 v86, v82, s102, s103
        v_permlanex16_b32 v87, v83, s102, s103
        s_cmp_gt_u32 s49, 2
        s_cbranch_scc1 .Lfour5
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v48, s60, v48 :: v_dual_subrev_f32 v49, s60, v49
        v_dual_subrev_f32 v56, s60, v56 :: v_dual_subrev_f32 v57, s60, v57
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v52, s60, v52 :: v_dual_subrev_f32 v53, s60, v53
        v_dual_subrev_f32 v60, s60, v60 :: v_dual_subrev_f32 v61, s60, v61
        v_dual_fmac_f32 v36, s58, v32 :: v_dual_fmac_f32 v37, s58, v33
        v_dual_fmac_f32 v44, s58, v40 :: v_dual_fmac_f32 v45, s58, v41
        v_dual_fmac_f32 v52, s58, v48 :: v_dual_fmac_f32 v53, s58, v49
        v_dual_fmac_f32 v60, s58, v56 :: v_dual_fmac_f32 v61, s58, v57
        v_dual_mul_f32 v36, v148, v36 :: v_dual_mul_f32 v37, v149, v37
        v_dual_mul_f32 v44, v148, v44 :: v_dual_mul_f32 v45, v149, v45
        v_dual_mul_f32 v52, v148, v52 :: v_dual_mul_f32 v53, v149, v53
        v_dual_mul_f32 v60, v148, v60 :: v_dual_mul_f32 v61, v149, v61
        v_permlanex16_b32 v32, v36, s102, s103
        v_permlanex16_b32 v33, v37, s102, s103
        v_permlanex16_b32 v40, v44, s102, s103
        v_permlanex16_b32 v41, v45, s102, s103
        v_permlanex16_b32 v48, v52, s102, s103
        v_permlanex16_b32 v49, v53, s102, s103
        v_permlanex16_b32 v56, v60, s102, s103
        v_permlanex16_b32 v57, v61, s102, s103
        v_dual_fmac_f32 v16, v36, v80 :: v_dual_fmac_f32 v17, v37, v80
        v_dual_fmac_f32 v20, v44, v81 :: v_dual_fmac_f32 v21, v45, v81
        v_dual_fmac_f32 v24, v52, v82 :: v_dual_fmac_f32 v25, v53, v82
        v_dual_fmac_f32 v28, v60, v83 :: v_dual_fmac_f32 v29, v61, v83
        v_dual_fmac_f32 v16, v32, v84 :: v_dual_fmac_f32 v17, v33, v84
        v_dual_fmac_f32 v20, v40, v85 :: v_dual_fmac_f32 v21, v41, v85
        v_dual_fmac_f32 v24, v48, v86 :: v_dual_fmac_f32 v25, v49, v86
        v_dual_fmac_f32 v28, v56, v87 :: v_dual_fmac_f32 v29, v57, v87
        s_branch .Lask5
.Lfour5:
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v48, s60, v48 :: v_dual_subrev_f32 v49, s60, v49
        v_dual_subrev_f32 v50, s60, v50 :: v_dual_subrev_f32 v51, s60, v51
        v_dual_subrev_f32 v56, s60, v56 :: v_dual_subrev_f32 v57, s60, v57
        v_dual_subrev_f32 v58, s60, v58 :: v_dual_subrev_f32 v59, s60, v59
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_subrev_f32 v52, s60, v52 :: v_dual_subrev_f32 v53, s60, v53
        v_dual_subrev_f32 v54, s60, v54 :: v_dual_subrev_f32 v55, s60, v55
        v_dual_subrev_f32 v60, s60, v60 :: v_dual_subrev_f32 v61, s60, v61
        v_dual_subrev_f32 v62, s60, v62 :: v_dual_subrev_f32 v63, s60, v63
        v_dual_fmac_f32 v36, s58, v32 :: v_dual_fmac_f32 v37, s58, v33
        v_dual_fmac_f32 v38, s58, v34 :: v_dual_fmac_f32 v39, s58, v35
        v_dual_fmac_f32 v44, s58, v40 :: v_dual_fmac_f32 v45, s58, v41
        v_dual_fmac_f32 v46, s58, v42 :: v_dual_fmac_f32 v47, s58, v43
        v_dual_fmac_f32 v52, s58, v48 :: v_dual_fmac_f32 v53, s58, v49
        v_dual_fmac_f32 v54, s58, v50 :: v_dual_fmac_f32 v55, s58, v51
        v_dual_fmac_f32 v60, s58, v56 :: v_dual_fmac_f32 v61, s58, v57
        v_dual_fmac_f32 v62, s58, v58 :: v_dual_fmac_f32 v63, s58, v59
        v_dual_mul_f32 v36, v148, v36 :: v_dual_mul_f32 v37, v149, v37
        v_dual_mul_f32 v38, v150, v38 :: v_dual_mul_f32 v39, v151, v39
        v_dual_mul_f32 v44, v148, v44 :: v_dual_mul_f32 v45, v149, v45
        v_dual_mul_f32 v46, v150, v46 :: v_dual_mul_f32 v47, v151, v47
        v_dual_mul_f32 v52, v148, v52 :: v_dual_mul_f32 v53, v149, v53
        v_dual_mul_f32 v54, v150, v54 :: v_dual_mul_f32 v55, v151, v55
        v_dual_mul_f32 v60, v148, v60 :: v_dual_mul_f32 v61, v149, v61
        v_dual_mul_f32 v62, v150, v62 :: v_dual_mul_f32 v63, v151, v63
        v_permlanex16_b32 v32, v36, s102, s103
        v_permlanex16_b32 v33, v37, s102, s103
        v_permlanex16_b32 v34, v38, s102, s103
        v_permlanex16_b32 v35, v39, s102, s103
        v_permlanex16_b32 v40, v44, s102, s103
        v_permlanex16_b32 v41, v45, s102, s103
        v_permlanex16_b32 v42, v46, s102, s103
        v_permlanex16_b32 v43, v47, s102, s103
        v_permlanex16_b32 v48, v52, s102, s103
        v_permlanex16_b32 v49, v53, s102, s103
        v_permlanex16_b32 v50, v54, s102, s103
        v_permlanex16_b32 v51, v55, s102, s103
        v_permlanex16_b32 v56, v60, s102, s103
        v_permlanex16_b32 v57, v61, s102, s103
        v_permlanex16_b32 v58, v62, s102, s103
        v_permlanex16_b32 v59, v63, s102, s103
        v_dual_fmac_f32 v16, v36, v80 :: v_dual_fmac_f32 v17, v37, v80
        v_dual_fmac_f32 v18, v38, v80 :: v_dual_fmac_f32 v19, v39, v80
        v_dual_fmac_f32 v20, v44, v81 :: v_dual_fmac_f32 v21, v45, v81
        v_dual_fmac_f32 v22, v46, v81 :: v_dual_fmac_f32 v23, v47, v81
        v_dual_fmac_f32 v24, v52, v82 :: v_dual_fmac_f32 v25, v53, v82
        v_dual_fmac_f32 v26, v54, v82 :: v_dual_fmac_f32 v27, v55, v82
        v_dual_fmac_f32 v28, v60, v83 :: v_dual_fmac_f32 v29, v61, v83
        v_dual_fmac_f32 v30, v62, v83 :: v_dual_fmac_f32 v31, v63, v83
        v_dual_fmac_f32 v16, v32, v84 :: v_dual_fmac_f32 v17, v33, v84
        v_dual_fmac_f32 v18, v34, v84 :: v_dual_fmac_f32 v19, v35, v84
        v_dual_fmac_f32 v20, v40, v85 :: v_dual_fmac_f32 v21, v41, v85
        v_dual_fmac_f32 v22, v42, v85 :: v_dual_fmac_f32 v23, v43, v85
        v_dual_fmac_f32 v24, v48, v86 :: v_dual_fmac_f32 v25, v49, v86
        v_dual_fmac_f32 v26, v50, v86 :: v_dual_fmac_f32 v27, v51, v86
        v_dual_fmac_f32 v28, v56, v87 :: v_dual_fmac_f32 v29, v57, v87
        v_dual_fmac_f32 v30, v58, v87 :: v_dual_fmac_f32 v31, v59, v87
.Lask5:
        s_mov_b32 s57, s59
        s_mul_i32 s36, s20, 24576
        s_wait_alu 0xfffe
        s_add_u32 s30, s4, s36
        s_addc_u32 s31, s5, 0
        s_mul_i32 s36, s20, 2176
        s_wait_alu 0xfffe
        s_add_u32 s32, s6, s36
        s_addc_u32 s33, s7, 0
        s_and_b32 s36, s21, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s36, s36, 8
        s_lshr_b32 s38, s21, 1
        s_lshl_b32 s38, s38, 3
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s38
        s_wait_alu 0xfffe
        s_add_u32 s34, s32, s36
        s_addc_u32 s35, s33, 0
        s_wait_dscnt 0
        s_mov_b32 exec_lo, s37
        v_dot4_u32_u8 v72, v160, 48, v1
        v_dot4_u32_u8 v73, v160, 0x00003000, v1
        v_dot4_u32_u8 v74, v160, 0x00300000, v1
        v_dot4_u32_u8 v75, v160, 0x30000000, v1
        v_dot4_u32_u8 v76, v161, 48, v1
        v_dot4_u32_u8 v77, v161, 0x00003000, v1
        v_dot4_u32_u8 v78, v161, 0x00300000, v1
        v_dot4_u32_u8 v79, v161, 0x30000000, v1
        global_load_d16_b16 v152, v72, s[30:31]
        global_load_d16_hi_b16 v152, v73, s[30:31]
        global_load_d16_b16 v153, v74, s[30:31]
        global_load_d16_hi_b16 v153, v75, s[30:31]
        global_load_d16_b16 v154, v76, s[30:31]
        global_load_d16_hi_b16 v154, v77, s[30:31]
        global_load_d16_b16 v155, v78, s[30:31]
        global_load_d16_hi_b16 v155, v79, s[30:31]
        s_mul_i32 s36, s20, 1536
        s_wait_alu 0xfffe
        v_add_nc_u32 v72, s36, v2
        global_load_dwordx4 v[148:151], v4, s[32:33]
        global_load_dword v158, v72, s[4:5]
        s_and_b32 exec_lo, s37, 0xff0000ff
        global_load_dwordx2 v[156:157], v3, s[34:35]
        s_mov_b32 exec_lo, -1
        s_branch .Lturn
.Lstore:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0
        s_mov_b32 exec_lo, 0xffff
        v_lshlrev_b32 v7, 2, v0
        global_store_dword v7, v16, s[8:9] offset:0
        global_store_dword v7, v20, s[8:9] offset:64
        global_store_dword v7, v24, s[8:9] offset:128
        global_store_dword v7, v28, s[8:9] offset:192
        s_cmp_le_u32 s49, 1
        s_cbranch_scc1 .Ldone
        v_add_nc_u32 v7, s17, v7
        global_store_dword v7, v17, s[8:9] offset:0
        global_store_dword v7, v21, s[8:9] offset:64
        global_store_dword v7, v25, s[8:9] offset:128
        global_store_dword v7, v29, s[8:9] offset:192
        s_cmp_le_u32 s49, 2
        s_cbranch_scc1 .Ldone
        v_add_nc_u32 v7, s17, v7
        global_store_dword v7, v18, s[8:9] offset:0
        global_store_dword v7, v22, s[8:9] offset:64
        global_store_dword v7, v26, s[8:9] offset:128
        global_store_dword v7, v30, s[8:9] offset:192
        s_cmp_le_u32 s49, 3
        s_cbranch_scc1 .Ldone
        v_add_nc_u32 v7, s17, v7
        global_store_dword v7, v19, s[8:9] offset:0
        global_store_dword v7, v23, s[8:9] offset:64
        global_store_dword v7, v27, s[8:9] offset:128
        global_store_dword v7, v31, s[8:9] offset:192
.Ldone:
        s_endpgm
