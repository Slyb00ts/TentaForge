// =============================================================================
// File: nano_expert_tiles_gfx1201_v1.s
// Description: Nano expert products of four matrix rows and up to sixteen token rows a wave over unmodified blocks.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_expert_tiles_gfx1201_v1.s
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
        s_cmp_eq_u32 s11, 39
        s_cbranch_scc1 .Ltype39x8
        s_cmp_eq_u32 s11, 21
        s_cbranch_scc1 .Ltype21x8
        s_cmp_eq_u32 s11, 18
        s_cbranch_scc1 .Ltype18x8
        s_branch .Ldone
.Ltype39x8:
        s_mul_i32 s96, s10, 136
        s_mul_i32 s98, s96, s99
        s_add_u32 s68, s4, s98
        s_addc_u32 s69, s5, 0
        s_add_u32 s70, s68, s96
        s_addc_u32 s71, s69, 0
        s_add_u32 s72, s70, s96
        s_addc_u32 s73, s71, 0
        s_add_u32 s74, s72, s96
        s_addc_u32 s75, s73, 0
        s_mov_b32 s84, 0x07070707
        s_mov_b32 s85, 0x80808080
        s_mov_b32 s86, 0x3f3f3f00
        s_mov_b32 s87, 0x40404040
        s_mov_b32 s88, 0xc0800000
        s_mov_b32 s89, 0xc0804000
        s_mov_b32 s90, 0x04000c0c
        s_mov_b32 s91, 0x05010c0c
        s_mov_b32 s92, 0x06020c0c
        s_mov_b32 s93, 0x07030c0c
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s96, v3
        v_and_b32 v4, 3, v0
        v_mul_u32_u24 v4, 17, v4
        v_add_u32 v3, v3, v4
        v_and_b32 v2, 15, v0
        v_lshrrev_b32 v5, 4, v0
        v_mul_u32_u24 v4, 17, v5
        v_add_u32 v2, v2, v4
        v_lshlrev_b32 v5, 2, v5
        v_sub_u32 v6, 4, v5
        v_mov_b32 v7, 0x00400000
.Lturn39x8:
        global_load_ubyte v80, v3, s[68:69]
        global_load_ubyte v81, v3, s[68:69] offset:68
        global_load_ubyte v64, v2, s[68:69] offset:1
        global_load_ubyte v65, v2, s[70:71] offset:1
        global_load_ubyte v66, v2, s[72:73] offset:1
        global_load_ubyte v67, v2, s[74:75] offset:1
        global_load_ubyte v68, v2, s[68:69] offset:35
        global_load_ubyte v69, v2, s[70:71] offset:35
        global_load_ubyte v70, v2, s[72:73] offset:35
        global_load_ubyte v71, v2, s[74:75] offset:35
        global_load_ubyte v72, v2, s[68:69] offset:69
        global_load_ubyte v73, v2, s[70:71] offset:69
        global_load_ubyte v74, v2, s[72:73] offset:69
        global_load_ubyte v75, v2, s[74:75] offset:69
        global_load_ubyte v76, v2, s[68:69] offset:103
        global_load_ubyte v77, v2, s[70:71] offset:103
        global_load_ubyte v78, v2, s[72:73] offset:103
        global_load_ubyte v79, v2, s[74:75] offset:103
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
        v_lshlrev_b32 v80, 23, v80
        v_cmp_class_f32 vcc_lo, v80, 0x240
        s_wait_alu 0xfffd
        v_cndmask_b32 v14, 0, v7, vcc_lo
        v_or_b32 v80, v80, v14
        s_wait_loadcnt 0x1c
        v_lshl_or_b32 v13, v65, 8, v64
        v_lshl_or_b32 v12, v67, 8, v66
        v_lshl_or_b32 v13, v12, 16, v13
        v_permlanex16_b32 v12, v13, s76, s77
        v_cndmask_b32 v64, v13, v12, s78
        v_cndmask_b32 v65, v12, v13, s78
        v_lshrrev_b32 v14, v5, v64
        v_lshlrev_b32 v64, v6, v64
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v64, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v80, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v80, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v80, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v80, v11 row_share:12 row_mask:0xf bank_mask:0xf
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
        v_lshrrev_b32 v14, v5, v65
        v_lshlrev_b32 v65, v6, v65
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v65, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v80, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v80, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v80, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v80, v11 row_share:13 row_mask:0xf bank_mask:0xf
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
        v_lshl_or_b32 v13, v69, 8, v68
        v_lshl_or_b32 v12, v71, 8, v70
        v_lshl_or_b32 v13, v12, 16, v13
        v_permlanex16_b32 v12, v13, s76, s77
        v_cndmask_b32 v68, v13, v12, s78
        v_cndmask_b32 v69, v12, v13, s78
        v_lshrrev_b32 v14, v5, v68
        v_lshlrev_b32 v68, v6, v68
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v68, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v80, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v80, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v80, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v80, v11 row_share:14 row_mask:0xf bank_mask:0xf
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
        v_lshrrev_b32 v14, v5, v69
        v_lshlrev_b32 v69, v6, v69
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v69, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v80, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v80, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v80, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v80, v11 row_share:15 row_mask:0xf bank_mask:0xf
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
        v_lshlrev_b32 v81, 23, v81
        v_cmp_class_f32 vcc_lo, v81, 0x240
        s_wait_alu 0xfffd
        v_cndmask_b32 v14, 0, v7, vcc_lo
        v_or_b32 v81, v81, v14
        v_lshl_or_b32 v13, v73, 8, v72
        v_lshl_or_b32 v12, v75, 8, v74
        v_lshl_or_b32 v13, v12, 16, v13
        v_permlanex16_b32 v12, v13, s76, s77
        v_cndmask_b32 v72, v13, v12, s78
        v_cndmask_b32 v73, v12, v13, s78
        v_lshrrev_b32 v14, v5, v72
        v_lshlrev_b32 v72, v6, v72
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v72, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v81, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v81, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v81, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v81, v11 row_share:12 row_mask:0xf bank_mask:0xf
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
        v_lshrrev_b32 v14, v5, v73
        v_lshlrev_b32 v73, v6, v73
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v73, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v81, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v81, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v81, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v81, v11 row_share:13 row_mask:0xf bank_mask:0xf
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
        v_lshl_or_b32 v13, v77, 8, v76
        v_lshl_or_b32 v12, v79, 8, v78
        v_lshl_or_b32 v13, v12, 16, v13
        v_permlanex16_b32 v12, v13, s76, s77
        v_cndmask_b32 v76, v13, v12, s78
        v_cndmask_b32 v77, v12, v13, s78
        v_lshrrev_b32 v14, v5, v76
        v_lshlrev_b32 v76, v6, v76
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v76, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v81, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v81, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v81, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v81, v11 row_share:14 row_mask:0xf bank_mask:0xf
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
        v_lshrrev_b32 v14, v5, v77
        v_lshlrev_b32 v77, v6, v77
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v77, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v81, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v81, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v81, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v81, v11 row_share:15 row_mask:0xf bank_mask:0xf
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
        v_add_u32 v2, 136, v2
        v_add_u32 v3, 136, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn39x8
        s_branch .Lreduce8
.Ltype21x8:
        s_mul_i32 s96, s10, 110
        s_mul_i32 s98, s96, s99
        s_add_u32 s68, s4, s98
        s_addc_u32 s69, s5, 0
        s_add_u32 s70, s68, s96
        s_addc_u32 s71, s69, 0
        s_add_u32 s72, s70, s96
        s_addc_u32 s73, s71, 0
        s_add_u32 s74, s72, s96
        s_addc_u32 s75, s73, 0
        s_mov_b32 s84, 0x7fffffff
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s96, v3
        v_and_b32 v4, 3, v0
        v_lshrrev_b32 v2, 2, v0
        v_lshl_or_b32 v2, v4, 3, v2
        v_mov_b32 v92, 0
        v_lshlrev_b32 v93, 2, v4
        v_and_b32 v5, 2, v0
        v_cmp_eq_u32 vcc_lo, 0, v5
        v_mov_b32 v6, 0x03020706
        v_mov_b32 v7, 0x05040100
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_and_b32 v5, 1, v0
        v_cmp_eq_u32 vcc_lo, 0, v5
        v_mov_b32 v7, 0x03070105
        v_mov_b32 v5, 0x06020400
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v7, v5, vcc_lo
        v_mov_b32 v5, v2
        v_sub_u32 v4, 31, v0
.Lturn21x8:
        global_load_ushort v12, v3, s[68:69]
        global_load_dword v13, v3, s[68:69] offset:106
        global_load_ubyte v80, v2, s[68:69] offset:2
        global_load_dword v88, v92, s[68:69] offset:66
        global_load_ubyte v81, v2, s[70:71] offset:2
        global_load_dword v89, v92, s[70:71] offset:66
        global_load_ubyte v82, v2, s[72:73] offset:2
        global_load_dword v90, v92, s[72:73] offset:66
        global_load_ubyte v83, v2, s[74:75] offset:2
        global_load_dword v91, v92, s[74:75] offset:66
        global_load_dwordx4 v[64:67], v92, s[68:69] offset:74
        global_load_dwordx4 v[68:71], v92, s[70:71] offset:74
        global_load_dwordx4 v[72:75], v92, s[72:73] offset:74
        global_load_dwordx4 v[76:79], v92, s[74:75] offset:74
        global_load_dword v48, v1, s[36:37]
        global_load_dword v49, v1, s[38:39]
        global_load_dword v50, v1, s[40:41]
        global_load_dword v51, v1, s[42:43]
        global_load_dword v52, v1, s[44:45]
        global_load_dword v53, v1, s[46:47]
        global_load_dword v54, v1, s[48:49]
        global_load_dword v55, v1, s[50:51]
        s_wait_loadcnt 0x14
        v_cvt_f32_f16 v12, v12
        v_lshrrev_b32 v13, v93, v13
        v_bfe_u32 v94, v13, 0, 4
        v_lshl_or_b32 v94, v94, 1, 1
        v_cvt_f32_u32 v94, v94
        v_mul_f32 v94, v12, v94
        v_bfe_u32 v95, v13, 16, 4
        v_lshl_or_b32 v95, v95, 1, 1
        v_cvt_f32_u32 v95, v95
        v_mul_f32 v95, v12, v95
        s_wait_loadcnt 0xc
        v_bfe_u32 v88, v88, v5, 1
        v_lshl_or_b32 v80, v88, 8, v80
        v_lshlrev_b32 v80, 2, v80
        global_load_dword v80, v80, s[12:13] offset:4224
        v_bfe_u32 v89, v89, v5, 1
        v_lshl_or_b32 v81, v89, 8, v81
        v_lshlrev_b32 v81, 2, v81
        global_load_dword v81, v81, s[12:13] offset:4224
        v_bfe_u32 v90, v90, v5, 1
        v_lshl_or_b32 v82, v90, 8, v82
        v_lshlrev_b32 v82, 2, v82
        global_load_dword v82, v82, s[12:13] offset:4224
        v_bfe_u32 v91, v91, v5, 1
        v_lshl_or_b32 v83, v91, 8, v83
        v_lshlrev_b32 v83, 2, v83
        global_load_dword v83, v83, s[12:13] offset:4224
        global_load_ubyte v84, v2, s[68:69] offset:34
        global_load_dword v88, v92, s[68:69] offset:70
        global_load_ubyte v85, v2, s[70:71] offset:34
        global_load_dword v89, v92, s[70:71] offset:70
        global_load_ubyte v86, v2, s[72:73] offset:34
        global_load_dword v90, v92, s[72:73] offset:70
        global_load_ubyte v87, v2, s[74:75] offset:34
        global_load_dword v91, v92, s[74:75] offset:70
        global_load_dword v56, v1, s[36:37] offset:128
        global_load_dword v57, v1, s[38:39] offset:128
        global_load_dword v58, v1, s[40:41] offset:128
        global_load_dword v59, v1, s[42:43] offset:128
        global_load_dword v60, v1, s[44:45] offset:128
        global_load_dword v61, v1, s[46:47] offset:128
        global_load_dword v62, v1, s[48:49] offset:128
        global_load_dword v63, v1, s[50:51] offset:128
        s_wait_loadcnt 0x1c
        s_wait_loadcnt 0x10
        v_mov_b32_dpp v12, v80 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v81 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v82 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v83 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32 v80, v12, v80, v6
        v_perm_b32 v81, v13, v81, v6
        v_perm_b32 v82, v14, v82, v6
        v_perm_b32 v83, v15, v83, v6
        v_mov_b32_dpp v12, v80 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v81 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v82 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v83 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v80, v12, v80, v7
        v_perm_b32 v81, v13, v81, v7
        v_perm_b32 v82, v14, v82, v7
        v_perm_b32 v83, v15, v83, v7
        v_lshlrev_b32 v12, v4, v64
        v_lshlrev_b32 v13, v4, v68
        v_lshlrev_b32 v14, v4, v72
        v_lshlrev_b32 v15, v4, v76
        v_cvt_f32_ubyte0 v8, v80
        v_cvt_f32_ubyte0 v9, v81
        v_cvt_f32_ubyte0 v10, v82
        v_cvt_f32_ubyte0 v11, v83
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v94, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v94, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v94, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v94, v11 row_share:12 row_mask:0xf bank_mask:0xf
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
        s_wait_loadcnt 0x10
        v_bfe_u32 v88, v88, v5, 1
        v_lshl_or_b32 v84, v88, 8, v84
        v_lshlrev_b32 v84, 2, v84
        global_load_dword v84, v84, s[12:13] offset:4224
        v_bfe_u32 v89, v89, v5, 1
        v_lshl_or_b32 v85, v89, 8, v85
        v_lshlrev_b32 v85, 2, v85
        global_load_dword v85, v85, s[12:13] offset:4224
        v_bfe_u32 v90, v90, v5, 1
        v_lshl_or_b32 v86, v90, 8, v86
        v_lshlrev_b32 v86, 2, v86
        global_load_dword v86, v86, s[12:13] offset:4224
        v_bfe_u32 v91, v91, v5, 1
        v_lshl_or_b32 v87, v91, 8, v87
        v_lshlrev_b32 v87, 2, v87
        global_load_dword v87, v87, s[12:13] offset:4224
        v_lshlrev_b32 v12, v4, v65
        v_lshlrev_b32 v13, v4, v69
        v_lshlrev_b32 v14, v4, v73
        v_lshlrev_b32 v15, v4, v77
        v_cvt_f32_ubyte1 v8, v80
        v_cvt_f32_ubyte1 v9, v81
        v_cvt_f32_ubyte1 v10, v82
        v_cvt_f32_ubyte1 v11, v83
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v94, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v94, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v94, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v94, v11 row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0xc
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
        v_lshlrev_b32 v12, v4, v66
        v_lshlrev_b32 v13, v4, v70
        v_lshlrev_b32 v14, v4, v74
        v_lshlrev_b32 v15, v4, v78
        v_cvt_f32_ubyte2 v8, v80
        v_cvt_f32_ubyte2 v9, v81
        v_cvt_f32_ubyte2 v10, v82
        v_cvt_f32_ubyte2 v11, v83
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v94, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v94, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v94, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v94, v11 row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0xc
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
        v_lshlrev_b32 v12, v4, v67
        v_lshlrev_b32 v13, v4, v71
        v_lshlrev_b32 v14, v4, v75
        v_lshlrev_b32 v15, v4, v79
        v_cvt_f32_ubyte3 v8, v80
        v_cvt_f32_ubyte3 v9, v81
        v_cvt_f32_ubyte3 v10, v82
        v_cvt_f32_ubyte3 v11, v83
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v94, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v94, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v94, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v94, v11 row_share:15 row_mask:0xf bank_mask:0xf
        global_load_dwordx4 v[64:67], v92, s[68:69] offset:90
        global_load_dwordx4 v[68:71], v92, s[70:71] offset:90
        global_load_dwordx4 v[72:75], v92, s[72:73] offset:90
        global_load_dwordx4 v[76:79], v92, s[74:75] offset:90
        s_wait_loadcnt 0xc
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
        s_wait_loadcnt 0x8
        v_mov_b32_dpp v12, v84 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v85 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v86 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v87 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32 v84, v12, v84, v6
        v_perm_b32 v85, v13, v85, v6
        v_perm_b32 v86, v14, v86, v6
        v_perm_b32 v87, v15, v87, v6
        v_mov_b32_dpp v12, v84 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v85 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v86 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v87 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v84, v12, v84, v7
        v_perm_b32 v85, v13, v85, v7
        v_perm_b32 v86, v14, v86, v7
        v_perm_b32 v87, v15, v87, v7
        v_lshlrev_b32 v12, v4, v64
        v_lshlrev_b32 v13, v4, v68
        v_lshlrev_b32 v14, v4, v72
        v_lshlrev_b32 v15, v4, v76
        v_cvt_f32_ubyte0 v8, v84
        v_cvt_f32_ubyte0 v9, v85
        v_cvt_f32_ubyte0 v10, v86
        v_cvt_f32_ubyte0 v11, v87
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v95, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v95, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v95, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v95, v11 row_share:12 row_mask:0xf bank_mask:0xf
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
        v_lshlrev_b32 v12, v4, v65
        v_lshlrev_b32 v13, v4, v69
        v_lshlrev_b32 v14, v4, v73
        v_lshlrev_b32 v15, v4, v77
        v_cvt_f32_ubyte1 v8, v84
        v_cvt_f32_ubyte1 v9, v85
        v_cvt_f32_ubyte1 v10, v86
        v_cvt_f32_ubyte1 v11, v87
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v95, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v95, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v95, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v95, v11 row_share:13 row_mask:0xf bank_mask:0xf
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
        v_lshlrev_b32 v12, v4, v66
        v_lshlrev_b32 v13, v4, v70
        v_lshlrev_b32 v14, v4, v74
        v_lshlrev_b32 v15, v4, v78
        v_cvt_f32_ubyte2 v8, v84
        v_cvt_f32_ubyte2 v9, v85
        v_cvt_f32_ubyte2 v10, v86
        v_cvt_f32_ubyte2 v11, v87
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v95, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v95, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v95, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v95, v11 row_share:14 row_mask:0xf bank_mask:0xf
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
        v_lshlrev_b32 v12, v4, v67
        v_lshlrev_b32 v13, v4, v71
        v_lshlrev_b32 v14, v4, v75
        v_lshlrev_b32 v15, v4, v79
        v_cvt_f32_ubyte3 v8, v84
        v_cvt_f32_ubyte3 v9, v85
        v_cvt_f32_ubyte3 v10, v86
        v_cvt_f32_ubyte3 v11, v87
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v95, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v95, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v95, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v95, v11 row_share:15 row_mask:0xf bank_mask:0xf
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
        v_add_u32 v92, 110, v92
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 110, v2
        v_add_u32 v3, 110, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn21x8
        s_branch .Lreduce8
.Ltype18x8:
        s_mul_i32 s96, s10, 98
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
        v_lshrrev_b32 v2, 2, v0
        v_lshl_or_b32 v2, v4, 3, v2
        v_mov_b32 v92, 0
        v_lshlrev_b32 v93, 2, v4
        v_and_b32 v5, 2, v0
        v_cmp_eq_u32 vcc_lo, 0, v5
        v_mov_b32 v6, 0x03020706
        v_mov_b32 v7, 0x05040100
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_and_b32 v5, 1, v0
        v_cmp_eq_u32 vcc_lo, 0, v5
        v_mov_b32 v7, 0x03070105
        v_mov_b32 v5, 0x06020400
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v7, v5, vcc_lo
        v_lshlrev_b32 v5, 2, v4
        v_add_u32 v5, v3, v5
        v_and_b32 v4, 7, v0
        v_cmp_eq_u32 vcc_lo, 7, v4
        v_lshlrev_b32 v4, v4, 1
        v_mov_b32 v12, 127
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v12, vcc_lo
        v_lshrrev_b32 v12, 3, v0
        v_mul_u32_u24 v12, 7, v12
        v_lshlrev_b32 v4, v12, v4
.Lturn18x8:
        global_load_ushort v12, v3, s[68:69]
        global_load_ubyte v13, v5, s[68:69] offset:69
        global_load_ubyte v14, v5, s[68:69] offset:85
        global_load_ubyte v80, v2, s[68:69] offset:2
        global_load_ubyte v81, v2, s[70:71] offset:2
        global_load_ubyte v82, v2, s[72:73] offset:2
        global_load_ubyte v83, v2, s[74:75] offset:2
        global_load_dwordx4 v[64:67], v92, s[68:69] offset:66
        global_load_dwordx4 v[68:71], v92, s[70:71] offset:66
        global_load_dwordx4 v[72:75], v92, s[72:73] offset:66
        global_load_dwordx4 v[76:79], v92, s[74:75] offset:66
        global_load_dword v48, v1, s[36:37]
        global_load_dword v49, v1, s[38:39]
        global_load_dword v50, v1, s[40:41]
        global_load_dword v51, v1, s[42:43]
        global_load_dword v52, v1, s[44:45]
        global_load_dword v53, v1, s[46:47]
        global_load_dword v54, v1, s[48:49]
        global_load_dword v55, v1, s[50:51]
        s_wait_loadcnt 0x10
        v_cvt_f32_f16 v12, v12
        v_mul_f32 v12, 0x3e800000, v12
        v_lshrrev_b32 v94, 3, v13
        v_or_b32 v94, 1, v94
        v_cvt_f32_u32 v94, v94
        v_mul_f32 v94, v12, v94
        v_lshrrev_b32 v95, 3, v14
        v_or_b32 v95, 1, v95
        v_cvt_f32_u32 v95, v95
        v_mul_f32 v95, v12, v95
        s_wait_loadcnt 0xc
        v_lshlrev_b32 v80, 2, v80
        global_load_dword v80, v80, s[12:13] offset:4224
        v_lshlrev_b32 v81, 2, v81
        global_load_dword v81, v81, s[12:13] offset:4224
        v_lshlrev_b32 v82, 2, v82
        global_load_dword v82, v82, s[12:13] offset:4224
        v_lshlrev_b32 v83, 2, v83
        global_load_dword v83, v83, s[12:13] offset:4224
        global_load_ubyte v84, v2, s[68:69] offset:34
        global_load_ubyte v85, v2, s[70:71] offset:34
        global_load_ubyte v86, v2, s[72:73] offset:34
        global_load_ubyte v87, v2, s[74:75] offset:34
        global_load_dword v56, v1, s[36:37] offset:128
        global_load_dword v57, v1, s[38:39] offset:128
        global_load_dword v58, v1, s[40:41] offset:128
        global_load_dword v59, v1, s[42:43] offset:128
        global_load_dword v60, v1, s[44:45] offset:128
        global_load_dword v61, v1, s[46:47] offset:128
        global_load_dword v62, v1, s[48:49] offset:128
        global_load_dword v63, v1, s[50:51] offset:128
        s_wait_loadcnt 0x18
        s_wait_loadcnt 0xc
        v_mov_b32_dpp v12, v80 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v81 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v82 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v83 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32 v80, v12, v80, v6
        v_perm_b32 v81, v13, v81, v6
        v_perm_b32 v82, v14, v82, v6
        v_perm_b32 v83, v15, v83, v6
        v_mov_b32_dpp v12, v80 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v81 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v82 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v83 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v80, v12, v80, v7
        v_perm_b32 v81, v13, v81, v7
        v_perm_b32 v82, v14, v82, v7
        v_perm_b32 v83, v15, v83, v7
        v_and_b32 v12, v4, v64
        v_and_b32 v13, v4, v68
        v_and_b32 v14, v4, v72
        v_and_b32 v15, v4, v76
        v_cvt_f32_ubyte0 v8, v80
        v_cvt_f32_ubyte0 v9, v81
        v_cvt_f32_ubyte0 v10, v82
        v_cvt_f32_ubyte0 v11, v83
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v94, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v94, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v94, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v94, v11 row_share:12 row_mask:0xf bank_mask:0xf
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
        s_wait_loadcnt 0x10
        v_lshlrev_b32 v84, 2, v84
        global_load_dword v84, v84, s[12:13] offset:4224
        v_lshlrev_b32 v85, 2, v85
        global_load_dword v85, v85, s[12:13] offset:4224
        v_lshlrev_b32 v86, 2, v86
        global_load_dword v86, v86, s[12:13] offset:4224
        v_lshlrev_b32 v87, 2, v87
        global_load_dword v87, v87, s[12:13] offset:4224
        v_and_b32 v12, v4, v65
        v_and_b32 v13, v4, v69
        v_and_b32 v14, v4, v73
        v_and_b32 v15, v4, v77
        v_cvt_f32_ubyte1 v8, v80
        v_cvt_f32_ubyte1 v9, v81
        v_cvt_f32_ubyte1 v10, v82
        v_cvt_f32_ubyte1 v11, v83
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v94, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v94, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v94, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v94, v11 row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0xc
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
        v_and_b32 v12, v4, v66
        v_and_b32 v13, v4, v70
        v_and_b32 v14, v4, v74
        v_and_b32 v15, v4, v78
        v_cvt_f32_ubyte2 v8, v80
        v_cvt_f32_ubyte2 v9, v81
        v_cvt_f32_ubyte2 v10, v82
        v_cvt_f32_ubyte2 v11, v83
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v94, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v94, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v94, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v94, v11 row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0xc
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
        v_and_b32 v12, v4, v67
        v_and_b32 v13, v4, v71
        v_and_b32 v14, v4, v75
        v_and_b32 v15, v4, v79
        v_cvt_f32_ubyte3 v8, v80
        v_cvt_f32_ubyte3 v9, v81
        v_cvt_f32_ubyte3 v10, v82
        v_cvt_f32_ubyte3 v11, v83
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v94, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v94, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v94, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v94, v11 row_share:15 row_mask:0xf bank_mask:0xf
        global_load_dwordx4 v[64:67], v92, s[68:69] offset:82
        global_load_dwordx4 v[68:71], v92, s[70:71] offset:82
        global_load_dwordx4 v[72:75], v92, s[72:73] offset:82
        global_load_dwordx4 v[76:79], v92, s[74:75] offset:82
        s_wait_loadcnt 0xc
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
        s_wait_loadcnt 0x8
        v_mov_b32_dpp v12, v84 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v85 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v86 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v87 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32 v84, v12, v84, v6
        v_perm_b32 v85, v13, v85, v6
        v_perm_b32 v86, v14, v86, v6
        v_perm_b32 v87, v15, v87, v6
        v_mov_b32_dpp v12, v84 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v85 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v86 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v87 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v84, v12, v84, v7
        v_perm_b32 v85, v13, v85, v7
        v_perm_b32 v86, v14, v86, v7
        v_perm_b32 v87, v15, v87, v7
        v_and_b32 v12, v4, v64
        v_and_b32 v13, v4, v68
        v_and_b32 v14, v4, v72
        v_and_b32 v15, v4, v76
        v_cvt_f32_ubyte0 v8, v84
        v_cvt_f32_ubyte0 v9, v85
        v_cvt_f32_ubyte0 v10, v86
        v_cvt_f32_ubyte0 v11, v87
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v95, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v95, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v95, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v95, v11 row_share:12 row_mask:0xf bank_mask:0xf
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
        v_and_b32 v12, v4, v65
        v_and_b32 v13, v4, v69
        v_and_b32 v14, v4, v73
        v_and_b32 v15, v4, v77
        v_cvt_f32_ubyte1 v8, v84
        v_cvt_f32_ubyte1 v9, v85
        v_cvt_f32_ubyte1 v10, v86
        v_cvt_f32_ubyte1 v11, v87
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v95, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v95, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v95, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v95, v11 row_share:13 row_mask:0xf bank_mask:0xf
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
        v_and_b32 v12, v4, v66
        v_and_b32 v13, v4, v70
        v_and_b32 v14, v4, v74
        v_and_b32 v15, v4, v78
        v_cvt_f32_ubyte2 v8, v84
        v_cvt_f32_ubyte2 v9, v85
        v_cvt_f32_ubyte2 v10, v86
        v_cvt_f32_ubyte2 v11, v87
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v95, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v95, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v95, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v95, v11 row_share:14 row_mask:0xf bank_mask:0xf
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
        v_and_b32 v12, v4, v67
        v_and_b32 v13, v4, v71
        v_and_b32 v14, v4, v75
        v_and_b32 v15, v4, v79
        v_cvt_f32_ubyte3 v8, v84
        v_cvt_f32_ubyte3 v9, v85
        v_cvt_f32_ubyte3 v10, v86
        v_cvt_f32_ubyte3 v11, v87
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v95, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v95, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v95, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v95, v11 row_share:15 row_mask:0xf bank_mask:0xf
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
        v_add_u32 v92, 98, v92
        v_add_u32 v5, 98, v5
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 98, v2
        v_add_u32 v3, 98, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn18x8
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
        s_wait_alu 0xfffd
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
        s_cmp_eq_u32 s11, 39
        s_cbranch_scc1 .Ltype39x16
        s_cmp_eq_u32 s11, 21
        s_cbranch_scc1 .Ltype21x16
        s_cmp_eq_u32 s11, 18
        s_cbranch_scc1 .Ltype18x16
        s_branch .Ldone
.Ltype39x16:
        s_mul_i32 s96, s10, 136
        s_mul_i32 s98, s96, s99
        s_add_u32 s68, s4, s98
        s_addc_u32 s69, s5, 0
        s_add_u32 s70, s68, s96
        s_addc_u32 s71, s69, 0
        s_add_u32 s72, s70, s96
        s_addc_u32 s73, s71, 0
        s_add_u32 s74, s72, s96
        s_addc_u32 s75, s73, 0
        s_mov_b32 s84, 0x07070707
        s_mov_b32 s85, 0x80808080
        s_mov_b32 s86, 0x3f3f3f00
        s_mov_b32 s87, 0x40404040
        s_mov_b32 s88, 0xc0800000
        s_mov_b32 s89, 0xc0804000
        s_mov_b32 s90, 0x04000c0c
        s_mov_b32 s91, 0x05010c0c
        s_mov_b32 s92, 0x06020c0c
        s_mov_b32 s93, 0x07030c0c
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s96, v3
        v_and_b32 v4, 3, v0
        v_mul_u32_u24 v4, 17, v4
        v_add_u32 v3, v3, v4
        v_and_b32 v2, 15, v0
        v_lshrrev_b32 v5, 4, v0
        v_mul_u32_u24 v4, 17, v5
        v_add_u32 v2, v2, v4
        v_lshlrev_b32 v5, 2, v5
        v_sub_u32 v6, 4, v5
        v_mov_b32 v7, 0x00400000
.Lturn39x16:
        global_load_ubyte v128, v3, s[68:69]
        global_load_ubyte v129, v3, s[68:69] offset:68
        global_load_ubyte v112, v2, s[68:69] offset:1
        global_load_ubyte v113, v2, s[70:71] offset:1
        global_load_ubyte v114, v2, s[72:73] offset:1
        global_load_ubyte v115, v2, s[74:75] offset:1
        global_load_ubyte v116, v2, s[68:69] offset:35
        global_load_ubyte v117, v2, s[70:71] offset:35
        global_load_ubyte v118, v2, s[72:73] offset:35
        global_load_ubyte v119, v2, s[74:75] offset:35
        global_load_ubyte v120, v2, s[68:69] offset:69
        global_load_ubyte v121, v2, s[70:71] offset:69
        global_load_ubyte v122, v2, s[72:73] offset:69
        global_load_ubyte v123, v2, s[74:75] offset:69
        global_load_ubyte v124, v2, s[68:69] offset:103
        global_load_ubyte v125, v2, s[70:71] offset:103
        global_load_ubyte v126, v2, s[72:73] offset:103
        global_load_ubyte v127, v2, s[74:75] offset:103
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
        v_lshlrev_b32 v128, 23, v128
        v_cmp_class_f32 vcc_lo, v128, 0x240
        s_wait_alu 0xfffd
        v_cndmask_b32 v14, 0, v7, vcc_lo
        v_or_b32 v128, v128, v14
        s_wait_loadcnt 0x2c
        v_lshl_or_b32 v13, v113, 8, v112
        v_lshl_or_b32 v12, v115, 8, v114
        v_lshl_or_b32 v13, v12, 16, v13
        v_permlanex16_b32 v12, v13, s76, s77
        v_cndmask_b32 v112, v13, v12, s78
        v_cndmask_b32 v113, v12, v13, s78
        v_lshrrev_b32 v14, v5, v112
        v_lshlrev_b32 v112, v6, v112
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v112, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v128, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v128, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v128, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v128, v11 row_share:12 row_mask:0xf bank_mask:0xf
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
        v_lshrrev_b32 v14, v5, v113
        v_lshlrev_b32 v113, v6, v113
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v113, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v128, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v128, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v128, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v128, v11 row_share:13 row_mask:0xf bank_mask:0xf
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
        v_lshl_or_b32 v13, v117, 8, v116
        v_lshl_or_b32 v12, v119, 8, v118
        v_lshl_or_b32 v13, v12, 16, v13
        v_permlanex16_b32 v12, v13, s76, s77
        v_cndmask_b32 v116, v13, v12, s78
        v_cndmask_b32 v117, v12, v13, s78
        v_lshrrev_b32 v14, v5, v116
        v_lshlrev_b32 v116, v6, v116
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v116, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v128, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v128, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v128, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v128, v11 row_share:14 row_mask:0xf bank_mask:0xf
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
        v_lshrrev_b32 v14, v5, v117
        v_lshlrev_b32 v117, v6, v117
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v117, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v128, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v128, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v128, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v128, v11 row_share:15 row_mask:0xf bank_mask:0xf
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
        v_lshlrev_b32 v129, 23, v129
        v_cmp_class_f32 vcc_lo, v129, 0x240
        s_wait_alu 0xfffd
        v_cndmask_b32 v14, 0, v7, vcc_lo
        v_or_b32 v129, v129, v14
        v_lshl_or_b32 v13, v121, 8, v120
        v_lshl_or_b32 v12, v123, 8, v122
        v_lshl_or_b32 v13, v12, 16, v13
        v_permlanex16_b32 v12, v13, s76, s77
        v_cndmask_b32 v120, v13, v12, s78
        v_cndmask_b32 v121, v12, v13, s78
        v_lshrrev_b32 v14, v5, v120
        v_lshlrev_b32 v120, v6, v120
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v120, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v129, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v129, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v129, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v129, v11 row_share:12 row_mask:0xf bank_mask:0xf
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
        v_lshrrev_b32 v14, v5, v121
        v_lshlrev_b32 v121, v6, v121
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v121, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v129, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v129, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v129, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v129, v11 row_share:13 row_mask:0xf bank_mask:0xf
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
        v_lshl_or_b32 v13, v125, 8, v124
        v_lshl_or_b32 v12, v127, 8, v126
        v_lshl_or_b32 v13, v12, 16, v13
        v_permlanex16_b32 v12, v13, s76, s77
        v_cndmask_b32 v124, v13, v12, s78
        v_cndmask_b32 v125, v12, v13, s78
        v_lshrrev_b32 v14, v5, v124
        v_lshlrev_b32 v124, v6, v124
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v124, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v129, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v129, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v129, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v129, v11 row_share:14 row_mask:0xf bank_mask:0xf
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
        v_lshrrev_b32 v14, v5, v125
        v_lshlrev_b32 v125, v6, v125
        v_and_b32 v14, s84, v14
        v_perm_b32 v12, s87, s86, v14
        v_perm_b32 v13, s89, s88, v14
        v_and_or_b32 v12, v125, s85, v12
        v_perm_b32 v8, v12, v13, s90
        v_perm_b32 v9, v12, v13, s91
        v_perm_b32 v10, v12, v13, s92
        v_perm_b32 v11, v12, v13, s93
        v_mul_f32_dpp v8, v129, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v129, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v129, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v129, v11 row_share:15 row_mask:0xf bank_mask:0xf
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
        v_add_u32 v2, 136, v2
        v_add_u32 v3, 136, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn39x16
        s_branch .Lreduce16
.Ltype21x16:
        s_mul_i32 s96, s10, 110
        s_mul_i32 s98, s96, s99
        s_add_u32 s68, s4, s98
        s_addc_u32 s69, s5, 0
        s_add_u32 s70, s68, s96
        s_addc_u32 s71, s69, 0
        s_add_u32 s72, s70, s96
        s_addc_u32 s73, s71, 0
        s_add_u32 s74, s72, s96
        s_addc_u32 s75, s73, 0
        s_mov_b32 s84, 0x7fffffff
        v_bfe_u32 v3, v0, 2, 2
        v_mul_u32_u24 v3, s96, v3
        v_and_b32 v4, 3, v0
        v_lshrrev_b32 v2, 2, v0
        v_lshl_or_b32 v2, v4, 3, v2
        v_mov_b32 v140, 0
        v_lshlrev_b32 v141, 2, v4
        v_and_b32 v5, 2, v0
        v_cmp_eq_u32 vcc_lo, 0, v5
        v_mov_b32 v6, 0x03020706
        v_mov_b32 v7, 0x05040100
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_and_b32 v5, 1, v0
        v_cmp_eq_u32 vcc_lo, 0, v5
        v_mov_b32 v7, 0x03070105
        v_mov_b32 v5, 0x06020400
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v7, v5, vcc_lo
        v_mov_b32 v5, v2
        v_sub_u32 v4, 31, v0
.Lturn21x16:
        global_load_ushort v12, v3, s[68:69]
        global_load_dword v13, v3, s[68:69] offset:106
        global_load_ubyte v128, v2, s[68:69] offset:2
        global_load_dword v136, v140, s[68:69] offset:66
        global_load_ubyte v129, v2, s[70:71] offset:2
        global_load_dword v137, v140, s[70:71] offset:66
        global_load_ubyte v130, v2, s[72:73] offset:2
        global_load_dword v138, v140, s[72:73] offset:66
        global_load_ubyte v131, v2, s[74:75] offset:2
        global_load_dword v139, v140, s[74:75] offset:66
        global_load_dwordx4 v[112:115], v140, s[68:69] offset:74
        global_load_dwordx4 v[116:119], v140, s[70:71] offset:74
        global_load_dwordx4 v[120:123], v140, s[72:73] offset:74
        global_load_dwordx4 v[124:127], v140, s[74:75] offset:74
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
        s_wait_loadcnt 0x1c
        v_cvt_f32_f16 v12, v12
        v_lshrrev_b32 v13, v141, v13
        v_bfe_u32 v142, v13, 0, 4
        v_lshl_or_b32 v142, v142, 1, 1
        v_cvt_f32_u32 v142, v142
        v_mul_f32 v142, v12, v142
        v_bfe_u32 v143, v13, 16, 4
        v_lshl_or_b32 v143, v143, 1, 1
        v_cvt_f32_u32 v143, v143
        v_mul_f32 v143, v12, v143
        s_wait_loadcnt 0x14
        v_bfe_u32 v136, v136, v5, 1
        v_lshl_or_b32 v128, v136, 8, v128
        v_lshlrev_b32 v128, 2, v128
        global_load_dword v128, v128, s[12:13] offset:4224
        v_bfe_u32 v137, v137, v5, 1
        v_lshl_or_b32 v129, v137, 8, v129
        v_lshlrev_b32 v129, 2, v129
        global_load_dword v129, v129, s[12:13] offset:4224
        v_bfe_u32 v138, v138, v5, 1
        v_lshl_or_b32 v130, v138, 8, v130
        v_lshlrev_b32 v130, 2, v130
        global_load_dword v130, v130, s[12:13] offset:4224
        v_bfe_u32 v139, v139, v5, 1
        v_lshl_or_b32 v131, v139, 8, v131
        v_lshlrev_b32 v131, 2, v131
        global_load_dword v131, v131, s[12:13] offset:4224
        global_load_ubyte v132, v2, s[68:69] offset:34
        global_load_dword v136, v140, s[68:69] offset:70
        global_load_ubyte v133, v2, s[70:71] offset:34
        global_load_dword v137, v140, s[70:71] offset:70
        global_load_ubyte v134, v2, s[72:73] offset:34
        global_load_dword v138, v140, s[72:73] offset:70
        global_load_ubyte v135, v2, s[74:75] offset:34
        global_load_dword v139, v140, s[74:75] offset:70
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
        s_wait_loadcnt 0x2c
        s_wait_loadcnt 0x18
        v_mov_b32_dpp v12, v128 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v129 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v130 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v131 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32 v128, v12, v128, v6
        v_perm_b32 v129, v13, v129, v6
        v_perm_b32 v130, v14, v130, v6
        v_perm_b32 v131, v15, v131, v6
        v_mov_b32_dpp v12, v128 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v129 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v130 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v131 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v128, v12, v128, v7
        v_perm_b32 v129, v13, v129, v7
        v_perm_b32 v130, v14, v130, v7
        v_perm_b32 v131, v15, v131, v7
        v_lshlrev_b32 v12, v4, v112
        v_lshlrev_b32 v13, v4, v116
        v_lshlrev_b32 v14, v4, v120
        v_lshlrev_b32 v15, v4, v124
        v_cvt_f32_ubyte0 v8, v128
        v_cvt_f32_ubyte0 v9, v129
        v_cvt_f32_ubyte0 v10, v130
        v_cvt_f32_ubyte0 v11, v131
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v142, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v142, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v142, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v142, v11 row_share:12 row_mask:0xf bank_mask:0xf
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
        s_wait_loadcnt 0x20
        v_bfe_u32 v136, v136, v5, 1
        v_lshl_or_b32 v132, v136, 8, v132
        v_lshlrev_b32 v132, 2, v132
        global_load_dword v132, v132, s[12:13] offset:4224
        v_bfe_u32 v137, v137, v5, 1
        v_lshl_or_b32 v133, v137, 8, v133
        v_lshlrev_b32 v133, 2, v133
        global_load_dword v133, v133, s[12:13] offset:4224
        v_bfe_u32 v138, v138, v5, 1
        v_lshl_or_b32 v134, v138, 8, v134
        v_lshlrev_b32 v134, 2, v134
        global_load_dword v134, v134, s[12:13] offset:4224
        v_bfe_u32 v139, v139, v5, 1
        v_lshl_or_b32 v135, v139, 8, v135
        v_lshlrev_b32 v135, 2, v135
        global_load_dword v135, v135, s[12:13] offset:4224
        v_lshlrev_b32 v12, v4, v113
        v_lshlrev_b32 v13, v4, v117
        v_lshlrev_b32 v14, v4, v121
        v_lshlrev_b32 v15, v4, v125
        v_cvt_f32_ubyte1 v8, v128
        v_cvt_f32_ubyte1 v9, v129
        v_cvt_f32_ubyte1 v10, v130
        v_cvt_f32_ubyte1 v11, v131
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v142, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v142, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v142, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v142, v11 row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x14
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
        v_lshlrev_b32 v12, v4, v114
        v_lshlrev_b32 v13, v4, v118
        v_lshlrev_b32 v14, v4, v122
        v_lshlrev_b32 v15, v4, v126
        v_cvt_f32_ubyte2 v8, v128
        v_cvt_f32_ubyte2 v9, v129
        v_cvt_f32_ubyte2 v10, v130
        v_cvt_f32_ubyte2 v11, v131
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v142, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v142, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v142, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v142, v11 row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x14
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
        v_lshlrev_b32 v12, v4, v115
        v_lshlrev_b32 v13, v4, v119
        v_lshlrev_b32 v14, v4, v123
        v_lshlrev_b32 v15, v4, v127
        v_cvt_f32_ubyte3 v8, v128
        v_cvt_f32_ubyte3 v9, v129
        v_cvt_f32_ubyte3 v10, v130
        v_cvt_f32_ubyte3 v11, v131
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v142, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v142, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v142, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v142, v11 row_share:15 row_mask:0xf bank_mask:0xf
        global_load_dwordx4 v[112:115], v140, s[68:69] offset:90
        global_load_dwordx4 v[116:119], v140, s[70:71] offset:90
        global_load_dwordx4 v[120:123], v140, s[72:73] offset:90
        global_load_dwordx4 v[124:127], v140, s[74:75] offset:90
        s_wait_loadcnt 0x14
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
        s_wait_loadcnt 0x10
        v_mov_b32_dpp v12, v132 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v133 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v134 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v135 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32 v132, v12, v132, v6
        v_perm_b32 v133, v13, v133, v6
        v_perm_b32 v134, v14, v134, v6
        v_perm_b32 v135, v15, v135, v6
        v_mov_b32_dpp v12, v132 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v133 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v134 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v135 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v132, v12, v132, v7
        v_perm_b32 v133, v13, v133, v7
        v_perm_b32 v134, v14, v134, v7
        v_perm_b32 v135, v15, v135, v7
        v_lshlrev_b32 v12, v4, v112
        v_lshlrev_b32 v13, v4, v116
        v_lshlrev_b32 v14, v4, v120
        v_lshlrev_b32 v15, v4, v124
        v_cvt_f32_ubyte0 v8, v132
        v_cvt_f32_ubyte0 v9, v133
        v_cvt_f32_ubyte0 v10, v134
        v_cvt_f32_ubyte0 v11, v135
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v143, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v143, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v143, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v143, v11 row_share:12 row_mask:0xf bank_mask:0xf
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
        v_lshlrev_b32 v12, v4, v113
        v_lshlrev_b32 v13, v4, v117
        v_lshlrev_b32 v14, v4, v121
        v_lshlrev_b32 v15, v4, v125
        v_cvt_f32_ubyte1 v8, v132
        v_cvt_f32_ubyte1 v9, v133
        v_cvt_f32_ubyte1 v10, v134
        v_cvt_f32_ubyte1 v11, v135
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v143, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v143, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v143, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v143, v11 row_share:13 row_mask:0xf bank_mask:0xf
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
        v_lshlrev_b32 v12, v4, v114
        v_lshlrev_b32 v13, v4, v118
        v_lshlrev_b32 v14, v4, v122
        v_lshlrev_b32 v15, v4, v126
        v_cvt_f32_ubyte2 v8, v132
        v_cvt_f32_ubyte2 v9, v133
        v_cvt_f32_ubyte2 v10, v134
        v_cvt_f32_ubyte2 v11, v135
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v143, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v143, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v143, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v143, v11 row_share:14 row_mask:0xf bank_mask:0xf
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
        v_lshlrev_b32 v12, v4, v115
        v_lshlrev_b32 v13, v4, v119
        v_lshlrev_b32 v14, v4, v123
        v_lshlrev_b32 v15, v4, v127
        v_cvt_f32_ubyte3 v8, v132
        v_cvt_f32_ubyte3 v9, v133
        v_cvt_f32_ubyte3 v10, v134
        v_cvt_f32_ubyte3 v11, v135
        v_bfi_b32 v8, s84, v8, v12
        v_bfi_b32 v9, s84, v9, v13
        v_bfi_b32 v10, s84, v10, v14
        v_bfi_b32 v11, s84, v11, v15
        v_mul_f32_dpp v8, v143, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v143, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v143, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v143, v11 row_share:15 row_mask:0xf bank_mask:0xf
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
        v_add_u32 v140, 110, v140
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 110, v2
        v_add_u32 v3, 110, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn21x16
        s_branch .Lreduce16
.Ltype18x16:
        s_mul_i32 s96, s10, 98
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
        v_lshrrev_b32 v2, 2, v0
        v_lshl_or_b32 v2, v4, 3, v2
        v_mov_b32 v140, 0
        v_lshlrev_b32 v141, 2, v4
        v_and_b32 v5, 2, v0
        v_cmp_eq_u32 vcc_lo, 0, v5
        v_mov_b32 v6, 0x03020706
        v_mov_b32 v7, 0x05040100
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_and_b32 v5, 1, v0
        v_cmp_eq_u32 vcc_lo, 0, v5
        v_mov_b32 v7, 0x03070105
        v_mov_b32 v5, 0x06020400
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v7, v5, vcc_lo
        v_lshlrev_b32 v5, 2, v4
        v_add_u32 v5, v3, v5
        v_and_b32 v4, 7, v0
        v_cmp_eq_u32 vcc_lo, 7, v4
        v_lshlrev_b32 v4, v4, 1
        v_mov_b32 v12, 127
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v12, vcc_lo
        v_lshrrev_b32 v12, 3, v0
        v_mul_u32_u24 v12, 7, v12
        v_lshlrev_b32 v4, v12, v4
.Lturn18x16:
        global_load_ushort v12, v3, s[68:69]
        global_load_ubyte v13, v5, s[68:69] offset:69
        global_load_ubyte v14, v5, s[68:69] offset:85
        global_load_ubyte v128, v2, s[68:69] offset:2
        global_load_ubyte v129, v2, s[70:71] offset:2
        global_load_ubyte v130, v2, s[72:73] offset:2
        global_load_ubyte v131, v2, s[74:75] offset:2
        global_load_dwordx4 v[112:115], v140, s[68:69] offset:66
        global_load_dwordx4 v[116:119], v140, s[70:71] offset:66
        global_load_dwordx4 v[120:123], v140, s[72:73] offset:66
        global_load_dwordx4 v[124:127], v140, s[74:75] offset:66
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
        s_wait_loadcnt 0x18
        v_cvt_f32_f16 v12, v12
        v_mul_f32 v12, 0x3e800000, v12
        v_lshrrev_b32 v142, 3, v13
        v_or_b32 v142, 1, v142
        v_cvt_f32_u32 v142, v142
        v_mul_f32 v142, v12, v142
        v_lshrrev_b32 v143, 3, v14
        v_or_b32 v143, 1, v143
        v_cvt_f32_u32 v143, v143
        v_mul_f32 v143, v12, v143
        s_wait_loadcnt 0x14
        v_lshlrev_b32 v128, 2, v128
        global_load_dword v128, v128, s[12:13] offset:4224
        v_lshlrev_b32 v129, 2, v129
        global_load_dword v129, v129, s[12:13] offset:4224
        v_lshlrev_b32 v130, 2, v130
        global_load_dword v130, v130, s[12:13] offset:4224
        v_lshlrev_b32 v131, 2, v131
        global_load_dword v131, v131, s[12:13] offset:4224
        global_load_ubyte v132, v2, s[68:69] offset:34
        global_load_ubyte v133, v2, s[70:71] offset:34
        global_load_ubyte v134, v2, s[72:73] offset:34
        global_load_ubyte v135, v2, s[74:75] offset:34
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
        s_wait_loadcnt 0x28
        s_wait_loadcnt 0x14
        v_mov_b32_dpp v12, v128 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v129 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v130 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v131 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32 v128, v12, v128, v6
        v_perm_b32 v129, v13, v129, v6
        v_perm_b32 v130, v14, v130, v6
        v_perm_b32 v131, v15, v131, v6
        v_mov_b32_dpp v12, v128 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v129 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v130 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v131 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v128, v12, v128, v7
        v_perm_b32 v129, v13, v129, v7
        v_perm_b32 v130, v14, v130, v7
        v_perm_b32 v131, v15, v131, v7
        v_and_b32 v12, v4, v112
        v_and_b32 v13, v4, v116
        v_and_b32 v14, v4, v120
        v_and_b32 v15, v4, v124
        v_cvt_f32_ubyte0 v8, v128
        v_cvt_f32_ubyte0 v9, v129
        v_cvt_f32_ubyte0 v10, v130
        v_cvt_f32_ubyte0 v11, v131
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v142, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v142, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v142, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v142, v11 row_share:12 row_mask:0xf bank_mask:0xf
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
        s_wait_loadcnt 0x20
        v_lshlrev_b32 v132, 2, v132
        global_load_dword v132, v132, s[12:13] offset:4224
        v_lshlrev_b32 v133, 2, v133
        global_load_dword v133, v133, s[12:13] offset:4224
        v_lshlrev_b32 v134, 2, v134
        global_load_dword v134, v134, s[12:13] offset:4224
        v_lshlrev_b32 v135, 2, v135
        global_load_dword v135, v135, s[12:13] offset:4224
        v_and_b32 v12, v4, v113
        v_and_b32 v13, v4, v117
        v_and_b32 v14, v4, v121
        v_and_b32 v15, v4, v125
        v_cvt_f32_ubyte1 v8, v128
        v_cvt_f32_ubyte1 v9, v129
        v_cvt_f32_ubyte1 v10, v130
        v_cvt_f32_ubyte1 v11, v131
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v142, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v142, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v142, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v142, v11 row_share:13 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x14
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
        v_and_b32 v12, v4, v114
        v_and_b32 v13, v4, v118
        v_and_b32 v14, v4, v122
        v_and_b32 v15, v4, v126
        v_cvt_f32_ubyte2 v8, v128
        v_cvt_f32_ubyte2 v9, v129
        v_cvt_f32_ubyte2 v10, v130
        v_cvt_f32_ubyte2 v11, v131
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v142, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v142, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v142, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v142, v11 row_share:14 row_mask:0xf bank_mask:0xf
        s_wait_loadcnt 0x14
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
        v_and_b32 v12, v4, v115
        v_and_b32 v13, v4, v119
        v_and_b32 v14, v4, v123
        v_and_b32 v15, v4, v127
        v_cvt_f32_ubyte3 v8, v128
        v_cvt_f32_ubyte3 v9, v129
        v_cvt_f32_ubyte3 v10, v130
        v_cvt_f32_ubyte3 v11, v131
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v142, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v142, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v142, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v142, v11 row_share:15 row_mask:0xf bank_mask:0xf
        global_load_dwordx4 v[112:115], v140, s[68:69] offset:82
        global_load_dwordx4 v[116:119], v140, s[70:71] offset:82
        global_load_dwordx4 v[120:123], v140, s[72:73] offset:82
        global_load_dwordx4 v[124:127], v140, s[74:75] offset:82
        s_wait_loadcnt 0x14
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
        s_wait_loadcnt 0x10
        v_mov_b32_dpp v12, v132 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v133 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v134 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v135 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_perm_b32 v132, v12, v132, v6
        v_perm_b32 v133, v13, v133, v6
        v_perm_b32 v134, v14, v134, v6
        v_perm_b32 v135, v15, v135, v6
        v_mov_b32_dpp v12, v132 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v13, v133 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v14, v134 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v135 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_perm_b32 v132, v12, v132, v7
        v_perm_b32 v133, v13, v133, v7
        v_perm_b32 v134, v14, v134, v7
        v_perm_b32 v135, v15, v135, v7
        v_and_b32 v12, v4, v112
        v_and_b32 v13, v4, v116
        v_and_b32 v14, v4, v120
        v_and_b32 v15, v4, v124
        v_cvt_f32_ubyte0 v8, v132
        v_cvt_f32_ubyte0 v9, v133
        v_cvt_f32_ubyte0 v10, v134
        v_cvt_f32_ubyte0 v11, v135
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v143, v8 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v143, v9 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v143, v10 row_share:8 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v143, v11 row_share:12 row_mask:0xf bank_mask:0xf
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
        v_and_b32 v12, v4, v113
        v_and_b32 v13, v4, v117
        v_and_b32 v14, v4, v121
        v_and_b32 v15, v4, v125
        v_cvt_f32_ubyte1 v8, v132
        v_cvt_f32_ubyte1 v9, v133
        v_cvt_f32_ubyte1 v10, v134
        v_cvt_f32_ubyte1 v11, v135
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v143, v8 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v143, v9 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v143, v10 row_share:9 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v143, v11 row_share:13 row_mask:0xf bank_mask:0xf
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
        v_and_b32 v12, v4, v114
        v_and_b32 v13, v4, v118
        v_and_b32 v14, v4, v122
        v_and_b32 v15, v4, v126
        v_cvt_f32_ubyte2 v8, v132
        v_cvt_f32_ubyte2 v9, v133
        v_cvt_f32_ubyte2 v10, v134
        v_cvt_f32_ubyte2 v11, v135
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v143, v8 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v143, v9 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v143, v10 row_share:10 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v143, v11 row_share:14 row_mask:0xf bank_mask:0xf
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
        v_and_b32 v12, v4, v115
        v_and_b32 v13, v4, v119
        v_and_b32 v14, v4, v123
        v_and_b32 v15, v4, v127
        v_cvt_f32_ubyte3 v8, v132
        v_cvt_f32_ubyte3 v9, v133
        v_cvt_f32_ubyte3 v10, v134
        v_cvt_f32_ubyte3 v11, v135
        v_bcnt_u32_b32 v12, v12, 0
        v_bcnt_u32_b32 v13, v13, 0
        v_bcnt_u32_b32 v14, v14, 0
        v_bcnt_u32_b32 v15, v15, 0
        v_lshl_or_b32 v8, v12, 31, v8
        v_lshl_or_b32 v9, v13, 31, v9
        v_lshl_or_b32 v10, v14, 31, v10
        v_lshl_or_b32 v11, v15, 31, v11
        v_mul_f32_dpp v8, v143, v8 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v9, v143, v9 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v10, v143, v10 row_share:11 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v11, v143, v11 row_share:15 row_mask:0xf bank_mask:0xf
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
        v_add_u32 v140, 98, v140
        v_add_u32 v5, 98, v5
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 98, v2
        v_add_u32 v3, 98, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn18x16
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
        s_wait_alu 0xfffd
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
