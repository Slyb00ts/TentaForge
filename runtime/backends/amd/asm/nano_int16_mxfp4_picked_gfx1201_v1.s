// =============================================================================
// File: nano_int16_mxfp4_picked_gfx1201_v1.s
// Description: MXFP4 rows, a wave's in one piece, by the Q16B32 token rows of a step that the slots of a record name, activated and stored as Q16B32 token tiles.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_int16_mxfp4_picked_gfx1201_v1.s
// =============================================================================

        .text
        // s26 the record, s27 its group of 32 matrix rows. Empty records form a suffix.
        s_lshr_b32 s26, ttmp9, 7
        s_and_b32 s27, ttmp9, 127
.Lmore:
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_load_dwordx2 s[20:21], s[0:1], 0x40
        s_mov_b32 s60, 0x4b400000
        v_and_b32 v0, 31, v0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s28, s26, 5
        s_wait_alu 0xfffe
        s_add_u32 s10, s10, s28
        s_addc_u32 s11, s11, 0
        s_load_dwordx8 s[44:51], s[10:11], 0x0
        s_mul_i32 s28, s27, 13056
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s49, 0
        s_cbranch_scc1 .Ldone
        s_add_u32 s4, s4, s44
        s_addc_u32 s5, s5, s45
        s_wait_alu 0xfffe
        s_add_u32 s4, s4, s28
        s_addc_u32 s5, s5, 0
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, s47
        s_lshl_b32 s28, s48, 6
        s_wait_alu 0xfffe
        s_add_u32 s20, s20, s28
        s_addc_u32 s21, s21, 0
        s_mov_b32 s58, 0x43800000
        s_mov_b32 s59, 0x4b400080
        s_mov_b32 s61, 0x0f0f0f0f
        s_mov_b32 s62, 0x08080808
        s_mov_b32 s64, 0x030201ff
        s_mov_b32 s63, 0xf3f7f904
        s_mov_b32 s66, 0x0201ff00
        s_mov_b32 s65, 0x0b0705fc
        v_mov_b32 v8, s60
        v_mov_b32 v9, s60
        v_mov_b32 v10, s60
        v_mov_b32 v11, s60
        v_mov_b32 v12, s60
        v_mov_b32 v13, s60
        v_mov_b32 v14, s60
        v_mov_b32 v15, s60
        v_and_b32 v7, 15, v0
        v_add_nc_u32 v16, 0, v7
        v_cmp_gt_u32 s70, s49, v16
        v_lshlrev_b32 v7, 2, v7
        s_mov_b32 exec_lo, s70
        global_load_dword v3, v7, s[20:21] offset:0
        s_mov_b32 exec_lo, -1
        v_and_b32 v7, 7, v0
        v_lshrrev_b32 v16, 4, v0
        v_lshl_add_u32 v7, v16, 3, v7
        v_add_nc_u32 v16, 0, v7
        v_cmp_gt_u32 s71, s49, v16
        v_lshlrev_b32 v7, 2, v7
        s_mov_b32 exec_lo, s71
        global_load_dword v4, v7, s[20:21] offset:0
        s_mov_b32 exec_lo, -1
        v_and_b32 v7, 15, v0
        v_add_nc_u32 v16, 16, v7
        v_cmp_gt_u32 s72, s49, v16
        v_lshlrev_b32 v7, 2, v7
        s_mov_b32 exec_lo, s72
        global_load_dword v5, v7, s[20:21] offset:64
        s_mov_b32 exec_lo, -1
        v_and_b32 v7, 7, v0
        v_lshrrev_b32 v16, 4, v0
        v_lshl_add_u32 v7, v16, 3, v7
        v_add_nc_u32 v16, 16, v7
        v_cmp_gt_u32 s73, s49, v16
        v_lshlrev_b32 v7, 2, v7
        s_mov_b32 exec_lo, s73
        global_load_dword v6, v7, s[20:21] offset:64
        s_mov_b32 exec_lo, -1
        // the wave's rows, whose last piece is half a one
        v_lshlrev_b32 v1, 4, v0
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:0
        global_load_dwordx4 v[100:103], v1, s[4:5] offset:512
        global_load_dwordx4 v[104:107], v1, s[4:5] offset:1024
        global_load_dwordx4 v[108:111], v1, s[4:5] offset:1536
        global_load_dwordx4 v[112:115], v1, s[4:5] offset:2048
        global_load_dwordx4 v[116:119], v1, s[4:5] offset:2560
        global_load_dwordx4 v[120:123], v1, s[4:5] offset:3072
        global_load_dwordx4 v[124:127], v1, s[4:5] offset:3584
        global_load_dwordx4 v[128:131], v1, s[4:5] offset:4096
        global_load_dwordx4 v[132:135], v1, s[4:5] offset:4608
        global_load_dwordx4 v[136:139], v1, s[4:5] offset:5120
        global_load_dwordx4 v[140:143], v1, s[4:5] offset:5632
        global_load_dwordx4 v[144:147], v1, s[4:5] offset:6144
        global_load_dwordx4 v[148:151], v1, s[4:5] offset:6656
        global_load_dwordx4 v[152:155], v1, s[4:5] offset:7168
        global_load_dwordx4 v[156:159], v1, s[4:5] offset:7680
        global_load_dwordx4 v[160:163], v1, s[4:5] offset:8192
        global_load_dwordx4 v[164:167], v1, s[4:5] offset:8704
        global_load_dwordx4 v[168:171], v1, s[4:5] offset:9216
        global_load_dwordx4 v[172:175], v1, s[4:5] offset:9728
        global_load_dwordx4 v[176:179], v1, s[4:5] offset:10240
        global_load_dwordx4 v[180:183], v1, s[4:5] offset:10752
        global_load_dwordx4 v[184:187], v1, s[4:5] offset:11264
        global_load_dwordx4 v[188:191], v1, s[4:5] offset:11776
        global_load_dwordx4 v[192:195], v1, s[4:5] offset:12288
        s_mov_b32 exec_lo, 0xffff
        global_load_dwordx4 v[196:199], v1, s[4:5] offset:12800
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x1a
        v_lshrrev_b32 v7, 4, v3
        v_and_b32 v3, 15, v3
        v_mul_u32_u24 v7, 26112, v7
        v_and_b32 v16, 16, v0
        v_or_b32 v3, v3, v16
        v_lshl_add_u32 v3, v3, 4, v7
        v_lshrrev_b32 v7, 4, v4
        v_and_b32 v4, 15, v4
        v_mul_u32_u24 v7, 26112, v7
        v_lshl_add_u32 v4, v4, 2, v7
        v_lshrrev_b32 v7, 4, v5
        v_and_b32 v5, 15, v5
        v_mul_u32_u24 v7, 26112, v7
        v_and_b32 v16, 16, v0
        v_or_b32 v5, v5, v16
        v_lshl_add_u32 v5, v5, 4, v7
        v_lshrrev_b32 v7, 4, v6
        v_and_b32 v6, 15, v6
        v_mul_u32_u24 v7, 26112, v7
        v_lshl_add_u32 v6, v6, 2, v7
        s_mov_b32 exec_lo, s70
        global_load_dwordx4 v[200:203], v3, s[6:7] offset:64
        global_load_dwordx4 v[204:207], v3, s[6:7] offset:576
        s_mov_b32 exec_lo, s71
        global_load_dword v208, v4, s[6:7] offset:0
        s_mov_b32 exec_lo, -1
        s_mov_b32 exec_lo, s70
        global_load_dwordx4 v[209:212], v3, s[6:7] offset:1152
        global_load_dwordx4 v[213:216], v3, s[6:7] offset:1664
        s_mov_b32 exec_lo, s71
        global_load_dword v217, v4, s[6:7] offset:1088
        s_mov_b32 exec_lo, -1
        s_mov_b32 exec_lo, s70
        global_load_dwordx4 v[218:221], v3, s[6:7] offset:2240
        global_load_dwordx4 v[222:225], v3, s[6:7] offset:2752
        s_mov_b32 exec_lo, s71
        global_load_dword v226, v4, s[6:7] offset:2176
        s_mov_b32 exec_lo, -1
        s_mov_b32 exec_lo, s70
        global_load_dwordx4 v[227:230], v3, s[6:7] offset:3328
        global_load_dwordx4 v[231:234], v3, s[6:7] offset:3840
        s_mov_b32 exec_lo, s71
        global_load_dword v235, v4, s[6:7] offset:3264
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0xc
        ds_store_b128 v1, v[96:99] offset:0
        ds_store_b128 v1, v[100:103] offset:512
        ds_store_b128 v1, v[104:107] offset:1024
        ds_store_b128 v1, v[108:111] offset:1536
        ds_store_b128 v1, v[112:115] offset:2048
        ds_store_b128 v1, v[116:119] offset:2560
        ds_store_b128 v1, v[120:123] offset:3072
        ds_store_b128 v1, v[124:127] offset:3584
        ds_store_b128 v1, v[128:131] offset:4096
        ds_store_b128 v1, v[132:135] offset:4608
        ds_store_b128 v1, v[136:139] offset:5120
        ds_store_b128 v1, v[140:143] offset:5632
        ds_store_b128 v1, v[144:147] offset:6144
        ds_store_b128 v1, v[148:151] offset:6656
        ds_store_b128 v1, v[152:155] offset:7168
        ds_store_b128 v1, v[156:159] offset:7680
        ds_store_b128 v1, v[160:163] offset:8192
        ds_store_b128 v1, v[164:167] offset:8704
        ds_store_b128 v1, v[168:171] offset:9216
        ds_store_b128 v1, v[172:175] offset:9728
        ds_store_b128 v1, v[176:179] offset:10240
        ds_store_b128 v1, v[180:183] offset:10752
        ds_store_b128 v1, v[184:187] offset:11264
        ds_store_b128 v1, v[188:191] offset:11776
        ds_store_b128 v1, v[192:195] offset:12288
        s_mov_b32 exec_lo, 0xffff
        ds_store_b128 v1, v[196:199] offset:12800
        s_mov_b32 exec_lo, -1
        v_and_b32 v7, 15, v0
        v_mul_u32_u24 v2, 408, v7
        v_lshrrev_b32 v7, 4, v0
        v_lshl_add_u32 v1, v7, 3, v2
        s_wait_dscnt 0
        s_cmp_le_u32 s49, 2
        s_cbranch_scc1 .Lfew
        s_cmp_le_u32 s49, 16
        s_cbranch_scc1 .Lone
        s_mov_b32 exec_lo, s72
        global_load_dwordx4 v[96:99], v5, s[6:7] offset:64
        global_load_dwordx4 v[100:103], v5, s[6:7] offset:576
        s_mov_b32 exec_lo, s73
        global_load_dword v104, v6, s[6:7] offset:0
        s_mov_b32 exec_lo, -1
        s_mov_b32 exec_lo, s70
        global_load_dwordx4 v[209:212], v3, s[6:7] offset:1152
        global_load_dwordx4 v[213:216], v3, s[6:7] offset:1664
        s_mov_b32 exec_lo, s71
        global_load_dword v217, v4, s[6:7] offset:1088
        s_mov_b32 exec_lo, -1
        s_mov_b32 exec_lo, s72
        global_load_dwordx4 v[105:108], v5, s[6:7] offset:1152
        global_load_dwordx4 v[109:112], v5, s[6:7] offset:1664
        s_mov_b32 exec_lo, s73
        global_load_dword v113, v6, s[6:7] offset:1088
        s_mov_b32 exec_lo, -1
        s_mov_b32 exec_lo, s70
        global_load_dwordx4 v[218:221], v3, s[6:7] offset:2240
        global_load_dwordx4 v[222:225], v3, s[6:7] offset:2752
        s_mov_b32 exec_lo, s71
        global_load_dword v226, v4, s[6:7] offset:2176
        s_mov_b32 exec_lo, -1
        s_mov_b32 exec_lo, s72
        global_load_dwordx4 v[114:117], v5, s[6:7] offset:2240
        global_load_dwordx4 v[118:121], v5, s[6:7] offset:2752
        s_mov_b32 exec_lo, s73
        global_load_dword v122, v6, s[6:7] offset:2176
        s_mov_b32 exec_lo, -1
        s_mov_b32 exec_lo, s70
        global_load_dwordx4 v[227:230], v3, s[6:7] offset:3328
        global_load_dwordx4 v[231:234], v3, s[6:7] offset:3840
        s_mov_b32 exec_lo, s71
        global_load_dword v235, v4, s[6:7] offset:3264
        s_mov_b32 exec_lo, -1
        s_mov_b32 exec_lo, s72
        global_load_dwordx4 v[123:126], v5, s[6:7] offset:3328
        global_load_dwordx4 v[127:130], v5, s[6:7] offset:3840
        s_mov_b32 exec_lo, s73
        global_load_dword v131, v6, s[6:7] offset:3264
        s_mov_b32 exec_lo, -1
        v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0
        v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v19, 0
        v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v21, 0
        v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v23, 0
        v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
        v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v51, 0
        v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v53, 0
        v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v55, 0
        v_dual_mov_b32 v24, 0 :: v_dual_mov_b32 v25, 0
        v_dual_mov_b32 v26, 0 :: v_dual_mov_b32 v27, 0
        v_dual_mov_b32 v28, 0 :: v_dual_mov_b32 v29, 0
        v_dual_mov_b32 v30, 0 :: v_dual_mov_b32 v31, 0
        v_dual_mov_b32 v56, 0 :: v_dual_mov_b32 v57, 0
        v_dual_mov_b32 v58, 0 :: v_dual_mov_b32 v59, 0
        v_dual_mov_b32 v60, 0 :: v_dual_mov_b32 v61, 0
        v_dual_mov_b32 v62, 0 :: v_dual_mov_b32 v63, 0
        ds_load_b96 v[64:66], v1 offset:0
        ds_load_u8 v67, v2 offset:0
        ds_load_b96 v[68:70], v1 offset:6528
        ds_load_u8 v71, v2 offset:6528
        s_mov_b32 s40, 6
.Lturn2x8:
        // the last turn asks for no tokens of a next one
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s74, 0, s70
        s_cselect_b32 s75, 0, s71
        s_cselect_b32 s76, 0, s72
        s_cselect_b32 s77, 0, s73
        ds_load_b96 v[72:74], v1 offset:16
        ds_load_u8 v75, v2 offset:17
        ds_load_b96 v[76:78], v1 offset:6544
        ds_load_u8 v79, v2 offset:6545
        s_wait_dscnt 4
        v_alignbyte_b32 v64, v65, v64, 1
        v_alignbyte_b32 v68, v69, v68, 1
        v_alignbyte_b32 v65, v66, v65, 1
        v_subrev_nc_u32 v67, 128, v67
        v_alignbyte_b32 v69, v70, v69, 1
        v_subrev_nc_u32 v71, 128, v71
        v_and_b32 v80, s61, v64
        v_lshrrev_b32 v64, 4, v64
        v_and_b32 v81, s61, v65
        v_lshrrev_b32 v65, 4, v65
        v_and_b32 v84, s61, v68
        v_lshrrev_b32 v68, 4, v68
        v_and_b32 v85, s61, v69
        v_lshrrev_b32 v69, 4, v69
        v_ldexp_f32 v67, 1.0, v67
        v_and_b32 v82, s61, v64
        v_and_b32 v83, s61, v65
        v_ldexp_f32 v71, 1.0, v71
        v_and_b32 v86, s61, v68
        v_and_b32 v87, s61, v69
        v_perm_b32 v88, s63, s64, v80
        v_perm_b32 v89, s63, s64, v81
        v_perm_b32 v90, s63, s64, v82
        v_perm_b32 v91, s63, s64, v83
        v_perm_b32 v92, s63, s64, v84
        v_perm_b32 v93, s63, s64, v85
        v_perm_b32 v94, s63, s64, v86
        v_perm_b32 v95, s63, s64, v87
        v_xor_b32 v80, s62, v80
        v_xor_b32 v81, s62, v81
        v_xor_b32 v82, s62, v82
        v_xor_b32 v83, s62, v83
        v_xor_b32 v84, s62, v84
        v_xor_b32 v85, s62, v85
        v_xor_b32 v86, s62, v86
        v_xor_b32 v87, s62, v87
        v_perm_b32 v80, s65, s66, v80
        v_perm_b32 v81, s65, s66, v81
        v_perm_b32 v82, s65, s66, v82
        v_perm_b32 v83, s65, s66, v83
        v_perm_b32 v84, s65, s66, v84
        v_perm_b32 v85, s65, s66, v85
        v_perm_b32 v86, s65, s66, v86
        v_perm_b32 v87, s65, s66, v87
        v_xor_b32 v80, v80, v88
        v_xor_b32 v81, v81, v89
        v_xor_b32 v82, v82, v90
        v_xor_b32 v83, v83, v91
        v_xor_b32 v84, v84, v92
        v_xor_b32 v85, v85, v93
        v_xor_b32 v86, v86, v94
        v_xor_b32 v87, v87, v95
        s_wait_loadcnt 0x15
        v_wmma_i32_16x16x16_iu8 v[32:39], v[200:201], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[202:203], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[204:205], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v208, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v208, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v208, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v208, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v208, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v208, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v208, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v208, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v40, v67 :: v_dual_fmac_f32 v17, v41, v67
        v_dual_fmac_f32 v18, v42, v67 :: v_dual_fmac_f32 v19, v43, v67
        v_dual_fmac_f32 v20, v44, v67 :: v_dual_fmac_f32 v21, v45, v67
        v_dual_fmac_f32 v22, v46, v67 :: v_dual_fmac_f32 v23, v47, v67
        v_wmma_i32_16x16x16_iu8 v[32:39], v[200:201], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[202:203], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[204:205], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v208, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v208, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v208, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v208, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v208, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v208, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v208, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v208, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v48, v40, v71 :: v_dual_fmac_f32 v49, v41, v71
        v_dual_fmac_f32 v50, v42, v71 :: v_dual_fmac_f32 v51, v43, v71
        v_dual_fmac_f32 v52, v44, v71 :: v_dual_fmac_f32 v53, v45, v71
        v_dual_fmac_f32 v54, v46, v71 :: v_dual_fmac_f32 v55, v47, v71
        s_mov_b32 exec_lo, s74
        global_load_dwordx4 v[200:203], v3, s[6:7] offset:4416
        global_load_dwordx4 v[204:207], v3, s[6:7] offset:4928
        s_mov_b32 exec_lo, s75
        global_load_dword v208, v4, s[6:7] offset:4352
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x15
        v_wmma_i32_16x16x16_iu8 v[32:39], v[96:97], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[98:99], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[100:101], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[102:103], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v104, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v104, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v104, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v104, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v104, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v104, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v104, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v104, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v24, v40, v67 :: v_dual_fmac_f32 v25, v41, v67
        v_dual_fmac_f32 v26, v42, v67 :: v_dual_fmac_f32 v27, v43, v67
        v_dual_fmac_f32 v28, v44, v67 :: v_dual_fmac_f32 v29, v45, v67
        v_dual_fmac_f32 v30, v46, v67 :: v_dual_fmac_f32 v31, v47, v67
        v_wmma_i32_16x16x16_iu8 v[32:39], v[96:97], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[98:99], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[100:101], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[102:103], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v104, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v104, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v104, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v104, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v104, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v104, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v104, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v104, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v56, v40, v71 :: v_dual_fmac_f32 v57, v41, v71
        v_dual_fmac_f32 v58, v42, v71 :: v_dual_fmac_f32 v59, v43, v71
        v_dual_fmac_f32 v60, v44, v71 :: v_dual_fmac_f32 v61, v45, v71
        v_dual_fmac_f32 v62, v46, v71 :: v_dual_fmac_f32 v63, v47, v71
        s_mov_b32 exec_lo, s76
        global_load_dwordx4 v[96:99], v5, s[6:7] offset:4416
        global_load_dwordx4 v[100:103], v5, s[6:7] offset:4928
        s_mov_b32 exec_lo, s77
        global_load_dword v104, v6, s[6:7] offset:4352
        s_mov_b32 exec_lo, -1
        ds_load_b96 v[64:66], v1 offset:32
        ds_load_u8 v67, v2 offset:34
        ds_load_b96 v[68:70], v1 offset:6560
        ds_load_u8 v71, v2 offset:6562
        s_wait_dscnt 4
        v_alignbyte_b32 v72, v73, v72, 2
        v_alignbyte_b32 v76, v77, v76, 2
        v_alignbyte_b32 v73, v74, v73, 2
        v_subrev_nc_u32 v75, 128, v75
        v_alignbyte_b32 v77, v78, v77, 2
        v_subrev_nc_u32 v79, 128, v79
        v_and_b32 v80, s61, v72
        v_lshrrev_b32 v72, 4, v72
        v_and_b32 v81, s61, v73
        v_lshrrev_b32 v73, 4, v73
        v_and_b32 v84, s61, v76
        v_lshrrev_b32 v76, 4, v76
        v_and_b32 v85, s61, v77
        v_lshrrev_b32 v77, 4, v77
        v_ldexp_f32 v75, 1.0, v75
        v_and_b32 v82, s61, v72
        v_and_b32 v83, s61, v73
        v_ldexp_f32 v79, 1.0, v79
        v_and_b32 v86, s61, v76
        v_and_b32 v87, s61, v77
        v_perm_b32 v88, s63, s64, v80
        v_perm_b32 v89, s63, s64, v81
        v_perm_b32 v90, s63, s64, v82
        v_perm_b32 v91, s63, s64, v83
        v_perm_b32 v92, s63, s64, v84
        v_perm_b32 v93, s63, s64, v85
        v_perm_b32 v94, s63, s64, v86
        v_perm_b32 v95, s63, s64, v87
        v_xor_b32 v80, s62, v80
        v_xor_b32 v81, s62, v81
        v_xor_b32 v82, s62, v82
        v_xor_b32 v83, s62, v83
        v_xor_b32 v84, s62, v84
        v_xor_b32 v85, s62, v85
        v_xor_b32 v86, s62, v86
        v_xor_b32 v87, s62, v87
        v_perm_b32 v80, s65, s66, v80
        v_perm_b32 v81, s65, s66, v81
        v_perm_b32 v82, s65, s66, v82
        v_perm_b32 v83, s65, s66, v83
        v_perm_b32 v84, s65, s66, v84
        v_perm_b32 v85, s65, s66, v85
        v_perm_b32 v86, s65, s66, v86
        v_perm_b32 v87, s65, s66, v87
        v_xor_b32 v80, v80, v88
        v_xor_b32 v81, v81, v89
        v_xor_b32 v82, v82, v90
        v_xor_b32 v83, v83, v91
        v_xor_b32 v84, v84, v92
        v_xor_b32 v85, v85, v93
        v_xor_b32 v86, v86, v94
        v_xor_b32 v87, v87, v95
        s_wait_loadcnt 0x15
        v_wmma_i32_16x16x16_iu8 v[32:39], v[209:210], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[211:212], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[213:214], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[215:216], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v217, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v217, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v217, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v217, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v217, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v217, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v217, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v217, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v40, v75 :: v_dual_fmac_f32 v17, v41, v75
        v_dual_fmac_f32 v18, v42, v75 :: v_dual_fmac_f32 v19, v43, v75
        v_dual_fmac_f32 v20, v44, v75 :: v_dual_fmac_f32 v21, v45, v75
        v_dual_fmac_f32 v22, v46, v75 :: v_dual_fmac_f32 v23, v47, v75
        v_wmma_i32_16x16x16_iu8 v[32:39], v[209:210], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[211:212], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[213:214], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[215:216], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v217, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v217, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v217, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v217, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v217, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v217, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v217, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v217, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v48, v40, v79 :: v_dual_fmac_f32 v49, v41, v79
        v_dual_fmac_f32 v50, v42, v79 :: v_dual_fmac_f32 v51, v43, v79
        v_dual_fmac_f32 v52, v44, v79 :: v_dual_fmac_f32 v53, v45, v79
        v_dual_fmac_f32 v54, v46, v79 :: v_dual_fmac_f32 v55, v47, v79
        s_mov_b32 exec_lo, s74
        global_load_dwordx4 v[209:212], v3, s[6:7] offset:5504
        global_load_dwordx4 v[213:216], v3, s[6:7] offset:6016
        s_mov_b32 exec_lo, s75
        global_load_dword v217, v4, s[6:7] offset:5440
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x15
        v_wmma_i32_16x16x16_iu8 v[32:39], v[105:106], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[107:108], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[109:110], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[111:112], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v113, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v113, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v113, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v113, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v113, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v113, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v113, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v113, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v24, v40, v75 :: v_dual_fmac_f32 v25, v41, v75
        v_dual_fmac_f32 v26, v42, v75 :: v_dual_fmac_f32 v27, v43, v75
        v_dual_fmac_f32 v28, v44, v75 :: v_dual_fmac_f32 v29, v45, v75
        v_dual_fmac_f32 v30, v46, v75 :: v_dual_fmac_f32 v31, v47, v75
        v_wmma_i32_16x16x16_iu8 v[32:39], v[105:106], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[107:108], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[109:110], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[111:112], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v113, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v113, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v113, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v113, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v113, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v113, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v113, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v113, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v56, v40, v79 :: v_dual_fmac_f32 v57, v41, v79
        v_dual_fmac_f32 v58, v42, v79 :: v_dual_fmac_f32 v59, v43, v79
        v_dual_fmac_f32 v60, v44, v79 :: v_dual_fmac_f32 v61, v45, v79
        v_dual_fmac_f32 v62, v46, v79 :: v_dual_fmac_f32 v63, v47, v79
        s_mov_b32 exec_lo, s76
        global_load_dwordx4 v[105:108], v5, s[6:7] offset:5504
        global_load_dwordx4 v[109:112], v5, s[6:7] offset:6016
        s_mov_b32 exec_lo, s77
        global_load_dword v113, v6, s[6:7] offset:5440
        s_mov_b32 exec_lo, -1
        ds_load_b64 v[72:73], v1 offset:52
        ds_load_u8 v75, v2 offset:51
        ds_load_b64 v[76:77], v1 offset:6580
        ds_load_u8 v79, v2 offset:6579
        s_wait_dscnt 4
        v_alignbyte_b32 v64, v65, v64, 3
        v_alignbyte_b32 v68, v69, v68, 3
        v_alignbyte_b32 v65, v66, v65, 3
        v_subrev_nc_u32 v67, 128, v67
        v_alignbyte_b32 v69, v70, v69, 3
        v_subrev_nc_u32 v71, 128, v71
        v_and_b32 v80, s61, v64
        v_lshrrev_b32 v64, 4, v64
        v_and_b32 v81, s61, v65
        v_lshrrev_b32 v65, 4, v65
        v_and_b32 v84, s61, v68
        v_lshrrev_b32 v68, 4, v68
        v_and_b32 v85, s61, v69
        v_lshrrev_b32 v69, 4, v69
        v_ldexp_f32 v67, 1.0, v67
        v_and_b32 v82, s61, v64
        v_and_b32 v83, s61, v65
        v_ldexp_f32 v71, 1.0, v71
        v_and_b32 v86, s61, v68
        v_and_b32 v87, s61, v69
        v_perm_b32 v88, s63, s64, v80
        v_perm_b32 v89, s63, s64, v81
        v_perm_b32 v90, s63, s64, v82
        v_perm_b32 v91, s63, s64, v83
        v_perm_b32 v92, s63, s64, v84
        v_perm_b32 v93, s63, s64, v85
        v_perm_b32 v94, s63, s64, v86
        v_perm_b32 v95, s63, s64, v87
        v_xor_b32 v80, s62, v80
        v_xor_b32 v81, s62, v81
        v_xor_b32 v82, s62, v82
        v_xor_b32 v83, s62, v83
        v_xor_b32 v84, s62, v84
        v_xor_b32 v85, s62, v85
        v_xor_b32 v86, s62, v86
        v_xor_b32 v87, s62, v87
        v_perm_b32 v80, s65, s66, v80
        v_perm_b32 v81, s65, s66, v81
        v_perm_b32 v82, s65, s66, v82
        v_perm_b32 v83, s65, s66, v83
        v_perm_b32 v84, s65, s66, v84
        v_perm_b32 v85, s65, s66, v85
        v_perm_b32 v86, s65, s66, v86
        v_perm_b32 v87, s65, s66, v87
        v_xor_b32 v80, v80, v88
        v_xor_b32 v81, v81, v89
        v_xor_b32 v82, v82, v90
        v_xor_b32 v83, v83, v91
        v_xor_b32 v84, v84, v92
        v_xor_b32 v85, v85, v93
        v_xor_b32 v86, v86, v94
        v_xor_b32 v87, v87, v95
        s_wait_loadcnt 0x15
        v_wmma_i32_16x16x16_iu8 v[32:39], v[218:219], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[224:225], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v226, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v226, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v226, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v226, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v226, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v226, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v226, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v226, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v40, v67 :: v_dual_fmac_f32 v17, v41, v67
        v_dual_fmac_f32 v18, v42, v67 :: v_dual_fmac_f32 v19, v43, v67
        v_dual_fmac_f32 v20, v44, v67 :: v_dual_fmac_f32 v21, v45, v67
        v_dual_fmac_f32 v22, v46, v67 :: v_dual_fmac_f32 v23, v47, v67
        v_wmma_i32_16x16x16_iu8 v[32:39], v[218:219], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[224:225], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v226, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v226, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v226, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v226, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v226, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v226, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v226, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v226, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v48, v40, v71 :: v_dual_fmac_f32 v49, v41, v71
        v_dual_fmac_f32 v50, v42, v71 :: v_dual_fmac_f32 v51, v43, v71
        v_dual_fmac_f32 v52, v44, v71 :: v_dual_fmac_f32 v53, v45, v71
        v_dual_fmac_f32 v54, v46, v71 :: v_dual_fmac_f32 v55, v47, v71
        s_mov_b32 exec_lo, s74
        global_load_dwordx4 v[218:221], v3, s[6:7] offset:6592
        global_load_dwordx4 v[222:225], v3, s[6:7] offset:7104
        s_mov_b32 exec_lo, s75
        global_load_dword v226, v4, s[6:7] offset:6528
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x15
        v_wmma_i32_16x16x16_iu8 v[32:39], v[114:115], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[116:117], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[118:119], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[120:121], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v122, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v122, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v122, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v122, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v122, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v122, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v122, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v122, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v24, v40, v67 :: v_dual_fmac_f32 v25, v41, v67
        v_dual_fmac_f32 v26, v42, v67 :: v_dual_fmac_f32 v27, v43, v67
        v_dual_fmac_f32 v28, v44, v67 :: v_dual_fmac_f32 v29, v45, v67
        v_dual_fmac_f32 v30, v46, v67 :: v_dual_fmac_f32 v31, v47, v67
        v_wmma_i32_16x16x16_iu8 v[32:39], v[114:115], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[116:117], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[118:119], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[120:121], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v122, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v122, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v122, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v122, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v122, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v122, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v122, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v122, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v56, v40, v71 :: v_dual_fmac_f32 v57, v41, v71
        v_dual_fmac_f32 v58, v42, v71 :: v_dual_fmac_f32 v59, v43, v71
        v_dual_fmac_f32 v60, v44, v71 :: v_dual_fmac_f32 v61, v45, v71
        v_dual_fmac_f32 v62, v46, v71 :: v_dual_fmac_f32 v63, v47, v71
        s_mov_b32 exec_lo, s76
        global_load_dwordx4 v[114:117], v5, s[6:7] offset:6592
        global_load_dwordx4 v[118:121], v5, s[6:7] offset:7104
        s_mov_b32 exec_lo, s77
        global_load_dword v122, v6, s[6:7] offset:6528
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v1, 68, v1
        v_add_nc_u32 v2, 68, v2
        ds_load_b96 v[64:66], v1 offset:0
        ds_load_u8 v67, v2 offset:0
        ds_load_b96 v[68:70], v1 offset:6528
        ds_load_u8 v71, v2 offset:6528
        v_add_nc_u32 v3, 4352, v3
        v_add_nc_u32 v4, 4352, v4
        v_add_nc_u32 v5, 4352, v5
        v_add_nc_u32 v6, 4352, v6
        s_wait_dscnt 4
        v_subrev_nc_u32 v75, 128, v75
        v_subrev_nc_u32 v79, 128, v79
        v_and_b32 v80, s61, v72
        v_lshrrev_b32 v72, 4, v72
        v_and_b32 v81, s61, v73
        v_lshrrev_b32 v73, 4, v73
        v_and_b32 v84, s61, v76
        v_lshrrev_b32 v76, 4, v76
        v_and_b32 v85, s61, v77
        v_lshrrev_b32 v77, 4, v77
        v_ldexp_f32 v75, 1.0, v75
        v_and_b32 v82, s61, v72
        v_and_b32 v83, s61, v73
        v_ldexp_f32 v79, 1.0, v79
        v_and_b32 v86, s61, v76
        v_and_b32 v87, s61, v77
        v_perm_b32 v88, s63, s64, v80
        v_perm_b32 v89, s63, s64, v81
        v_perm_b32 v90, s63, s64, v82
        v_perm_b32 v91, s63, s64, v83
        v_perm_b32 v92, s63, s64, v84
        v_perm_b32 v93, s63, s64, v85
        v_perm_b32 v94, s63, s64, v86
        v_perm_b32 v95, s63, s64, v87
        v_xor_b32 v80, s62, v80
        v_xor_b32 v81, s62, v81
        v_xor_b32 v82, s62, v82
        v_xor_b32 v83, s62, v83
        v_xor_b32 v84, s62, v84
        v_xor_b32 v85, s62, v85
        v_xor_b32 v86, s62, v86
        v_xor_b32 v87, s62, v87
        v_perm_b32 v80, s65, s66, v80
        v_perm_b32 v81, s65, s66, v81
        v_perm_b32 v82, s65, s66, v82
        v_perm_b32 v83, s65, s66, v83
        v_perm_b32 v84, s65, s66, v84
        v_perm_b32 v85, s65, s66, v85
        v_perm_b32 v86, s65, s66, v86
        v_perm_b32 v87, s65, s66, v87
        v_xor_b32 v80, v80, v88
        v_xor_b32 v81, v81, v89
        v_xor_b32 v82, v82, v90
        v_xor_b32 v83, v83, v91
        v_xor_b32 v84, v84, v92
        v_xor_b32 v85, v85, v93
        v_xor_b32 v86, v86, v94
        v_xor_b32 v87, v87, v95
        s_wait_loadcnt 0x15
        v_wmma_i32_16x16x16_iu8 v[32:39], v[227:228], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[229:230], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[231:232], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[233:234], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v235, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v235, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v235, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v235, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v235, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v235, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v235, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v235, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v40, v75 :: v_dual_fmac_f32 v17, v41, v75
        v_dual_fmac_f32 v18, v42, v75 :: v_dual_fmac_f32 v19, v43, v75
        v_dual_fmac_f32 v20, v44, v75 :: v_dual_fmac_f32 v21, v45, v75
        v_dual_fmac_f32 v22, v46, v75 :: v_dual_fmac_f32 v23, v47, v75
        v_wmma_i32_16x16x16_iu8 v[32:39], v[227:228], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[229:230], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[231:232], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[233:234], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v235, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v235, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v235, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v235, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v235, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v235, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v235, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v235, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v48, v40, v79 :: v_dual_fmac_f32 v49, v41, v79
        v_dual_fmac_f32 v50, v42, v79 :: v_dual_fmac_f32 v51, v43, v79
        v_dual_fmac_f32 v52, v44, v79 :: v_dual_fmac_f32 v53, v45, v79
        v_dual_fmac_f32 v54, v46, v79 :: v_dual_fmac_f32 v55, v47, v79
        s_mov_b32 exec_lo, s74
        global_load_dwordx4 v[227:230], v3, s[6:7] offset:3328
        global_load_dwordx4 v[231:234], v3, s[6:7] offset:3840
        s_mov_b32 exec_lo, s75
        global_load_dword v235, v4, s[6:7] offset:3264
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x15
        v_wmma_i32_16x16x16_iu8 v[32:39], v[123:124], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[125:126], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[127:128], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[129:130], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v131, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v131, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v131, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v131, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v131, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v131, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v131, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v131, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v24, v40, v75 :: v_dual_fmac_f32 v25, v41, v75
        v_dual_fmac_f32 v26, v42, v75 :: v_dual_fmac_f32 v27, v43, v75
        v_dual_fmac_f32 v28, v44, v75 :: v_dual_fmac_f32 v29, v45, v75
        v_dual_fmac_f32 v30, v46, v75 :: v_dual_fmac_f32 v31, v47, v75
        v_wmma_i32_16x16x16_iu8 v[32:39], v[123:124], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[125:126], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[127:128], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[129:130], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v131, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v131, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v131, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v131, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v131, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v131, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v131, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v131, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v56, v40, v79 :: v_dual_fmac_f32 v57, v41, v79
        v_dual_fmac_f32 v58, v42, v79 :: v_dual_fmac_f32 v59, v43, v79
        v_dual_fmac_f32 v60, v44, v79 :: v_dual_fmac_f32 v61, v45, v79
        v_dual_fmac_f32 v62, v46, v79 :: v_dual_fmac_f32 v63, v47, v79
        s_mov_b32 exec_lo, s76
        global_load_dwordx4 v[123:126], v5, s[6:7] offset:3328
        global_load_dwordx4 v[127:130], v5, s[6:7] offset:3840
        s_mov_b32 exec_lo, s77
        global_load_dword v131, v6, s[6:7] offset:3264
        s_mov_b32 exec_lo, -1
        s_sub_u32 s40, s40, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s40, 0
        s_cbranch_scc0 .Lturn2x8
        s_branch .Lstore
.Lone:
        v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0
        v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v19, 0
        v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v21, 0
        v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v23, 0
        v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
        v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v51, 0
        v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v53, 0
        v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v55, 0
        ds_load_b96 v[64:66], v1 offset:0
        ds_load_u8 v67, v2 offset:0
        ds_load_b96 v[68:70], v1 offset:6528
        ds_load_u8 v71, v2 offset:6528
        s_mov_b32 s40, 6
.Lturn1x8:
        // the last turn asks for no tokens of a next one
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s74, 0, s70
        s_cselect_b32 s75, 0, s71
        ds_load_b96 v[72:74], v1 offset:16
        ds_load_u8 v75, v2 offset:17
        ds_load_b96 v[76:78], v1 offset:6544
        ds_load_u8 v79, v2 offset:6545
        s_wait_dscnt 4
        v_alignbyte_b32 v64, v65, v64, 1
        v_alignbyte_b32 v68, v69, v68, 1
        v_alignbyte_b32 v65, v66, v65, 1
        v_subrev_nc_u32 v67, 128, v67
        v_alignbyte_b32 v69, v70, v69, 1
        v_subrev_nc_u32 v71, 128, v71
        v_and_b32 v80, s61, v64
        v_lshrrev_b32 v64, 4, v64
        v_and_b32 v81, s61, v65
        v_lshrrev_b32 v65, 4, v65
        v_and_b32 v84, s61, v68
        v_lshrrev_b32 v68, 4, v68
        v_and_b32 v85, s61, v69
        v_lshrrev_b32 v69, 4, v69
        v_ldexp_f32 v67, 1.0, v67
        v_and_b32 v82, s61, v64
        v_and_b32 v83, s61, v65
        v_ldexp_f32 v71, 1.0, v71
        v_and_b32 v86, s61, v68
        v_and_b32 v87, s61, v69
        v_perm_b32 v88, s63, s64, v80
        v_perm_b32 v89, s63, s64, v81
        v_perm_b32 v90, s63, s64, v82
        v_perm_b32 v91, s63, s64, v83
        v_perm_b32 v92, s63, s64, v84
        v_perm_b32 v93, s63, s64, v85
        v_perm_b32 v94, s63, s64, v86
        v_perm_b32 v95, s63, s64, v87
        v_xor_b32 v80, s62, v80
        v_xor_b32 v81, s62, v81
        v_xor_b32 v82, s62, v82
        v_xor_b32 v83, s62, v83
        v_xor_b32 v84, s62, v84
        v_xor_b32 v85, s62, v85
        v_xor_b32 v86, s62, v86
        v_xor_b32 v87, s62, v87
        v_perm_b32 v80, s65, s66, v80
        v_perm_b32 v81, s65, s66, v81
        v_perm_b32 v82, s65, s66, v82
        v_perm_b32 v83, s65, s66, v83
        v_perm_b32 v84, s65, s66, v84
        v_perm_b32 v85, s65, s66, v85
        v_perm_b32 v86, s65, s66, v86
        v_perm_b32 v87, s65, s66, v87
        v_xor_b32 v80, v80, v88
        v_xor_b32 v81, v81, v89
        v_xor_b32 v82, v82, v90
        v_xor_b32 v83, v83, v91
        v_xor_b32 v84, v84, v92
        v_xor_b32 v85, v85, v93
        v_xor_b32 v86, v86, v94
        v_xor_b32 v87, v87, v95
        s_wait_loadcnt 0x9
        v_wmma_i32_16x16x16_iu8 v[32:39], v[200:201], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[202:203], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[204:205], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v208, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v208, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v208, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v208, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v208, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v208, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v208, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v208, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v40, v67 :: v_dual_fmac_f32 v17, v41, v67
        v_dual_fmac_f32 v18, v42, v67 :: v_dual_fmac_f32 v19, v43, v67
        v_dual_fmac_f32 v20, v44, v67 :: v_dual_fmac_f32 v21, v45, v67
        v_dual_fmac_f32 v22, v46, v67 :: v_dual_fmac_f32 v23, v47, v67
        v_wmma_i32_16x16x16_iu8 v[32:39], v[200:201], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[202:203], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[204:205], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v208, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v208, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v208, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v208, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v208, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v208, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v208, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v208, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v48, v40, v71 :: v_dual_fmac_f32 v49, v41, v71
        v_dual_fmac_f32 v50, v42, v71 :: v_dual_fmac_f32 v51, v43, v71
        v_dual_fmac_f32 v52, v44, v71 :: v_dual_fmac_f32 v53, v45, v71
        v_dual_fmac_f32 v54, v46, v71 :: v_dual_fmac_f32 v55, v47, v71
        s_mov_b32 exec_lo, s74
        global_load_dwordx4 v[200:203], v3, s[6:7] offset:4416
        global_load_dwordx4 v[204:207], v3, s[6:7] offset:4928
        s_mov_b32 exec_lo, s75
        global_load_dword v208, v4, s[6:7] offset:4352
        s_mov_b32 exec_lo, -1
        ds_load_b96 v[64:66], v1 offset:32
        ds_load_u8 v67, v2 offset:34
        ds_load_b96 v[68:70], v1 offset:6560
        ds_load_u8 v71, v2 offset:6562
        s_wait_dscnt 4
        v_alignbyte_b32 v72, v73, v72, 2
        v_alignbyte_b32 v76, v77, v76, 2
        v_alignbyte_b32 v73, v74, v73, 2
        v_subrev_nc_u32 v75, 128, v75
        v_alignbyte_b32 v77, v78, v77, 2
        v_subrev_nc_u32 v79, 128, v79
        v_and_b32 v80, s61, v72
        v_lshrrev_b32 v72, 4, v72
        v_and_b32 v81, s61, v73
        v_lshrrev_b32 v73, 4, v73
        v_and_b32 v84, s61, v76
        v_lshrrev_b32 v76, 4, v76
        v_and_b32 v85, s61, v77
        v_lshrrev_b32 v77, 4, v77
        v_ldexp_f32 v75, 1.0, v75
        v_and_b32 v82, s61, v72
        v_and_b32 v83, s61, v73
        v_ldexp_f32 v79, 1.0, v79
        v_and_b32 v86, s61, v76
        v_and_b32 v87, s61, v77
        v_perm_b32 v88, s63, s64, v80
        v_perm_b32 v89, s63, s64, v81
        v_perm_b32 v90, s63, s64, v82
        v_perm_b32 v91, s63, s64, v83
        v_perm_b32 v92, s63, s64, v84
        v_perm_b32 v93, s63, s64, v85
        v_perm_b32 v94, s63, s64, v86
        v_perm_b32 v95, s63, s64, v87
        v_xor_b32 v80, s62, v80
        v_xor_b32 v81, s62, v81
        v_xor_b32 v82, s62, v82
        v_xor_b32 v83, s62, v83
        v_xor_b32 v84, s62, v84
        v_xor_b32 v85, s62, v85
        v_xor_b32 v86, s62, v86
        v_xor_b32 v87, s62, v87
        v_perm_b32 v80, s65, s66, v80
        v_perm_b32 v81, s65, s66, v81
        v_perm_b32 v82, s65, s66, v82
        v_perm_b32 v83, s65, s66, v83
        v_perm_b32 v84, s65, s66, v84
        v_perm_b32 v85, s65, s66, v85
        v_perm_b32 v86, s65, s66, v86
        v_perm_b32 v87, s65, s66, v87
        v_xor_b32 v80, v80, v88
        v_xor_b32 v81, v81, v89
        v_xor_b32 v82, v82, v90
        v_xor_b32 v83, v83, v91
        v_xor_b32 v84, v84, v92
        v_xor_b32 v85, v85, v93
        v_xor_b32 v86, v86, v94
        v_xor_b32 v87, v87, v95
        s_wait_loadcnt 0x9
        v_wmma_i32_16x16x16_iu8 v[32:39], v[209:210], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[211:212], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[213:214], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[215:216], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v217, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v217, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v217, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v217, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v217, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v217, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v217, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v217, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v40, v75 :: v_dual_fmac_f32 v17, v41, v75
        v_dual_fmac_f32 v18, v42, v75 :: v_dual_fmac_f32 v19, v43, v75
        v_dual_fmac_f32 v20, v44, v75 :: v_dual_fmac_f32 v21, v45, v75
        v_dual_fmac_f32 v22, v46, v75 :: v_dual_fmac_f32 v23, v47, v75
        v_wmma_i32_16x16x16_iu8 v[32:39], v[209:210], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[211:212], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[213:214], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[215:216], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v217, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v217, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v217, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v217, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v217, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v217, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v217, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v217, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v48, v40, v79 :: v_dual_fmac_f32 v49, v41, v79
        v_dual_fmac_f32 v50, v42, v79 :: v_dual_fmac_f32 v51, v43, v79
        v_dual_fmac_f32 v52, v44, v79 :: v_dual_fmac_f32 v53, v45, v79
        v_dual_fmac_f32 v54, v46, v79 :: v_dual_fmac_f32 v55, v47, v79
        s_mov_b32 exec_lo, s74
        global_load_dwordx4 v[209:212], v3, s[6:7] offset:5504
        global_load_dwordx4 v[213:216], v3, s[6:7] offset:6016
        s_mov_b32 exec_lo, s75
        global_load_dword v217, v4, s[6:7] offset:5440
        s_mov_b32 exec_lo, -1
        ds_load_b64 v[72:73], v1 offset:52
        ds_load_u8 v75, v2 offset:51
        ds_load_b64 v[76:77], v1 offset:6580
        ds_load_u8 v79, v2 offset:6579
        s_wait_dscnt 4
        v_alignbyte_b32 v64, v65, v64, 3
        v_alignbyte_b32 v68, v69, v68, 3
        v_alignbyte_b32 v65, v66, v65, 3
        v_subrev_nc_u32 v67, 128, v67
        v_alignbyte_b32 v69, v70, v69, 3
        v_subrev_nc_u32 v71, 128, v71
        v_and_b32 v80, s61, v64
        v_lshrrev_b32 v64, 4, v64
        v_and_b32 v81, s61, v65
        v_lshrrev_b32 v65, 4, v65
        v_and_b32 v84, s61, v68
        v_lshrrev_b32 v68, 4, v68
        v_and_b32 v85, s61, v69
        v_lshrrev_b32 v69, 4, v69
        v_ldexp_f32 v67, 1.0, v67
        v_and_b32 v82, s61, v64
        v_and_b32 v83, s61, v65
        v_ldexp_f32 v71, 1.0, v71
        v_and_b32 v86, s61, v68
        v_and_b32 v87, s61, v69
        v_perm_b32 v88, s63, s64, v80
        v_perm_b32 v89, s63, s64, v81
        v_perm_b32 v90, s63, s64, v82
        v_perm_b32 v91, s63, s64, v83
        v_perm_b32 v92, s63, s64, v84
        v_perm_b32 v93, s63, s64, v85
        v_perm_b32 v94, s63, s64, v86
        v_perm_b32 v95, s63, s64, v87
        v_xor_b32 v80, s62, v80
        v_xor_b32 v81, s62, v81
        v_xor_b32 v82, s62, v82
        v_xor_b32 v83, s62, v83
        v_xor_b32 v84, s62, v84
        v_xor_b32 v85, s62, v85
        v_xor_b32 v86, s62, v86
        v_xor_b32 v87, s62, v87
        v_perm_b32 v80, s65, s66, v80
        v_perm_b32 v81, s65, s66, v81
        v_perm_b32 v82, s65, s66, v82
        v_perm_b32 v83, s65, s66, v83
        v_perm_b32 v84, s65, s66, v84
        v_perm_b32 v85, s65, s66, v85
        v_perm_b32 v86, s65, s66, v86
        v_perm_b32 v87, s65, s66, v87
        v_xor_b32 v80, v80, v88
        v_xor_b32 v81, v81, v89
        v_xor_b32 v82, v82, v90
        v_xor_b32 v83, v83, v91
        v_xor_b32 v84, v84, v92
        v_xor_b32 v85, v85, v93
        v_xor_b32 v86, v86, v94
        v_xor_b32 v87, v87, v95
        s_wait_loadcnt 0x9
        v_wmma_i32_16x16x16_iu8 v[32:39], v[218:219], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[224:225], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v226, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v226, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v226, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v226, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v226, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v226, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v226, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v226, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v40, v67 :: v_dual_fmac_f32 v17, v41, v67
        v_dual_fmac_f32 v18, v42, v67 :: v_dual_fmac_f32 v19, v43, v67
        v_dual_fmac_f32 v20, v44, v67 :: v_dual_fmac_f32 v21, v45, v67
        v_dual_fmac_f32 v22, v46, v67 :: v_dual_fmac_f32 v23, v47, v67
        v_wmma_i32_16x16x16_iu8 v[32:39], v[218:219], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[224:225], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v226, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v226, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v226, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v226, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v226, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v226, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v226, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v226, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v48, v40, v71 :: v_dual_fmac_f32 v49, v41, v71
        v_dual_fmac_f32 v50, v42, v71 :: v_dual_fmac_f32 v51, v43, v71
        v_dual_fmac_f32 v52, v44, v71 :: v_dual_fmac_f32 v53, v45, v71
        v_dual_fmac_f32 v54, v46, v71 :: v_dual_fmac_f32 v55, v47, v71
        s_mov_b32 exec_lo, s74
        global_load_dwordx4 v[218:221], v3, s[6:7] offset:6592
        global_load_dwordx4 v[222:225], v3, s[6:7] offset:7104
        s_mov_b32 exec_lo, s75
        global_load_dword v226, v4, s[6:7] offset:6528
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v1, 68, v1
        v_add_nc_u32 v2, 68, v2
        ds_load_b96 v[64:66], v1 offset:0
        ds_load_u8 v67, v2 offset:0
        ds_load_b96 v[68:70], v1 offset:6528
        ds_load_u8 v71, v2 offset:6528
        v_add_nc_u32 v3, 4352, v3
        v_add_nc_u32 v4, 4352, v4
        s_wait_dscnt 4
        v_subrev_nc_u32 v75, 128, v75
        v_subrev_nc_u32 v79, 128, v79
        v_and_b32 v80, s61, v72
        v_lshrrev_b32 v72, 4, v72
        v_and_b32 v81, s61, v73
        v_lshrrev_b32 v73, 4, v73
        v_and_b32 v84, s61, v76
        v_lshrrev_b32 v76, 4, v76
        v_and_b32 v85, s61, v77
        v_lshrrev_b32 v77, 4, v77
        v_ldexp_f32 v75, 1.0, v75
        v_and_b32 v82, s61, v72
        v_and_b32 v83, s61, v73
        v_ldexp_f32 v79, 1.0, v79
        v_and_b32 v86, s61, v76
        v_and_b32 v87, s61, v77
        v_perm_b32 v88, s63, s64, v80
        v_perm_b32 v89, s63, s64, v81
        v_perm_b32 v90, s63, s64, v82
        v_perm_b32 v91, s63, s64, v83
        v_perm_b32 v92, s63, s64, v84
        v_perm_b32 v93, s63, s64, v85
        v_perm_b32 v94, s63, s64, v86
        v_perm_b32 v95, s63, s64, v87
        v_xor_b32 v80, s62, v80
        v_xor_b32 v81, s62, v81
        v_xor_b32 v82, s62, v82
        v_xor_b32 v83, s62, v83
        v_xor_b32 v84, s62, v84
        v_xor_b32 v85, s62, v85
        v_xor_b32 v86, s62, v86
        v_xor_b32 v87, s62, v87
        v_perm_b32 v80, s65, s66, v80
        v_perm_b32 v81, s65, s66, v81
        v_perm_b32 v82, s65, s66, v82
        v_perm_b32 v83, s65, s66, v83
        v_perm_b32 v84, s65, s66, v84
        v_perm_b32 v85, s65, s66, v85
        v_perm_b32 v86, s65, s66, v86
        v_perm_b32 v87, s65, s66, v87
        v_xor_b32 v80, v80, v88
        v_xor_b32 v81, v81, v89
        v_xor_b32 v82, v82, v90
        v_xor_b32 v83, v83, v91
        v_xor_b32 v84, v84, v92
        v_xor_b32 v85, v85, v93
        v_xor_b32 v86, v86, v94
        v_xor_b32 v87, v87, v95
        s_wait_loadcnt 0x9
        v_wmma_i32_16x16x16_iu8 v[32:39], v[227:228], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[229:230], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[231:232], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[233:234], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v235, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v235, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v235, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v235, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v235, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v235, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v235, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v235, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v40, v75 :: v_dual_fmac_f32 v17, v41, v75
        v_dual_fmac_f32 v18, v42, v75 :: v_dual_fmac_f32 v19, v43, v75
        v_dual_fmac_f32 v20, v44, v75 :: v_dual_fmac_f32 v21, v45, v75
        v_dual_fmac_f32 v22, v46, v75 :: v_dual_fmac_f32 v23, v47, v75
        v_wmma_i32_16x16x16_iu8 v[32:39], v[227:228], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[229:230], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[231:232], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[233:234], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_dual_fmac_f32 v42, s58, v34 :: v_dual_fmac_f32 v43, s58, v35
        v_dual_fmac_f32 v44, s58, v36 :: v_dual_fmac_f32 v45, s58, v37
        v_dual_fmac_f32 v46, s58, v38 :: v_dual_fmac_f32 v47, s58, v39
        v_mul_f32_dpp v40, v235, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v235, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v42, v235, v42 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v43, v235, v43 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v44, v235, v44 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v45, v235, v45 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v46, v235, v46 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v47, v235, v47 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v48, v40, v79 :: v_dual_fmac_f32 v49, v41, v79
        v_dual_fmac_f32 v50, v42, v79 :: v_dual_fmac_f32 v51, v43, v79
        v_dual_fmac_f32 v52, v44, v79 :: v_dual_fmac_f32 v53, v45, v79
        v_dual_fmac_f32 v54, v46, v79 :: v_dual_fmac_f32 v55, v47, v79
        s_mov_b32 exec_lo, s74
        global_load_dwordx4 v[227:230], v3, s[6:7] offset:3328
        global_load_dwordx4 v[231:234], v3, s[6:7] offset:3840
        s_mov_b32 exec_lo, s75
        global_load_dword v235, v4, s[6:7] offset:3264
        s_mov_b32 exec_lo, -1
        s_sub_u32 s40, s40, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s40, 0
        s_cbranch_scc0 .Lturn1x8
        s_branch .Lstore
.Lfew:
        v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0
        v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
        ds_load_b96 v[64:66], v1 offset:0
        ds_load_u8 v67, v2 offset:0
        ds_load_b96 v[68:70], v1 offset:6528
        ds_load_u8 v71, v2 offset:6528
        s_mov_b32 s40, 6
.Lturn1x2:
        // the last turn asks for no tokens of a next one
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s74, 0, s70
        s_cselect_b32 s75, 0, s71
        ds_load_b96 v[72:74], v1 offset:16
        ds_load_u8 v75, v2 offset:17
        ds_load_b96 v[76:78], v1 offset:6544
        ds_load_u8 v79, v2 offset:6545
        s_wait_dscnt 4
        v_alignbyte_b32 v64, v65, v64, 1
        v_alignbyte_b32 v68, v69, v68, 1
        v_alignbyte_b32 v65, v66, v65, 1
        v_subrev_nc_u32 v67, 128, v67
        v_alignbyte_b32 v69, v70, v69, 1
        v_subrev_nc_u32 v71, 128, v71
        v_and_b32 v80, s61, v64
        v_lshrrev_b32 v64, 4, v64
        v_and_b32 v81, s61, v65
        v_lshrrev_b32 v65, 4, v65
        v_and_b32 v84, s61, v68
        v_lshrrev_b32 v68, 4, v68
        v_and_b32 v85, s61, v69
        v_lshrrev_b32 v69, 4, v69
        v_ldexp_f32 v67, 1.0, v67
        v_and_b32 v82, s61, v64
        v_and_b32 v83, s61, v65
        v_ldexp_f32 v71, 1.0, v71
        v_and_b32 v86, s61, v68
        v_and_b32 v87, s61, v69
        v_perm_b32 v88, s63, s64, v80
        v_perm_b32 v89, s63, s64, v81
        v_perm_b32 v90, s63, s64, v82
        v_perm_b32 v91, s63, s64, v83
        v_perm_b32 v92, s63, s64, v84
        v_perm_b32 v93, s63, s64, v85
        v_perm_b32 v94, s63, s64, v86
        v_perm_b32 v95, s63, s64, v87
        v_xor_b32 v80, s62, v80
        v_xor_b32 v81, s62, v81
        v_xor_b32 v82, s62, v82
        v_xor_b32 v83, s62, v83
        v_xor_b32 v84, s62, v84
        v_xor_b32 v85, s62, v85
        v_xor_b32 v86, s62, v86
        v_xor_b32 v87, s62, v87
        v_perm_b32 v80, s65, s66, v80
        v_perm_b32 v81, s65, s66, v81
        v_perm_b32 v82, s65, s66, v82
        v_perm_b32 v83, s65, s66, v83
        v_perm_b32 v84, s65, s66, v84
        v_perm_b32 v85, s65, s66, v85
        v_perm_b32 v86, s65, s66, v86
        v_perm_b32 v87, s65, s66, v87
        v_xor_b32 v80, v80, v88
        v_xor_b32 v81, v81, v89
        v_xor_b32 v82, v82, v90
        v_xor_b32 v83, v83, v91
        v_xor_b32 v84, v84, v92
        v_xor_b32 v85, v85, v93
        v_xor_b32 v86, v86, v94
        v_xor_b32 v87, v87, v95
        s_wait_loadcnt 0x9
        v_wmma_i32_16x16x16_iu8 v[32:39], v[200:201], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[202:203], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[204:205], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_mul_f32_dpp v40, v208, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v208, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v40, v67 :: v_dual_fmac_f32 v17, v41, v67
        v_wmma_i32_16x16x16_iu8 v[32:39], v[200:201], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[202:203], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[204:205], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_mul_f32_dpp v40, v208, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v208, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v48, v40, v71 :: v_dual_fmac_f32 v49, v41, v71
        s_mov_b32 exec_lo, s74
        global_load_dwordx4 v[200:203], v3, s[6:7] offset:4416
        global_load_dwordx4 v[204:207], v3, s[6:7] offset:4928
        s_mov_b32 exec_lo, s75
        global_load_dword v208, v4, s[6:7] offset:4352
        s_mov_b32 exec_lo, -1
        ds_load_b96 v[64:66], v1 offset:32
        ds_load_u8 v67, v2 offset:34
        ds_load_b96 v[68:70], v1 offset:6560
        ds_load_u8 v71, v2 offset:6562
        s_wait_dscnt 4
        v_alignbyte_b32 v72, v73, v72, 2
        v_alignbyte_b32 v76, v77, v76, 2
        v_alignbyte_b32 v73, v74, v73, 2
        v_subrev_nc_u32 v75, 128, v75
        v_alignbyte_b32 v77, v78, v77, 2
        v_subrev_nc_u32 v79, 128, v79
        v_and_b32 v80, s61, v72
        v_lshrrev_b32 v72, 4, v72
        v_and_b32 v81, s61, v73
        v_lshrrev_b32 v73, 4, v73
        v_and_b32 v84, s61, v76
        v_lshrrev_b32 v76, 4, v76
        v_and_b32 v85, s61, v77
        v_lshrrev_b32 v77, 4, v77
        v_ldexp_f32 v75, 1.0, v75
        v_and_b32 v82, s61, v72
        v_and_b32 v83, s61, v73
        v_ldexp_f32 v79, 1.0, v79
        v_and_b32 v86, s61, v76
        v_and_b32 v87, s61, v77
        v_perm_b32 v88, s63, s64, v80
        v_perm_b32 v89, s63, s64, v81
        v_perm_b32 v90, s63, s64, v82
        v_perm_b32 v91, s63, s64, v83
        v_perm_b32 v92, s63, s64, v84
        v_perm_b32 v93, s63, s64, v85
        v_perm_b32 v94, s63, s64, v86
        v_perm_b32 v95, s63, s64, v87
        v_xor_b32 v80, s62, v80
        v_xor_b32 v81, s62, v81
        v_xor_b32 v82, s62, v82
        v_xor_b32 v83, s62, v83
        v_xor_b32 v84, s62, v84
        v_xor_b32 v85, s62, v85
        v_xor_b32 v86, s62, v86
        v_xor_b32 v87, s62, v87
        v_perm_b32 v80, s65, s66, v80
        v_perm_b32 v81, s65, s66, v81
        v_perm_b32 v82, s65, s66, v82
        v_perm_b32 v83, s65, s66, v83
        v_perm_b32 v84, s65, s66, v84
        v_perm_b32 v85, s65, s66, v85
        v_perm_b32 v86, s65, s66, v86
        v_perm_b32 v87, s65, s66, v87
        v_xor_b32 v80, v80, v88
        v_xor_b32 v81, v81, v89
        v_xor_b32 v82, v82, v90
        v_xor_b32 v83, v83, v91
        v_xor_b32 v84, v84, v92
        v_xor_b32 v85, v85, v93
        v_xor_b32 v86, v86, v94
        v_xor_b32 v87, v87, v95
        s_wait_loadcnt 0x9
        v_wmma_i32_16x16x16_iu8 v[32:39], v[209:210], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[211:212], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[213:214], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[215:216], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_mul_f32_dpp v40, v217, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v217, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v40, v75 :: v_dual_fmac_f32 v17, v41, v75
        v_wmma_i32_16x16x16_iu8 v[32:39], v[209:210], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[211:212], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[213:214], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[215:216], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_mul_f32_dpp v40, v217, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v217, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v48, v40, v79 :: v_dual_fmac_f32 v49, v41, v79
        s_mov_b32 exec_lo, s74
        global_load_dwordx4 v[209:212], v3, s[6:7] offset:5504
        global_load_dwordx4 v[213:216], v3, s[6:7] offset:6016
        s_mov_b32 exec_lo, s75
        global_load_dword v217, v4, s[6:7] offset:5440
        s_mov_b32 exec_lo, -1
        ds_load_b64 v[72:73], v1 offset:52
        ds_load_u8 v75, v2 offset:51
        ds_load_b64 v[76:77], v1 offset:6580
        ds_load_u8 v79, v2 offset:6579
        s_wait_dscnt 4
        v_alignbyte_b32 v64, v65, v64, 3
        v_alignbyte_b32 v68, v69, v68, 3
        v_alignbyte_b32 v65, v66, v65, 3
        v_subrev_nc_u32 v67, 128, v67
        v_alignbyte_b32 v69, v70, v69, 3
        v_subrev_nc_u32 v71, 128, v71
        v_and_b32 v80, s61, v64
        v_lshrrev_b32 v64, 4, v64
        v_and_b32 v81, s61, v65
        v_lshrrev_b32 v65, 4, v65
        v_and_b32 v84, s61, v68
        v_lshrrev_b32 v68, 4, v68
        v_and_b32 v85, s61, v69
        v_lshrrev_b32 v69, 4, v69
        v_ldexp_f32 v67, 1.0, v67
        v_and_b32 v82, s61, v64
        v_and_b32 v83, s61, v65
        v_ldexp_f32 v71, 1.0, v71
        v_and_b32 v86, s61, v68
        v_and_b32 v87, s61, v69
        v_perm_b32 v88, s63, s64, v80
        v_perm_b32 v89, s63, s64, v81
        v_perm_b32 v90, s63, s64, v82
        v_perm_b32 v91, s63, s64, v83
        v_perm_b32 v92, s63, s64, v84
        v_perm_b32 v93, s63, s64, v85
        v_perm_b32 v94, s63, s64, v86
        v_perm_b32 v95, s63, s64, v87
        v_xor_b32 v80, s62, v80
        v_xor_b32 v81, s62, v81
        v_xor_b32 v82, s62, v82
        v_xor_b32 v83, s62, v83
        v_xor_b32 v84, s62, v84
        v_xor_b32 v85, s62, v85
        v_xor_b32 v86, s62, v86
        v_xor_b32 v87, s62, v87
        v_perm_b32 v80, s65, s66, v80
        v_perm_b32 v81, s65, s66, v81
        v_perm_b32 v82, s65, s66, v82
        v_perm_b32 v83, s65, s66, v83
        v_perm_b32 v84, s65, s66, v84
        v_perm_b32 v85, s65, s66, v85
        v_perm_b32 v86, s65, s66, v86
        v_perm_b32 v87, s65, s66, v87
        v_xor_b32 v80, v80, v88
        v_xor_b32 v81, v81, v89
        v_xor_b32 v82, v82, v90
        v_xor_b32 v83, v83, v91
        v_xor_b32 v84, v84, v92
        v_xor_b32 v85, v85, v93
        v_xor_b32 v86, v86, v94
        v_xor_b32 v87, v87, v95
        s_wait_loadcnt 0x9
        v_wmma_i32_16x16x16_iu8 v[32:39], v[218:219], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[224:225], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_mul_f32_dpp v40, v226, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v226, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v40, v67 :: v_dual_fmac_f32 v17, v41, v67
        v_wmma_i32_16x16x16_iu8 v[32:39], v[218:219], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[224:225], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_mul_f32_dpp v40, v226, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v226, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v48, v40, v71 :: v_dual_fmac_f32 v49, v41, v71
        s_mov_b32 exec_lo, s74
        global_load_dwordx4 v[218:221], v3, s[6:7] offset:6592
        global_load_dwordx4 v[222:225], v3, s[6:7] offset:7104
        s_mov_b32 exec_lo, s75
        global_load_dword v226, v4, s[6:7] offset:6528
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v1, 68, v1
        v_add_nc_u32 v2, 68, v2
        ds_load_b96 v[64:66], v1 offset:0
        ds_load_u8 v67, v2 offset:0
        ds_load_b96 v[68:70], v1 offset:6528
        ds_load_u8 v71, v2 offset:6528
        v_add_nc_u32 v3, 4352, v3
        v_add_nc_u32 v4, 4352, v4
        s_wait_dscnt 4
        v_subrev_nc_u32 v75, 128, v75
        v_subrev_nc_u32 v79, 128, v79
        v_and_b32 v80, s61, v72
        v_lshrrev_b32 v72, 4, v72
        v_and_b32 v81, s61, v73
        v_lshrrev_b32 v73, 4, v73
        v_and_b32 v84, s61, v76
        v_lshrrev_b32 v76, 4, v76
        v_and_b32 v85, s61, v77
        v_lshrrev_b32 v77, 4, v77
        v_ldexp_f32 v75, 1.0, v75
        v_and_b32 v82, s61, v72
        v_and_b32 v83, s61, v73
        v_ldexp_f32 v79, 1.0, v79
        v_and_b32 v86, s61, v76
        v_and_b32 v87, s61, v77
        v_perm_b32 v88, s63, s64, v80
        v_perm_b32 v89, s63, s64, v81
        v_perm_b32 v90, s63, s64, v82
        v_perm_b32 v91, s63, s64, v83
        v_perm_b32 v92, s63, s64, v84
        v_perm_b32 v93, s63, s64, v85
        v_perm_b32 v94, s63, s64, v86
        v_perm_b32 v95, s63, s64, v87
        v_xor_b32 v80, s62, v80
        v_xor_b32 v81, s62, v81
        v_xor_b32 v82, s62, v82
        v_xor_b32 v83, s62, v83
        v_xor_b32 v84, s62, v84
        v_xor_b32 v85, s62, v85
        v_xor_b32 v86, s62, v86
        v_xor_b32 v87, s62, v87
        v_perm_b32 v80, s65, s66, v80
        v_perm_b32 v81, s65, s66, v81
        v_perm_b32 v82, s65, s66, v82
        v_perm_b32 v83, s65, s66, v83
        v_perm_b32 v84, s65, s66, v84
        v_perm_b32 v85, s65, s66, v85
        v_perm_b32 v86, s65, s66, v86
        v_perm_b32 v87, s65, s66, v87
        v_xor_b32 v80, v80, v88
        v_xor_b32 v81, v81, v89
        v_xor_b32 v82, v82, v90
        v_xor_b32 v83, v83, v91
        v_xor_b32 v84, v84, v92
        v_xor_b32 v85, v85, v93
        v_xor_b32 v86, v86, v94
        v_xor_b32 v87, v87, v95
        s_wait_loadcnt 0x9
        v_wmma_i32_16x16x16_iu8 v[32:39], v[227:228], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[229:230], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[231:232], v[80:81], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[233:234], v[82:83], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_mul_f32_dpp v40, v235, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v235, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v40, v75 :: v_dual_fmac_f32 v17, v41, v75
        v_wmma_i32_16x16x16_iu8 v[32:39], v[227:228], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[229:230], v[86:87], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[231:232], v[84:85], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[233:234], v[86:87], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_fmac_f32 v40, s58, v32 :: v_dual_fmac_f32 v41, s58, v33
        v_mul_f32_dpp v40, v235, v40 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v41, v235, v41 row_share:1 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v48, v40, v79 :: v_dual_fmac_f32 v49, v41, v79
        s_mov_b32 exec_lo, s74
        global_load_dwordx4 v[227:230], v3, s[6:7] offset:3328
        global_load_dwordx4 v[231:234], v3, s[6:7] offset:3840
        s_mov_b32 exec_lo, s75
        global_load_dword v235, v4, s[6:7] offset:3264
        s_mov_b32 exec_lo, -1
        s_sub_u32 s40, s40, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s40, 0
        s_cbranch_scc0 .Lturn1x2
.Lstore:
        // the last turn's words land in registers the stores use
        s_wait_dscnt 0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_eq_u64 s[18:19], 0
        s_cselect_b32 s14, 32, s49
        s_mul_i32 s28, s27, 1088
        s_wait_alu 0xfffe
        s_add_u32 s8, s8, s28
        s_addc_u32 s9, s9, 0
        v_mov_b32 v95, 0x46fefe00
        v_mov_b32 v94, 0
        v_and_b32 v7, 15, v0
        v_lshrrev_b32 v10, 4, v0
        v_lshrrev_b32 v8, 3, v7
        v_and_b32 v9, 7, v0
        v_lshlrev_b32 v5, 7, v10
        v_lshl_add_u32 v6, v10, 3, v9
        v_lshlrev_b32 v6, 2, v6
        v_lshl_add_u32 v5, v8, 8, v5
        v_add_nc_u32 v5, v5, v9
        s_mov_b32 s32, s8
        s_mov_b32 s33, s9
        s_mov_b32 s42, 0
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        v_maximum_f32 v16, v16, 0
        v_maximum_f32 v17, v17, 0
        v_maximum_f32 v18, v18, 0
        v_maximum_f32 v19, v19, 0
        v_maximum_f32 v20, v20, 0
        v_maximum_f32 v21, v21, 0
        v_maximum_f32 v22, v22, 0
        v_maximum_f32 v23, v23, 0
        v_maximum_f32 v48, v48, 0
        v_maximum_f32 v49, v49, 0
        v_maximum_f32 v50, v50, 0
        v_maximum_f32 v51, v51, 0
        v_maximum_f32 v52, v52, 0
        v_maximum_f32 v53, v53, 0
        v_maximum_f32 v54, v54, 0
        v_maximum_f32 v55, v55, 0
        v_dual_mul_f32 v16, 0x3d800000, v16 :: v_dual_mul_f32 v17, 0x3d800000, v17
        v_dual_mul_f32 v18, 0x3d800000, v18 :: v_dual_mul_f32 v19, 0x3d800000, v19
        v_dual_mul_f32 v20, 0x3d800000, v20 :: v_dual_mul_f32 v21, 0x3d800000, v21
        v_dual_mul_f32 v22, 0x3d800000, v22 :: v_dual_mul_f32 v23, 0x3d800000, v23
        v_dual_mul_f32 v48, 0x3d800000, v48 :: v_dual_mul_f32 v49, 0x3d800000, v49
        v_dual_mul_f32 v50, 0x3d800000, v50 :: v_dual_mul_f32 v51, 0x3d800000, v51
        v_dual_mul_f32 v52, 0x3d800000, v52 :: v_dual_mul_f32 v53, 0x3d800000, v53
        v_dual_mul_f32 v54, 0x3d800000, v54 :: v_dual_mul_f32 v55, 0x3d800000, v55
        v_dual_mul_f32 v96, 0xc038aa3b, v16 :: v_dual_mul_f32 v97, 0xc038aa3b, v17
        v_dual_mul_f32 v98, 0xc038aa3b, v18 :: v_dual_mul_f32 v99, 0xc038aa3b, v19
        v_dual_mul_f32 v100, 0xc038aa3b, v20 :: v_dual_mul_f32 v101, 0xc038aa3b, v21
        v_dual_mul_f32 v102, 0xc038aa3b, v22 :: v_dual_mul_f32 v103, 0xc038aa3b, v23
        v_dual_mul_f32 v104, 0xc038aa3b, v48 :: v_dual_mul_f32 v105, 0xc038aa3b, v49
        v_dual_mul_f32 v106, 0xc038aa3b, v50 :: v_dual_mul_f32 v107, 0xc038aa3b, v51
        v_dual_mul_f32 v108, 0xc038aa3b, v52 :: v_dual_mul_f32 v109, 0xc038aa3b, v53
        v_dual_mul_f32 v110, 0xc038aa3b, v54 :: v_dual_mul_f32 v111, 0xc038aa3b, v55
        v_exp_f32 v96, v96
        v_exp_f32 v97, v97
        v_exp_f32 v98, v98
        v_exp_f32 v99, v99
        v_exp_f32 v100, v100
        v_exp_f32 v101, v101
        v_exp_f32 v102, v102
        v_exp_f32 v103, v103
        v_exp_f32 v104, v104
        v_exp_f32 v105, v105
        v_exp_f32 v106, v106
        v_exp_f32 v107, v107
        v_exp_f32 v108, v108
        v_exp_f32 v109, v109
        v_exp_f32 v110, v110
        v_exp_f32 v111, v111
        v_dual_mul_f32 v112, v16, v16 :: v_dual_mul_f32 v113, v17, v17
        v_dual_mul_f32 v114, v18, v18 :: v_dual_mul_f32 v115, v19, v19
        v_dual_mul_f32 v116, v20, v20 :: v_dual_mul_f32 v117, v21, v21
        v_dual_mul_f32 v118, v22, v22 :: v_dual_mul_f32 v119, v23, v23
        v_dual_mul_f32 v120, v48, v48 :: v_dual_mul_f32 v121, v49, v49
        v_dual_mul_f32 v122, v50, v50 :: v_dual_mul_f32 v123, v51, v51
        v_dual_mul_f32 v124, v52, v52 :: v_dual_mul_f32 v125, v53, v53
        v_dual_mul_f32 v126, v54, v54 :: v_dual_mul_f32 v127, v55, v55
        v_mov_b32 v128, 0x3cb327a4
        v_mov_b32 v129, 0x3cb327a4
        v_mov_b32 v130, 0x3cb327a4
        v_mov_b32 v131, 0x3cb327a4
        v_mov_b32 v132, 0x3cb327a4
        v_mov_b32 v133, 0x3cb327a4
        v_mov_b32 v134, 0x3cb327a4
        v_mov_b32 v135, 0x3cb327a4
        v_mov_b32 v136, 0x3cb327a4
        v_mov_b32 v137, 0x3cb327a4
        v_mov_b32 v138, 0x3cb327a4
        v_mov_b32 v139, 0x3cb327a4
        v_mov_b32 v140, 0x3cb327a4
        v_mov_b32 v141, 0x3cb327a4
        v_mov_b32 v142, 0x3cb327a4
        v_mov_b32 v143, 0x3cb327a4
        v_dual_sub_f32 v144, 1.0, v96 :: v_dual_sub_f32 v145, 1.0, v97
        v_dual_sub_f32 v146, 1.0, v98 :: v_dual_sub_f32 v147, 1.0, v99
        v_dual_sub_f32 v148, 1.0, v100 :: v_dual_sub_f32 v149, 1.0, v101
        v_dual_sub_f32 v150, 1.0, v102 :: v_dual_sub_f32 v151, 1.0, v103
        v_dual_sub_f32 v152, 1.0, v104 :: v_dual_sub_f32 v153, 1.0, v105
        v_dual_sub_f32 v154, 1.0, v106 :: v_dual_sub_f32 v155, 1.0, v107
        v_dual_sub_f32 v156, 1.0, v108 :: v_dual_sub_f32 v157, 1.0, v109
        v_dual_sub_f32 v158, 1.0, v110 :: v_dual_sub_f32 v159, 1.0, v111
        v_dual_add_f32 v160, 1.0, v96 :: v_dual_add_f32 v161, 1.0, v97
        v_dual_add_f32 v162, 1.0, v98 :: v_dual_add_f32 v163, 1.0, v99
        v_dual_add_f32 v164, 1.0, v100 :: v_dual_add_f32 v165, 1.0, v101
        v_dual_add_f32 v166, 1.0, v102 :: v_dual_add_f32 v167, 1.0, v103
        v_dual_add_f32 v168, 1.0, v104 :: v_dual_add_f32 v169, 1.0, v105
        v_dual_add_f32 v170, 1.0, v106 :: v_dual_add_f32 v171, 1.0, v107
        v_dual_add_f32 v172, 1.0, v108 :: v_dual_add_f32 v173, 1.0, v109
        v_dual_add_f32 v174, 1.0, v110 :: v_dual_add_f32 v175, 1.0, v111
        v_rcp_f32 v160, v160
        v_rcp_f32 v161, v161
        v_rcp_f32 v162, v162
        v_rcp_f32 v163, v163
        v_rcp_f32 v164, v164
        v_rcp_f32 v165, v165
        v_rcp_f32 v166, v166
        v_rcp_f32 v167, v167
        v_rcp_f32 v168, v168
        v_rcp_f32 v169, v169
        v_rcp_f32 v170, v170
        v_rcp_f32 v171, v171
        v_rcp_f32 v172, v172
        v_rcp_f32 v173, v173
        v_rcp_f32 v174, v174
        v_rcp_f32 v175, v175
        v_dual_fmaak_f32 v128, v128, v112, 0xbd5d0dd1 :: v_dual_fmaak_f32 v129, v129, v113, 0xbd5d0dd1
        v_dual_fmaak_f32 v130, v130, v114, 0xbd5d0dd1 :: v_dual_fmaak_f32 v131, v131, v115, 0xbd5d0dd1
        v_dual_fmaak_f32 v132, v132, v116, 0xbd5d0dd1 :: v_dual_fmaak_f32 v133, v133, v117, 0xbd5d0dd1
        v_dual_fmaak_f32 v134, v134, v118, 0xbd5d0dd1 :: v_dual_fmaak_f32 v135, v135, v119, 0xbd5d0dd1
        v_dual_fmaak_f32 v136, v136, v120, 0xbd5d0dd1 :: v_dual_fmaak_f32 v137, v137, v121, 0xbd5d0dd1
        v_dual_fmaak_f32 v138, v138, v122, 0xbd5d0dd1 :: v_dual_fmaak_f32 v139, v139, v123, 0xbd5d0dd1
        v_dual_fmaak_f32 v140, v140, v124, 0xbd5d0dd1 :: v_dual_fmaak_f32 v141, v141, v125, 0xbd5d0dd1
        v_dual_fmaak_f32 v142, v142, v126, 0xbd5d0dd1 :: v_dual_fmaak_f32 v143, v143, v127, 0xbd5d0dd1
        v_dual_fmaak_f32 v128, v128, v112, 0x3e088889 :: v_dual_fmaak_f32 v129, v129, v113, 0x3e088889
        v_dual_fmaak_f32 v130, v130, v114, 0x3e088889 :: v_dual_fmaak_f32 v131, v131, v115, 0x3e088889
        v_dual_fmaak_f32 v132, v132, v116, 0x3e088889 :: v_dual_fmaak_f32 v133, v133, v117, 0x3e088889
        v_dual_fmaak_f32 v134, v134, v118, 0x3e088889 :: v_dual_fmaak_f32 v135, v135, v119, 0x3e088889
        v_dual_fmaak_f32 v136, v136, v120, 0x3e088889 :: v_dual_fmaak_f32 v137, v137, v121, 0x3e088889
        v_dual_fmaak_f32 v138, v138, v122, 0x3e088889 :: v_dual_fmaak_f32 v139, v139, v123, 0x3e088889
        v_dual_fmaak_f32 v140, v140, v124, 0x3e088889 :: v_dual_fmaak_f32 v141, v141, v125, 0x3e088889
        v_dual_fmaak_f32 v142, v142, v126, 0x3e088889 :: v_dual_fmaak_f32 v143, v143, v127, 0x3e088889
        v_dual_fmaak_f32 v128, v128, v112, 0xbeaaaaab :: v_dual_fmaak_f32 v129, v129, v113, 0xbeaaaaab
        v_dual_fmaak_f32 v130, v130, v114, 0xbeaaaaab :: v_dual_fmaak_f32 v131, v131, v115, 0xbeaaaaab
        v_dual_fmaak_f32 v132, v132, v116, 0xbeaaaaab :: v_dual_fmaak_f32 v133, v133, v117, 0xbeaaaaab
        v_dual_fmaak_f32 v134, v134, v118, 0xbeaaaaab :: v_dual_fmaak_f32 v135, v135, v119, 0xbeaaaaab
        v_dual_fmaak_f32 v136, v136, v120, 0xbeaaaaab :: v_dual_fmaak_f32 v137, v137, v121, 0xbeaaaaab
        v_dual_fmaak_f32 v138, v138, v122, 0xbeaaaaab :: v_dual_fmaak_f32 v139, v139, v123, 0xbeaaaaab
        v_dual_fmaak_f32 v140, v140, v124, 0xbeaaaaab :: v_dual_fmaak_f32 v141, v141, v125, 0xbeaaaaab
        v_dual_fmaak_f32 v142, v142, v126, 0xbeaaaaab :: v_dual_fmaak_f32 v143, v143, v127, 0xbeaaaaab
        v_fma_f32 v128, v128, v112, 1.0
        v_fma_f32 v129, v129, v113, 1.0
        v_fma_f32 v130, v130, v114, 1.0
        v_fma_f32 v131, v131, v115, 1.0
        v_fma_f32 v132, v132, v116, 1.0
        v_fma_f32 v133, v133, v117, 1.0
        v_fma_f32 v134, v134, v118, 1.0
        v_fma_f32 v135, v135, v119, 1.0
        v_fma_f32 v136, v136, v120, 1.0
        v_fma_f32 v137, v137, v121, 1.0
        v_fma_f32 v138, v138, v122, 1.0
        v_fma_f32 v139, v139, v123, 1.0
        v_fma_f32 v140, v140, v124, 1.0
        v_fma_f32 v141, v141, v125, 1.0
        v_fma_f32 v142, v142, v126, 1.0
        v_fma_f32 v143, v143, v127, 1.0
        v_dual_mul_f32 v128, v128, v16 :: v_dual_mul_f32 v129, v129, v17
        v_dual_mul_f32 v130, v130, v18 :: v_dual_mul_f32 v131, v131, v19
        v_dual_mul_f32 v132, v132, v20 :: v_dual_mul_f32 v133, v133, v21
        v_dual_mul_f32 v134, v134, v22 :: v_dual_mul_f32 v135, v135, v23
        v_dual_mul_f32 v136, v136, v48 :: v_dual_mul_f32 v137, v137, v49
        v_dual_mul_f32 v138, v138, v50 :: v_dual_mul_f32 v139, v139, v51
        v_dual_mul_f32 v140, v140, v52 :: v_dual_mul_f32 v141, v141, v53
        v_dual_mul_f32 v142, v142, v54 :: v_dual_mul_f32 v143, v143, v55
        v_dual_mul_f32 v144, v144, v160 :: v_dual_mul_f32 v145, v145, v161
        v_dual_mul_f32 v146, v146, v162 :: v_dual_mul_f32 v147, v147, v163
        v_dual_mul_f32 v148, v148, v164 :: v_dual_mul_f32 v149, v149, v165
        v_dual_mul_f32 v150, v150, v166 :: v_dual_mul_f32 v151, v151, v167
        v_dual_mul_f32 v152, v152, v168 :: v_dual_mul_f32 v153, v153, v169
        v_dual_mul_f32 v154, v154, v170 :: v_dual_mul_f32 v155, v155, v171
        v_dual_mul_f32 v156, v156, v172 :: v_dual_mul_f32 v157, v157, v173
        v_dual_mul_f32 v158, v158, v174 :: v_dual_mul_f32 v159, v159, v175
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v16
        s_wait_alu 0xfffd
        v_cndmask_b32 v16, v144, v128, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v145, v129, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v18
        s_wait_alu 0xfffd
        v_cndmask_b32 v18, v146, v130, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v19
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v147, v131, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v20
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v148, v132, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v21
        s_wait_alu 0xfffd
        v_cndmask_b32 v21, v149, v133, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v150, v134, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, v151, v135, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v48
        s_wait_alu 0xfffd
        v_cndmask_b32 v48, v152, v136, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v49
        s_wait_alu 0xfffd
        v_cndmask_b32 v49, v153, v137, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v50
        s_wait_alu 0xfffd
        v_cndmask_b32 v50, v154, v138, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v51
        s_wait_alu 0xfffd
        v_cndmask_b32 v51, v155, v139, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v52
        s_wait_alu 0xfffd
        v_cndmask_b32 v52, v156, v140, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v53
        s_wait_alu 0xfffd
        v_cndmask_b32 v53, v157, v141, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v54
        s_wait_alu 0xfffd
        v_cndmask_b32 v54, v158, v142, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v55
        s_wait_alu 0xfffd
        v_cndmask_b32 v55, v159, v143, vcc_lo
        v_dual_mul_f32 v16, 0x41800000, v16 :: v_dual_mul_f32 v17, 0x41800000, v17
        v_dual_mul_f32 v18, 0x41800000, v18 :: v_dual_mul_f32 v19, 0x41800000, v19
        v_dual_mul_f32 v20, 0x41800000, v20 :: v_dual_mul_f32 v21, 0x41800000, v21
        v_dual_mul_f32 v22, 0x41800000, v22 :: v_dual_mul_f32 v23, 0x41800000, v23
        v_dual_mul_f32 v48, 0x41800000, v48 :: v_dual_mul_f32 v49, 0x41800000, v49
        v_dual_mul_f32 v50, 0x41800000, v50 :: v_dual_mul_f32 v51, 0x41800000, v51
        v_dual_mul_f32 v52, 0x41800000, v52 :: v_dual_mul_f32 v53, 0x41800000, v53
        v_dual_mul_f32 v54, 0x41800000, v54 :: v_dual_mul_f32 v55, 0x41800000, v55
        v_dual_mul_f32 v16, v16, v16 :: v_dual_mul_f32 v17, v17, v17
        v_dual_mul_f32 v18, v18, v18 :: v_dual_mul_f32 v19, v19, v19
        v_dual_mul_f32 v20, v20, v20 :: v_dual_mul_f32 v21, v21, v21
        v_dual_mul_f32 v22, v22, v22 :: v_dual_mul_f32 v23, v23, v23
        v_dual_mul_f32 v48, v48, v48 :: v_dual_mul_f32 v49, v49, v49
        v_dual_mul_f32 v50, v50, v50 :: v_dual_mul_f32 v51, v51, v51
        v_dual_mul_f32 v52, v52, v52 :: v_dual_mul_f32 v53, v53, v53
        v_dual_mul_f32 v54, v54, v54 :: v_dual_mul_f32 v55, v55, v55
        // each token's largest value, over both row tiles and the sixteen lanes of its half
        v_maximum_f32 v96, v16, v48
        v_maximum_f32 v97, v17, v49
        v_maximum_f32 v98, v18, v50
        v_maximum_f32 v99, v19, v51
        v_maximum_f32 v100, v20, v52
        v_maximum_f32 v101, v21, v53
        v_maximum_f32 v102, v22, v54
        v_maximum_f32 v103, v23, v55
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:1 row_mask:0xf bank_mask:0xf
        // lane 16 h + e of v88 takes token 8 h + e, and past the live tokens zero
        s_mov_b32 exec_lo, 0x1010101
        v_mov_b32 v88, v96
        s_mov_b32 exec_lo, 0x2020202
        v_mov_b32 v88, v97
        s_mov_b32 exec_lo, 0x4040404
        v_mov_b32 v88, v98
        s_mov_b32 exec_lo, 0x8080808
        v_mov_b32 v88, v99
        s_mov_b32 exec_lo, 0x10101010
        v_mov_b32 v88, v100
        s_mov_b32 exec_lo, 0x20202020
        v_mov_b32 v88, v101
        s_mov_b32 exec_lo, 0x40404040
        v_mov_b32 v88, v102
        s_mov_b32 exec_lo, 0x80808080
        v_mov_b32 v88, v103
        s_mov_b32 exec_lo, -1
        v_lshl_add_u32 v89, v10, 3, v9
        v_add_nc_u32 v89, 0, v89
        v_cmp_gt_u32 vcc_lo, s49, v89
        s_wait_alu 0xfffd
        v_cndmask_b32 v88, 0, v88, vcc_lo
        v_div_scale_f32 v104, null, v95, v95, v88
        v_rcp_f32 v105, v104
        v_xor_b32 v104, 0x80000000, v104
        v_fma_f32 v106, v104, v105, 1.0
        v_fmac_f32 v105, v106, v105
        v_div_scale_f32 v106, vcc_lo, v88, v95, v88
        v_mul_f32 v107, v106, v105
        v_fma_f32 v108, v104, v107, v106
        v_fmac_f32 v107, v108, v105
        v_fmac_f32 v106, v104, v107
        s_wait_alu 0xfffd
        v_div_fmas_f32 v104, v106, v105, v107
        v_div_fixup_f32 v90, v104, v95, v88
        v_div_scale_f32 v104, null, v88, v88, v95
        v_rcp_f32 v105, v104
        v_xor_b32 v104, 0x80000000, v104
        v_fma_f32 v106, v104, v105, 1.0
        v_fmac_f32 v105, v106, v105
        v_div_scale_f32 v106, vcc_lo, v95, v88, v95
        v_mul_f32 v107, v106, v105
        v_fma_f32 v108, v104, v107, v106
        v_fmac_f32 v107, v108, v105
        v_fmac_f32 v106, v104, v107
        s_wait_alu 0xfffd
        v_div_fmas_f32 v104, v106, v105, v107
        v_div_fixup_f32 v91, v104, v88, v95
        v_cmp_class_f32 s21, v88, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v88
        s_or_b32 vcc_lo, s21, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v90, v90, 0, s22
        v_cndmask_b32_e64 v90, v90, 0x7fc00000, s21
        s_wait_alu 0xfffe
        v_cndmask_b32 v91, v91, v94, vcc_lo
        s_cmp_gt_u32 s14, 4
        s_cselect_b32 s40, 0xff, 15
        s_cmp_gt_u32 s14, 8
        s_wait_alu 0xfffe
        s_cselect_b32 s40, 0xf00ff, s40
        s_cmp_gt_u32 s14, 12
        s_wait_alu 0xfffe
        s_cselect_b32 exec_lo, 0x00ff00ff, s40
        global_store_dword v6, v90, s[8:9]
        s_mov_b32 exec_lo, -1
        s_or_b32 s42, s42, s21
        v_mul_dx9_zero_f32_dpp v16, v91, v16 dpp8:[0,0,0,0,0,0,0,0]
        v_mul_dx9_zero_f32_dpp v48, v91, v48 dpp8:[0,0,0,0,0,0,0,0]
        v_add_f32 v16, s59, v16
        v_xor_b32 v16, 0x80, v16
        v_or_b32 v11, v11, v16
        v_add_f32 v48, s59, v48
        v_xor_b32 v48, 0x80, v48
        v_or_b32 v12, v12, v48
        v_mul_dx9_zero_f32_dpp v17, v91, v17 dpp8:[1,1,1,1,1,1,1,1]
        v_mul_dx9_zero_f32_dpp v49, v91, v49 dpp8:[1,1,1,1,1,1,1,1]
        v_add_f32 v17, s59, v17
        v_xor_b32 v17, 0x80, v17
        v_or_b32 v11, v11, v17
        v_add_f32 v49, s59, v49
        v_xor_b32 v49, 0x80, v49
        v_or_b32 v12, v12, v49
        v_mul_dx9_zero_f32_dpp v18, v91, v18 dpp8:[2,2,2,2,2,2,2,2]
        v_mul_dx9_zero_f32_dpp v50, v91, v50 dpp8:[2,2,2,2,2,2,2,2]
        v_add_f32 v18, s59, v18
        v_xor_b32 v18, 0x80, v18
        v_or_b32 v11, v11, v18
        v_add_f32 v50, s59, v50
        v_xor_b32 v50, 0x80, v50
        v_or_b32 v12, v12, v50
        v_mul_dx9_zero_f32_dpp v19, v91, v19 dpp8:[3,3,3,3,3,3,3,3]
        v_mul_dx9_zero_f32_dpp v51, v91, v51 dpp8:[3,3,3,3,3,3,3,3]
        v_add_f32 v19, s59, v19
        v_xor_b32 v19, 0x80, v19
        v_or_b32 v11, v11, v19
        v_add_f32 v51, s59, v51
        v_xor_b32 v51, 0x80, v51
        v_or_b32 v12, v12, v51
        v_mul_dx9_zero_f32_dpp v20, v91, v20 dpp8:[4,4,4,4,4,4,4,4]
        v_mul_dx9_zero_f32_dpp v52, v91, v52 dpp8:[4,4,4,4,4,4,4,4]
        v_add_f32 v20, s59, v20
        v_xor_b32 v20, 0x80, v20
        v_or_b32 v11, v11, v20
        v_add_f32 v52, s59, v52
        v_xor_b32 v52, 0x80, v52
        v_or_b32 v12, v12, v52
        v_mul_dx9_zero_f32_dpp v21, v91, v21 dpp8:[5,5,5,5,5,5,5,5]
        v_mul_dx9_zero_f32_dpp v53, v91, v53 dpp8:[5,5,5,5,5,5,5,5]
        v_add_f32 v21, s59, v21
        v_xor_b32 v21, 0x80, v21
        v_or_b32 v11, v11, v21
        v_add_f32 v53, s59, v53
        v_xor_b32 v53, 0x80, v53
        v_or_b32 v12, v12, v53
        v_mul_dx9_zero_f32_dpp v22, v91, v22 dpp8:[6,6,6,6,6,6,6,6]
        v_mul_dx9_zero_f32_dpp v54, v91, v54 dpp8:[6,6,6,6,6,6,6,6]
        v_add_f32 v22, s59, v22
        v_xor_b32 v22, 0x80, v22
        v_or_b32 v11, v11, v22
        v_add_f32 v54, s59, v54
        v_xor_b32 v54, 0x80, v54
        v_or_b32 v12, v12, v54
        v_mul_dx9_zero_f32_dpp v23, v91, v23 dpp8:[7,7,7,7,7,7,7,7]
        v_mul_dx9_zero_f32_dpp v55, v91, v55 dpp8:[7,7,7,7,7,7,7,7]
        v_add_f32 v23, s59, v23
        v_xor_b32 v23, 0x80, v23
        v_or_b32 v11, v11, v23
        v_add_f32 v55, s59, v55
        v_xor_b32 v55, 0x80, v55
        v_or_b32 v12, v12, v55
        s_cmp_le_u32 s49, 16
        s_cbranch_scc1 .Lcoded
        s_add_u32 s8, s8, s17
        s_addc_u32 s9, s9, 0
        v_maximum_f32 v24, v24, 0
        v_maximum_f32 v25, v25, 0
        v_maximum_f32 v26, v26, 0
        v_maximum_f32 v27, v27, 0
        v_maximum_f32 v28, v28, 0
        v_maximum_f32 v29, v29, 0
        v_maximum_f32 v30, v30, 0
        v_maximum_f32 v31, v31, 0
        v_maximum_f32 v56, v56, 0
        v_maximum_f32 v57, v57, 0
        v_maximum_f32 v58, v58, 0
        v_maximum_f32 v59, v59, 0
        v_maximum_f32 v60, v60, 0
        v_maximum_f32 v61, v61, 0
        v_maximum_f32 v62, v62, 0
        v_maximum_f32 v63, v63, 0
        v_dual_mul_f32 v24, 0x3d800000, v24 :: v_dual_mul_f32 v25, 0x3d800000, v25
        v_dual_mul_f32 v26, 0x3d800000, v26 :: v_dual_mul_f32 v27, 0x3d800000, v27
        v_dual_mul_f32 v28, 0x3d800000, v28 :: v_dual_mul_f32 v29, 0x3d800000, v29
        v_dual_mul_f32 v30, 0x3d800000, v30 :: v_dual_mul_f32 v31, 0x3d800000, v31
        v_dual_mul_f32 v56, 0x3d800000, v56 :: v_dual_mul_f32 v57, 0x3d800000, v57
        v_dual_mul_f32 v58, 0x3d800000, v58 :: v_dual_mul_f32 v59, 0x3d800000, v59
        v_dual_mul_f32 v60, 0x3d800000, v60 :: v_dual_mul_f32 v61, 0x3d800000, v61
        v_dual_mul_f32 v62, 0x3d800000, v62 :: v_dual_mul_f32 v63, 0x3d800000, v63
        v_dual_mul_f32 v96, 0xc038aa3b, v24 :: v_dual_mul_f32 v97, 0xc038aa3b, v25
        v_dual_mul_f32 v98, 0xc038aa3b, v26 :: v_dual_mul_f32 v99, 0xc038aa3b, v27
        v_dual_mul_f32 v100, 0xc038aa3b, v28 :: v_dual_mul_f32 v101, 0xc038aa3b, v29
        v_dual_mul_f32 v102, 0xc038aa3b, v30 :: v_dual_mul_f32 v103, 0xc038aa3b, v31
        v_dual_mul_f32 v104, 0xc038aa3b, v56 :: v_dual_mul_f32 v105, 0xc038aa3b, v57
        v_dual_mul_f32 v106, 0xc038aa3b, v58 :: v_dual_mul_f32 v107, 0xc038aa3b, v59
        v_dual_mul_f32 v108, 0xc038aa3b, v60 :: v_dual_mul_f32 v109, 0xc038aa3b, v61
        v_dual_mul_f32 v110, 0xc038aa3b, v62 :: v_dual_mul_f32 v111, 0xc038aa3b, v63
        v_exp_f32 v96, v96
        v_exp_f32 v97, v97
        v_exp_f32 v98, v98
        v_exp_f32 v99, v99
        v_exp_f32 v100, v100
        v_exp_f32 v101, v101
        v_exp_f32 v102, v102
        v_exp_f32 v103, v103
        v_exp_f32 v104, v104
        v_exp_f32 v105, v105
        v_exp_f32 v106, v106
        v_exp_f32 v107, v107
        v_exp_f32 v108, v108
        v_exp_f32 v109, v109
        v_exp_f32 v110, v110
        v_exp_f32 v111, v111
        v_dual_mul_f32 v112, v24, v24 :: v_dual_mul_f32 v113, v25, v25
        v_dual_mul_f32 v114, v26, v26 :: v_dual_mul_f32 v115, v27, v27
        v_dual_mul_f32 v116, v28, v28 :: v_dual_mul_f32 v117, v29, v29
        v_dual_mul_f32 v118, v30, v30 :: v_dual_mul_f32 v119, v31, v31
        v_dual_mul_f32 v120, v56, v56 :: v_dual_mul_f32 v121, v57, v57
        v_dual_mul_f32 v122, v58, v58 :: v_dual_mul_f32 v123, v59, v59
        v_dual_mul_f32 v124, v60, v60 :: v_dual_mul_f32 v125, v61, v61
        v_dual_mul_f32 v126, v62, v62 :: v_dual_mul_f32 v127, v63, v63
        v_mov_b32 v128, 0x3cb327a4
        v_mov_b32 v129, 0x3cb327a4
        v_mov_b32 v130, 0x3cb327a4
        v_mov_b32 v131, 0x3cb327a4
        v_mov_b32 v132, 0x3cb327a4
        v_mov_b32 v133, 0x3cb327a4
        v_mov_b32 v134, 0x3cb327a4
        v_mov_b32 v135, 0x3cb327a4
        v_mov_b32 v136, 0x3cb327a4
        v_mov_b32 v137, 0x3cb327a4
        v_mov_b32 v138, 0x3cb327a4
        v_mov_b32 v139, 0x3cb327a4
        v_mov_b32 v140, 0x3cb327a4
        v_mov_b32 v141, 0x3cb327a4
        v_mov_b32 v142, 0x3cb327a4
        v_mov_b32 v143, 0x3cb327a4
        v_dual_sub_f32 v144, 1.0, v96 :: v_dual_sub_f32 v145, 1.0, v97
        v_dual_sub_f32 v146, 1.0, v98 :: v_dual_sub_f32 v147, 1.0, v99
        v_dual_sub_f32 v148, 1.0, v100 :: v_dual_sub_f32 v149, 1.0, v101
        v_dual_sub_f32 v150, 1.0, v102 :: v_dual_sub_f32 v151, 1.0, v103
        v_dual_sub_f32 v152, 1.0, v104 :: v_dual_sub_f32 v153, 1.0, v105
        v_dual_sub_f32 v154, 1.0, v106 :: v_dual_sub_f32 v155, 1.0, v107
        v_dual_sub_f32 v156, 1.0, v108 :: v_dual_sub_f32 v157, 1.0, v109
        v_dual_sub_f32 v158, 1.0, v110 :: v_dual_sub_f32 v159, 1.0, v111
        v_dual_add_f32 v160, 1.0, v96 :: v_dual_add_f32 v161, 1.0, v97
        v_dual_add_f32 v162, 1.0, v98 :: v_dual_add_f32 v163, 1.0, v99
        v_dual_add_f32 v164, 1.0, v100 :: v_dual_add_f32 v165, 1.0, v101
        v_dual_add_f32 v166, 1.0, v102 :: v_dual_add_f32 v167, 1.0, v103
        v_dual_add_f32 v168, 1.0, v104 :: v_dual_add_f32 v169, 1.0, v105
        v_dual_add_f32 v170, 1.0, v106 :: v_dual_add_f32 v171, 1.0, v107
        v_dual_add_f32 v172, 1.0, v108 :: v_dual_add_f32 v173, 1.0, v109
        v_dual_add_f32 v174, 1.0, v110 :: v_dual_add_f32 v175, 1.0, v111
        v_rcp_f32 v160, v160
        v_rcp_f32 v161, v161
        v_rcp_f32 v162, v162
        v_rcp_f32 v163, v163
        v_rcp_f32 v164, v164
        v_rcp_f32 v165, v165
        v_rcp_f32 v166, v166
        v_rcp_f32 v167, v167
        v_rcp_f32 v168, v168
        v_rcp_f32 v169, v169
        v_rcp_f32 v170, v170
        v_rcp_f32 v171, v171
        v_rcp_f32 v172, v172
        v_rcp_f32 v173, v173
        v_rcp_f32 v174, v174
        v_rcp_f32 v175, v175
        v_dual_fmaak_f32 v128, v128, v112, 0xbd5d0dd1 :: v_dual_fmaak_f32 v129, v129, v113, 0xbd5d0dd1
        v_dual_fmaak_f32 v130, v130, v114, 0xbd5d0dd1 :: v_dual_fmaak_f32 v131, v131, v115, 0xbd5d0dd1
        v_dual_fmaak_f32 v132, v132, v116, 0xbd5d0dd1 :: v_dual_fmaak_f32 v133, v133, v117, 0xbd5d0dd1
        v_dual_fmaak_f32 v134, v134, v118, 0xbd5d0dd1 :: v_dual_fmaak_f32 v135, v135, v119, 0xbd5d0dd1
        v_dual_fmaak_f32 v136, v136, v120, 0xbd5d0dd1 :: v_dual_fmaak_f32 v137, v137, v121, 0xbd5d0dd1
        v_dual_fmaak_f32 v138, v138, v122, 0xbd5d0dd1 :: v_dual_fmaak_f32 v139, v139, v123, 0xbd5d0dd1
        v_dual_fmaak_f32 v140, v140, v124, 0xbd5d0dd1 :: v_dual_fmaak_f32 v141, v141, v125, 0xbd5d0dd1
        v_dual_fmaak_f32 v142, v142, v126, 0xbd5d0dd1 :: v_dual_fmaak_f32 v143, v143, v127, 0xbd5d0dd1
        v_dual_fmaak_f32 v128, v128, v112, 0x3e088889 :: v_dual_fmaak_f32 v129, v129, v113, 0x3e088889
        v_dual_fmaak_f32 v130, v130, v114, 0x3e088889 :: v_dual_fmaak_f32 v131, v131, v115, 0x3e088889
        v_dual_fmaak_f32 v132, v132, v116, 0x3e088889 :: v_dual_fmaak_f32 v133, v133, v117, 0x3e088889
        v_dual_fmaak_f32 v134, v134, v118, 0x3e088889 :: v_dual_fmaak_f32 v135, v135, v119, 0x3e088889
        v_dual_fmaak_f32 v136, v136, v120, 0x3e088889 :: v_dual_fmaak_f32 v137, v137, v121, 0x3e088889
        v_dual_fmaak_f32 v138, v138, v122, 0x3e088889 :: v_dual_fmaak_f32 v139, v139, v123, 0x3e088889
        v_dual_fmaak_f32 v140, v140, v124, 0x3e088889 :: v_dual_fmaak_f32 v141, v141, v125, 0x3e088889
        v_dual_fmaak_f32 v142, v142, v126, 0x3e088889 :: v_dual_fmaak_f32 v143, v143, v127, 0x3e088889
        v_dual_fmaak_f32 v128, v128, v112, 0xbeaaaaab :: v_dual_fmaak_f32 v129, v129, v113, 0xbeaaaaab
        v_dual_fmaak_f32 v130, v130, v114, 0xbeaaaaab :: v_dual_fmaak_f32 v131, v131, v115, 0xbeaaaaab
        v_dual_fmaak_f32 v132, v132, v116, 0xbeaaaaab :: v_dual_fmaak_f32 v133, v133, v117, 0xbeaaaaab
        v_dual_fmaak_f32 v134, v134, v118, 0xbeaaaaab :: v_dual_fmaak_f32 v135, v135, v119, 0xbeaaaaab
        v_dual_fmaak_f32 v136, v136, v120, 0xbeaaaaab :: v_dual_fmaak_f32 v137, v137, v121, 0xbeaaaaab
        v_dual_fmaak_f32 v138, v138, v122, 0xbeaaaaab :: v_dual_fmaak_f32 v139, v139, v123, 0xbeaaaaab
        v_dual_fmaak_f32 v140, v140, v124, 0xbeaaaaab :: v_dual_fmaak_f32 v141, v141, v125, 0xbeaaaaab
        v_dual_fmaak_f32 v142, v142, v126, 0xbeaaaaab :: v_dual_fmaak_f32 v143, v143, v127, 0xbeaaaaab
        v_fma_f32 v128, v128, v112, 1.0
        v_fma_f32 v129, v129, v113, 1.0
        v_fma_f32 v130, v130, v114, 1.0
        v_fma_f32 v131, v131, v115, 1.0
        v_fma_f32 v132, v132, v116, 1.0
        v_fma_f32 v133, v133, v117, 1.0
        v_fma_f32 v134, v134, v118, 1.0
        v_fma_f32 v135, v135, v119, 1.0
        v_fma_f32 v136, v136, v120, 1.0
        v_fma_f32 v137, v137, v121, 1.0
        v_fma_f32 v138, v138, v122, 1.0
        v_fma_f32 v139, v139, v123, 1.0
        v_fma_f32 v140, v140, v124, 1.0
        v_fma_f32 v141, v141, v125, 1.0
        v_fma_f32 v142, v142, v126, 1.0
        v_fma_f32 v143, v143, v127, 1.0
        v_dual_mul_f32 v128, v128, v24 :: v_dual_mul_f32 v129, v129, v25
        v_dual_mul_f32 v130, v130, v26 :: v_dual_mul_f32 v131, v131, v27
        v_dual_mul_f32 v132, v132, v28 :: v_dual_mul_f32 v133, v133, v29
        v_dual_mul_f32 v134, v134, v30 :: v_dual_mul_f32 v135, v135, v31
        v_dual_mul_f32 v136, v136, v56 :: v_dual_mul_f32 v137, v137, v57
        v_dual_mul_f32 v138, v138, v58 :: v_dual_mul_f32 v139, v139, v59
        v_dual_mul_f32 v140, v140, v60 :: v_dual_mul_f32 v141, v141, v61
        v_dual_mul_f32 v142, v142, v62 :: v_dual_mul_f32 v143, v143, v63
        v_dual_mul_f32 v144, v144, v160 :: v_dual_mul_f32 v145, v145, v161
        v_dual_mul_f32 v146, v146, v162 :: v_dual_mul_f32 v147, v147, v163
        v_dual_mul_f32 v148, v148, v164 :: v_dual_mul_f32 v149, v149, v165
        v_dual_mul_f32 v150, v150, v166 :: v_dual_mul_f32 v151, v151, v167
        v_dual_mul_f32 v152, v152, v168 :: v_dual_mul_f32 v153, v153, v169
        v_dual_mul_f32 v154, v154, v170 :: v_dual_mul_f32 v155, v155, v171
        v_dual_mul_f32 v156, v156, v172 :: v_dual_mul_f32 v157, v157, v173
        v_dual_mul_f32 v158, v158, v174 :: v_dual_mul_f32 v159, v159, v175
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v24
        s_wait_alu 0xfffd
        v_cndmask_b32 v24, v144, v128, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v25
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, v145, v129, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v26
        s_wait_alu 0xfffd
        v_cndmask_b32 v26, v146, v130, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v27, v147, v131, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v28, v148, v132, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v29
        s_wait_alu 0xfffd
        v_cndmask_b32 v29, v149, v133, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v30
        s_wait_alu 0xfffd
        v_cndmask_b32 v30, v150, v134, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v31
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v151, v135, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v56
        s_wait_alu 0xfffd
        v_cndmask_b32 v56, v152, v136, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v57
        s_wait_alu 0xfffd
        v_cndmask_b32 v57, v153, v137, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v58
        s_wait_alu 0xfffd
        v_cndmask_b32 v58, v154, v138, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v59
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, v155, v139, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v60
        s_wait_alu 0xfffd
        v_cndmask_b32 v60, v156, v140, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v61
        s_wait_alu 0xfffd
        v_cndmask_b32 v61, v157, v141, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v62
        s_wait_alu 0xfffd
        v_cndmask_b32 v62, v158, v142, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v63, v159, v143, vcc_lo
        v_dual_mul_f32 v24, 0x41800000, v24 :: v_dual_mul_f32 v25, 0x41800000, v25
        v_dual_mul_f32 v26, 0x41800000, v26 :: v_dual_mul_f32 v27, 0x41800000, v27
        v_dual_mul_f32 v28, 0x41800000, v28 :: v_dual_mul_f32 v29, 0x41800000, v29
        v_dual_mul_f32 v30, 0x41800000, v30 :: v_dual_mul_f32 v31, 0x41800000, v31
        v_dual_mul_f32 v56, 0x41800000, v56 :: v_dual_mul_f32 v57, 0x41800000, v57
        v_dual_mul_f32 v58, 0x41800000, v58 :: v_dual_mul_f32 v59, 0x41800000, v59
        v_dual_mul_f32 v60, 0x41800000, v60 :: v_dual_mul_f32 v61, 0x41800000, v61
        v_dual_mul_f32 v62, 0x41800000, v62 :: v_dual_mul_f32 v63, 0x41800000, v63
        v_dual_mul_f32 v24, v24, v24 :: v_dual_mul_f32 v25, v25, v25
        v_dual_mul_f32 v26, v26, v26 :: v_dual_mul_f32 v27, v27, v27
        v_dual_mul_f32 v28, v28, v28 :: v_dual_mul_f32 v29, v29, v29
        v_dual_mul_f32 v30, v30, v30 :: v_dual_mul_f32 v31, v31, v31
        v_dual_mul_f32 v56, v56, v56 :: v_dual_mul_f32 v57, v57, v57
        v_dual_mul_f32 v58, v58, v58 :: v_dual_mul_f32 v59, v59, v59
        v_dual_mul_f32 v60, v60, v60 :: v_dual_mul_f32 v61, v61, v61
        v_dual_mul_f32 v62, v62, v62 :: v_dual_mul_f32 v63, v63, v63
        // each token's largest value, over both row tiles and the sixteen lanes of its half
        v_maximum_f32 v96, v24, v56
        v_maximum_f32 v97, v25, v57
        v_maximum_f32 v98, v26, v58
        v_maximum_f32 v99, v27, v59
        v_maximum_f32 v100, v28, v60
        v_maximum_f32 v101, v29, v61
        v_maximum_f32 v102, v30, v62
        v_maximum_f32 v103, v31, v63
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:1 row_mask:0xf bank_mask:0xf
        // lane 16 h + e of v88 takes token 8 h + e, and past the live tokens zero
        s_mov_b32 exec_lo, 0x1010101
        v_mov_b32 v88, v96
        s_mov_b32 exec_lo, 0x2020202
        v_mov_b32 v88, v97
        s_mov_b32 exec_lo, 0x4040404
        v_mov_b32 v88, v98
        s_mov_b32 exec_lo, 0x8080808
        v_mov_b32 v88, v99
        s_mov_b32 exec_lo, 0x10101010
        v_mov_b32 v88, v100
        s_mov_b32 exec_lo, 0x20202020
        v_mov_b32 v88, v101
        s_mov_b32 exec_lo, 0x40404040
        v_mov_b32 v88, v102
        s_mov_b32 exec_lo, 0x80808080
        v_mov_b32 v88, v103
        s_mov_b32 exec_lo, -1
        v_lshl_add_u32 v89, v10, 3, v9
        v_add_nc_u32 v89, 16, v89
        v_cmp_gt_u32 vcc_lo, s49, v89
        s_wait_alu 0xfffd
        v_cndmask_b32 v88, 0, v88, vcc_lo
        v_div_scale_f32 v104, null, v95, v95, v88
        v_rcp_f32 v105, v104
        v_xor_b32 v104, 0x80000000, v104
        v_fma_f32 v106, v104, v105, 1.0
        v_fmac_f32 v105, v106, v105
        v_div_scale_f32 v106, vcc_lo, v88, v95, v88
        v_mul_f32 v107, v106, v105
        v_fma_f32 v108, v104, v107, v106
        v_fmac_f32 v107, v108, v105
        v_fmac_f32 v106, v104, v107
        s_wait_alu 0xfffd
        v_div_fmas_f32 v104, v106, v105, v107
        v_div_fixup_f32 v90, v104, v95, v88
        v_div_scale_f32 v104, null, v88, v88, v95
        v_rcp_f32 v105, v104
        v_xor_b32 v104, 0x80000000, v104
        v_fma_f32 v106, v104, v105, 1.0
        v_fmac_f32 v105, v106, v105
        v_div_scale_f32 v106, vcc_lo, v95, v88, v95
        v_mul_f32 v107, v106, v105
        v_fma_f32 v108, v104, v107, v106
        v_fmac_f32 v107, v108, v105
        v_fmac_f32 v106, v104, v107
        s_wait_alu 0xfffd
        v_div_fmas_f32 v104, v106, v105, v107
        v_div_fixup_f32 v91, v104, v88, v95
        v_cmp_class_f32 s21, v88, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v88
        s_or_b32 vcc_lo, s21, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v90, v90, 0, s22
        v_cndmask_b32_e64 v90, v90, 0x7fc00000, s21
        s_wait_alu 0xfffe
        v_cndmask_b32 v91, v91, v94, vcc_lo
        s_cmp_gt_u32 s14, 20
        s_cselect_b32 s40, 0xff, 15
        s_cmp_gt_u32 s14, 24
        s_wait_alu 0xfffe
        s_cselect_b32 s40, 0xf00ff, s40
        s_cmp_gt_u32 s14, 28
        s_wait_alu 0xfffe
        s_cselect_b32 exec_lo, 0x00ff00ff, s40
        global_store_dword v6, v90, s[8:9]
        s_mov_b32 exec_lo, -1
        s_or_b32 s42, s42, s21
        v_mul_dx9_zero_f32_dpp v24, v91, v24 dpp8:[0,0,0,0,0,0,0,0]
        v_mul_dx9_zero_f32_dpp v56, v91, v56 dpp8:[0,0,0,0,0,0,0,0]
        v_add_f32 v24, s59, v24
        v_xor_b32 v24, 0x80, v24
        v_or_b32 v11, v11, v24
        v_add_f32 v56, s59, v56
        v_xor_b32 v56, 0x80, v56
        v_or_b32 v12, v12, v56
        v_mul_dx9_zero_f32_dpp v25, v91, v25 dpp8:[1,1,1,1,1,1,1,1]
        v_mul_dx9_zero_f32_dpp v57, v91, v57 dpp8:[1,1,1,1,1,1,1,1]
        v_add_f32 v25, s59, v25
        v_xor_b32 v25, 0x80, v25
        v_or_b32 v11, v11, v25
        v_add_f32 v57, s59, v57
        v_xor_b32 v57, 0x80, v57
        v_or_b32 v12, v12, v57
        v_mul_dx9_zero_f32_dpp v26, v91, v26 dpp8:[2,2,2,2,2,2,2,2]
        v_mul_dx9_zero_f32_dpp v58, v91, v58 dpp8:[2,2,2,2,2,2,2,2]
        v_add_f32 v26, s59, v26
        v_xor_b32 v26, 0x80, v26
        v_or_b32 v11, v11, v26
        v_add_f32 v58, s59, v58
        v_xor_b32 v58, 0x80, v58
        v_or_b32 v12, v12, v58
        v_mul_dx9_zero_f32_dpp v27, v91, v27 dpp8:[3,3,3,3,3,3,3,3]
        v_mul_dx9_zero_f32_dpp v59, v91, v59 dpp8:[3,3,3,3,3,3,3,3]
        v_add_f32 v27, s59, v27
        v_xor_b32 v27, 0x80, v27
        v_or_b32 v11, v11, v27
        v_add_f32 v59, s59, v59
        v_xor_b32 v59, 0x80, v59
        v_or_b32 v12, v12, v59
        v_mul_dx9_zero_f32_dpp v28, v91, v28 dpp8:[4,4,4,4,4,4,4,4]
        v_mul_dx9_zero_f32_dpp v60, v91, v60 dpp8:[4,4,4,4,4,4,4,4]
        v_add_f32 v28, s59, v28
        v_xor_b32 v28, 0x80, v28
        v_or_b32 v11, v11, v28
        v_add_f32 v60, s59, v60
        v_xor_b32 v60, 0x80, v60
        v_or_b32 v12, v12, v60
        v_mul_dx9_zero_f32_dpp v29, v91, v29 dpp8:[5,5,5,5,5,5,5,5]
        v_mul_dx9_zero_f32_dpp v61, v91, v61 dpp8:[5,5,5,5,5,5,5,5]
        v_add_f32 v29, s59, v29
        v_xor_b32 v29, 0x80, v29
        v_or_b32 v11, v11, v29
        v_add_f32 v61, s59, v61
        v_xor_b32 v61, 0x80, v61
        v_or_b32 v12, v12, v61
        v_mul_dx9_zero_f32_dpp v30, v91, v30 dpp8:[6,6,6,6,6,6,6,6]
        v_mul_dx9_zero_f32_dpp v62, v91, v62 dpp8:[6,6,6,6,6,6,6,6]
        v_add_f32 v30, s59, v30
        v_xor_b32 v30, 0x80, v30
        v_or_b32 v11, v11, v30
        v_add_f32 v62, s59, v62
        v_xor_b32 v62, 0x80, v62
        v_or_b32 v12, v12, v62
        v_mul_dx9_zero_f32_dpp v31, v91, v31 dpp8:[7,7,7,7,7,7,7,7]
        v_mul_dx9_zero_f32_dpp v63, v91, v63 dpp8:[7,7,7,7,7,7,7,7]
        v_add_f32 v31, s59, v31
        v_xor_b32 v31, 0x80, v31
        v_or_b32 v11, v11, v31
        v_add_f32 v63, s59, v63
        v_xor_b32 v63, 0x80, v63
        v_or_b32 v12, v12, v63
.Lcoded:
        v_and_b32 v11, 0xffff, v11
        v_and_b32 v12, 0xffff, v12
        v_cmp_ne_u32 s36, 0, v11
        v_cmp_ne_u32 s37, 0, v12
        s_lshr_b32 s38, s36, 16
        s_wait_alu 0xfffe
        s_or_b32 s36, s36, s38
        s_lshr_b32 s38, s37, 16
        s_wait_alu 0xfffe
        s_or_b32 s37, s37, s38
        s_wait_alu 0xfffe
        s_pack_ll_b32_b16 s38, s36, s37
        s_cmp_eq_u64 s[18:19], 0
        s_wait_alu 0xfffe
        s_cselect_b32 s38, -1, s38
        s_cselect_b32 s41, 0, -1
        s_wait_alu 0xfffe
        s_pack_ll_b32_b16 s36, s38, s38
        s_pack_hh_b32_b16 s37, s38, s38
        s_bcnt1_i32_b32 s39, s38
        s_ctz_i32_b32 s40, s38
        s_wait_alu 0xfffe
        s_max_i32 s40, s40, 0
        s_wait_alu 0xfffe
        s_lshl_b32 s40, s40, 3
        s_mul_i32 s28, s48, 4224
        s_wait_alu 0xfffe
        s_add_u32 s34, s18, s28
        s_addc_u32 s35, s19, 0
        s_lshl_b32 s28, s27, 3
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s28
        s_addc_u32 s35, s35, 0
        // v15 the neuron's place, v14 what the list says of it
        v_add_nc_u32 v14, 0, v7
        v_bfm_b32 v15, v14, 0
        v_and_b32 v15, s38, v15
        v_bcnt_u32_b32 v15, v15, 0
        v_sub_nc_u32 v8, v14, v15
        v_add_nc_u32 v8, s39, v8
        v_cndmask_b32_e64 v15, v8, v15, s36
        v_lshlrev_b32 v14, 3, v14
        v_cndmask_b32_e64 v14, s40, v14, s36
        v_lshrrev_b32 v8, 3, v15
        v_and_b32 v9, 7, v15
        v_lshl_add_u32 v8, v8, 10, v9
        s_and_b32 exec_lo, s41, 0xffff
        global_store_byte v8, v14, s[34:35]
        s_mov_b32 exec_lo, -1
        v_bfe_u32 v8, v15, 3, 1
        v_lshl_add_u32 v9, v8, 8, v9
        v_lshrrev_b32 v8, 4, v15
        v_lshl_add_u32 v9, v8, 3, v9
        v_lshl_add_u32 v5, v10, 7, v9
        // v15 the neuron's place, v14 what the list says of it
        v_add_nc_u32 v14, 16, v7
        v_bfm_b32 v15, v14, 0
        v_and_b32 v15, s38, v15
        v_bcnt_u32_b32 v15, v15, 0
        v_sub_nc_u32 v8, v14, v15
        v_add_nc_u32 v8, s39, v8
        v_cndmask_b32_e64 v15, v8, v15, s37
        v_lshlrev_b32 v14, 3, v14
        v_cndmask_b32_e64 v14, s40, v14, s37
        v_lshrrev_b32 v8, 3, v15
        v_and_b32 v9, 7, v15
        v_lshl_add_u32 v8, v8, 10, v9
        s_and_b32 exec_lo, s41, 0xffff
        global_store_byte v8, v14, s[34:35]
        s_mov_b32 exec_lo, -1
        v_bfe_u32 v8, v15, 3, 1
        v_lshl_add_u32 v9, v8, 8, v9
        v_lshrrev_b32 v8, 4, v15
        v_lshl_add_u32 v9, v8, 3, v9
        v_lshl_add_u32 v13, v10, 7, v9
        // the eights of places the block has
        s_add_u32 s39, s39, 7
        s_wait_alu 0xfffe
        s_lshr_b32 s39, s39, 3
        s_cmp_lg_u32 s42, 0
        s_cselect_b32 s28, 1, 0
        s_wait_alu 0xfffe
        s_max_u32 s39, s39, s28
        s_mul_i32 s28, s27, 7
        s_wait_alu 0xfffe
        s_sub_u32 s28, 4096, s28
        s_wait_alu 0xfffe
        v_mov_b32 v8, s28
        s_wait_alu 0xfffe
        v_mov_b32 v9, s39
        s_and_b32 exec_lo, s41, 1
        global_store_byte v8, v9, s[34:35]
        s_mov_b32 exec_lo, -1
        s_cmp_gt_u32 s14, 8
        s_cselect_b32 s46, -1, 0xffff
        s_mov_b32 exec_lo, s46
        v_lshrrev_b32 v92, 8, v16
        global_store_byte v5, v92, s[32:33] offset:64
        global_store_byte v5, v16, s[32:33] offset:576
        v_lshrrev_b32 v92, 8, v17
        global_store_byte v5, v92, s[32:33] offset:80
        global_store_byte v5, v17, s[32:33] offset:592
        v_lshrrev_b32 v92, 8, v18
        global_store_byte v5, v92, s[32:33] offset:96
        global_store_byte v5, v18, s[32:33] offset:608
        v_lshrrev_b32 v92, 8, v19
        global_store_byte v5, v92, s[32:33] offset:112
        global_store_byte v5, v19, s[32:33] offset:624
        v_lshrrev_b32 v92, 8, v48
        global_store_byte v13, v92, s[32:33] offset:64
        global_store_byte v13, v48, s[32:33] offset:576
        v_lshrrev_b32 v92, 8, v49
        global_store_byte v13, v92, s[32:33] offset:80
        global_store_byte v13, v49, s[32:33] offset:592
        v_lshrrev_b32 v92, 8, v50
        global_store_byte v13, v92, s[32:33] offset:96
        global_store_byte v13, v50, s[32:33] offset:608
        v_lshrrev_b32 v92, 8, v51
        global_store_byte v13, v92, s[32:33] offset:112
        global_store_byte v13, v51, s[32:33] offset:624
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s14, 4
        s_cbranch_scc1 .Lshort0
        s_cmp_gt_u32 s14, 12
        s_cselect_b32 s46, -1, 0xffff
        s_mov_b32 exec_lo, s46
        v_lshrrev_b32 v92, 8, v20
        global_store_byte v5, v92, s[32:33] offset:128
        global_store_byte v5, v20, s[32:33] offset:640
        v_lshrrev_b32 v92, 8, v21
        global_store_byte v5, v92, s[32:33] offset:144
        global_store_byte v5, v21, s[32:33] offset:656
        v_lshrrev_b32 v92, 8, v22
        global_store_byte v5, v92, s[32:33] offset:160
        global_store_byte v5, v22, s[32:33] offset:672
        v_lshrrev_b32 v92, 8, v23
        global_store_byte v5, v92, s[32:33] offset:176
        global_store_byte v5, v23, s[32:33] offset:688
        v_lshrrev_b32 v92, 8, v52
        global_store_byte v13, v92, s[32:33] offset:128
        global_store_byte v13, v52, s[32:33] offset:640
        v_lshrrev_b32 v92, 8, v53
        global_store_byte v13, v92, s[32:33] offset:144
        global_store_byte v13, v53, s[32:33] offset:656
        v_lshrrev_b32 v92, 8, v54
        global_store_byte v13, v92, s[32:33] offset:160
        global_store_byte v13, v54, s[32:33] offset:672
        v_lshrrev_b32 v92, 8, v55
        global_store_byte v13, v92, s[32:33] offset:176
        global_store_byte v13, v55, s[32:33] offset:688
        s_mov_b32 exec_lo, -1
.Lshort0:
        s_cmp_le_u32 s49, 16
        s_cbranch_scc1 .Lnext
        s_add_u32 s32, s32, s17
        s_addc_u32 s33, s33, 0
        s_cmp_gt_u32 s14, 24
        s_cselect_b32 s46, -1, 0xffff
        s_mov_b32 exec_lo, s46
        v_lshrrev_b32 v92, 8, v24
        global_store_byte v5, v92, s[32:33] offset:64
        global_store_byte v5, v24, s[32:33] offset:576
        v_lshrrev_b32 v92, 8, v25
        global_store_byte v5, v92, s[32:33] offset:80
        global_store_byte v5, v25, s[32:33] offset:592
        v_lshrrev_b32 v92, 8, v26
        global_store_byte v5, v92, s[32:33] offset:96
        global_store_byte v5, v26, s[32:33] offset:608
        v_lshrrev_b32 v92, 8, v27
        global_store_byte v5, v92, s[32:33] offset:112
        global_store_byte v5, v27, s[32:33] offset:624
        v_lshrrev_b32 v92, 8, v56
        global_store_byte v13, v92, s[32:33] offset:64
        global_store_byte v13, v56, s[32:33] offset:576
        v_lshrrev_b32 v92, 8, v57
        global_store_byte v13, v92, s[32:33] offset:80
        global_store_byte v13, v57, s[32:33] offset:592
        v_lshrrev_b32 v92, 8, v58
        global_store_byte v13, v92, s[32:33] offset:96
        global_store_byte v13, v58, s[32:33] offset:608
        v_lshrrev_b32 v92, 8, v59
        global_store_byte v13, v92, s[32:33] offset:112
        global_store_byte v13, v59, s[32:33] offset:624
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s14, 20
        s_cbranch_scc1 .Lshort1
        s_cmp_gt_u32 s14, 28
        s_cselect_b32 s46, -1, 0xffff
        s_mov_b32 exec_lo, s46
        v_lshrrev_b32 v92, 8, v28
        global_store_byte v5, v92, s[32:33] offset:128
        global_store_byte v5, v28, s[32:33] offset:640
        v_lshrrev_b32 v92, 8, v29
        global_store_byte v5, v92, s[32:33] offset:144
        global_store_byte v5, v29, s[32:33] offset:656
        v_lshrrev_b32 v92, 8, v30
        global_store_byte v5, v92, s[32:33] offset:160
        global_store_byte v5, v30, s[32:33] offset:672
        v_lshrrev_b32 v92, 8, v31
        global_store_byte v5, v92, s[32:33] offset:176
        global_store_byte v5, v31, s[32:33] offset:688
        v_lshrrev_b32 v92, 8, v60
        global_store_byte v13, v92, s[32:33] offset:128
        global_store_byte v13, v60, s[32:33] offset:640
        v_lshrrev_b32 v92, 8, v61
        global_store_byte v13, v92, s[32:33] offset:144
        global_store_byte v13, v61, s[32:33] offset:656
        v_lshrrev_b32 v92, 8, v62
        global_store_byte v13, v92, s[32:33] offset:160
        global_store_byte v13, v62, s[32:33] offset:672
        v_lshrrev_b32 v92, 8, v63
        global_store_byte v13, v92, s[32:33] offset:176
        global_store_byte v13, v63, s[32:33] offset:688
        s_mov_b32 exec_lo, -1
.Lshort1:
.Lnext:
        s_add_u32 s26, s26, s12
        s_cmp_lt_u32 s26, s13
        s_cbranch_scc1 .Lmore
.Ldone:
        s_endpgm
