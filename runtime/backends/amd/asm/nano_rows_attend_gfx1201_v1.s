// =============================================================================
// File: nano_rows_attend_gfx1201_v1.s
// Description: One head of a Nano attention row over a card's E4M3 positions, folded over its tiles.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_rows_attend_gfx1201_v1.s
// =============================================================================

        .text
        s_denorm_mode 0xc
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx2 s[68:69], s[0:1], 0x30
        v_and_b32 v0, 31, v0
        s_lshr_b32 s16, ttmp9, 4
        s_lshl_b32 s17, s16, 2
        s_lshl_b32 s18, ttmp9, 10
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
        s_wait_kmcnt 0x0
        s_load_dword s19, s[10:11], s17
        v_lshlrev_b32 v1, 5, v0
        v_add_nc_u32 v1, s18, v1
        v_lshlrev_b32 v3, 3, v0
        global_load_dwordx4 v[4:7], v1, s[4:5]
        global_load_dwordx4 v[8:11], v1, s[4:5] offset:16
        v_mov_b32 v13, 0
        v_mov_b32 v17, 0
        v_mov_b32 v20, 0xff800000
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        s_mov_b32 s60, 0x0
        s_mov_b32 s61, 0x42e80000
        s_mov_b32 s62, 0x4b912394
        s_mov_b32 s63, 0x3fac6af8
        s_mov_b32 s64, 0x50fac4f3
        s_mov_b32 s65, 0x3fcebfce
        s_mov_b32 s66, 0xff0c52d6
        s_mov_b32 s67, 0x3fe62e42
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s19, 0
        s_cbranch_scc1 .Lstore
        s_add_u32 s20, s19, 31
        s_lshr_b32 s20, s20, 5
        s_mov_b32 s21, 0
        s_mov_b32 s22, s19
        global_load_dwordx2 v[64:65], v3, s[6:7] offset:0
        global_load_dwordx2 v[66:67], v3, s[6:7] offset:256
        global_load_dwordx2 v[68:69], v3, s[6:7] offset:512
        global_load_dwordx2 v[70:71], v3, s[6:7] offset:768
        global_load_dwordx2 v[72:73], v3, s[6:7] offset:1024
        global_load_dwordx2 v[74:75], v3, s[6:7] offset:1280
        global_load_dwordx2 v[76:77], v3, s[6:7] offset:1536
        global_load_dwordx2 v[78:79], v3, s[6:7] offset:1792
        global_load_dwordx2 v[80:81], v3, s[6:7] offset:2048
        global_load_dwordx2 v[82:83], v3, s[6:7] offset:2304
        global_load_dwordx2 v[84:85], v3, s[6:7] offset:2560
        global_load_dwordx2 v[86:87], v3, s[6:7] offset:2816
        global_load_dwordx2 v[88:89], v3, s[6:7] offset:3072
        global_load_dwordx2 v[90:91], v3, s[6:7] offset:3328
        global_load_dwordx2 v[92:93], v3, s[6:7] offset:3584
        global_load_dwordx2 v[94:95], v3, s[6:7] offset:3840
        s_cmp_le_u32 s22, 16
        s_cbranch_scc1 .Lkeys_issued
        global_load_dwordx2 v[96:97], v3, s[6:7] offset:4096
        global_load_dwordx2 v[98:99], v3, s[6:7] offset:4352
        global_load_dwordx2 v[100:101], v3, s[6:7] offset:4608
        global_load_dwordx2 v[102:103], v3, s[6:7] offset:4864
        global_load_dwordx2 v[104:105], v3, s[6:7] offset:5120
        global_load_dwordx2 v[106:107], v3, s[6:7] offset:5376
        global_load_dwordx2 v[108:109], v3, s[6:7] offset:5632
        global_load_dwordx2 v[110:111], v3, s[6:7] offset:5888
        global_load_dwordx2 v[112:113], v3, s[6:7] offset:6144
        global_load_dwordx2 v[114:115], v3, s[6:7] offset:6400
        global_load_dwordx2 v[116:117], v3, s[6:7] offset:6656
        global_load_dwordx2 v[118:119], v3, s[6:7] offset:6912
        global_load_dwordx2 v[120:121], v3, s[6:7] offset:7168
        global_load_dwordx2 v[122:123], v3, s[6:7] offset:7424
        global_load_dwordx2 v[124:125], v3, s[6:7] offset:7680
        global_load_dwordx2 v[126:127], v3, s[6:7] offset:7936
.Lkeys_issued:
.Lkeys:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_le_u32 s22, 32
        s_cbranch_scc1 .Lkeys_alone0
        global_load_dwordx2 v[128:129], v3, s[6:7] offset:8192
        global_load_dwordx2 v[130:131], v3, s[6:7] offset:8448
        global_load_dwordx2 v[132:133], v3, s[6:7] offset:8704
        global_load_dwordx2 v[134:135], v3, s[6:7] offset:8960
        global_load_dwordx2 v[136:137], v3, s[6:7] offset:9216
        global_load_dwordx2 v[138:139], v3, s[6:7] offset:9472
        global_load_dwordx2 v[140:141], v3, s[6:7] offset:9728
        global_load_dwordx2 v[142:143], v3, s[6:7] offset:9984
        global_load_dwordx2 v[144:145], v3, s[6:7] offset:10240
        global_load_dwordx2 v[146:147], v3, s[6:7] offset:10496
        global_load_dwordx2 v[148:149], v3, s[6:7] offset:10752
        global_load_dwordx2 v[150:151], v3, s[6:7] offset:11008
        global_load_dwordx2 v[152:153], v3, s[6:7] offset:11264
        global_load_dwordx2 v[154:155], v3, s[6:7] offset:11520
        global_load_dwordx2 v[156:157], v3, s[6:7] offset:11776
        global_load_dwordx2 v[158:159], v3, s[6:7] offset:12032
        s_cmp_le_u32 s22, 48
        s_cbranch_scc1 .Lkeys0_issued
        global_load_dwordx2 v[160:161], v3, s[6:7] offset:12288
        global_load_dwordx2 v[162:163], v3, s[6:7] offset:12544
        global_load_dwordx2 v[164:165], v3, s[6:7] offset:12800
        global_load_dwordx2 v[166:167], v3, s[6:7] offset:13056
        global_load_dwordx2 v[168:169], v3, s[6:7] offset:13312
        global_load_dwordx2 v[170:171], v3, s[6:7] offset:13568
        global_load_dwordx2 v[172:173], v3, s[6:7] offset:13824
        global_load_dwordx2 v[174:175], v3, s[6:7] offset:14080
        global_load_dwordx2 v[176:177], v3, s[6:7] offset:14336
        global_load_dwordx2 v[178:179], v3, s[6:7] offset:14592
        global_load_dwordx2 v[180:181], v3, s[6:7] offset:14848
        global_load_dwordx2 v[182:183], v3, s[6:7] offset:15104
        global_load_dwordx2 v[184:185], v3, s[6:7] offset:15360
        global_load_dwordx2 v[186:187], v3, s[6:7] offset:15616
        global_load_dwordx2 v[188:189], v3, s[6:7] offset:15872
        global_load_dwordx2 v[190:191], v3, s[6:7] offset:16128
.Lkeys0_issued:
.Lkeys_alone0:
        v_mov_b32 v12, 0
        v_cvt_pk_f32_fp8 v[24:25], v64 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v64 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v65 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v65 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x1
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 1
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v66 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v66 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v67 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v67 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x2
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 2
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v68 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v68 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v69 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v69 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x4
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 3
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v70 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v70 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v71 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v71 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x8
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 4
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v72 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v72 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v73 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v73 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x10
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 5
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v74 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v74 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v75 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v75 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x20
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 6
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v76 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v76 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v77 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v77 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x40
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 7
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v78 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v78 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v79 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v79 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x80
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 8
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v80 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v80 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v81 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v81 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x100
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 9
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v82 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v82 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v83 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v83 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x200
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 10
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v84 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v84 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v85 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v85 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x400
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 11
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v86 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v86 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v87 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v87 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x800
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 12
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v88 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v88 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v89 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v89 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x1000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 13
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v90 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v90 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v91 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v91 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x2000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 14
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v92 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v92 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v93 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v93 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x4000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 15
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v94 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v94 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v95 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v95 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x8000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 16
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v96 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v96 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v97 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v97 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x10000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 17
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v98 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v98 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v99 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v99 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x20000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 18
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v100 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v100 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v101 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v101 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x40000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 19
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v102 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v102 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v103 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v103 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x80000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 20
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v104 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v104 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v105 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v105 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x100000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 21
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v106 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v106 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v107 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v107 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x200000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 22
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v108 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v108 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v109 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v109 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x400000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 23
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v110 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v110 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v111 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v111 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x800000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 24
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v112 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v112 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v113 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v113 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x1000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 25
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v114 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v114 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v115 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v115 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x2000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 26
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v116 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v116 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v117 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v117 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x4000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 27
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v118 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v118 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v119 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v119 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x8000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 28
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v120 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v120 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v121 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v121 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x10000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 29
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v122 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v122 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v123 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v123 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x20000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 30
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v124 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v124 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v125 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v125 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x40000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 31
        s_cbranch_scc1 .Lkeys0_scored
        v_cvt_pk_f32_fp8 v[24:25], v126 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v126 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v127 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v127 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x80000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
.Lkeys0_scored:
        s_mov_b32 m0, s21
        // m0 reaches v[208:239]
        v_movreld_b32 v208, v12
        s_add_u32 s6, s6, 8192
        s_addc_u32 s7, s7, 0
        s_add_u32 s21, s21, 1
        s_cmp_le_u32 s22, 32
        s_cbranch_scc1 .Lkeys_done
        s_sub_u32 s22, s22, 32
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_le_u32 s22, 32
        s_cbranch_scc1 .Lkeys_alone1
        global_load_dwordx2 v[64:65], v3, s[6:7] offset:8192
        global_load_dwordx2 v[66:67], v3, s[6:7] offset:8448
        global_load_dwordx2 v[68:69], v3, s[6:7] offset:8704
        global_load_dwordx2 v[70:71], v3, s[6:7] offset:8960
        global_load_dwordx2 v[72:73], v3, s[6:7] offset:9216
        global_load_dwordx2 v[74:75], v3, s[6:7] offset:9472
        global_load_dwordx2 v[76:77], v3, s[6:7] offset:9728
        global_load_dwordx2 v[78:79], v3, s[6:7] offset:9984
        global_load_dwordx2 v[80:81], v3, s[6:7] offset:10240
        global_load_dwordx2 v[82:83], v3, s[6:7] offset:10496
        global_load_dwordx2 v[84:85], v3, s[6:7] offset:10752
        global_load_dwordx2 v[86:87], v3, s[6:7] offset:11008
        global_load_dwordx2 v[88:89], v3, s[6:7] offset:11264
        global_load_dwordx2 v[90:91], v3, s[6:7] offset:11520
        global_load_dwordx2 v[92:93], v3, s[6:7] offset:11776
        global_load_dwordx2 v[94:95], v3, s[6:7] offset:12032
        s_cmp_le_u32 s22, 48
        s_cbranch_scc1 .Lkeys1_issued
        global_load_dwordx2 v[96:97], v3, s[6:7] offset:12288
        global_load_dwordx2 v[98:99], v3, s[6:7] offset:12544
        global_load_dwordx2 v[100:101], v3, s[6:7] offset:12800
        global_load_dwordx2 v[102:103], v3, s[6:7] offset:13056
        global_load_dwordx2 v[104:105], v3, s[6:7] offset:13312
        global_load_dwordx2 v[106:107], v3, s[6:7] offset:13568
        global_load_dwordx2 v[108:109], v3, s[6:7] offset:13824
        global_load_dwordx2 v[110:111], v3, s[6:7] offset:14080
        global_load_dwordx2 v[112:113], v3, s[6:7] offset:14336
        global_load_dwordx2 v[114:115], v3, s[6:7] offset:14592
        global_load_dwordx2 v[116:117], v3, s[6:7] offset:14848
        global_load_dwordx2 v[118:119], v3, s[6:7] offset:15104
        global_load_dwordx2 v[120:121], v3, s[6:7] offset:15360
        global_load_dwordx2 v[122:123], v3, s[6:7] offset:15616
        global_load_dwordx2 v[124:125], v3, s[6:7] offset:15872
        global_load_dwordx2 v[126:127], v3, s[6:7] offset:16128
.Lkeys1_issued:
.Lkeys_alone1:
        v_mov_b32 v12, 0
        v_cvt_pk_f32_fp8 v[24:25], v128 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v128 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v129 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v129 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x1
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 1
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v130 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v130 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v131 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v131 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x2
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 2
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v132 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v132 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v133 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v133 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x4
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 3
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v134 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v134 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v135 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v135 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x8
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 4
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v136 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v136 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v137 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v137 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x10
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 5
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v138 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v138 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v139 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v139 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x20
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 6
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v140 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v140 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v141 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v141 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x40
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 7
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v142 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v142 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v143 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v143 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x80
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 8
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v144 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v144 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v145 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v145 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x100
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 9
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v146 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v146 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v147 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v147 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x200
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 10
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v148 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v148 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v149 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v149 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x400
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 11
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v150 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v150 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v151 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v151 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x800
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 12
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v152 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v152 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v153 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v153 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x1000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 13
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v154 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v154 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v155 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v155 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x2000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 14
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v156 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v156 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v157 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v157 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x4000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 15
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v158 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v158 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v159 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v159 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x8000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 16
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v160 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v160 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v161 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v161 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x10000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 17
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v162 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v162 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v163 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v163 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x20000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 18
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v164 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v164 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v165 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v165 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x40000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 19
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v166 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v166 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v167 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v167 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x80000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 20
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v168 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v168 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v169 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v169 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x100000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 21
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v170 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v170 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v171 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v171 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x200000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 22
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v172 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v172 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v173 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v173 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x400000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 23
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v174 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v174 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v175 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v175 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x800000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 24
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v176 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v176 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v177 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v177 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x1000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 25
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v178 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v178 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v179 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v179 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x2000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 26
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v180 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v180 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v181 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v181 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x4000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 27
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v182 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v182 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v183 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v183 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x8000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 28
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v184 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v184 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v185 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v185 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x10000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 29
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v186 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v186 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v187 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v187 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x20000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 30
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v188 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v188 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v189 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v189 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x40000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s22, 31
        s_cbranch_scc1 .Lkeys1_scored
        v_cvt_pk_f32_fp8 v[24:25], v190 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v190 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v191 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v191 op_sel:[1,0]
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_max_num_f32 v20, v20, v22
        v_fma_f32 v13, v22, 0, v13
        s_mov_b32 exec_lo, 0x80000000
        v_mov_b32 v12, v22
        s_mov_b32 exec_lo, -1
.Lkeys1_scored:
        s_mov_b32 m0, s21
        // m0 reaches v[208:239]
        v_movreld_b32 v208, v12
        s_add_u32 s6, s6, 8192
        s_addc_u32 s7, s7, 0
        s_add_u32 s21, s21, 1
        s_cmp_le_u32 s22, 32
        s_cbranch_scc1 .Lkeys_done
        s_sub_u32 s22, s22, 32
        s_branch .Lkeys
.Lkeys_done:
        s_mov_b32 s21, 0
        s_mov_b32 s22, s19
        global_load_dwordx2 v[64:65], v3, s[8:9] offset:0
        global_load_dwordx2 v[66:67], v3, s[8:9] offset:256
        global_load_dwordx2 v[68:69], v3, s[8:9] offset:512
        global_load_dwordx2 v[70:71], v3, s[8:9] offset:768
        global_load_dwordx2 v[72:73], v3, s[8:9] offset:1024
        global_load_dwordx2 v[74:75], v3, s[8:9] offset:1280
        global_load_dwordx2 v[76:77], v3, s[8:9] offset:1536
        global_load_dwordx2 v[78:79], v3, s[8:9] offset:1792
        global_load_dwordx2 v[80:81], v3, s[8:9] offset:2048
        global_load_dwordx2 v[82:83], v3, s[8:9] offset:2304
        global_load_dwordx2 v[84:85], v3, s[8:9] offset:2560
        global_load_dwordx2 v[86:87], v3, s[8:9] offset:2816
        global_load_dwordx2 v[88:89], v3, s[8:9] offset:3072
        global_load_dwordx2 v[90:91], v3, s[8:9] offset:3328
        global_load_dwordx2 v[92:93], v3, s[8:9] offset:3584
        global_load_dwordx2 v[94:95], v3, s[8:9] offset:3840
        s_cmp_le_u32 s22, 16
        s_cbranch_scc1 .Lvalues_issued
        global_load_dwordx2 v[96:97], v3, s[8:9] offset:4096
        global_load_dwordx2 v[98:99], v3, s[8:9] offset:4352
        global_load_dwordx2 v[100:101], v3, s[8:9] offset:4608
        global_load_dwordx2 v[102:103], v3, s[8:9] offset:4864
        global_load_dwordx2 v[104:105], v3, s[8:9] offset:5120
        global_load_dwordx2 v[106:107], v3, s[8:9] offset:5376
        global_load_dwordx2 v[108:109], v3, s[8:9] offset:5632
        global_load_dwordx2 v[110:111], v3, s[8:9] offset:5888
        global_load_dwordx2 v[112:113], v3, s[8:9] offset:6144
        global_load_dwordx2 v[114:115], v3, s[8:9] offset:6400
        global_load_dwordx2 v[116:117], v3, s[8:9] offset:6656
        global_load_dwordx2 v[118:119], v3, s[8:9] offset:6912
        global_load_dwordx2 v[120:121], v3, s[8:9] offset:7168
        global_load_dwordx2 v[122:123], v3, s[8:9] offset:7424
        global_load_dwordx2 v[124:125], v3, s[8:9] offset:7680
        global_load_dwordx2 v[126:127], v3, s[8:9] offset:7936
.Lvalues_issued:
.Lvalues:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_le_u32 s22, 32
        s_cbranch_scc1 .Lvalues_alone0
        global_load_dwordx2 v[128:129], v3, s[8:9] offset:8192
        global_load_dwordx2 v[130:131], v3, s[8:9] offset:8448
        global_load_dwordx2 v[132:133], v3, s[8:9] offset:8704
        global_load_dwordx2 v[134:135], v3, s[8:9] offset:8960
        global_load_dwordx2 v[136:137], v3, s[8:9] offset:9216
        global_load_dwordx2 v[138:139], v3, s[8:9] offset:9472
        global_load_dwordx2 v[140:141], v3, s[8:9] offset:9728
        global_load_dwordx2 v[142:143], v3, s[8:9] offset:9984
        global_load_dwordx2 v[144:145], v3, s[8:9] offset:10240
        global_load_dwordx2 v[146:147], v3, s[8:9] offset:10496
        global_load_dwordx2 v[148:149], v3, s[8:9] offset:10752
        global_load_dwordx2 v[150:151], v3, s[8:9] offset:11008
        global_load_dwordx2 v[152:153], v3, s[8:9] offset:11264
        global_load_dwordx2 v[154:155], v3, s[8:9] offset:11520
        global_load_dwordx2 v[156:157], v3, s[8:9] offset:11776
        global_load_dwordx2 v[158:159], v3, s[8:9] offset:12032
        s_cmp_le_u32 s22, 48
        s_cbranch_scc1 .Lvalues0_issued
        global_load_dwordx2 v[160:161], v3, s[8:9] offset:12288
        global_load_dwordx2 v[162:163], v3, s[8:9] offset:12544
        global_load_dwordx2 v[164:165], v3, s[8:9] offset:12800
        global_load_dwordx2 v[166:167], v3, s[8:9] offset:13056
        global_load_dwordx2 v[168:169], v3, s[8:9] offset:13312
        global_load_dwordx2 v[170:171], v3, s[8:9] offset:13568
        global_load_dwordx2 v[172:173], v3, s[8:9] offset:13824
        global_load_dwordx2 v[174:175], v3, s[8:9] offset:14080
        global_load_dwordx2 v[176:177], v3, s[8:9] offset:14336
        global_load_dwordx2 v[178:179], v3, s[8:9] offset:14592
        global_load_dwordx2 v[180:181], v3, s[8:9] offset:14848
        global_load_dwordx2 v[182:183], v3, s[8:9] offset:15104
        global_load_dwordx2 v[184:185], v3, s[8:9] offset:15360
        global_load_dwordx2 v[186:187], v3, s[8:9] offset:15616
        global_load_dwordx2 v[188:189], v3, s[8:9] offset:15872
        global_load_dwordx2 v[190:191], v3, s[8:9] offset:16128
.Lvalues0_issued:
.Lvalues_alone0:
        // v14 the scores of the tile's first sixteen positions in both halves, v15 of the others
        // m0 reaches v[208:239]
        s_mov_b32 m0, s21
        v_movrels_b32 v12, v208
        v_permlanex16_b32 v16, v12, s24, s25
        v_cmp_gt_u32 vcc_lo, 16, v0
        v_cndmask_b32 v14, v16, v12, vcc_lo
        v_cndmask_b32 v15, v12, v16, vcc_lo
        v_mov_b32 v21, 0xff7fffff
        v_mov_b32 v18, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        v_cvt_pk_f32_fp8 v[24:25], v64 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v64 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v65 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v65 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:0 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 1
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v66 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v66 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v67 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v67 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:1 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 2
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v68 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v68 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v69 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v69 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 3
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v70 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v70 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v71 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v71 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:3 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 4
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v72 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v72 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v73 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v73 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 5
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v74 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v74 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v75 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v75 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:5 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 6
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v76 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v76 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v77 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v77 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:6 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 7
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v78 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v78 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v79 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v79 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:7 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 8
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v80 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v80 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v81 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v81 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 9
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v82 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v82 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v83 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v83 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:9 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 10
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v84 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v84 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v85 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v85 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:10 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 11
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v86 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v86 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v87 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v87 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:11 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 12
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v88 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v88 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v89 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v89 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:12 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 13
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v90 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v90 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v91 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v91 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:13 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 14
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v92 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v92 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v93 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v93 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:14 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 15
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v94 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v94 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v95 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v95 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:15 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 16
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v96 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v96 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v97 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v97 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:0 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 17
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v98 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v98 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v99 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v99 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:1 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 18
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v100 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v100 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v101 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v101 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 19
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v102 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v102 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v103 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v103 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:3 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 20
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v104 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v104 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v105 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v105 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 21
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v106 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v106 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v107 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v107 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:5 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 22
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v108 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v108 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v109 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v109 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:6 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 23
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v110 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v110 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v111 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v111 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:7 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 24
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v112 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v112 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v113 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v113 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 25
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v114 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v114 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v115 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v115 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:9 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 26
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v116 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v116 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v117 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v117 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:10 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 27
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v118 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v118 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v119 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v119 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:11 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 28
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v120 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v120 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v121 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v121 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:12 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 29
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v122 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v122 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v123 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v123 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:13 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 30
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v124 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v124 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v125 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v125 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:14 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 31
        s_cbranch_scc1 .Lvalues0_summed
        v_cvt_pk_f32_fp8 v[24:25], v126 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v126 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v127 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v127 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:15 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
.Lvalues0_summed:
        s_denorm_mode 0xf
        v_sub_f32 v22, v21, v20
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_max_num_f32 v19, 0xc3200000, v22
        v_cvt_f64_f32 v[48:49], v19
        v_add_f64 v[50:51], v[48:49], s[60:61]
        v_and_b32 v58, 31, v50
        v_lshlrev_b32 v58, 3, v58
        global_load_dwordx2 v[58:59], v58, s[68:69]
        v_lshlrev_b32 v19, 15, v50
        v_add_f64 v[50:51], v[50:51], -s[60:61]
        v_add_f64 v[52:53], v[48:49], -v[50:51]
        v_fma_f64 v[56:57], v[52:53], s[62:63], s[64:65]
        v_mul_f64 v[54:55], v[52:53], v[52:53]
        v_fma_f64 v[48:49], v[52:53], s[66:67], 1.0
        v_fma_f64 v[48:49], v[56:57], v[54:55], v[48:49]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_nc_u32 v59, v59, v19
        v_mul_f64 v[48:49], v[48:49], v[58:59]
        v_cvt_f32_f64 v19, v[48:49]
        v_fma_f32 v17, v19, v18, v17
        v_fma_f32 v40, v19, v32, v40
        v_fma_f32 v41, v19, v33, v41
        v_fma_f32 v42, v19, v34, v42
        v_fma_f32 v43, v19, v35, v43
        v_fma_f32 v44, v19, v36, v44
        v_fma_f32 v45, v19, v37, v45
        v_fma_f32 v46, v19, v38, v46
        v_fma_f32 v47, v19, v39, v47
        s_denorm_mode 0xc
        s_add_u32 s8, s8, 8192
        s_addc_u32 s9, s9, 0
        s_add_u32 s21, s21, 1
        s_cmp_le_u32 s22, 32
        s_cbranch_scc1 .Lvalues_done
        s_sub_u32 s22, s22, 32
        s_wait_loadcnt 0x0
        s_cmp_le_u32 s22, 32
        s_cbranch_scc1 .Lvalues_alone1
        global_load_dwordx2 v[64:65], v3, s[8:9] offset:8192
        global_load_dwordx2 v[66:67], v3, s[8:9] offset:8448
        global_load_dwordx2 v[68:69], v3, s[8:9] offset:8704
        global_load_dwordx2 v[70:71], v3, s[8:9] offset:8960
        global_load_dwordx2 v[72:73], v3, s[8:9] offset:9216
        global_load_dwordx2 v[74:75], v3, s[8:9] offset:9472
        global_load_dwordx2 v[76:77], v3, s[8:9] offset:9728
        global_load_dwordx2 v[78:79], v3, s[8:9] offset:9984
        global_load_dwordx2 v[80:81], v3, s[8:9] offset:10240
        global_load_dwordx2 v[82:83], v3, s[8:9] offset:10496
        global_load_dwordx2 v[84:85], v3, s[8:9] offset:10752
        global_load_dwordx2 v[86:87], v3, s[8:9] offset:11008
        global_load_dwordx2 v[88:89], v3, s[8:9] offset:11264
        global_load_dwordx2 v[90:91], v3, s[8:9] offset:11520
        global_load_dwordx2 v[92:93], v3, s[8:9] offset:11776
        global_load_dwordx2 v[94:95], v3, s[8:9] offset:12032
        s_cmp_le_u32 s22, 48
        s_cbranch_scc1 .Lvalues1_issued
        global_load_dwordx2 v[96:97], v3, s[8:9] offset:12288
        global_load_dwordx2 v[98:99], v3, s[8:9] offset:12544
        global_load_dwordx2 v[100:101], v3, s[8:9] offset:12800
        global_load_dwordx2 v[102:103], v3, s[8:9] offset:13056
        global_load_dwordx2 v[104:105], v3, s[8:9] offset:13312
        global_load_dwordx2 v[106:107], v3, s[8:9] offset:13568
        global_load_dwordx2 v[108:109], v3, s[8:9] offset:13824
        global_load_dwordx2 v[110:111], v3, s[8:9] offset:14080
        global_load_dwordx2 v[112:113], v3, s[8:9] offset:14336
        global_load_dwordx2 v[114:115], v3, s[8:9] offset:14592
        global_load_dwordx2 v[116:117], v3, s[8:9] offset:14848
        global_load_dwordx2 v[118:119], v3, s[8:9] offset:15104
        global_load_dwordx2 v[120:121], v3, s[8:9] offset:15360
        global_load_dwordx2 v[122:123], v3, s[8:9] offset:15616
        global_load_dwordx2 v[124:125], v3, s[8:9] offset:15872
        global_load_dwordx2 v[126:127], v3, s[8:9] offset:16128
.Lvalues1_issued:
.Lvalues_alone1:
        // v14 the scores of the tile's first sixteen positions in both halves, v15 of the others
        // m0 reaches v[208:239]
        s_mov_b32 m0, s21
        v_movrels_b32 v12, v208
        v_permlanex16_b32 v16, v12, s24, s25
        v_cmp_gt_u32 vcc_lo, 16, v0
        v_cndmask_b32 v14, v16, v12, vcc_lo
        v_cndmask_b32 v15, v12, v16, vcc_lo
        v_mov_b32 v21, 0xff7fffff
        v_mov_b32 v18, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        v_cvt_pk_f32_fp8 v[24:25], v128 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v128 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v129 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v129 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:0 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 1
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v130 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v130 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v131 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v131 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:1 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 2
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v132 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v132 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v133 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v133 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 3
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v134 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v134 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v135 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v135 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:3 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 4
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v136 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v136 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v137 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v137 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 5
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v138 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v138 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v139 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v139 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:5 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 6
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v140 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v140 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v141 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v141 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:6 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 7
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v142 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v142 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v143 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v143 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:7 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 8
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v144 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v144 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v145 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v145 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 9
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v146 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v146 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v147 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v147 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:9 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 10
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v148 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v148 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v149 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v149 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:10 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 11
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v150 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v150 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v151 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v151 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:11 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 12
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v152 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v152 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v153 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v153 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:12 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 13
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v154 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v154 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v155 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v155 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:13 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 14
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v156 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v156 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v157 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v157 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:14 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 15
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v158 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v158 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v159 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v159 op_sel:[1,0]
        v_mov_b32_dpp v22, v14 row_share:15 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 16
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v160 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v160 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v161 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v161 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:0 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 17
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v162 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v162 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v163 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v163 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:1 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 18
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v164 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v164 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v165 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v165 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 19
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v166 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v166 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v167 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v167 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:3 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 20
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v168 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v168 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v169 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v169 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 21
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v170 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v170 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v171 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v171 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:5 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 22
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v172 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v172 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v173 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v173 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:6 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 23
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v174 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v174 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v175 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v175 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:7 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 24
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v176 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v176 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v177 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v177 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 25
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v178 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v178 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v179 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v179 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:9 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 26
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v180 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v180 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v181 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v181 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:10 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 27
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v182 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v182 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v183 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v183 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:11 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 28
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v184 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v184 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v185 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v185 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:12 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 29
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v186 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v186 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v187 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v187 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:13 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 30
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v188 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v188 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v189 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v189 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:14 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
        s_cmp_le_u32 s22, 31
        s_cbranch_scc1 .Lvalues1_summed
        v_cvt_pk_f32_fp8 v[24:25], v190 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v190 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v191 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v191 op_sel:[1,0]
        v_mov_b32_dpp v22, v15 row_share:15 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v23, v21, v22
        v_sub_f32 v19, v21, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v21, v23
        v_mul_f32 v19, 0x3fb8aa3b, v19
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v19, v19
        v_exp_f32 v22, v22
        v_fma_f32 v18, v18, v19, v22
        v_mul_f32 v32, v19, v32
        v_mul_f32 v33, v19, v33
        v_mul_f32 v34, v19, v34
        v_mul_f32 v35, v19, v35
        v_mul_f32 v36, v19, v36
        v_mul_f32 v37, v19, v37
        v_mul_f32 v38, v19, v38
        v_mul_f32 v39, v19, v39
        v_fma_f32 v32, v22, v24, v32
        v_fma_f32 v33, v22, v25, v33
        v_fma_f32 v34, v22, v26, v34
        v_fma_f32 v35, v22, v27, v35
        v_fma_f32 v36, v22, v28, v36
        v_fma_f32 v37, v22, v29, v37
        v_fma_f32 v38, v22, v30, v38
        v_fma_f32 v39, v22, v31, v39
.Lvalues1_summed:
        s_denorm_mode 0xf
        v_sub_f32 v22, v21, v20
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_max_num_f32 v19, 0xc3200000, v22
        v_cvt_f64_f32 v[48:49], v19
        v_add_f64 v[50:51], v[48:49], s[60:61]
        v_and_b32 v58, 31, v50
        v_lshlrev_b32 v58, 3, v58
        global_load_dwordx2 v[58:59], v58, s[68:69]
        v_lshlrev_b32 v19, 15, v50
        v_add_f64 v[50:51], v[50:51], -s[60:61]
        v_add_f64 v[52:53], v[48:49], -v[50:51]
        v_fma_f64 v[56:57], v[52:53], s[62:63], s[64:65]
        v_mul_f64 v[54:55], v[52:53], v[52:53]
        v_fma_f64 v[48:49], v[52:53], s[66:67], 1.0
        v_fma_f64 v[48:49], v[56:57], v[54:55], v[48:49]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_nc_u32 v59, v59, v19
        v_mul_f64 v[48:49], v[48:49], v[58:59]
        v_cvt_f32_f64 v19, v[48:49]
        v_fma_f32 v17, v19, v18, v17
        v_fma_f32 v40, v19, v32, v40
        v_fma_f32 v41, v19, v33, v41
        v_fma_f32 v42, v19, v34, v42
        v_fma_f32 v43, v19, v35, v43
        v_fma_f32 v44, v19, v36, v44
        v_fma_f32 v45, v19, v37, v45
        v_fma_f32 v46, v19, v38, v46
        v_fma_f32 v47, v19, v39, v47
        s_denorm_mode 0xc
        s_add_u32 s8, s8, 8192
        s_addc_u32 s9, s9, 0
        s_add_u32 s21, s21, 1
        s_cmp_le_u32 s22, 32
        s_cbranch_scc1 .Lvalues_done
        s_sub_u32 s22, s22, 32
        s_branch .Lvalues
.Lvalues_done:
.Lstore:
        v_add_f32 v21, v17, v13
        global_store_dwordx4 v1, v[40:43], s[12:13]
        global_store_dwordx4 v1, v[44:47], s[12:13] offset:16
        s_lshl_b32 s18, ttmp9, 3
        v_mov_b32 v1, s18
        s_mov_b32 exec_lo, 1
        global_store_dwordx2 v1, v[20:21], s[14:15]
        s_endpgm
