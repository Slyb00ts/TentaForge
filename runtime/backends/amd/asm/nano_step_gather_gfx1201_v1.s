// =============================================================================
// File: nano_step_gather_gfx1201_v1.s
// Description: The rows of each Nano expert of a pass, as the records and the token slots of its two products.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_step_gather_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx2 s[20:21], s[0:1], 0x40
        s_load_dwordx2 s[24:25], s[0:1], 0x48
        v_and_b32 v0, 31, v0
        v_lshlrev_b32 v2, 2, v0
        v_lshlrev_b32 v3, 4, v0
        v_mov_b32 v4, 0
        v_mov_b32 v8, -1
        v_mov_b32 v5, 0
        v_mov_b32 v9, -1
        v_mov_b32 v6, 0
        v_mov_b32 v10, -1
        v_mov_b32 v7, 0
        v_mov_b32 v11, -1
        ds_store_b128 v3, v[4:7] offset:0
        ds_store_b128 v3, v[8:11] offset:12288
        ds_store_b128 v3, v[4:7] offset:512
        ds_store_b128 v3, v[8:11] offset:12800
        ds_store_b128 v3, v[4:7] offset:1024
        ds_store_b128 v3, v[8:11] offset:13312
        ds_store_b128 v3, v[4:7] offset:1536
        ds_store_b128 v3, v[8:11] offset:13824
        ds_store_b128 v3, v[4:7] offset:2048
        ds_store_b128 v3, v[8:11] offset:14336
        ds_store_b128 v3, v[4:7] offset:2560
        ds_store_b128 v3, v[8:11] offset:14848
        ds_store_b128 v3, v[4:7] offset:3072
        ds_store_b128 v3, v[8:11] offset:15360
        ds_store_b128 v3, v[4:7] offset:3584
        ds_store_b128 v3, v[8:11] offset:15872
        ds_store_b128 v3, v[4:7] offset:4096
        ds_store_b128 v3, v[8:11] offset:16384
        ds_store_b128 v3, v[4:7] offset:4608
        ds_store_b128 v3, v[8:11] offset:16896
        ds_store_b128 v3, v[4:7] offset:5120
        ds_store_b128 v3, v[8:11] offset:17408
        ds_store_b128 v3, v[4:7] offset:5632
        ds_store_b128 v3, v[8:11] offset:17920
        ds_store_b128 v3, v[4:7] offset:6144
        ds_store_b128 v3, v[8:11] offset:18432
        ds_store_b128 v3, v[4:7] offset:6656
        ds_store_b128 v3, v[8:11] offset:18944
        ds_store_b128 v3, v[4:7] offset:7168
        ds_store_b128 v3, v[8:11] offset:19456
        ds_store_b128 v3, v[4:7] offset:7680
        ds_store_b128 v3, v[8:11] offset:19968
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_mul_i32 s23, s16, 10
        s_lshl_b32 s31, 1, s24
        // the picks and the own experts' entries: m0 reaches v[32:135]
        global_load_dword v32, v2, s[4:5] offset:0
        s_cmp_le_u32 s23, 32
        s_cbranch_scc1 .Lasked
        global_load_dword v33, v2, s[4:5] offset:128
        s_cmp_le_u32 s23, 64
        s_cbranch_scc1 .Lasked
        global_load_dword v34, v2, s[4:5] offset:256
        s_cmp_le_u32 s23, 96
        s_cbranch_scc1 .Lasked
        global_load_dword v35, v2, s[4:5] offset:384
        s_cmp_le_u32 s23, 128
        s_cbranch_scc1 .Lasked
        global_load_dword v36, v2, s[4:5] offset:512
        s_cmp_le_u32 s23, 160
        s_cbranch_scc1 .Lasked
        global_load_dword v37, v2, s[4:5] offset:640
        s_cmp_le_u32 s23, 192
        s_cbranch_scc1 .Lasked
        global_load_dword v38, v2, s[4:5] offset:768
        s_cmp_le_u32 s23, 224
        s_cbranch_scc1 .Lasked
        global_load_dword v39, v2, s[4:5] offset:896
        s_cmp_le_u32 s23, 256
        s_cbranch_scc1 .Lasked
        global_load_dword v40, v2, s[4:5] offset:1024
        s_cmp_le_u32 s23, 288
        s_cbranch_scc1 .Lasked
        global_load_dword v41, v2, s[4:5] offset:1152
        s_cmp_le_u32 s23, 320
        s_cbranch_scc1 .Lasked
        global_load_dword v42, v2, s[4:5] offset:1280
        s_cmp_le_u32 s23, 352
        s_cbranch_scc1 .Lasked
        global_load_dword v43, v2, s[4:5] offset:1408
        s_cmp_le_u32 s23, 384
        s_cbranch_scc1 .Lasked
        global_load_dword v44, v2, s[4:5] offset:1536
        s_cmp_le_u32 s23, 416
        s_cbranch_scc1 .Lasked
        global_load_dword v45, v2, s[4:5] offset:1664
        s_cmp_le_u32 s23, 448
        s_cbranch_scc1 .Lasked
        global_load_dword v46, v2, s[4:5] offset:1792
        s_cmp_le_u32 s23, 480
        s_cbranch_scc1 .Lasked
        global_load_dword v47, v2, s[4:5] offset:1920
        s_cmp_le_u32 s23, 512
        s_cbranch_scc1 .Lasked
        global_load_dword v48, v2, s[4:5] offset:2048
        s_cmp_le_u32 s23, 544
        s_cbranch_scc1 .Lasked
        global_load_dword v49, v2, s[4:5] offset:2176
        s_cmp_le_u32 s23, 576
        s_cbranch_scc1 .Lasked
        global_load_dword v50, v2, s[4:5] offset:2304
        s_cmp_le_u32 s23, 608
        s_cbranch_scc1 .Lasked
        global_load_dword v51, v2, s[4:5] offset:2432
        s_cmp_le_u32 s23, 640
        s_cbranch_scc1 .Lasked
        global_load_dword v52, v2, s[4:5] offset:2560
        s_cmp_le_u32 s23, 672
        s_cbranch_scc1 .Lasked
        global_load_dword v53, v2, s[4:5] offset:2688
        s_cmp_le_u32 s23, 704
        s_cbranch_scc1 .Lasked
        global_load_dword v54, v2, s[4:5] offset:2816
        s_cmp_le_u32 s23, 736
        s_cbranch_scc1 .Lasked
        global_load_dword v55, v2, s[4:5] offset:2944
        s_cmp_le_u32 s23, 768
        s_cbranch_scc1 .Lasked
        global_load_dword v56, v2, s[4:5] offset:3072
        s_cmp_le_u32 s23, 800
        s_cbranch_scc1 .Lasked
        global_load_dword v57, v2, s[4:5] offset:3200
        s_cmp_le_u32 s23, 832
        s_cbranch_scc1 .Lasked
        global_load_dword v58, v2, s[4:5] offset:3328
        s_cmp_le_u32 s23, 864
        s_cbranch_scc1 .Lasked
        global_load_dword v59, v2, s[4:5] offset:3456
        s_cmp_le_u32 s23, 896
        s_cbranch_scc1 .Lasked
        global_load_dword v60, v2, s[4:5] offset:3584
        s_cmp_le_u32 s23, 928
        s_cbranch_scc1 .Lasked
        global_load_dword v61, v2, s[4:5] offset:3712
        s_cmp_le_u32 s23, 960
        s_cbranch_scc1 .Lasked
        global_load_dword v62, v2, s[4:5] offset:3840
        s_cmp_le_u32 s23, 992
        s_cbranch_scc1 .Lasked
        global_load_dword v63, v2, s[4:5] offset:3968
        s_cmp_le_u32 s23, 1024
        s_cbranch_scc1 .Lasked
        global_load_dword v64, v2, s[4:5] offset:4096
        s_cmp_le_u32 s23, 1056
        s_cbranch_scc1 .Lasked
        global_load_dword v65, v2, s[4:5] offset:4224
        s_cmp_le_u32 s23, 1088
        s_cbranch_scc1 .Lasked
        global_load_dword v66, v2, s[4:5] offset:4352
        s_cmp_le_u32 s23, 1120
        s_cbranch_scc1 .Lasked
        global_load_dword v67, v2, s[4:5] offset:4480
        s_cmp_le_u32 s23, 1152
        s_cbranch_scc1 .Lasked
        global_load_dword v68, v2, s[4:5] offset:4608
        s_cmp_le_u32 s23, 1184
        s_cbranch_scc1 .Lasked
        global_load_dword v69, v2, s[4:5] offset:4736
        s_cmp_le_u32 s23, 1216
        s_cbranch_scc1 .Lasked
        global_load_dword v70, v2, s[4:5] offset:4864
        s_cmp_le_u32 s23, 1248
        s_cbranch_scc1 .Lasked
        global_load_dword v71, v2, s[4:5] offset:4992
        s_cmp_le_u32 s23, 1280
        s_cbranch_scc1 .Lasked
.Lasked:
        v_add_nc_u32 v5, 0, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[72:75], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[76:79], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 64, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[80:83], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 96, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[84:87], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 128, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[88:91], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 160, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[92:95], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 192, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[96:99], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 224, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[100:103], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 256, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[104:107], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 288, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[108:111], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 320, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[112:115], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 352, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[116:119], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 384, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[120:123], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 416, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[124:127], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 448, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[128:131], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 480, v0
        v_subrev_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s18, v5
        v_lshlrev_b32 v5, 4, v5
        global_load_dwordx4 v[132:135], v5, s[6:7]
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // a lane is a pick: its row is a bit of its expert's
        s_mov_b32 s33, 0
        s_mov_b32 m0, 0
        s_cmp_ge_u32 s33, s23
        s_cbranch_scc1 .Lpicked_done
.Lpicked:
        v_add_nc_u32 v6, s33, v0
        v_cmpx_gt_u32 s23, v6
        v_movrels_b32 v4, v32
        v_mul_hi_u32 v5, 0x1999999a, v6
        v_and_b32 v9, 31, v5
        v_lshlrev_b32_e64 v9, v9, 1
        v_lshrrev_b32 v10, 5, v5
        v_lshlrev_b32 v4, 4, v4
        v_lshl_add_u32 v4, v10, 2, v4
        ds_or_b32 v4, v9
        s_mov_b32 exec_lo, -1
        s_add_u32 m0, m0, 1
        s_add_u32 s33, s33, 32
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s33, s23
        s_cbranch_scc1 .Lpicked
.Lpicked_done:
        // a lane is an expert: how many rows it has, and for an own one its records and tiles
        // s26, s28, s27 and s29: the picks, the ups' and downs' records and the tiles of the turns before
        s_mov_b32 s26, 0
        s_mov_b32 s27, 0
        s_mov_b32 s28, 0
        s_mov_b32 s29, 0
        s_mov_b32 s33, 0
        s_mov_b32 m0, 0
.Lexperts:
        s_wait_alu 0xfffe
        v_add_nc_u32 v6, s33, v0
        v_lshlrev_b32 v3, 4, v6
        ds_load_b128 v[24:27], v3
        v_subrev_nc_u32 v9, s17, v6
        v_cmp_gt_u32 s30, s18, v9
        v_mov_b32 v8, 0
        s_wait_dscnt 0x0
        v_bcnt_u32_b32 v8, v24, v8
        v_bcnt_u32_b32 v8, v25, v8
        v_bcnt_u32_b32 v8, v26, v8
        v_bcnt_u32_b32 v8, v27, v8
        v_cmp_ne_u32 vcc_lo, 0, v8
        s_and_b32 s30, s30, vcc_lo
        v_mov_b32 v13, v8
        v_add_nc_u32 v10, 31, v8
        v_lshrrev_b32 v10, 5, v10
        v_add_nc_u32 v11, 15, v8
        v_lshrrev_b32 v11, 4, v11
        v_lshl_or_b32 v11, v11, 20, v10
        v_add_nc_u32 v10, s31, v8
        v_add_nc_u32 v10, -1, v10
        v_lshrrev_b32 v10, s24, v10
        v_lshl_or_b32 v11, v10, 10, v11
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v11, 0, v11, s30
        v_mov_b32 v14, v11
        v_add_nc_u32_dpp v13, v13, v13 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v13, v13, v13 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v13, v13, v13 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v13, v13, v13 row_shr:8 bound_ctrl:0
        v_permlanex16_b32 v3, v13, -1, -1
        s_mov_b32 exec_lo, 0xffff0000
        v_add_nc_u32 v13, v13, v3
        s_mov_b32 exec_lo, -1
        v_add_nc_u32_dpp v14, v14, v14 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v14, v14, v14 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v14, v14, v14 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v14, v14, v14 row_shr:8 bound_ctrl:0
        v_permlanex16_b32 v3, v14, -1, -1
        s_mov_b32 exec_lo, 0xffff0000
        v_add_nc_u32 v14, v14, v3
        s_mov_b32 exec_lo, -1
        v_readlane_b32 s34, v13, 31
        v_readlane_b32 s35, v14, 31
        v_sub_nc_u32 v13, v13, v8
        v_add_nc_u32 v13, s26, v13
        v_sub_nc_u32 v14, v14, v11
        v_lshrrev_b32 v12, 20, v14
        v_add_nc_u32 v12, s29, v12
        v_bfe_u32 v16, v14, 10, 10
        v_add_nc_u32 v16, s27, v16
        v_and_b32 v14, 0x3ff, v14
        v_add_nc_u32 v14, s28, v14
        s_add_u32 s26, s26, s34
        s_lshr_b32 s34, s35, 20
        s_add_u32 s29, s29, s34
        s_bfe_u32 s34, s35, 0xa000a
        s_add_u32 s27, s27, s34
        s_and_b32 s35, s35, 0x3ff
        s_add_u32 s28, s28, s35
        v_lshlrev_b32 v2, 2, v6
        v_lshlrev_b32 v3, 4, v12
        v_cndmask_b32_e64 v3, -1, v3, s30
        ds_store_b32 v2, v13 offset:8192
        ds_store_b32 v2, v3 offset:10240
        s_mov_b32 exec_lo, s30
        s_cbranch_execz .Lnone
        // the records of the own experts: v17 the rows that have one
        v_movrels_b32 v136, v72
        v_movrels_b32 v137, v73
        v_movrels_b32 v144, v74
        v_movrels_b32 v145, v75
        v_mov_b32 v147, 0
        v_mov_b32 v142, 0
        v_mov_b32 v17, 0
.Ldowned:
        v_lshlrev_b32 v15, 5, v16
        v_add_nc_u32 v18, v13, v17
        v_mul_u32_u24 v146, 3072, v18
        v_lshrrev_b32 v18, 4, v17
        v_add_nc_u32 v148, v12, v18
        v_sub_nc_u32 v18, v8, v17
        v_min_u32 v149, s31, v18
        v_and_b32 v150, 15, v17
        v_lshrrev_b32 v18, 5, v17
        v_lshl_add_u32 v151, v18, 1, v12
        global_store_dwordx4 v15, v[144:147], s[10:11] offset:0
        global_store_dwordx4 v15, v[148:151], s[10:11] offset:16
        v_add_nc_u32 v16, 1, v16
        v_add_nc_u32 v17, s31, v17
        v_cmpx_lt_u32 v17, v8
        s_cbranch_execnz .Ldowned
        s_mov_b32 exec_lo, s30
.Lrecorded:
        v_lshlrev_b32 v15, 5, v14
        v_mul_lo_u32 v138, s21, v12
        v_mul_hi_u32 v139, s21, v12
        v_mov_b32 v140, v12
        v_min_u32 v141, 32, v8
        v_mov_b32 v143, v12
        global_store_dwordx4 v15, v[136:139], s[8:9] offset:0
        global_store_dwordx4 v15, v[140:143], s[8:9] offset:16
        v_add_nc_u32 v14, 1, v14
        v_add_nc_u32 v12, 2, v12
        v_cmpx_lt_u32 32, v8
        v_subrev_nc_u32 v8, 32, v8
        s_cbranch_execnz .Lrecorded
.Lnone:
        s_mov_b32 exec_lo, -1
        s_add_u32 m0, m0, 4
        s_add_u32 s33, s33, 32
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s33, 512
        s_cbranch_scc1 .Lexperts
        // a lane is a record behind them: no rows
        v_mov_b32 v4, 0
        s_mov_b32 s33, s28
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s33, s19
        s_cbranch_scc1 .Lempty_done
.Lempty:
        v_add_nc_u32 v6, s33, v0
        v_cmpx_gt_u32 s19, v6
        v_lshlrev_b32 v7, 5, v6
        global_store_dword v7, v4, s[8:9] offset:20
        s_mov_b32 exec_lo, -1
        s_add_u32 m0, m0, 0
        s_add_u32 s33, s33, 32
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s33, s19
        s_cbranch_scc1 .Lempty
.Lempty_done:
        s_mov_b32 s33, s27
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s33, s25
        s_cbranch_scc1 .Lunfed_done
.Lunfed:
        v_add_nc_u32 v6, s33, v0
        v_cmpx_gt_u32 s25, v6
        v_lshlrev_b32 v7, 5, v6
        global_store_dword v7, v4, s[10:11] offset:20
        s_mov_b32 exec_lo, -1
        s_add_u32 m0, m0, 0
        s_add_u32 s33, s33, 32
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s33, s25
        s_cbranch_scc1 .Lunfed
.Lunfed_done:
        // a lane is a pick again: it lies behind the rows of its expert before its own
        s_mov_b32 s33, 0
        s_mov_b32 m0, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s33, s23
        s_cbranch_scc1 .Lplaced_done
.Lplaced:
        v_add_nc_u32 v6, s33, v0
        v_cmpx_gt_u32 s23, v6
        v_movrels_b32 v4, v32
        v_lshlrev_b32 v7, 2, v6
        v_mul_hi_u32 v5, 0x1999999a, v6
        v_and_b32 v9, 31, v5
        v_bfm_b32 v9, v9, 0
        v_lshrrev_b32 v10, 5, v5
        v_lshlrev_b32 v11, 4, v4
        v_lshlrev_b32 v4, 2, v4
        ds_load_b128 v[24:27], v11
        ds_load_b32 v20, v4 offset:8192
        ds_load_b32 v21, v4 offset:10240
        v_mov_b32 v22, 0
        s_wait_dscnt 0x0
        v_cmp_lt_u32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, -1, vcc_lo
        v_cmp_eq_u32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, v23, v9, vcc_lo
        v_and_b32 v23, v23, v24
        v_bcnt_u32_b32 v22, v23, v22
        v_cmp_lt_u32 vcc_lo, 1, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, -1, vcc_lo
        v_cmp_eq_u32 vcc_lo, 1, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, v23, v9, vcc_lo
        v_and_b32 v23, v23, v25
        v_bcnt_u32_b32 v22, v23, v22
        v_cmp_lt_u32 vcc_lo, 2, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, -1, vcc_lo
        v_cmp_eq_u32 vcc_lo, 2, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, v23, v9, vcc_lo
        v_and_b32 v23, v23, v26
        v_bcnt_u32_b32 v22, v23, v22
        v_cmp_lt_u32 vcc_lo, 3, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, -1, vcc_lo
        v_cmp_eq_u32 vcc_lo, 3, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, v23, v9, vcc_lo
        v_and_b32 v23, v23, v27
        v_bcnt_u32_b32 v22, v23, v22
        v_add_nc_u32 v20, v20, v22
        v_add_nc_u32 v22, v21, v22
        s_mov_b32 s35, exec_lo
        v_cmpx_ne_u32 -1, v21
        ds_store_b8 v22, v5 offset:12288
        s_mov_b32 exec_lo, s35
        s_cmp_eq_u64 s[14:15], 0
        s_cselect_b32 exec_lo, 0, exec_lo
        global_store_dword v7, v20, s[14:15]
        s_mov_b32 exec_lo, -1
        s_add_u32 m0, m0, 1
        s_add_u32 s33, s33, 32
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s33, s23
        s_cbranch_scc1 .Lplaced
.Lplaced_done:
        // a lane is a tile: its slots have a row each, none, or no tile
        s_mov_b32 s33, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s33, s20
        s_cbranch_scc1 .Lslotted_done
.Lslotted:
        v_add_nc_u32 v6, s33, v0
        v_cmpx_gt_u32 s20, v6
        v_lshlrev_b32 v7, 4, v6
        ds_load_b128 v[24:27], v7 offset:12288
        v_cmp_gt_u32 vcc_lo, s29, v6
        v_lshlrev_b32 v7, 6, v6
        s_wait_dscnt 0x0
        v_bfe_i32 v8, v24, 0, 8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, -2, v8, vcc_lo
        v_bfe_i32 v9, v24, 8, 8
        v_cndmask_b32 v9, -2, v9, vcc_lo
        v_bfe_i32 v10, v24, 16, 8
        v_cndmask_b32 v10, -2, v10, vcc_lo
        v_bfe_i32 v11, v24, 24, 8
        v_cndmask_b32 v11, -2, v11, vcc_lo
        global_store_dwordx4 v7, v[8:11], s[12:13] offset:0
        v_bfe_i32 v8, v25, 0, 8
        v_cndmask_b32 v8, -2, v8, vcc_lo
        v_bfe_i32 v9, v25, 8, 8
        v_cndmask_b32 v9, -2, v9, vcc_lo
        v_bfe_i32 v10, v25, 16, 8
        v_cndmask_b32 v10, -2, v10, vcc_lo
        v_bfe_i32 v11, v25, 24, 8
        v_cndmask_b32 v11, -2, v11, vcc_lo
        global_store_dwordx4 v7, v[8:11], s[12:13] offset:16
        v_bfe_i32 v8, v26, 0, 8
        v_cndmask_b32 v8, -2, v8, vcc_lo
        v_bfe_i32 v9, v26, 8, 8
        v_cndmask_b32 v9, -2, v9, vcc_lo
        v_bfe_i32 v10, v26, 16, 8
        v_cndmask_b32 v10, -2, v10, vcc_lo
        v_bfe_i32 v11, v26, 24, 8
        v_cndmask_b32 v11, -2, v11, vcc_lo
        global_store_dwordx4 v7, v[8:11], s[12:13] offset:32
        v_bfe_i32 v8, v27, 0, 8
        v_cndmask_b32 v8, -2, v8, vcc_lo
        v_bfe_i32 v9, v27, 8, 8
        v_cndmask_b32 v9, -2, v9, vcc_lo
        v_bfe_i32 v10, v27, 16, 8
        v_cndmask_b32 v10, -2, v10, vcc_lo
        v_bfe_i32 v11, v27, 24, 8
        v_cndmask_b32 v11, -2, v11, vcc_lo
        global_store_dwordx4 v7, v[8:11], s[12:13] offset:48
        s_mov_b32 exec_lo, -1
        s_add_u32 m0, m0, 0
        s_add_u32 s33, s33, 32
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s33, s20
        s_cbranch_scc1 .Lslotted
.Lslotted_done:
        s_endpgm
