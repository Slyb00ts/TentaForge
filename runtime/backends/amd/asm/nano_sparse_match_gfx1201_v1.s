// =============================================================================
// File: nano_sparse_match_gfx1201_v1.s
// Description: The scores of 512 positions of the Nano index for up to 32 rows a wave, on the matrix unit.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sparse_match_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_mov_b32 s26, s18
        s_load_dwordx2 s[24:25], s[16:17], 0x8
        s_mul_hi_u32 s16, ttmp9, s15
        s_cmp_eq_u32 s14, 1
        s_cselect_b32 s16, ttmp9, s16
        s_mul_i32 s17, s16, s14
        s_sub_u32 s17, ttmp9, s17
        s_lshl_b32 s17, s17, 5
        s_sub_u32 s27, s12, s17
        s_min_u32 s27, s27, 32
        s_lshr_b32 s28, s13, 4
        s_add_u32 s28, s28, s13
        s_lshl_b32 s28, s28, 2
        s_lshl_b32 s18, s17, 9
        s_add_u32 s6, s6, s18
        s_addc_u32 s7, s7, 0
        s_lshl_b32 s18, s17, 4
        s_add_u32 s8, s8, s18
        s_addc_u32 s9, s9, 0
        v_and_b32 v4, 15, v0
        v_lshrrev_b32 v5, 4, v0
        v_lshlrev_b32 v1, 7, v4
        v_lshl_add_u32 v1, v5, 6, v1
        v_lshlrev_b32 v6, 5, v5
        s_lshl_b32 s18, s16, 6
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[32:47], s[24:25], s18
        // v2 the byte of the lane's position in the scores of its row's tile, v3 the one of the tile's largest
        s_lshl_b32 s18, s16, 11
        v_lshl_add_u32 v2, v4, 2, s18
        s_lshl_b32 s18, s28, 1
        s_wait_alu 0xfffe
        v_mul_u32_u24 v5, s18, v5
        v_add_nc_u32 v2, v2, v5
        s_lshl_b32 s18, s16, 7
        s_lshl_b32 s19, s13, 2
        s_wait_alu 0xfffe
        s_add_u32 s18, s18, s19
        v_lshrrev_b32 v5, 3, v0
        v_mul_lo_u32 v5, s28, v5
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s18, v5
        s_mov_b32 vcc_lo, 0xff00ff00
        s_mul_i32 s18, s17, s28
        s_wait_alu 0xfffe
        s_add_u32 s10, s10, s18
        s_addc_u32 s11, s11, 0
        s_mul_i32 s18, s28, 0
        s_wait_alu 0xfffe
        s_add_u32 s48, s10, s18
        s_addc_u32 s49, s11, 0
        s_mul_i32 s18, s28, 1
        s_wait_alu 0xfffe
        s_add_u32 s50, s10, s18
        s_addc_u32 s51, s11, 0
        s_cmp_gt_u32 s27, 2
        s_cselect_b32 s80, -1, 0xffff
        s_cmp_gt_u32 s27, 1
        s_cselect_b32 s18, 0xffff, 0
        s_cmp_gt_u32 s27, 3
        s_wait_alu 0xfffe
        s_cselect_b32 s88, -1, s18
        s_sub_u32 s18, s27, 0
        s_wait_alu 0xfffe
        s_min_u32 s18, s18, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s18, s18, 3
        s_wait_alu 0xfffe
        s_sub_u32 s18, 32, s18
        s_wait_alu 0xfffe
        s_lshr_b32 s96, 0x1010101, s18
        global_load_dwordx4 v[48:51], v1, s[6:7] offset:0
        global_load_dwordx4 v[52:55], v1, s[6:7] offset:16
        global_load_dwordx4 v[56:59], v1, s[6:7] offset:32
        global_load_dwordx4 v[60:63], v1, s[6:7] offset:48
        global_load_dwordx4 v[178:181], v6, s[8:9] offset:0
        global_load_dwordx4 v[182:185], v6, s[8:9] offset:16
        s_cmp_le_u32 s27, 4
        s_cbranch_scc1 .Lasked
        s_mul_i32 s18, s28, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s10, s18
        s_addc_u32 s53, s11, 0
        s_mul_i32 s18, s28, 5
        s_wait_alu 0xfffe
        s_add_u32 s54, s10, s18
        s_addc_u32 s55, s11, 0
        s_cmp_gt_u32 s27, 6
        s_cselect_b32 s81, -1, 0xffff
        s_cmp_gt_u32 s27, 5
        s_cselect_b32 s18, 0xffff, 0
        s_cmp_gt_u32 s27, 7
        s_wait_alu 0xfffe
        s_cselect_b32 s89, -1, s18
        s_sub_u32 s18, s27, 4
        s_wait_alu 0xfffe
        s_min_u32 s18, s18, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s18, s18, 3
        s_wait_alu 0xfffe
        s_sub_u32 s18, 32, s18
        s_wait_alu 0xfffe
        s_lshr_b32 s97, 0x1010101, s18
        global_load_dwordx4 v[64:67], v1, s[6:7] offset:2048
        global_load_dwordx4 v[68:71], v1, s[6:7] offset:2064
        global_load_dwordx4 v[72:75], v1, s[6:7] offset:2080
        global_load_dwordx4 v[76:79], v1, s[6:7] offset:2096
        global_load_dwordx4 v[186:189], v6, s[8:9] offset:64
        global_load_dwordx4 v[190:193], v6, s[8:9] offset:80
        s_cmp_le_u32 s27, 8
        s_cbranch_scc1 .Lasked
        s_mul_i32 s18, s28, 8
        s_wait_alu 0xfffe
        s_add_u32 s56, s10, s18
        s_addc_u32 s57, s11, 0
        s_mul_i32 s18, s28, 9
        s_wait_alu 0xfffe
        s_add_u32 s58, s10, s18
        s_addc_u32 s59, s11, 0
        s_cmp_gt_u32 s27, 10
        s_cselect_b32 s82, -1, 0xffff
        s_cmp_gt_u32 s27, 9
        s_cselect_b32 s18, 0xffff, 0
        s_cmp_gt_u32 s27, 11
        s_wait_alu 0xfffe
        s_cselect_b32 s90, -1, s18
        s_sub_u32 s18, s27, 8
        s_wait_alu 0xfffe
        s_min_u32 s18, s18, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s18, s18, 3
        s_wait_alu 0xfffe
        s_sub_u32 s18, 32, s18
        s_wait_alu 0xfffe
        s_lshr_b32 s98, 0x1010101, s18
        global_load_dwordx4 v[80:83], v1, s[6:7] offset:4096
        global_load_dwordx4 v[84:87], v1, s[6:7] offset:4112
        global_load_dwordx4 v[88:91], v1, s[6:7] offset:4128
        global_load_dwordx4 v[92:95], v1, s[6:7] offset:4144
        global_load_dwordx4 v[194:197], v6, s[8:9] offset:128
        global_load_dwordx4 v[198:201], v6, s[8:9] offset:144
        s_cmp_le_u32 s27, 12
        s_cbranch_scc1 .Lasked
        s_mul_i32 s18, s28, 12
        s_wait_alu 0xfffe
        s_add_u32 s60, s10, s18
        s_addc_u32 s61, s11, 0
        s_mul_i32 s18, s28, 13
        s_wait_alu 0xfffe
        s_add_u32 s62, s10, s18
        s_addc_u32 s63, s11, 0
        s_cmp_gt_u32 s27, 14
        s_cselect_b32 s83, -1, 0xffff
        s_cmp_gt_u32 s27, 13
        s_cselect_b32 s18, 0xffff, 0
        s_cmp_gt_u32 s27, 15
        s_wait_alu 0xfffe
        s_cselect_b32 s91, -1, s18
        s_sub_u32 s18, s27, 12
        s_wait_alu 0xfffe
        s_min_u32 s18, s18, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s18, s18, 3
        s_wait_alu 0xfffe
        s_sub_u32 s18, 32, s18
        s_wait_alu 0xfffe
        s_lshr_b32 s99, 0x1010101, s18
        global_load_dwordx4 v[96:99], v1, s[6:7] offset:6144
        global_load_dwordx4 v[100:103], v1, s[6:7] offset:6160
        global_load_dwordx4 v[104:107], v1, s[6:7] offset:6176
        global_load_dwordx4 v[108:111], v1, s[6:7] offset:6192
        global_load_dwordx4 v[202:205], v6, s[8:9] offset:192
        global_load_dwordx4 v[206:209], v6, s[8:9] offset:208
        s_cmp_le_u32 s27, 16
        s_cbranch_scc1 .Lasked
        s_mul_i32 s18, s28, 16
        s_wait_alu 0xfffe
        s_add_u32 s64, s10, s18
        s_addc_u32 s65, s11, 0
        s_mul_i32 s18, s28, 17
        s_wait_alu 0xfffe
        s_add_u32 s66, s10, s18
        s_addc_u32 s67, s11, 0
        s_cmp_gt_u32 s27, 18
        s_cselect_b32 s84, -1, 0xffff
        s_cmp_gt_u32 s27, 17
        s_cselect_b32 s18, 0xffff, 0
        s_cmp_gt_u32 s27, 19
        s_wait_alu 0xfffe
        s_cselect_b32 s92, -1, s18
        s_sub_u32 s18, s27, 16
        s_wait_alu 0xfffe
        s_min_u32 s18, s18, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s18, s18, 3
        s_wait_alu 0xfffe
        s_sub_u32 s18, 32, s18
        s_wait_alu 0xfffe
        s_lshr_b32 s100, 0x1010101, s18
        global_load_dwordx4 v[112:115], v1, s[6:7] offset:8192
        global_load_dwordx4 v[116:119], v1, s[6:7] offset:8208
        global_load_dwordx4 v[120:123], v1, s[6:7] offset:8224
        global_load_dwordx4 v[124:127], v1, s[6:7] offset:8240
        global_load_dwordx4 v[210:213], v6, s[8:9] offset:256
        global_load_dwordx4 v[214:217], v6, s[8:9] offset:272
        s_cmp_le_u32 s27, 20
        s_cbranch_scc1 .Lasked
        s_mul_i32 s18, s28, 20
        s_wait_alu 0xfffe
        s_add_u32 s68, s10, s18
        s_addc_u32 s69, s11, 0
        s_mul_i32 s18, s28, 21
        s_wait_alu 0xfffe
        s_add_u32 s70, s10, s18
        s_addc_u32 s71, s11, 0
        s_cmp_gt_u32 s27, 22
        s_cselect_b32 s85, -1, 0xffff
        s_cmp_gt_u32 s27, 21
        s_cselect_b32 s18, 0xffff, 0
        s_cmp_gt_u32 s27, 23
        s_wait_alu 0xfffe
        s_cselect_b32 s93, -1, s18
        s_sub_u32 s18, s27, 20
        s_wait_alu 0xfffe
        s_min_u32 s18, s18, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s18, s18, 3
        s_wait_alu 0xfffe
        s_sub_u32 s18, 32, s18
        s_wait_alu 0xfffe
        s_lshr_b32 s101, 0x1010101, s18
        global_load_dwordx4 v[128:131], v1, s[6:7] offset:10240
        global_load_dwordx4 v[132:135], v1, s[6:7] offset:10256
        global_load_dwordx4 v[136:139], v1, s[6:7] offset:10272
        global_load_dwordx4 v[140:143], v1, s[6:7] offset:10288
        global_load_dwordx4 v[218:221], v6, s[8:9] offset:320
        global_load_dwordx4 v[222:225], v6, s[8:9] offset:336
        s_cmp_le_u32 s27, 24
        s_cbranch_scc1 .Lasked
        s_mul_i32 s18, s28, 24
        s_wait_alu 0xfffe
        s_add_u32 s72, s10, s18
        s_addc_u32 s73, s11, 0
        s_mul_i32 s18, s28, 25
        s_wait_alu 0xfffe
        s_add_u32 s74, s10, s18
        s_addc_u32 s75, s11, 0
        s_cmp_gt_u32 s27, 26
        s_cselect_b32 s86, -1, 0xffff
        s_cmp_gt_u32 s27, 25
        s_cselect_b32 s18, 0xffff, 0
        s_cmp_gt_u32 s27, 27
        s_wait_alu 0xfffe
        s_cselect_b32 s94, -1, s18
        s_sub_u32 s18, s27, 24
        s_wait_alu 0xfffe
        s_min_u32 s18, s18, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s18, s18, 3
        s_wait_alu 0xfffe
        s_sub_u32 s18, 32, s18
        s_wait_alu 0xfffe
        s_lshr_b32 s102, 0x1010101, s18
        global_load_dwordx4 v[144:147], v1, s[6:7] offset:12288
        global_load_dwordx4 v[148:151], v1, s[6:7] offset:12304
        global_load_dwordx4 v[152:155], v1, s[6:7] offset:12320
        global_load_dwordx4 v[156:159], v1, s[6:7] offset:12336
        global_load_dwordx4 v[226:229], v6, s[8:9] offset:384
        global_load_dwordx4 v[230:233], v6, s[8:9] offset:400
        s_cmp_le_u32 s27, 28
        s_cbranch_scc1 .Lasked
        s_mul_i32 s18, s28, 28
        s_wait_alu 0xfffe
        s_add_u32 s76, s10, s18
        s_addc_u32 s77, s11, 0
        s_mul_i32 s18, s28, 29
        s_wait_alu 0xfffe
        s_add_u32 s78, s10, s18
        s_addc_u32 s79, s11, 0
        s_cmp_gt_u32 s27, 30
        s_cselect_b32 s87, -1, 0xffff
        s_cmp_gt_u32 s27, 29
        s_cselect_b32 s18, 0xffff, 0
        s_cmp_gt_u32 s27, 31
        s_wait_alu 0xfffe
        s_cselect_b32 s95, -1, s18
        s_sub_u32 s18, s27, 28
        s_wait_alu 0xfffe
        s_min_u32 s18, s18, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s18, s18, 3
        s_wait_alu 0xfffe
        s_sub_u32 s18, 32, s18
        s_wait_alu 0xfffe
        s_lshr_b32 s103, 0x1010101, s18
        global_load_dwordx4 v[160:163], v1, s[6:7] offset:14336
        global_load_dwordx4 v[164:167], v1, s[6:7] offset:14352
        global_load_dwordx4 v[168:171], v1, s[6:7] offset:14368
        global_load_dwordx4 v[172:175], v1, s[6:7] offset:14384
        global_load_dwordx4 v[234:237], v6, s[8:9] offset:448
        global_load_dwordx4 v[238:241], v6, s[8:9] offset:464
.Lasked:
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_mov_b32 s29, 0
        s_wait_alu 0xfffe
        s_mov_b32 m0, s29
        s_movrels_b32 s18, s32
        s_wait_alu 0xfffe
        s_mul_i32 s20, s18, s26
        s_mul_hi_u32 s21, s18, s26
        s_add_u32 s20, s20, s4
        s_addc_u32 s21, s21, s5
        global_load_dwordx4 v[16:19], v1, s[20:21] offset:0
        global_load_dwordx4 v[20:23], v1, s[20:21] offset:16
        global_load_dwordx4 v[24:27], v1, s[20:21] offset:32
        global_load_dwordx4 v[28:31], v1, s[20:21] offset:48
        global_load_dwordx4 v[32:35], v1, s[20:21] offset:2048
        global_load_dwordx4 v[36:39], v1, s[20:21] offset:2064
        global_load_dwordx4 v[40:43], v1, s[20:21] offset:2080
        global_load_dwordx4 v[44:47], v1, s[20:21] offset:2096
.Lblock:
        s_wait_loadcnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[48:49], v[16:17], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[50:51], v[18:19], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[52:53], v[20:21], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[54:55], v[22:23], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[56:57], v[24:25], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[58:59], v[26:27], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[60:61], v[28:29], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[62:63], v[30:31], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v178, 0
        v_fma_f32 v5, v12, v182, 0
        v_dual_fmac_f32 v4, v9, v179 :: v_dual_fmac_f32 v5, v183, v13
        v_dual_fmac_f32 v4, v10, v180 :: v_dual_fmac_f32 v5, v184, v14
        v_dual_fmac_f32 v4, v11, v181 :: v_dual_fmac_f32 v5, v185, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s80
        global_store_dword v2, v4, s[48:49] offset:0
        s_mov_b32 exec_lo, s88
        global_store_dword v2, v5, s[50:51] offset:0
        s_mov_b32 exec_lo, s96
        global_store_dword v3, v6, s[48:49] offset:0
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s27, 4
        s_cbranch_scc1 .Lscored0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[64:65], v[16:17], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[66:67], v[18:19], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[68:69], v[20:21], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[70:71], v[22:23], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[72:73], v[24:25], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[74:75], v[26:27], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[76:77], v[28:29], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[78:79], v[30:31], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v186, 0
        v_fma_f32 v5, v12, v190, 0
        v_dual_fmac_f32 v4, v9, v187 :: v_dual_fmac_f32 v5, v191, v13
        v_dual_fmac_f32 v4, v10, v188 :: v_dual_fmac_f32 v5, v192, v14
        v_dual_fmac_f32 v4, v11, v189 :: v_dual_fmac_f32 v5, v193, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s81
        global_store_dword v2, v4, s[52:53] offset:0
        s_mov_b32 exec_lo, s89
        global_store_dword v2, v5, s[54:55] offset:0
        s_mov_b32 exec_lo, s97
        global_store_dword v3, v6, s[52:53] offset:0
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s27, 8
        s_cbranch_scc1 .Lscored0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[80:81], v[16:17], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[82:83], v[18:19], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[84:85], v[20:21], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[86:87], v[22:23], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[88:89], v[24:25], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[90:91], v[26:27], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[92:93], v[28:29], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[94:95], v[30:31], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v194, 0
        v_fma_f32 v5, v12, v198, 0
        v_dual_fmac_f32 v4, v9, v195 :: v_dual_fmac_f32 v5, v199, v13
        v_dual_fmac_f32 v4, v10, v196 :: v_dual_fmac_f32 v5, v200, v14
        v_dual_fmac_f32 v4, v11, v197 :: v_dual_fmac_f32 v5, v201, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s82
        global_store_dword v2, v4, s[56:57] offset:0
        s_mov_b32 exec_lo, s90
        global_store_dword v2, v5, s[58:59] offset:0
        s_mov_b32 exec_lo, s98
        global_store_dword v3, v6, s[56:57] offset:0
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s27, 12
        s_cbranch_scc1 .Lscored0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[96:97], v[16:17], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[98:99], v[18:19], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[100:101], v[20:21], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[102:103], v[22:23], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[104:105], v[24:25], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[106:107], v[26:27], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[108:109], v[28:29], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[110:111], v[30:31], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v202, 0
        v_fma_f32 v5, v12, v206, 0
        v_dual_fmac_f32 v4, v9, v203 :: v_dual_fmac_f32 v5, v207, v13
        v_dual_fmac_f32 v4, v10, v204 :: v_dual_fmac_f32 v5, v208, v14
        v_dual_fmac_f32 v4, v11, v205 :: v_dual_fmac_f32 v5, v209, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s83
        global_store_dword v2, v4, s[60:61] offset:0
        s_mov_b32 exec_lo, s91
        global_store_dword v2, v5, s[62:63] offset:0
        s_mov_b32 exec_lo, s99
        global_store_dword v3, v6, s[60:61] offset:0
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s27, 16
        s_cbranch_scc1 .Lscored0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[112:113], v[16:17], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[114:115], v[18:19], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[116:117], v[20:21], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[118:119], v[22:23], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[120:121], v[24:25], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[122:123], v[26:27], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[124:125], v[28:29], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[126:127], v[30:31], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v210, 0
        v_fma_f32 v5, v12, v214, 0
        v_dual_fmac_f32 v4, v9, v211 :: v_dual_fmac_f32 v5, v215, v13
        v_dual_fmac_f32 v4, v10, v212 :: v_dual_fmac_f32 v5, v216, v14
        v_dual_fmac_f32 v4, v11, v213 :: v_dual_fmac_f32 v5, v217, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s84
        global_store_dword v2, v4, s[64:65] offset:0
        s_mov_b32 exec_lo, s92
        global_store_dword v2, v5, s[66:67] offset:0
        s_mov_b32 exec_lo, s100
        global_store_dword v3, v6, s[64:65] offset:0
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s27, 20
        s_cbranch_scc1 .Lscored0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[128:129], v[16:17], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[130:131], v[18:19], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[132:133], v[20:21], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[134:135], v[22:23], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[136:137], v[24:25], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[138:139], v[26:27], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[140:141], v[28:29], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[142:143], v[30:31], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v218, 0
        v_fma_f32 v5, v12, v222, 0
        v_dual_fmac_f32 v4, v9, v219 :: v_dual_fmac_f32 v5, v223, v13
        v_dual_fmac_f32 v4, v10, v220 :: v_dual_fmac_f32 v5, v224, v14
        v_dual_fmac_f32 v4, v11, v221 :: v_dual_fmac_f32 v5, v225, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s85
        global_store_dword v2, v4, s[68:69] offset:0
        s_mov_b32 exec_lo, s93
        global_store_dword v2, v5, s[70:71] offset:0
        s_mov_b32 exec_lo, s101
        global_store_dword v3, v6, s[68:69] offset:0
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s27, 24
        s_cbranch_scc1 .Lscored0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[144:145], v[16:17], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[146:147], v[18:19], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[148:149], v[20:21], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[150:151], v[22:23], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[152:153], v[24:25], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[154:155], v[26:27], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[156:157], v[28:29], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[158:159], v[30:31], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v226, 0
        v_fma_f32 v5, v12, v230, 0
        v_dual_fmac_f32 v4, v9, v227 :: v_dual_fmac_f32 v5, v231, v13
        v_dual_fmac_f32 v4, v10, v228 :: v_dual_fmac_f32 v5, v232, v14
        v_dual_fmac_f32 v4, v11, v229 :: v_dual_fmac_f32 v5, v233, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s86
        global_store_dword v2, v4, s[72:73] offset:0
        s_mov_b32 exec_lo, s94
        global_store_dword v2, v5, s[74:75] offset:0
        s_mov_b32 exec_lo, s102
        global_store_dword v3, v6, s[72:73] offset:0
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s27, 28
        s_cbranch_scc1 .Lscored0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[160:161], v[16:17], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[162:163], v[18:19], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[164:165], v[20:21], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[166:167], v[22:23], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[168:169], v[24:25], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[170:171], v[26:27], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[172:173], v[28:29], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[174:175], v[30:31], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v234, 0
        v_fma_f32 v5, v12, v238, 0
        v_dual_fmac_f32 v4, v9, v235 :: v_dual_fmac_f32 v5, v239, v13
        v_dual_fmac_f32 v4, v10, v236 :: v_dual_fmac_f32 v5, v240, v14
        v_dual_fmac_f32 v4, v11, v237 :: v_dual_fmac_f32 v5, v241, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s87
        global_store_dword v2, v4, s[76:77] offset:0
        s_mov_b32 exec_lo, s95
        global_store_dword v2, v5, s[78:79] offset:0
        s_mov_b32 exec_lo, s103
        global_store_dword v3, v6, s[76:77] offset:0
        s_mov_b32 exec_lo, -1
.Lscored0:
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s29, 15
        s_cbranch_scc1 .Llast
        s_mov_b32 m0, s29
        s_movrels_b32 s18, s33
        s_wait_alu 0xfffe
        s_mul_i32 s20, s18, s26
        s_mul_hi_u32 s21, s18, s26
        s_add_u32 s20, s20, s4
        s_addc_u32 s21, s21, s5
        global_load_dwordx4 v[16:19], v1, s[20:21] offset:0
        global_load_dwordx4 v[20:23], v1, s[20:21] offset:16
        global_load_dwordx4 v[24:27], v1, s[20:21] offset:32
        global_load_dwordx4 v[28:31], v1, s[20:21] offset:48
        s_wait_loadcnt 0x4
        s_branch .Lread
.Llast:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread:
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[48:49], v[32:33], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[50:51], v[34:35], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[52:53], v[36:37], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[54:55], v[38:39], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[56:57], v[40:41], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[58:59], v[42:43], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[60:61], v[44:45], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[62:63], v[46:47], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v178, 0
        v_fma_f32 v5, v12, v182, 0
        v_dual_fmac_f32 v4, v9, v179 :: v_dual_fmac_f32 v5, v183, v13
        v_dual_fmac_f32 v4, v10, v180 :: v_dual_fmac_f32 v5, v184, v14
        v_dual_fmac_f32 v4, v11, v181 :: v_dual_fmac_f32 v5, v185, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s80
        global_store_dword v2, v4, s[48:49] offset:64
        s_mov_b32 exec_lo, s88
        global_store_dword v2, v5, s[50:51] offset:64
        s_mov_b32 exec_lo, s96
        global_store_dword v3, v6, s[48:49] offset:4
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s27, 4
        s_cbranch_scc1 .Lscored1
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[64:65], v[32:33], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[66:67], v[34:35], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[68:69], v[36:37], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[70:71], v[38:39], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[72:73], v[40:41], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[74:75], v[42:43], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[76:77], v[44:45], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[78:79], v[46:47], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v186, 0
        v_fma_f32 v5, v12, v190, 0
        v_dual_fmac_f32 v4, v9, v187 :: v_dual_fmac_f32 v5, v191, v13
        v_dual_fmac_f32 v4, v10, v188 :: v_dual_fmac_f32 v5, v192, v14
        v_dual_fmac_f32 v4, v11, v189 :: v_dual_fmac_f32 v5, v193, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s81
        global_store_dword v2, v4, s[52:53] offset:64
        s_mov_b32 exec_lo, s89
        global_store_dword v2, v5, s[54:55] offset:64
        s_mov_b32 exec_lo, s97
        global_store_dword v3, v6, s[52:53] offset:4
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s27, 8
        s_cbranch_scc1 .Lscored1
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[80:81], v[32:33], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[82:83], v[34:35], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[84:85], v[36:37], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[86:87], v[38:39], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[88:89], v[40:41], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[90:91], v[42:43], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[92:93], v[44:45], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[94:95], v[46:47], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v194, 0
        v_fma_f32 v5, v12, v198, 0
        v_dual_fmac_f32 v4, v9, v195 :: v_dual_fmac_f32 v5, v199, v13
        v_dual_fmac_f32 v4, v10, v196 :: v_dual_fmac_f32 v5, v200, v14
        v_dual_fmac_f32 v4, v11, v197 :: v_dual_fmac_f32 v5, v201, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s82
        global_store_dword v2, v4, s[56:57] offset:64
        s_mov_b32 exec_lo, s90
        global_store_dword v2, v5, s[58:59] offset:64
        s_mov_b32 exec_lo, s98
        global_store_dword v3, v6, s[56:57] offset:4
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s27, 12
        s_cbranch_scc1 .Lscored1
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[96:97], v[32:33], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[98:99], v[34:35], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[100:101], v[36:37], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[102:103], v[38:39], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[104:105], v[40:41], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[106:107], v[42:43], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[108:109], v[44:45], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[110:111], v[46:47], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v202, 0
        v_fma_f32 v5, v12, v206, 0
        v_dual_fmac_f32 v4, v9, v203 :: v_dual_fmac_f32 v5, v207, v13
        v_dual_fmac_f32 v4, v10, v204 :: v_dual_fmac_f32 v5, v208, v14
        v_dual_fmac_f32 v4, v11, v205 :: v_dual_fmac_f32 v5, v209, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s83
        global_store_dword v2, v4, s[60:61] offset:64
        s_mov_b32 exec_lo, s91
        global_store_dword v2, v5, s[62:63] offset:64
        s_mov_b32 exec_lo, s99
        global_store_dword v3, v6, s[60:61] offset:4
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s27, 16
        s_cbranch_scc1 .Lscored1
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[112:113], v[32:33], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[114:115], v[34:35], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[116:117], v[36:37], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[118:119], v[38:39], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[120:121], v[40:41], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[122:123], v[42:43], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[124:125], v[44:45], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[126:127], v[46:47], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v210, 0
        v_fma_f32 v5, v12, v214, 0
        v_dual_fmac_f32 v4, v9, v211 :: v_dual_fmac_f32 v5, v215, v13
        v_dual_fmac_f32 v4, v10, v212 :: v_dual_fmac_f32 v5, v216, v14
        v_dual_fmac_f32 v4, v11, v213 :: v_dual_fmac_f32 v5, v217, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s84
        global_store_dword v2, v4, s[64:65] offset:64
        s_mov_b32 exec_lo, s92
        global_store_dword v2, v5, s[66:67] offset:64
        s_mov_b32 exec_lo, s100
        global_store_dword v3, v6, s[64:65] offset:4
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s27, 20
        s_cbranch_scc1 .Lscored1
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[128:129], v[32:33], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[130:131], v[34:35], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[132:133], v[36:37], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[134:135], v[38:39], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[136:137], v[40:41], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[138:139], v[42:43], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[140:141], v[44:45], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[142:143], v[46:47], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v218, 0
        v_fma_f32 v5, v12, v222, 0
        v_dual_fmac_f32 v4, v9, v219 :: v_dual_fmac_f32 v5, v223, v13
        v_dual_fmac_f32 v4, v10, v220 :: v_dual_fmac_f32 v5, v224, v14
        v_dual_fmac_f32 v4, v11, v221 :: v_dual_fmac_f32 v5, v225, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s85
        global_store_dword v2, v4, s[68:69] offset:64
        s_mov_b32 exec_lo, s93
        global_store_dword v2, v5, s[70:71] offset:64
        s_mov_b32 exec_lo, s101
        global_store_dword v3, v6, s[68:69] offset:4
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s27, 24
        s_cbranch_scc1 .Lscored1
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[144:145], v[32:33], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[146:147], v[34:35], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[148:149], v[36:37], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[150:151], v[38:39], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[152:153], v[40:41], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[154:155], v[42:43], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[156:157], v[44:45], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[158:159], v[46:47], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v226, 0
        v_fma_f32 v5, v12, v230, 0
        v_dual_fmac_f32 v4, v9, v227 :: v_dual_fmac_f32 v5, v231, v13
        v_dual_fmac_f32 v4, v10, v228 :: v_dual_fmac_f32 v5, v232, v14
        v_dual_fmac_f32 v4, v11, v229 :: v_dual_fmac_f32 v5, v233, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s86
        global_store_dword v2, v4, s[72:73] offset:64
        s_mov_b32 exec_lo, s94
        global_store_dword v2, v5, s[74:75] offset:64
        s_mov_b32 exec_lo, s102
        global_store_dword v3, v6, s[72:73] offset:4
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s27, 28
        s_cbranch_scc1 .Lscored1
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[160:161], v[32:33], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[162:163], v[34:35], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[164:165], v[36:37], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[166:167], v[38:39], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[168:169], v[40:41], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[170:171], v[42:43], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[172:173], v[44:45], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[174:175], v[46:47], v[8:15]
        v_dual_max_num_f32 v8, 0, v8 :: v_dual_max_num_f32 v9, 0, v9
        v_dual_max_num_f32 v10, 0, v10 :: v_dual_max_num_f32 v11, 0, v11
        v_dual_max_num_f32 v12, 0, v12 :: v_dual_max_num_f32 v13, 0, v13
        v_dual_max_num_f32 v14, 0, v14 :: v_dual_max_num_f32 v15, 0, v15
        v_fma_f32 v4, v8, v234, 0
        v_fma_f32 v5, v12, v238, 0
        v_dual_fmac_f32 v4, v9, v235 :: v_dual_fmac_f32 v5, v239, v13
        v_dual_fmac_f32 v4, v10, v236 :: v_dual_fmac_f32 v5, v240, v14
        v_dual_fmac_f32 v4, v11, v237 :: v_dual_fmac_f32 v5, v241, v15
        v_max_num_f32_dpp v6, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v7, v5, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v6, v6, v7, vcc_lo
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, s87
        global_store_dword v2, v4, s[76:77] offset:64
        s_mov_b32 exec_lo, s95
        global_store_dword v2, v5, s[78:79] offset:64
        s_mov_b32 exec_lo, s103
        global_store_dword v3, v6, s[76:77] offset:4
        s_mov_b32 exec_lo, -1
.Lscored1:
        s_cmp_eq_u32 s29, 15
        s_cbranch_scc1 .Ldone
        s_mov_b32 m0, s29
        s_movrels_b32 s18, s33
        s_wait_alu 0xfffe
        s_mul_i32 s20, s18, s26
        s_mul_hi_u32 s21, s18, s26
        s_add_u32 s20, s20, s4
        s_addc_u32 s21, s21, s5
        global_load_dwordx4 v[32:35], v1, s[20:21] offset:2048
        global_load_dwordx4 v[36:39], v1, s[20:21] offset:2064
        global_load_dwordx4 v[40:43], v1, s[20:21] offset:2080
        global_load_dwordx4 v[44:47], v1, s[20:21] offset:2096
        s_add_u32 s29, s29, 1
        v_add_nc_u32 v2, 0x80, v2
        v_add_nc_u32 v3, 8, v3
        s_branch .Lblock
.Ldone:
        s_endpgm
