// =============================================================================
// File: nano_sparse_select_gfx1201_v1.s
// Description: The 2,048 visible positions of a Nano row with the largest index scores, as a list for each of two cards.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sparse_select_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx4 s[48:51], s[0:1], 0x40
        v_and_b32 v0, 0x3ff, v0
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s29, v1
        v_lshlrev_b32 v3, 4, v0
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        ds_store_b128 v3, v[8:11]
        v_and_b32 v0, 31, v0
        v_mov_b32 v6, 1
        v_sub_nc_u32 v7, 31, v0
        v_lshlrev_b32 v7, 2, v7
        s_lshl_b32 s30, ttmp9, 2
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_load_dword s23, s[6:7], s30
        s_mul_i32 s31, ttmp9, s50
        s_add_u32 s48, s48, s31
        s_addc_u32 s49, s49, 0
        s_load_dwordx2 s[52:53], s[48:49], 0x8
        s_and_b32 s54, s19, 0xffff
        s_lshr_b32 s55, s19, 16
        s_mul_i32 s31, ttmp9, s18
        s_lshl_b32 s31, s31, 2
        s_add_u32 s4, s4, s31
        s_addc_u32 s5, s5, 0
        s_mov_b32 s26, 0
        s_mov_b32 s27, 0
        s_mov_b32 s28, 2048
        s_wait_kmcnt 0x0
        s_add_u32 s32, s23, 127
        s_lshr_b32 s32, s32, 7
        s_add_u32 s33, s32, 15
        s_lshr_b32 s33, s33, 4
        s_mul_i32 s20, s29, s33
        s_add_u32 s21, s20, s33
        s_min_u32 s21, s21, s32
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        s_cmp_le_u32 s23, 2048
        s_cbranch_scc1 .Lchosen
        s_mov_b32 s22, s20
        s_cmp_ge_u32 s22, s21
        s_cbranch_scc1 .Lround0_done
.Lround0:
        s_lshl_b32 s40, s22, 7
        s_wait_alu 0xfffe
        v_or_b32 v2, s40, v0
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v8, v3, s[4:5] offset:0
        global_load_dword v9, v3, s[4:5] offset:128
        global_load_dword v10, v3, s[4:5] offset:256
        global_load_dword v11, v3, s[4:5] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmpx_gt_u32 s23, v2
        v_bfe_u32 v5, v8, 24, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:0
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_bfe_u32 v5, v9, 24, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:0
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_bfe_u32 v5, v10, 24, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:0
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_bfe_u32 v5, v11, 24, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:0
        s_mov_b32 exec_lo, -1
        s_add_u32 s22, s22, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s22, s21
        s_cbranch_scc1 .Lround0
.Lround0_done:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        s_mov_b32 s41, 0
        ds_load_b32 v8, v7 offset:896
        ds_load_b32 v9, v7 offset:768
        ds_load_b32 v10, v7 offset:640
        ds_load_b32 v11, v7 offset:512
        ds_load_b32 v12, v7 offset:384
        ds_load_b32 v13, v7 offset:256
        ds_load_b32 v14, v7 offset:128
        ds_load_b32 v15, v7 offset:0
        s_wait_dscnt 0x0
        v_mov_b32 v4, v8
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound0_0
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v9
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound0_1
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v10
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound0_2
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v11
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound0_3
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v12
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound0_4
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v13
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound0_5
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v14
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound0_6
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v15
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound0_7
        v_readlane_b32 s41, v4, 31
        s_endpgm
.Lfound0_0:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v8, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 255, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 24
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken0
.Lfound0_1:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v9, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 223, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 24
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken0
.Lfound0_2:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v10, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 191, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 24
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken0
.Lfound0_3:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v11, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 159, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 24
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken0
.Lfound0_4:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v12, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 127, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 24
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken0
.Lfound0_5:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v13, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 95, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 24
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken0
.Lfound0_6:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v14, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 63, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 24
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken0
.Lfound0_7:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v15, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 31, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 24
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken0
.Ltaken0:
        s_mov_b32 s22, s20
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s22, s21
        s_cbranch_scc1 .Lround1_done
.Lround1:
        s_lshl_b32 s40, s22, 7
        s_wait_alu 0xfffe
        v_or_b32 v2, s40, v0
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v8, v3, s[4:5] offset:0
        global_load_dword v9, v3, s[4:5] offset:128
        global_load_dword v10, v3, s[4:5] offset:256
        global_load_dword v11, v3, s[4:5] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v5, s26, v8
        v_cmpx_gt_u32 0x1000000, v5
        v_bfe_u32 v5, v8, 16, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:1024
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v5, s26, v9
        v_cmpx_gt_u32 0x1000000, v5
        v_bfe_u32 v5, v9, 16, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:1024
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v5, s26, v10
        v_cmpx_gt_u32 0x1000000, v5
        v_bfe_u32 v5, v10, 16, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:1024
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v5, s26, v11
        v_cmpx_gt_u32 0x1000000, v5
        v_bfe_u32 v5, v11, 16, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:1024
        s_mov_b32 exec_lo, -1
        s_add_u32 s22, s22, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s22, s21
        s_cbranch_scc1 .Lround1
.Lround1_done:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        s_mov_b32 s41, 0
        ds_load_b32 v8, v7 offset:1920
        ds_load_b32 v9, v7 offset:1792
        ds_load_b32 v10, v7 offset:1664
        ds_load_b32 v11, v7 offset:1536
        ds_load_b32 v12, v7 offset:1408
        ds_load_b32 v13, v7 offset:1280
        ds_load_b32 v14, v7 offset:1152
        ds_load_b32 v15, v7 offset:1024
        s_wait_dscnt 0x0
        v_mov_b32 v4, v8
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound1_0
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v9
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound1_1
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v10
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound1_2
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v11
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound1_3
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v12
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound1_4
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v13
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound1_5
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v14
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound1_6
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v15
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound1_7
        v_readlane_b32 s41, v4, 31
        s_endpgm
.Lfound1_0:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v8, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 255, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken1
.Lfound1_1:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v9, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 223, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken1
.Lfound1_2:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v10, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 191, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken1
.Lfound1_3:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v11, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 159, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken1
.Lfound1_4:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v12, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 127, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken1
.Lfound1_5:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v13, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 95, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken1
.Lfound1_6:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v14, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 63, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken1
.Lfound1_7:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v15, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 31, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken1
.Ltaken1:
        s_mov_b32 s22, s20
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s22, s21
        s_cbranch_scc1 .Lround2_done
.Lround2:
        s_lshl_b32 s40, s22, 7
        s_wait_alu 0xfffe
        v_or_b32 v2, s40, v0
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v8, v3, s[4:5] offset:0
        global_load_dword v9, v3, s[4:5] offset:128
        global_load_dword v10, v3, s[4:5] offset:256
        global_load_dword v11, v3, s[4:5] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v5, s26, v8
        v_cmpx_gt_u32 0x10000, v5
        v_bfe_u32 v5, v8, 8, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:2048
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v5, s26, v9
        v_cmpx_gt_u32 0x10000, v5
        v_bfe_u32 v5, v9, 8, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:2048
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v5, s26, v10
        v_cmpx_gt_u32 0x10000, v5
        v_bfe_u32 v5, v10, 8, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:2048
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v5, s26, v11
        v_cmpx_gt_u32 0x10000, v5
        v_bfe_u32 v5, v11, 8, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:2048
        s_mov_b32 exec_lo, -1
        s_add_u32 s22, s22, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s22, s21
        s_cbranch_scc1 .Lround2
.Lround2_done:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        s_mov_b32 s41, 0
        ds_load_b32 v8, v7 offset:2944
        ds_load_b32 v9, v7 offset:2816
        ds_load_b32 v10, v7 offset:2688
        ds_load_b32 v11, v7 offset:2560
        ds_load_b32 v12, v7 offset:2432
        ds_load_b32 v13, v7 offset:2304
        ds_load_b32 v14, v7 offset:2176
        ds_load_b32 v15, v7 offset:2048
        s_wait_dscnt 0x0
        v_mov_b32 v4, v8
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound2_0
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v9
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound2_1
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v10
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound2_2
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v11
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound2_3
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v12
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound2_4
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v13
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound2_5
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v14
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound2_6
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v15
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound2_7
        v_readlane_b32 s41, v4, 31
        s_endpgm
.Lfound2_0:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v8, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 255, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken2
.Lfound2_1:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v9, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 223, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken2
.Lfound2_2:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v10, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 191, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken2
.Lfound2_3:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v11, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 159, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken2
.Lfound2_4:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v12, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 127, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken2
.Lfound2_5:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v13, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 95, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken2
.Lfound2_6:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v14, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 63, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken2
.Lfound2_7:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v15, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 31, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken2
.Ltaken2:
        s_mov_b32 s22, s20
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s22, s21
        s_cbranch_scc1 .Lround3_done
.Lround3:
        s_lshl_b32 s40, s22, 7
        s_wait_alu 0xfffe
        v_or_b32 v2, s40, v0
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v8, v3, s[4:5] offset:0
        global_load_dword v9, v3, s[4:5] offset:128
        global_load_dword v10, v3, s[4:5] offset:256
        global_load_dword v11, v3, s[4:5] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v5, s26, v8
        v_cmpx_gt_u32 0x100, v5
        v_bfe_u32 v5, v8, 0, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:3072
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v5, s26, v9
        v_cmpx_gt_u32 0x100, v5
        v_bfe_u32 v5, v9, 0, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:3072
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v5, s26, v10
        v_cmpx_gt_u32 0x100, v5
        v_bfe_u32 v5, v10, 0, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:3072
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v5, s26, v11
        v_cmpx_gt_u32 0x100, v5
        v_bfe_u32 v5, v11, 0, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:3072
        s_mov_b32 exec_lo, -1
        s_add_u32 s22, s22, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s22, s21
        s_cbranch_scc1 .Lround3
.Lround3_done:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        s_mov_b32 s41, 0
        ds_load_b32 v8, v7 offset:3968
        ds_load_b32 v9, v7 offset:3840
        ds_load_b32 v10, v7 offset:3712
        ds_load_b32 v11, v7 offset:3584
        ds_load_b32 v12, v7 offset:3456
        ds_load_b32 v13, v7 offset:3328
        ds_load_b32 v14, v7 offset:3200
        ds_load_b32 v15, v7 offset:3072
        s_wait_dscnt 0x0
        v_mov_b32 v4, v8
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound3_0
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v9
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound3_1
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v10
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound3_2
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v11
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound3_3
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v12
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound3_4
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v13
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound3_5
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v14
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound3_6
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v15
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound3_7
        v_readlane_b32 s41, v4, 31
        s_endpgm
.Lfound3_0:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v8, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 255, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken3
.Lfound3_1:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v9, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 223, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken3
.Lfound3_2:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v10, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 191, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken3
.Lfound3_3:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v11, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 159, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken3
.Lfound3_4:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v12, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 127, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken3
.Lfound3_5:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v13, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 95, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken3
.Lfound3_6:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v14, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 63, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken3
.Lfound3_7:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v15, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 31, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, s43
        s_branch .Ltaken3
.Ltaken3:
        // s45 the positions at the threshold: where all of them are kept, no place decides
        s_cmp_eq_u32 s45, s28
        s_cbranch_scc1 .Lchosen
        s_mov_b32 s22, s20
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s22, s21
        s_cbranch_scc1 .Lround4_done
.Lround4:
        s_lshl_b32 s40, s22, 7
        s_wait_alu 0xfffe
        v_or_b32 v2, s40, v0
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v8, v3, s[4:5] offset:0
        global_load_dword v9, v3, s[4:5] offset:128
        global_load_dword v10, v3, s[4:5] offset:256
        global_load_dword v11, v3, s[4:5] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmpx_gt_u32 s23, v2
        v_cmpx_eq_u32 s26, v8
        v_xor_b32 v4, 0xffffff, v2
        v_bfe_u32 v5, v4, 16, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:4096
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_cmpx_eq_u32 s26, v9
        v_xor_b32 v4, 0xffffff, v2
        v_bfe_u32 v5, v4, 16, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:4096
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_cmpx_eq_u32 s26, v10
        v_xor_b32 v4, 0xffffff, v2
        v_bfe_u32 v5, v4, 16, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:4096
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_cmpx_eq_u32 s26, v11
        v_xor_b32 v4, 0xffffff, v2
        v_bfe_u32 v5, v4, 16, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:4096
        s_mov_b32 exec_lo, -1
        s_add_u32 s22, s22, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s22, s21
        s_cbranch_scc1 .Lround4
.Lround4_done:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        s_mov_b32 s41, 0
        ds_load_b32 v8, v7 offset:4992
        ds_load_b32 v9, v7 offset:4864
        ds_load_b32 v10, v7 offset:4736
        ds_load_b32 v11, v7 offset:4608
        ds_load_b32 v12, v7 offset:4480
        ds_load_b32 v13, v7 offset:4352
        ds_load_b32 v14, v7 offset:4224
        ds_load_b32 v15, v7 offset:4096
        s_wait_dscnt 0x0
        v_mov_b32 v4, v8
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound4_0
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v9
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound4_1
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v10
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound4_2
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v11
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound4_3
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v12
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound4_4
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v13
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound4_5
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v14
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound4_6
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v15
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound4_7
        v_readlane_b32 s41, v4, 31
        s_endpgm
.Lfound4_0:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v8, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 255, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken4
.Lfound4_1:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v9, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 223, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken4
.Lfound4_2:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v10, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 191, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken4
.Lfound4_3:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v11, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 159, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken4
.Lfound4_4:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v12, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 127, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken4
.Lfound4_5:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v13, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 95, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken4
.Lfound4_6:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v14, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 63, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken4
.Lfound4_7:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v15, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 31, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 16
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken4
.Ltaken4:
        s_mov_b32 s22, s20
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s22, s21
        s_cbranch_scc1 .Lround5_done
.Lround5:
        s_lshl_b32 s40, s22, 7
        s_wait_alu 0xfffe
        v_or_b32 v2, s40, v0
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v8, v3, s[4:5] offset:0
        global_load_dword v9, v3, s[4:5] offset:128
        global_load_dword v10, v3, s[4:5] offset:256
        global_load_dword v11, v3, s[4:5] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmpx_gt_u32 s23, v2
        v_cmpx_eq_u32 s26, v8
        v_xor_b32 v4, 0xffffff, v2
        v_xor_b32 v5, s27, v4
        v_cmpx_gt_u32 0x10000, v5
        v_bfe_u32 v5, v4, 8, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:5120
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_cmpx_eq_u32 s26, v9
        v_xor_b32 v4, 0xffffff, v2
        v_xor_b32 v5, s27, v4
        v_cmpx_gt_u32 0x10000, v5
        v_bfe_u32 v5, v4, 8, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:5120
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_cmpx_eq_u32 s26, v10
        v_xor_b32 v4, 0xffffff, v2
        v_xor_b32 v5, s27, v4
        v_cmpx_gt_u32 0x10000, v5
        v_bfe_u32 v5, v4, 8, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:5120
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_cmpx_eq_u32 s26, v11
        v_xor_b32 v4, 0xffffff, v2
        v_xor_b32 v5, s27, v4
        v_cmpx_gt_u32 0x10000, v5
        v_bfe_u32 v5, v4, 8, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:5120
        s_mov_b32 exec_lo, -1
        s_add_u32 s22, s22, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s22, s21
        s_cbranch_scc1 .Lround5
.Lround5_done:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        s_mov_b32 s41, 0
        ds_load_b32 v8, v7 offset:6016
        ds_load_b32 v9, v7 offset:5888
        ds_load_b32 v10, v7 offset:5760
        ds_load_b32 v11, v7 offset:5632
        ds_load_b32 v12, v7 offset:5504
        ds_load_b32 v13, v7 offset:5376
        ds_load_b32 v14, v7 offset:5248
        ds_load_b32 v15, v7 offset:5120
        s_wait_dscnt 0x0
        v_mov_b32 v4, v8
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound5_0
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v9
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound5_1
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v10
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound5_2
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v11
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound5_3
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v12
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound5_4
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v13
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound5_5
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v14
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound5_6
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v15
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound5_7
        v_readlane_b32 s41, v4, 31
        s_endpgm
.Lfound5_0:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v8, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 255, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken5
.Lfound5_1:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v9, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 223, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken5
.Lfound5_2:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v10, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 191, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken5
.Lfound5_3:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v11, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 159, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken5
.Lfound5_4:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v12, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 127, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken5
.Lfound5_5:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v13, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 95, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken5
.Lfound5_6:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v14, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 63, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken5
.Lfound5_7:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v15, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 31, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 8
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken5
.Ltaken5:
        s_mov_b32 s22, s20
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s22, s21
        s_cbranch_scc1 .Lround6_done
.Lround6:
        s_lshl_b32 s40, s22, 7
        s_wait_alu 0xfffe
        v_or_b32 v2, s40, v0
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v8, v3, s[4:5] offset:0
        global_load_dword v9, v3, s[4:5] offset:128
        global_load_dword v10, v3, s[4:5] offset:256
        global_load_dword v11, v3, s[4:5] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmpx_gt_u32 s23, v2
        v_cmpx_eq_u32 s26, v8
        v_xor_b32 v4, 0xffffff, v2
        v_xor_b32 v5, s27, v4
        v_cmpx_gt_u32 0x100, v5
        v_bfe_u32 v5, v4, 0, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:6144
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_cmpx_eq_u32 s26, v9
        v_xor_b32 v4, 0xffffff, v2
        v_xor_b32 v5, s27, v4
        v_cmpx_gt_u32 0x100, v5
        v_bfe_u32 v5, v4, 0, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:6144
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_cmpx_eq_u32 s26, v10
        v_xor_b32 v4, 0xffffff, v2
        v_xor_b32 v5, s27, v4
        v_cmpx_gt_u32 0x100, v5
        v_bfe_u32 v5, v4, 0, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:6144
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_cmpx_eq_u32 s26, v11
        v_xor_b32 v4, 0xffffff, v2
        v_xor_b32 v5, s27, v4
        v_cmpx_gt_u32 0x100, v5
        v_bfe_u32 v5, v4, 0, 8
        v_lshlrev_b32 v5, 2, v5
        ds_add_u32 v5, v6 offset:6144
        s_mov_b32 exec_lo, -1
        s_add_u32 s22, s22, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s22, s21
        s_cbranch_scc1 .Lround6
.Lround6_done:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        s_mov_b32 s41, 0
        ds_load_b32 v8, v7 offset:7040
        ds_load_b32 v9, v7 offset:6912
        ds_load_b32 v10, v7 offset:6784
        ds_load_b32 v11, v7 offset:6656
        ds_load_b32 v12, v7 offset:6528
        ds_load_b32 v13, v7 offset:6400
        ds_load_b32 v14, v7 offset:6272
        ds_load_b32 v15, v7 offset:6144
        s_wait_dscnt 0x0
        v_mov_b32 v4, v8
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound6_0
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v9
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound6_1
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v10
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound6_2
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v11
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound6_3
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v12
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound6_4
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v13
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound6_5
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v14
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound6_6
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v15
        v_add_nc_u32_dpp v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_nc_u32_dpp v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s42, v4, 15
        s_mov_b32 exec_lo, 0xffff0000
        s_wait_alu 0xf1ff
        v_add_nc_u32 v4, s42, v4
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lfound6_7
        v_readlane_b32 s41, v4, 31
        s_endpgm
.Lfound6_0:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v8, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 255, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken6
.Lfound6_1:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v9, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 223, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken6
.Lfound6_2:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v10, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 191, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken6
.Lfound6_3:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v11, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 159, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken6
.Lfound6_4:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v12, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 127, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken6
.Lfound6_5:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v13, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 95, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken6
.Lfound6_6:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v14, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 63, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken6
.Lfound6_7:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v15, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_sub_u32 s43, 31, s43
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, 0
        s_wait_alu 0xfffe
        s_or_b32 s27, s27, s43
        s_branch .Ltaken6
.Ltaken6:
.Lchosen:
        // s34 and s35 how many the wave keeps for each card, then how many the waves before it do
        s_mov_b32 s34, 0
        s_mov_b32 s35, 0
        s_mov_b32 s36, 0
        s_mov_b32 s22, s20
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s22, s21
        s_cbranch_scc1 .Lcount_done
.Lcount:
        s_lshl_b32 s40, s22, 7
        s_wait_alu 0xfffe
        v_or_b32 v2, s40, v0
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v8, v3, s[4:5] offset:0
        global_load_dword v9, v3, s[4:5] offset:128
        global_load_dword v10, v3, s[4:5] offset:256
        global_load_dword v11, v3, s[4:5] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v4, 0xffffff, v2
        v_cmp_eq_u32 s47, s26, v8
        v_cmp_le_u32 vcc_lo, s27, v4
        s_and_b32 s47, s47, vcc_lo
        v_cmp_lt_u32 vcc_lo, s26, v8
        s_or_b32 s46, s47, vcc_lo
        v_cmp_eq_u32 vcc_lo, -1, v8
        s_or_b32 s36, s36, vcc_lo
        s_and_b32 s47, s46, 0xffff
        s_bcnt1_i32_b32 s47, s47
        s_add_u32 s34, s34, s47
        s_lshr_b32 s47, s46, 16
        s_bcnt1_i32_b32 s47, s47
        s_add_u32 s35, s35, s47
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v4, 0xffffff, v2
        v_cmp_eq_u32 s47, s26, v9
        v_cmp_le_u32 vcc_lo, s27, v4
        s_and_b32 s47, s47, vcc_lo
        v_cmp_lt_u32 vcc_lo, s26, v9
        s_or_b32 s46, s47, vcc_lo
        v_cmp_eq_u32 vcc_lo, -1, v9
        s_or_b32 s36, s36, vcc_lo
        s_and_b32 s47, s46, 0xffff
        s_bcnt1_i32_b32 s47, s47
        s_add_u32 s34, s34, s47
        s_lshr_b32 s47, s46, 16
        s_bcnt1_i32_b32 s47, s47
        s_add_u32 s35, s35, s47
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v4, 0xffffff, v2
        v_cmp_eq_u32 s47, s26, v10
        v_cmp_le_u32 vcc_lo, s27, v4
        s_and_b32 s47, s47, vcc_lo
        v_cmp_lt_u32 vcc_lo, s26, v10
        s_or_b32 s46, s47, vcc_lo
        v_cmp_eq_u32 vcc_lo, -1, v10
        s_or_b32 s36, s36, vcc_lo
        s_and_b32 s47, s46, 0xffff
        s_bcnt1_i32_b32 s47, s47
        s_add_u32 s34, s34, s47
        s_lshr_b32 s47, s46, 16
        s_bcnt1_i32_b32 s47, s47
        s_add_u32 s35, s35, s47
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v4, 0xffffff, v2
        v_cmp_eq_u32 s47, s26, v11
        v_cmp_le_u32 vcc_lo, s27, v4
        s_and_b32 s47, s47, vcc_lo
        v_cmp_lt_u32 vcc_lo, s26, v11
        s_or_b32 s46, s47, vcc_lo
        v_cmp_eq_u32 vcc_lo, -1, v11
        s_or_b32 s36, s36, vcc_lo
        s_and_b32 s47, s46, 0xffff
        s_bcnt1_i32_b32 s47, s47
        s_add_u32 s34, s34, s47
        s_lshr_b32 s47, s46, 16
        s_bcnt1_i32_b32 s47, s47
        s_add_u32 s35, s35, s47
        s_mov_b32 exec_lo, -1
        s_add_u32 s22, s22, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s22, s21
        s_cbranch_scc1 .Lcount
.Lcount_done:
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lsound
        s_cmp_le_u32 s23, 2048
        s_cbranch_scc1 .Lsound
        s_mov_b32 exec_lo, 1
        v_mov_b32 v4, s30
        global_store_dword v4, v6, s[16:17]
        s_mov_b32 exec_lo, -1
.Lsound:
        s_mov_b32 exec_lo, 1
        v_mov_b32 v3, s29
        v_lshlrev_b32 v3, 3, v3
        v_mov_b32 v4, s34
        v_mov_b32 v5, s35
        ds_store_b64 v3, v[4:5] offset:7168
        s_mov_b32 exec_lo, -1
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        s_mov_b32 exec_lo, 0xffff
        v_lshlrev_b32 v3, 3, v0
        ds_load_b64 v[8:9], v3 offset:7168
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, -1
        v_cmp_gt_u32 vcc_lo, 16, v0
        v_cndmask_b32 v8, 0, v8, vcc_lo
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_cmp_gt_u32 vcc_lo, s29, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, 0, v8, vcc_lo
        v_cndmask_b32 v11, 0, v9, vcc_lo
        v_permlanex16_b32 v4, v8, s24, s25
        v_add_nc_u32 v8, v4, v8
        v_add_nc_u32_dpp v8, v8, v8 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v8, v8, v8 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v8, v8, v8 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v4, v9, s24, s25
        v_add_nc_u32 v9, v4, v9
        v_add_nc_u32_dpp v9, v9, v9 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v9, v9, v9 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v9, v9, v9 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v9, v9, v9 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v4, v10, s24, s25
        v_add_nc_u32 v10, v4, v10
        v_add_nc_u32_dpp v10, v10, v10 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v10, v10, v10 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v10, v10, v10 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v10, v10, v10 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v4, v11, s24, s25
        v_add_nc_u32 v11, v4, v11
        v_add_nc_u32_dpp v11, v11, v11 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v11, v11, v11 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v11, v11, v11 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v11, v11, v11 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_readfirstlane_b32 s34, v10
        v_readfirstlane_b32 s35, v11
        s_cmp_lg_u32 s29, 0
        s_cbranch_scc1 .Lcounted
        s_mov_b32 exec_lo, 1
        v_mov_b32 v3, s30
        global_store_dword v3, v8, s[12:13]
        global_store_dword v3, v9, s[14:15]
        s_mov_b32 exec_lo, -1
.Lcounted:
        s_mul_i32 s31, ttmp9, 8192
        s_wait_alu 0xfffe
        s_add_u32 s8, s8, s31
        s_addc_u32 s9, s9, 0
        s_add_u32 s10, s10, s31
        s_addc_u32 s11, s11, 0
        s_mov_b32 s22, s20
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s22, s21
        s_cbranch_scc1 .Llist_done
.Llist:
        s_lshl_b32 s40, s22, 7
        s_wait_alu 0xfffe
        v_or_b32 v2, s40, v0
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v8, v3, s[4:5] offset:0
        global_load_dword v9, v3, s[4:5] offset:128
        global_load_dword v10, v3, s[4:5] offset:256
        global_load_dword v11, v3, s[4:5] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmpx_gt_u32 s23, v2
        s_lshl_b32 s47, s22, 4
        s_load_dwordx4 s[56:59], s[52:53], s47
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_xor_b32 v4, 0xffffff, v2
        v_cmp_eq_u32 s47, s26, v8
        v_cmp_le_u32 vcc_lo, s27, v4
        s_and_b32 s47, s47, vcc_lo
        v_cmp_lt_u32 vcc_lo, s26, v8
        s_or_b32 s46, s47, vcc_lo
        v_and_b32 v7, 15, v2
        s_mul_i32 s60, s56, s54
        s_mul_i32 s61, s56, s55
        s_and_b32 exec_lo, s46, 0xffff
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s60, v7
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v5, exec_lo, s34
        v_lshlrev_b32 v5, 2, v5
        global_store_dword v5, v4, s[8:9]
        s_bcnt1_i32_b32 s47, exec_lo
        s_add_u32 s34, s34, s47
        s_and_b32 exec_lo, s46, 0xffff0000
        v_add_nc_u32 v4, s61, v7
        v_mbcnt_lo_u32_b32 v5, exec_lo, s35
        v_lshlrev_b32 v5, 2, v5
        global_store_dword v5, v4, s[10:11]
        s_bcnt1_i32_b32 s47, exec_lo
        s_add_u32 s35, s35, s47
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v4, 0xffffff, v2
        v_cmp_eq_u32 s47, s26, v9
        v_cmp_le_u32 vcc_lo, s27, v4
        s_and_b32 s47, s47, vcc_lo
        v_cmp_lt_u32 vcc_lo, s26, v9
        s_or_b32 s46, s47, vcc_lo
        v_and_b32 v7, 15, v2
        s_mul_i32 s60, s57, s54
        s_mul_i32 s61, s57, s55
        s_and_b32 exec_lo, s46, 0xffff
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s60, v7
        v_mbcnt_lo_u32_b32 v5, exec_lo, s34
        v_lshlrev_b32 v5, 2, v5
        global_store_dword v5, v4, s[8:9]
        s_bcnt1_i32_b32 s47, exec_lo
        s_add_u32 s34, s34, s47
        s_and_b32 exec_lo, s46, 0xffff0000
        v_add_nc_u32 v4, s61, v7
        v_mbcnt_lo_u32_b32 v5, exec_lo, s35
        v_lshlrev_b32 v5, 2, v5
        global_store_dword v5, v4, s[10:11]
        s_bcnt1_i32_b32 s47, exec_lo
        s_add_u32 s35, s35, s47
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v4, 0xffffff, v2
        v_cmp_eq_u32 s47, s26, v10
        v_cmp_le_u32 vcc_lo, s27, v4
        s_and_b32 s47, s47, vcc_lo
        v_cmp_lt_u32 vcc_lo, s26, v10
        s_or_b32 s46, s47, vcc_lo
        v_and_b32 v7, 15, v2
        s_mul_i32 s60, s58, s54
        s_mul_i32 s61, s58, s55
        s_and_b32 exec_lo, s46, 0xffff
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s60, v7
        v_mbcnt_lo_u32_b32 v5, exec_lo, s34
        v_lshlrev_b32 v5, 2, v5
        global_store_dword v5, v4, s[8:9]
        s_bcnt1_i32_b32 s47, exec_lo
        s_add_u32 s34, s34, s47
        s_and_b32 exec_lo, s46, 0xffff0000
        v_add_nc_u32 v4, s61, v7
        v_mbcnt_lo_u32_b32 v5, exec_lo, s35
        v_lshlrev_b32 v5, 2, v5
        global_store_dword v5, v4, s[10:11]
        s_bcnt1_i32_b32 s47, exec_lo
        s_add_u32 s35, s35, s47
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v2, 32, v2
        v_cmpx_gt_u32 s23, v2
        v_xor_b32 v4, 0xffffff, v2
        v_cmp_eq_u32 s47, s26, v11
        v_cmp_le_u32 vcc_lo, s27, v4
        s_and_b32 s47, s47, vcc_lo
        v_cmp_lt_u32 vcc_lo, s26, v11
        s_or_b32 s46, s47, vcc_lo
        v_and_b32 v7, 15, v2
        s_mul_i32 s60, s59, s54
        s_mul_i32 s61, s59, s55
        s_and_b32 exec_lo, s46, 0xffff
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s60, v7
        v_mbcnt_lo_u32_b32 v5, exec_lo, s34
        v_lshlrev_b32 v5, 2, v5
        global_store_dword v5, v4, s[8:9]
        s_bcnt1_i32_b32 s47, exec_lo
        s_add_u32 s34, s34, s47
        s_and_b32 exec_lo, s46, 0xffff0000
        v_add_nc_u32 v4, s61, v7
        v_mbcnt_lo_u32_b32 v5, exec_lo, s35
        v_lshlrev_b32 v5, 2, v5
        global_store_dword v5, v4, s[10:11]
        s_bcnt1_i32_b32 s47, exec_lo
        s_add_u32 s35, s35, s47
        s_mov_b32 exec_lo, -1
        s_add_u32 s22, s22, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s22, s21
        s_cbranch_scc1 .Llist
.Llist_done:
        s_endpgm
