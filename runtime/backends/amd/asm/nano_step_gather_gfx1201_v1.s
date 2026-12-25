// =============================================================================
// File: nano_step_gather_gfx1201_v1.s
// Description: The rows of each Nano expert of a pass, as the records and the token slots of its two products.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_step_gather_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx2 s[20:21], s[0:1], 0x40
        v_and_b32 v0, 0x3ff, v0
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s22, v1
        v_and_b32 v1, 31, v0
        v_lshlrev_b32 v2, 2, v0
        v_mov_b32 v3, 0
        ds_store_b32 v2, v3
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_mul_i32 s23, s16, 10
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // a thread is a pick: v4 the expert's word, v5 the row
        v_cmpx_gt_u32 s23, v0
        global_load_dword v4, v2, s[4:5]
        v_mul_hi_u32 v5, 0x1999999a, v0
        v_lshlrev_b32_e64 v6, v5, 1
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v4, 2, v4
        ds_or_b32 v4, v6
        s_mov_b32 exec_lo, -1
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // a thread is an expert: its rows, how many, and whether it is an own one of some
        ds_load_b32 v7, v2
        v_subrev_nc_u32 v9, s17, v0
        v_cmp_gt_u32 s30, s18, v9
        s_wait_dscnt 0x0
        v_bcnt_u32_b32 v8, v7, 0
        v_cmp_ne_u32 vcc_lo, 0, v7
        s_and_b32 s30, s30, vcc_lo
        v_cndmask_b32_e64 v10, 0, 1, s30
        v_mov_b32 v13, v8
        v_mov_b32 v14, v10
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
        v_mov_b32 v3, s22
        v_lshlrev_b32 v3, 3, v3
        v_readlane_b32 s26, v13, 31
        v_readlane_b32 s27, v14, 31
        v_mov_b32 v16, s26
        v_mov_b32 v17, s27
        s_mov_b32 exec_lo, 1
        ds_store_b64 v3, v[16:17] offset:4096
        s_mov_b32 exec_lo, -1
        v_sub_nc_u32 v13, v13, v8
        v_sub_nc_u32 v14, v14, v10
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // the totals of the waves before this one, and all records
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_lshlrev_b32 v3, 3, v1
        s_mov_b32 exec_lo, 0xffff
        ds_load_b64 v[16:17], v3 offset:4096
        s_mov_b32 exec_lo, -1
        s_wait_dscnt 0x0
        v_cmp_gt_u32 vcc_lo, s22, v1
        v_cndmask_b32 v18, 0, v16, vcc_lo
        v_cndmask_b32 v19, 0, v17, vcc_lo
        v_permlanex16_b32 v3, v17, s24, s25
        v_add_nc_u32 v17, v3, v17
        v_add_nc_u32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v17, v17, v17 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v17, v17, v17 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v3, v18, s24, s25
        v_add_nc_u32 v18, v3, v18
        v_add_nc_u32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v3, v19, s24, s25
        v_add_nc_u32 v19, v3, v19
        v_add_nc_u32_dpp v19, v19, v19 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v19, v19, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_readfirstlane_b32 s28, v17
        v_add_nc_u32 v13, v18, v13
        v_add_nc_u32 v14, v19, v14
        ds_store_b32 v2, v13 offset:2048
        // the records of the own experts
        s_mov_b32 exec_lo, s30
        v_lshlrev_b32 v9, 4, v9
        global_load_dwordx4 v[32:35], v9, s[6:7]
        v_lshlrev_b32 v15, 5, v14
        v_mul_lo_u32 v16, s20, v14
        v_mul_lo_u32 v42, s21, v16
        v_mul_hi_u32 v43, s21, v16
        v_mul_u32_u24 v50, 3072, v13
        v_mov_b32 v51, 0
        v_mov_b32 v44, v16
        v_mov_b32 v45, v8
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        s_wait_loadcnt 0x0
        v_mov_b32 v40, v32
        v_mov_b32 v41, v33
        v_mov_b32 v48, v34
        v_mov_b32 v49, v35
        global_store_dwordx4 v15, v[40:43], s[8:9] offset:0
        global_store_dwordx4 v15, v[44:47], s[8:9] offset:16
        global_store_dwordx4 v15, v[48:51], s[10:11] offset:0
        global_store_dwordx4 v15, v[44:47], s[10:11] offset:16
        // their slots: the rows in ascending order, then none, and no tile where one stays empty
        v_lshlrev_b32 v16, 6, v16
        v_mov_b32 v20, -2
        v_cmp_eq_u32 vcc_lo, 0, v7
        v_ctz_i32_b32 v64, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        s_wait_alu 0xfffd
        v_cndmask_b32 v64, v64, v20, vcc_lo
        v_ctz_i32_b32 v65, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v65, v65, v20, vcc_lo
        v_ctz_i32_b32 v66, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v66, v66, v20, vcc_lo
        v_ctz_i32_b32 v67, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v67, v67, v20, vcc_lo
        v_ctz_i32_b32 v68, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v68, v68, v20, vcc_lo
        v_ctz_i32_b32 v69, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v69, v69, v20, vcc_lo
        v_ctz_i32_b32 v70, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v70, v70, v20, vcc_lo
        v_ctz_i32_b32 v71, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v71, v71, v20, vcc_lo
        v_ctz_i32_b32 v72, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v72, v72, v20, vcc_lo
        v_ctz_i32_b32 v73, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v73, v73, v20, vcc_lo
        v_ctz_i32_b32 v74, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v74, v74, v20, vcc_lo
        v_ctz_i32_b32 v75, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v75, v75, v20, vcc_lo
        v_ctz_i32_b32 v76, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v76, v76, v20, vcc_lo
        v_ctz_i32_b32 v77, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v77, v77, v20, vcc_lo
        v_ctz_i32_b32 v78, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v78, v78, v20, vcc_lo
        v_ctz_i32_b32 v79, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v79, v79, v20, vcc_lo
        global_store_dwordx4 v16, v[64:67], s[12:13] offset:0
        global_store_dwordx4 v16, v[68:71], s[12:13] offset:16
        global_store_dwordx4 v16, v[72:75], s[12:13] offset:32
        global_store_dwordx4 v16, v[76:79], s[12:13] offset:48
        s_cmp_le_u32 s20, 1
        s_cbranch_scc1 .Lslotted
        v_cmp_eq_u32 vcc_lo, 0, v7
        v_ctz_i32_b32 v64, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        s_wait_alu 0xfffd
        v_cndmask_b32 v64, v64, v20, vcc_lo
        v_ctz_i32_b32 v65, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v65, v65, v20, vcc_lo
        v_ctz_i32_b32 v66, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v66, v66, v20, vcc_lo
        v_ctz_i32_b32 v67, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v67, v67, v20, vcc_lo
        v_ctz_i32_b32 v68, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v68, v68, v20, vcc_lo
        v_ctz_i32_b32 v69, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v69, v69, v20, vcc_lo
        v_ctz_i32_b32 v70, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v70, v70, v20, vcc_lo
        v_ctz_i32_b32 v71, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v71, v71, v20, vcc_lo
        v_ctz_i32_b32 v72, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v72, v72, v20, vcc_lo
        v_ctz_i32_b32 v73, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v73, v73, v20, vcc_lo
        v_ctz_i32_b32 v74, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v74, v74, v20, vcc_lo
        v_ctz_i32_b32 v75, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v75, v75, v20, vcc_lo
        v_ctz_i32_b32 v76, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v76, v76, v20, vcc_lo
        v_ctz_i32_b32 v77, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v77, v77, v20, vcc_lo
        v_ctz_i32_b32 v78, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v78, v78, v20, vcc_lo
        v_ctz_i32_b32 v79, v7
        v_add_nc_u32 v21, -1, v7
        v_and_b32 v7, v7, v21
        v_cndmask_b32 v79, v79, v20, vcc_lo
        global_store_dwordx4 v16, v[64:67], s[12:13] offset:64
        global_store_dwordx4 v16, v[68:71], s[12:13] offset:80
        global_store_dwordx4 v16, v[72:75], s[12:13] offset:96
        global_store_dwordx4 v16, v[76:79], s[12:13] offset:112
.Lslotted:
        // a thread is a record behind them: no rows, and slots of no tile
        s_mov_b32 exec_lo, -1
        v_cmp_gt_u32 vcc_lo, s19, v0
        v_cmp_le_u32 s31, s28, v0
        s_and_b32 exec_lo, vcc_lo, s31
        v_lshlrev_b32 v15, 5, v0
        v_mul_lo_u32 v16, s20, v0
        v_lshlrev_b32 v16, 6, v16
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v64, -2
        v_mov_b32 v65, -2
        v_mov_b32 v66, -2
        v_mov_b32 v67, -2
        global_store_dwordx4 v15, v[40:43], s[8:9] offset:0
        global_store_dwordx4 v15, v[40:43], s[8:9] offset:16
        global_store_dwordx4 v15, v[40:43], s[10:11] offset:0
        global_store_dwordx4 v15, v[40:43], s[10:11] offset:16
        global_store_dwordx4 v16, v[64:67], s[12:13] offset:0
        global_store_dwordx4 v16, v[64:67], s[12:13] offset:16
        global_store_dwordx4 v16, v[64:67], s[12:13] offset:32
        global_store_dwordx4 v16, v[64:67], s[12:13] offset:48
        s_cmp_le_u32 s20, 1
        s_cbranch_scc1 .Lempty
        global_store_dwordx4 v16, v[64:67], s[12:13] offset:64
        global_store_dwordx4 v16, v[64:67], s[12:13] offset:80
        global_store_dwordx4 v16, v[64:67], s[12:13] offset:96
        global_store_dwordx4 v16, v[64:67], s[12:13] offset:112
.Lempty:
        s_mov_b32 exec_lo, -1
        s_cmp_eq_u64 s[14:15], 0
        s_cbranch_scc1 .Ldone
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // a thread is a pick again: its place is behind the rows of its expert before its own
        v_cmpx_gt_u32 s23, v0
        ds_load_b32 v20, v4 offset:2048
        ds_load_b32 v21, v4
        v_bfm_b32 v22, v5, 0
        s_wait_dscnt 0x0
        v_and_b32 v21, v21, v22
        v_bcnt_u32_b32 v20, v21, v20
        global_store_dword v2, v20, s[14:15]
.Ldone:
        s_endpgm
