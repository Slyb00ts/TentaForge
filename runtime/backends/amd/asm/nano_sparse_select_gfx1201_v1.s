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
        v_lshlrev_b32 v4, 4, v0
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        v_mov_b32 v16, -1
        v_mov_b32 v17, -1
        v_mov_b32 v18, -1
        v_mov_b32 v19, -1
        ds_store_b128 v4, v[12:15]
        ds_store_b128 v4, v[16:19] offset:8848
        v_cmpx_gt_u32 41, v0
        ds_store_b128 v4, v[12:15] offset:8192
        s_mov_b32 exec_lo, -1
        v_cmpx_gt_u32 32, v0
        ds_store_b128 v4, v[16:19] offset:17040
        s_mov_b32 exec_lo, -1
        v_and_b32 v0, 31, v0
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        v_mov_b32 v3, 1
        v_lshlrev_b32 v10, 2, v0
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
        s_lshr_b32 s31, s18, 4
        s_add_u32 s31, s31, s18
        s_mul_i32 s31, s31, ttmp9
        s_lshl_b32 s31, s31, 2
        s_add_u32 s4, s4, s31
        s_addc_u32 s5, s5, 0
        s_mov_b32 s57, -1
        s_mov_b32 s28, 2048
        s_wait_kmcnt 0x0
        s_lshr_b32 s22, s23, 4
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        s_cmp_gt_u32 s22, 2048
        s_cbranch_scc1 .Lmany
        // s56 the tiles the row reads: here all it sees
        s_add_u32 s56, s23, 15
        s_lshr_b32 s56, s56, 4
        s_lshl_b32 s31, s29, 5
        v_or_b32 v4, s31, v0
        v_cmpx_gt_u32 s56, v4
        v_lshlrev_b32 v5, 2, v4
        ds_store_b32 v5, v4 offset:8848
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 512, v4
        s_cmp_le_u32 s56, 512
        s_cbranch_scc1 .Lnamed
        v_cmpx_gt_u32 s56, v4
        v_lshlrev_b32 v5, 2, v4
        ds_store_b32 v5, v4 offset:8848
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 512, v4
        v_cmpx_gt_u32 s56, v4
        v_lshlrev_b32 v5, 2, v4
        ds_store_b32 v5, v4 offset:8848
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 512, v4
        v_cmpx_gt_u32 s56, v4
        v_lshlrev_b32 v5, 2, v4
        ds_store_b32 v5, v4 offset:8848
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 512, v4
        v_cmpx_gt_u32 s56, v4
        v_lshlrev_b32 v5, 2, v4
        ds_store_b32 v5, v4 offset:8848
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 512, v4
        s_branch .Lnamed
.Lmany:
        // the whole tiles with the largest scores at their top
        s_lshl_b32 s31, s18, 2
        s_add_u32 s58, s4, s31
        s_addc_u32 s59, s5, 0
        s_mov_b32 s61, 0
        s_mov_b32 s62, 0
.Lwalk:
        s_wait_alu 0xfffe
        s_sub_u32 s68, s61, s62
        s_wait_alu 0xfffe
        s_sub_u32 s63, s22, s68
        s_wait_alu 0xfffe
        s_min_u32 s63, s63, 16384
        s_wait_alu 0xfffe
        s_add_u32 s32, s63, 2047
        s_wait_alu 0xfffe
        s_lshr_b32 s32, s32, 11
        s_wait_alu 0xfffe
        s_lshl_b32 s32, s32, 2
        s_wait_alu 0xfffe
        s_mul_i32 s33, s29, s32
        s_wait_alu 0xfffe
        s_lshl_b32 s33, s33, 5
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s33, v0
        v_add_nc_u32 v6, s68, v5
        v_add_nc_u32 v76, 0, v6
        v_add_nc_u32 v77, 32, v76
        v_add_nc_u32 v78, 32, v77
        v_add_nc_u32 v79, 32, v78
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Ltiles
        v_add_nc_u32 v80, 32, v79
        v_add_nc_u32 v81, 32, v80
        v_add_nc_u32 v82, 32, v81
        v_add_nc_u32 v83, 32, v82
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Ltiles
        v_add_nc_u32 v84, 32, v83
        v_add_nc_u32 v85, 32, v84
        v_add_nc_u32 v86, 32, v85
        v_add_nc_u32 v87, 32, v86
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Ltiles
        v_add_nc_u32 v88, 32, v87
        v_add_nc_u32 v89, 32, v88
        v_add_nc_u32 v90, 32, v89
        v_add_nc_u32 v91, 32, v90
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Ltiles
        v_add_nc_u32 v92, 32, v91
        v_add_nc_u32 v93, 32, v92
        v_add_nc_u32 v94, 32, v93
        v_add_nc_u32 v95, 32, v94
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Ltiles
        v_add_nc_u32 v96, 32, v95
        v_add_nc_u32 v97, 32, v96
        v_add_nc_u32 v98, 32, v97
        v_add_nc_u32 v99, 32, v98
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Ltiles
        v_add_nc_u32 v100, 32, v99
        v_add_nc_u32 v101, 32, v100
        v_add_nc_u32 v102, 32, v101
        v_add_nc_u32 v103, 32, v102
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Ltiles
        v_add_nc_u32 v104, 32, v103
        v_add_nc_u32 v105, 32, v104
        v_add_nc_u32 v106, 32, v105
        v_add_nc_u32 v107, 32, v106
.Ltiles:
        // the kept tiles in front fill whole registers, a multiple of LEAP in each wave that has any
        s_cmp_le_u32 s62, s33
        s_cbranch_scc1 .Lnew
        s_sub_u32 s31, s62, s33
        s_wait_alu 0xfffe
        s_lshr_b32 s31, s31, 5
        s_wait_alu 0xfffe
        s_min_u32 s31, s31, s32
        v_lshlrev_b32 v4, 2, v5
        ds_load_b32 v76, v4 offset:8848
        ds_load_b32 v77, v4 offset:8976
        ds_load_b32 v78, v4 offset:9104
        ds_load_b32 v79, v4 offset:9232
        s_wait_alu 0xfffe
        s_cmp_le_u32 s31, 4
        s_cbranch_scc1 .Lfronts
        ds_load_b32 v80, v4 offset:9360
        ds_load_b32 v81, v4 offset:9488
        ds_load_b32 v82, v4 offset:9616
        ds_load_b32 v83, v4 offset:9744
        s_cmp_le_u32 s31, 8
        s_cbranch_scc1 .Lfronts
        ds_load_b32 v84, v4 offset:9872
        ds_load_b32 v85, v4 offset:10000
        ds_load_b32 v86, v4 offset:10128
        ds_load_b32 v87, v4 offset:10256
        s_cmp_le_u32 s31, 12
        s_cbranch_scc1 .Lfronts
        ds_load_b32 v88, v4 offset:10384
        ds_load_b32 v89, v4 offset:10512
        ds_load_b32 v90, v4 offset:10640
        ds_load_b32 v91, v4 offset:10768
        s_cmp_le_u32 s31, 16
        s_cbranch_scc1 .Lfronts
        ds_load_b32 v92, v4 offset:10896
        ds_load_b32 v93, v4 offset:11024
        ds_load_b32 v94, v4 offset:11152
        ds_load_b32 v95, v4 offset:11280
        s_cmp_le_u32 s31, 20
        s_cbranch_scc1 .Lfronts
        ds_load_b32 v96, v4 offset:11408
        ds_load_b32 v97, v4 offset:11536
        ds_load_b32 v98, v4 offset:11664
        ds_load_b32 v99, v4 offset:11792
        s_cmp_le_u32 s31, 24
        s_cbranch_scc1 .Lfronts
        ds_load_b32 v100, v4 offset:11920
        ds_load_b32 v101, v4 offset:12048
        ds_load_b32 v102, v4 offset:12176
        ds_load_b32 v103, v4 offset:12304
        s_cmp_le_u32 s31, 28
        s_cbranch_scc1 .Lfronts
        ds_load_b32 v104, v4 offset:12432
        ds_load_b32 v105, v4 offset:12560
        ds_load_b32 v106, v4 offset:12688
        ds_load_b32 v107, v4 offset:12816
.Lfronts:
        s_wait_dscnt 0x0
.Lnew:
        v_mov_b32 v44, -1
        v_lshlrev_b32 v4, 2, v76
        v_cmpx_gt_u32 s63, v5
        global_load_dword v44, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v45, -1
        v_lshlrev_b32 v4, 2, v77
        v_cmpx_gt_u32 s63, v5
        global_load_dword v45, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v46, -1
        v_lshlrev_b32 v4, 2, v78
        v_cmpx_gt_u32 s63, v5
        global_load_dword v46, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v47, -1
        v_lshlrev_b32 v4, 2, v79
        v_cmpx_gt_u32 s63, v5
        global_load_dword v47, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Ltops
        v_mov_b32 v48, -1
        v_lshlrev_b32 v4, 2, v80
        v_cmpx_gt_u32 s63, v5
        global_load_dword v48, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v49, -1
        v_lshlrev_b32 v4, 2, v81
        v_cmpx_gt_u32 s63, v5
        global_load_dword v49, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v50, -1
        v_lshlrev_b32 v4, 2, v82
        v_cmpx_gt_u32 s63, v5
        global_load_dword v50, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v51, -1
        v_lshlrev_b32 v4, 2, v83
        v_cmpx_gt_u32 s63, v5
        global_load_dword v51, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Ltops
        v_mov_b32 v52, -1
        v_lshlrev_b32 v4, 2, v84
        v_cmpx_gt_u32 s63, v5
        global_load_dword v52, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v53, -1
        v_lshlrev_b32 v4, 2, v85
        v_cmpx_gt_u32 s63, v5
        global_load_dword v53, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v54, -1
        v_lshlrev_b32 v4, 2, v86
        v_cmpx_gt_u32 s63, v5
        global_load_dword v54, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v55, -1
        v_lshlrev_b32 v4, 2, v87
        v_cmpx_gt_u32 s63, v5
        global_load_dword v55, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Ltops
        v_mov_b32 v56, -1
        v_lshlrev_b32 v4, 2, v88
        v_cmpx_gt_u32 s63, v5
        global_load_dword v56, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v57, -1
        v_lshlrev_b32 v4, 2, v89
        v_cmpx_gt_u32 s63, v5
        global_load_dword v57, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v58, -1
        v_lshlrev_b32 v4, 2, v90
        v_cmpx_gt_u32 s63, v5
        global_load_dword v58, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v59, -1
        v_lshlrev_b32 v4, 2, v91
        v_cmpx_gt_u32 s63, v5
        global_load_dword v59, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Ltops
        v_mov_b32 v60, -1
        v_lshlrev_b32 v4, 2, v92
        v_cmpx_gt_u32 s63, v5
        global_load_dword v60, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v61, -1
        v_lshlrev_b32 v4, 2, v93
        v_cmpx_gt_u32 s63, v5
        global_load_dword v61, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v62, -1
        v_lshlrev_b32 v4, 2, v94
        v_cmpx_gt_u32 s63, v5
        global_load_dword v62, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v63, -1
        v_lshlrev_b32 v4, 2, v95
        v_cmpx_gt_u32 s63, v5
        global_load_dword v63, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Ltops
        v_mov_b32 v64, -1
        v_lshlrev_b32 v4, 2, v96
        v_cmpx_gt_u32 s63, v5
        global_load_dword v64, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v65, -1
        v_lshlrev_b32 v4, 2, v97
        v_cmpx_gt_u32 s63, v5
        global_load_dword v65, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v66, -1
        v_lshlrev_b32 v4, 2, v98
        v_cmpx_gt_u32 s63, v5
        global_load_dword v66, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v67, -1
        v_lshlrev_b32 v4, 2, v99
        v_cmpx_gt_u32 s63, v5
        global_load_dword v67, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Ltops
        v_mov_b32 v68, -1
        v_lshlrev_b32 v4, 2, v100
        v_cmpx_gt_u32 s63, v5
        global_load_dword v68, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v69, -1
        v_lshlrev_b32 v4, 2, v101
        v_cmpx_gt_u32 s63, v5
        global_load_dword v69, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v70, -1
        v_lshlrev_b32 v4, 2, v102
        v_cmpx_gt_u32 s63, v5
        global_load_dword v70, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v71, -1
        v_lshlrev_b32 v4, 2, v103
        v_cmpx_gt_u32 s63, v5
        global_load_dword v71, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Ltops
        v_mov_b32 v72, -1
        v_lshlrev_b32 v4, 2, v104
        v_cmpx_gt_u32 s63, v5
        global_load_dword v72, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v73, -1
        v_lshlrev_b32 v4, 2, v105
        v_cmpx_gt_u32 s63, v5
        global_load_dword v73, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v74, -1
        v_lshlrev_b32 v4, 2, v106
        v_cmpx_gt_u32 s63, v5
        global_load_dword v74, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
        v_mov_b32 v75, -1
        v_lshlrev_b32 v4, 2, v107
        v_cmpx_gt_u32 s63, v5
        global_load_dword v75, v4, s[58:59]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v5, 32, v5
.Ltops:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 s40, 0x7fffffff
        s_wait_alu 0xfffe
        v_xor_b32 v4, s40, v44
        v_cmp_gt_i32 vcc_lo, 0, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v44, v4, v44, vcc_lo
        v_xor_b32 v4, s40, v45
        v_cmp_gt_i32 vcc_lo, 0, v45
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, v4, v45, vcc_lo
        v_xor_b32 v4, s40, v46
        v_cmp_gt_i32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v4, v46, vcc_lo
        v_xor_b32 v4, s40, v47
        v_cmp_gt_i32 vcc_lo, 0, v47
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, v4, v47, vcc_lo
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Ltopped
        v_xor_b32 v4, s40, v48
        v_cmp_gt_i32 vcc_lo, 0, v48
        s_wait_alu 0xfffd
        v_cndmask_b32 v48, v4, v48, vcc_lo
        v_xor_b32 v4, s40, v49
        v_cmp_gt_i32 vcc_lo, 0, v49
        s_wait_alu 0xfffd
        v_cndmask_b32 v49, v4, v49, vcc_lo
        v_xor_b32 v4, s40, v50
        v_cmp_gt_i32 vcc_lo, 0, v50
        s_wait_alu 0xfffd
        v_cndmask_b32 v50, v4, v50, vcc_lo
        v_xor_b32 v4, s40, v51
        v_cmp_gt_i32 vcc_lo, 0, v51
        s_wait_alu 0xfffd
        v_cndmask_b32 v51, v4, v51, vcc_lo
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Ltopped
        v_xor_b32 v4, s40, v52
        v_cmp_gt_i32 vcc_lo, 0, v52
        s_wait_alu 0xfffd
        v_cndmask_b32 v52, v4, v52, vcc_lo
        v_xor_b32 v4, s40, v53
        v_cmp_gt_i32 vcc_lo, 0, v53
        s_wait_alu 0xfffd
        v_cndmask_b32 v53, v4, v53, vcc_lo
        v_xor_b32 v4, s40, v54
        v_cmp_gt_i32 vcc_lo, 0, v54
        s_wait_alu 0xfffd
        v_cndmask_b32 v54, v4, v54, vcc_lo
        v_xor_b32 v4, s40, v55
        v_cmp_gt_i32 vcc_lo, 0, v55
        s_wait_alu 0xfffd
        v_cndmask_b32 v55, v4, v55, vcc_lo
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Ltopped
        v_xor_b32 v4, s40, v56
        v_cmp_gt_i32 vcc_lo, 0, v56
        s_wait_alu 0xfffd
        v_cndmask_b32 v56, v4, v56, vcc_lo
        v_xor_b32 v4, s40, v57
        v_cmp_gt_i32 vcc_lo, 0, v57
        s_wait_alu 0xfffd
        v_cndmask_b32 v57, v4, v57, vcc_lo
        v_xor_b32 v4, s40, v58
        v_cmp_gt_i32 vcc_lo, 0, v58
        s_wait_alu 0xfffd
        v_cndmask_b32 v58, v4, v58, vcc_lo
        v_xor_b32 v4, s40, v59
        v_cmp_gt_i32 vcc_lo, 0, v59
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, v4, v59, vcc_lo
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Ltopped
        v_xor_b32 v4, s40, v60
        v_cmp_gt_i32 vcc_lo, 0, v60
        s_wait_alu 0xfffd
        v_cndmask_b32 v60, v4, v60, vcc_lo
        v_xor_b32 v4, s40, v61
        v_cmp_gt_i32 vcc_lo, 0, v61
        s_wait_alu 0xfffd
        v_cndmask_b32 v61, v4, v61, vcc_lo
        v_xor_b32 v4, s40, v62
        v_cmp_gt_i32 vcc_lo, 0, v62
        s_wait_alu 0xfffd
        v_cndmask_b32 v62, v4, v62, vcc_lo
        v_xor_b32 v4, s40, v63
        v_cmp_gt_i32 vcc_lo, 0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v63, v4, v63, vcc_lo
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Ltopped
        v_xor_b32 v4, s40, v64
        v_cmp_gt_i32 vcc_lo, 0, v64
        s_wait_alu 0xfffd
        v_cndmask_b32 v64, v4, v64, vcc_lo
        v_xor_b32 v4, s40, v65
        v_cmp_gt_i32 vcc_lo, 0, v65
        s_wait_alu 0xfffd
        v_cndmask_b32 v65, v4, v65, vcc_lo
        v_xor_b32 v4, s40, v66
        v_cmp_gt_i32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v4, v66, vcc_lo
        v_xor_b32 v4, s40, v67
        v_cmp_gt_i32 vcc_lo, 0, v67
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, v4, v67, vcc_lo
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Ltopped
        v_xor_b32 v4, s40, v68
        v_cmp_gt_i32 vcc_lo, 0, v68
        s_wait_alu 0xfffd
        v_cndmask_b32 v68, v4, v68, vcc_lo
        v_xor_b32 v4, s40, v69
        v_cmp_gt_i32 vcc_lo, 0, v69
        s_wait_alu 0xfffd
        v_cndmask_b32 v69, v4, v69, vcc_lo
        v_xor_b32 v4, s40, v70
        v_cmp_gt_i32 vcc_lo, 0, v70
        s_wait_alu 0xfffd
        v_cndmask_b32 v70, v4, v70, vcc_lo
        v_xor_b32 v4, s40, v71
        v_cmp_gt_i32 vcc_lo, 0, v71
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, v4, v71, vcc_lo
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Ltopped
        v_xor_b32 v4, s40, v72
        v_cmp_gt_i32 vcc_lo, 0, v72
        s_wait_alu 0xfffd
        v_cndmask_b32 v72, v4, v72, vcc_lo
        v_xor_b32 v4, s40, v73
        v_cmp_gt_i32 vcc_lo, 0, v73
        s_wait_alu 0xfffd
        v_cndmask_b32 v73, v4, v73, vcc_lo
        v_xor_b32 v4, s40, v74
        v_cmp_gt_i32 vcc_lo, 0, v74
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v4, v74, vcc_lo
        v_xor_b32 v4, s40, v75
        v_cmp_gt_i32 vcc_lo, 0, v75
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, v4, v75, vcc_lo
.Ltopped:
        v_mov_b32 v42, -1
        v_mov_b32 v43, 0
        v_min_u32 v42, v42, v44
        v_add_nc_u32 v4, 1, v44
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v45
        v_add_nc_u32 v4, 1, v45
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v46
        v_add_nc_u32 v4, 1, v46
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v47
        v_add_nc_u32 v4, 1, v47
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Ltop_ranged
        v_min_u32 v42, v42, v48
        v_add_nc_u32 v4, 1, v48
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v49
        v_add_nc_u32 v4, 1, v49
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v50
        v_add_nc_u32 v4, 1, v50
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v51
        v_add_nc_u32 v4, 1, v51
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Ltop_ranged
        v_min_u32 v42, v42, v52
        v_add_nc_u32 v4, 1, v52
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v53
        v_add_nc_u32 v4, 1, v53
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v54
        v_add_nc_u32 v4, 1, v54
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v55
        v_add_nc_u32 v4, 1, v55
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Ltop_ranged
        v_min_u32 v42, v42, v56
        v_add_nc_u32 v4, 1, v56
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v57
        v_add_nc_u32 v4, 1, v57
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v58
        v_add_nc_u32 v4, 1, v58
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v59
        v_add_nc_u32 v4, 1, v59
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Ltop_ranged
        v_min_u32 v42, v42, v60
        v_add_nc_u32 v4, 1, v60
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v61
        v_add_nc_u32 v4, 1, v61
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v62
        v_add_nc_u32 v4, 1, v62
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v63
        v_add_nc_u32 v4, 1, v63
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Ltop_ranged
        v_min_u32 v42, v42, v64
        v_add_nc_u32 v4, 1, v64
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v65
        v_add_nc_u32 v4, 1, v65
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v66
        v_add_nc_u32 v4, 1, v66
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v67
        v_add_nc_u32 v4, 1, v67
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Ltop_ranged
        v_min_u32 v42, v42, v68
        v_add_nc_u32 v4, 1, v68
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v69
        v_add_nc_u32 v4, 1, v69
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v70
        v_add_nc_u32 v4, 1, v70
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v71
        v_add_nc_u32 v4, 1, v71
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Ltop_ranged
        v_min_u32 v42, v42, v72
        v_add_nc_u32 v4, 1, v72
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v73
        v_add_nc_u32 v4, 1, v73
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v74
        v_add_nc_u32 v4, 1, v74
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v75
        v_add_nc_u32 v4, 1, v75
        v_max_u32 v43, v43, v4
.Ltop_ranged:
        v_permlanex16_b32 v4, v42, s24, s25
        v_min_u32 v42, v4, v42
        v_min_u32_dpp v42, v42, v42 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v42, v42, v42 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v42, v42, v42 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v42, v42, v42 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v4, v43, s24, s25
        v_max_u32 v43, v4, v43
        v_max_u32_dpp v43, v43, v43 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_u32_dpp v43, v43, v43 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_u32_dpp v43, v43, v43 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_u32_dpp v43, v43, v43 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, 1
        v_not_b32 v42, v42
        v_mov_b32 v4, 0
        ds_max_u32 v4, v42 offset:8192
        ds_max_u32 v4, v43 offset:8196
        s_mov_b32 exec_lo, -1
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v4, 0
        ds_load_b64 v[42:43], v4 offset:8192
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s26, v42
        v_readfirstlane_b32 s40, v43
        s_not_b32 s26, s26
        s_min_u32 s40, s40, s57
        s_wait_alu 0xfffe
        s_sub_u32 s40, s40, 1
        s_wait_alu 0xfffe
        s_sub_u32 s40, s40, s26
        s_wait_alu 0xfffe
        s_or_b32 s40, s40, 1
        s_wait_alu 0xfffe
        s_clz_i32_u32 s40, s40
        s_wait_alu 0xfffe
        s_sub_u32 s27, 24, s40
        s_wait_alu 0xfffe
        s_max_i32 s27, s27, 0
        s_mov_b32 s37, 0
.Ltop_round:
        v_subrev_nc_u32 v4, s26, v44
        s_wait_alu 0xfffe
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v45
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v46
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v47
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Ltop_binned
        v_subrev_nc_u32 v4, s26, v48
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v49
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v50
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v51
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Ltop_binned
        v_subrev_nc_u32 v4, s26, v52
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v53
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v54
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v55
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Ltop_binned
        v_subrev_nc_u32 v4, s26, v56
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v57
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v58
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v59
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Ltop_binned
        v_subrev_nc_u32 v4, s26, v60
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v61
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v62
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v63
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Ltop_binned
        v_subrev_nc_u32 v4, s26, v64
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v65
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v66
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v67
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Ltop_binned
        v_subrev_nc_u32 v4, s26, v68
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v69
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v70
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v71
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Ltop_binned
        v_subrev_nc_u32 v4, s26, v72
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v73
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v74
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v75
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
.Ltop_binned:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        s_mov_b32 s41, 0
        v_add_nc_u32 v5, s37, v10
        ds_load_b32 v12, v5 offset:0
        ds_load_b32 v13, v5 offset:128
        ds_load_b32 v14, v5 offset:256
        ds_load_b32 v15, v5 offset:384
        ds_load_b32 v16, v5 offset:512
        ds_load_b32 v17, v5 offset:640
        ds_load_b32 v18, v5 offset:768
        ds_load_b32 v19, v5 offset:896
        s_wait_dscnt 0x0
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
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Ltop_found0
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
        s_cbranch_scc1 .Ltop_found1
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
        s_cbranch_scc1 .Ltop_found2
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
        s_cbranch_scc1 .Ltop_found3
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v16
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
        s_cbranch_scc1 .Ltop_found4
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v17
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
        s_cbranch_scc1 .Ltop_found5
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v18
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
        s_cbranch_scc1 .Ltop_found6
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v19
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
        s_cbranch_scc1 .Ltop_found7
        v_readlane_b32 s41, v4, 31
        s_endpgm
.Ltop_found0:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v12, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 0
        s_branch .Ltop_taken
.Ltop_found1:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v13, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 32
        s_branch .Ltop_taken
.Ltop_found2:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v14, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 64
        s_branch .Ltop_taken
.Ltop_found3:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v15, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 96
        s_branch .Ltop_taken
.Ltop_found4:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v16, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 128
        s_branch .Ltop_taken
.Ltop_found5:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v17, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 160
        s_branch .Ltop_taken
.Ltop_found6:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v18, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 192
        s_branch .Ltop_taken
.Ltop_found7:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v19, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 224
        s_branch .Ltop_taken
.Ltop_taken:
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, s27
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s43
        s_cmp_eq_u32 s45, s28
        s_cbranch_scc1 .Ltop_whole
        s_cmp_eq_u32 s27, 0
        s_cbranch_scc1 .Ltop_one
        s_sub_u32 s27, s27, 8
        s_wait_alu 0xfffe
        s_max_i32 s27, s27, 0
        s_add_u32 s37, s37, 1024
        s_branch .Ltop_round
.Ltop_whole:
        s_lshl_b32 s40, 1, s27
        s_wait_alu 0xfffe
        s_add_u32 s38, s26, s40
        s_wait_alu 0xfffe
        s_cselect_b32 s38, -1, s38
        s_mov_b32 s39, 0
        s_branch .Ltop_sifted
.Ltop_one:
        s_wait_alu 0xfffe
        s_mov_b32 s38, s26
        s_mov_b32 s39, s28
.Ltop_sifted:
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s39, 0
        s_cbranch_scc1 .Ltop_settled
        s_mov_b32 s34, 0
        s_mov_b32 s35, 0
        v_cmp_eq_u32 vcc_lo, s38, v44
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v45
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v46
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v47
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Ltop_tied
        v_cmp_eq_u32 vcc_lo, s38, v48
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v49
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v50
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v51
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Ltop_tied
        v_cmp_eq_u32 vcc_lo, s38, v52
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v53
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v54
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v55
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Ltop_tied
        v_cmp_eq_u32 vcc_lo, s38, v56
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v57
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v58
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v59
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Ltop_tied
        v_cmp_eq_u32 vcc_lo, s38, v60
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v61
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v62
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v63
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Ltop_tied
        v_cmp_eq_u32 vcc_lo, s38, v64
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v65
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v66
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v67
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Ltop_tied
        v_cmp_eq_u32 vcc_lo, s38, v68
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v69
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v70
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v71
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Ltop_tied
        v_cmp_eq_u32 vcc_lo, s38, v72
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v73
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v74
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v75
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
.Ltop_tied:
        s_mov_b32 exec_lo, 1
        v_mov_b32 v4, s29
        v_lshlrev_b32 v4, 3, v4
        s_wait_alu 0xfffe
        v_mov_b32 v6, s34
        v_mov_b32 v7, s35
        ds_store_b64 v4, v[6:7] offset:8208
        s_mov_b32 exec_lo, -1
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0
        s_mov_b32 exec_lo, 0xffff
        v_lshlrev_b32 v4, 3, v0
        ds_load_b64 v[6:7], v4 offset:8208
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, -1
        v_cmp_gt_u32 vcc_lo, s29, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, 0, v6, vcc_lo
        v_cndmask_b32 v9, 0, v7, vcc_lo
        v_permlanex16_b32 v4, v6, s24, s25
        v_add_nc_u32 v6, v4, v6
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v4, v7, s24, s25
        v_add_nc_u32 v7, v4, v7
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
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
        v_readfirstlane_b32 s34, v8
        v_readfirstlane_b32 s35, v9
        s_sub_u32 s36, s39, s34
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v44
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v44, v44, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v45
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v45, v45, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v46
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v46, v46, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v47
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v47, v47, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Ltop_shared
        v_cmp_eq_u32 s46, s38, v48
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v48, v48, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v49
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v49, v49, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v50
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v50, v50, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v51
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v51, v51, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Ltop_shared
        v_cmp_eq_u32 s46, s38, v52
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v52, v52, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v53
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v53, v53, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v54
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v54, v54, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v55
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v55, v55, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Ltop_shared
        v_cmp_eq_u32 s46, s38, v56
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v56, v56, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v57
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v57, v57, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v58
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v58, v58, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v59
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v59, v59, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Ltop_shared
        v_cmp_eq_u32 s46, s38, v60
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v60, v60, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v61
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v61, v61, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v62
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v62, v62, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v63
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v63, v63, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Ltop_shared
        v_cmp_eq_u32 s46, s38, v64
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v64, v64, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v65
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v65, v65, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v66
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v66, v66, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v67
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v67, v67, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Ltop_shared
        v_cmp_eq_u32 s46, s38, v68
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v68, v68, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v69
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v69, v69, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v70
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v70, v70, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v71
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v71, v71, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Ltop_shared
        v_cmp_eq_u32 s46, s38, v72
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v72, v72, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v73
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v73, v73, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v74
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v74, v74, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v75
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v75, v75, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
.Ltop_shared:
        s_max_u32 s38, s38, 1
.Ltop_settled:
        s_mov_b32 s34, 0
        s_mov_b32 s35, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s38, v44
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v45
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v46
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v47
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Ltop_counted
        v_cmp_gt_u32 vcc_lo, s38, v48
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v49
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v50
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v51
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Ltop_counted
        v_cmp_gt_u32 vcc_lo, s38, v52
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v53
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v54
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v55
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Ltop_counted
        v_cmp_gt_u32 vcc_lo, s38, v56
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v57
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v58
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v59
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Ltop_counted
        v_cmp_gt_u32 vcc_lo, s38, v60
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v61
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v62
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v63
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Ltop_counted
        v_cmp_gt_u32 vcc_lo, s38, v64
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v65
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v66
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v67
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Ltop_counted
        v_cmp_gt_u32 vcc_lo, s38, v68
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v69
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v70
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v71
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Ltop_counted
        v_cmp_gt_u32 vcc_lo, s38, v72
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v73
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v74
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v75
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
.Ltop_counted:
        s_mov_b32 exec_lo, 1
        v_mov_b32 v4, s29
        v_lshlrev_b32 v4, 3, v4
        s_wait_alu 0xfffe
        v_mov_b32 v6, s34
        v_mov_b32 v7, s35
        ds_store_b64 v4, v[6:7] offset:8336
        s_mov_b32 exec_lo, -1
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0
        s_mov_b32 exec_lo, 0xffff
        v_lshlrev_b32 v4, 3, v0
        ds_load_b64 v[6:7], v4 offset:8336
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, -1
        v_cmp_gt_u32 vcc_lo, s29, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, 0, v6, vcc_lo
        v_cndmask_b32 v9, 0, v7, vcc_lo
        v_permlanex16_b32 v4, v6, s24, s25
        v_add_nc_u32 v6, v4, v6
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v4, v7, s24, s25
        v_add_nc_u32 v7, v4, v7
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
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
        v_readfirstlane_b32 s34, v8
        v_readfirstlane_b32 s35, v9
        v_cmp_gt_u32 vcc_lo, s38, v44
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xf1fd
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v76 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v45
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v77 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v46
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v78 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v47
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v79 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Ltop_named
        v_cmp_gt_u32 vcc_lo, s38, v48
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v80 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v49
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v81 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v50
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v82 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v51
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v83 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Ltop_named
        v_cmp_gt_u32 vcc_lo, s38, v52
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v84 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v53
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v85 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v54
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v86 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v55
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v87 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Ltop_named
        v_cmp_gt_u32 vcc_lo, s38, v56
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v88 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v57
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v89 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v58
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v90 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v59
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v91 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Ltop_named
        v_cmp_gt_u32 vcc_lo, s38, v60
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v92 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v61
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v93 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v62
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v94 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v63
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v95 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Ltop_named
        v_cmp_gt_u32 vcc_lo, s38, v64
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v96 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v65
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v97 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v66
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v98 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v67
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v99 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Ltop_named
        v_cmp_gt_u32 vcc_lo, s38, v68
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v100 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v69
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v101 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v70
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v102 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v71
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v103 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Ltop_named
        v_cmp_gt_u32 vcc_lo, s38, v72
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v104 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v73
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v105 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v74
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v106 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        v_cmp_gt_u32 vcc_lo, s38, v75
        s_mov_b32 exec_lo, vcc_lo
        s_wait_alu 0xfffc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        ds_store_b32 v4, v107 offset:8848
        s_mov_b32 exec_lo, -1
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
.Ltop_named:
        // a round over the next tiles finds no count of this one
        s_add_u32 s61, s68, s63
        s_cmp_ge_u32 s61, s22
        s_cbranch_scc1 .Lwalked
        s_mov_b32 s62, 2048
        s_mov_b32 s28, 2048
        s_lshl_b32 s31, s29, 5
        s_wait_alu 0xfffe
        v_or_b32 v4, s31, v0
        v_lshlrev_b32 v4, 3, v4
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0
        ds_store_b64 v4, v[6:7]
        s_mov_b32 exec_lo, 1
        v_mov_b32 v4, 0
        ds_store_b64 v4, v[6:7] offset:8192
        s_mov_b32 exec_lo, -1
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        s_branch .Lwalk
.Lwalked:
        // nothing the row keeps lies past the last tile's top, and the tile its sight ends in comes last
        s_add_u32 s57, s38, 1
        s_mov_b32 s28, 2048
        s_mov_b32 exec_lo, 1
        v_mov_b32 v4, 8192
        v_mov_b32 v5, s22
        ds_store_b32 v4, v5 offset:8848
        s_mov_b32 exec_lo, -1
        s_mov_b32 s56, 2049
.Lnamed:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // two tiles a register
        s_add_u32 s32, s56, 127
        s_wait_alu 0xfffe
        s_lshr_b32 s32, s32, 7
        s_wait_alu 0xfffe
        s_lshl_b32 s32, s32, 2
        s_wait_alu 0xfffe
        s_mul_i32 s33, s29, s32
        s_wait_alu 0xfffe
        s_lshl_b32 s33, s33, 1
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s33, v2
        v_lshlrev_b32 v5, 2, v5
        ds_load_b32 v44, v5 offset:8848
        ds_load_b32 v45, v5 offset:8856
        ds_load_b32 v46, v5 offset:8864
        ds_load_b32 v47, v5 offset:8872
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v48, v5 offset:8880
        ds_load_b32 v49, v5 offset:8888
        ds_load_b32 v50, v5 offset:8896
        ds_load_b32 v51, v5 offset:8904
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v52, v5 offset:8912
        ds_load_b32 v53, v5 offset:8920
        ds_load_b32 v54, v5 offset:8928
        ds_load_b32 v55, v5 offset:8936
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v56, v5 offset:8944
        ds_load_b32 v57, v5 offset:8952
        ds_load_b32 v58, v5 offset:8960
        ds_load_b32 v59, v5 offset:8968
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v60, v5 offset:8976
        ds_load_b32 v61, v5 offset:8984
        ds_load_b32 v62, v5 offset:8992
        ds_load_b32 v63, v5 offset:9000
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v64, v5 offset:9008
        ds_load_b32 v65, v5 offset:9016
        ds_load_b32 v66, v5 offset:9024
        ds_load_b32 v67, v5 offset:9032
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v68, v5 offset:9040
        ds_load_b32 v69, v5 offset:9048
        ds_load_b32 v70, v5 offset:9056
        ds_load_b32 v71, v5 offset:9064
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v72, v5 offset:9072
        ds_load_b32 v73, v5 offset:9080
        ds_load_b32 v74, v5 offset:9088
        ds_load_b32 v75, v5 offset:9096
        s_cmp_le_u32 s32, 32
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v76, v5 offset:9104
        ds_load_b32 v77, v5 offset:9112
        ds_load_b32 v78, v5 offset:9120
        ds_load_b32 v79, v5 offset:9128
        s_cmp_le_u32 s32, 36
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v80, v5 offset:9136
        ds_load_b32 v81, v5 offset:9144
        ds_load_b32 v82, v5 offset:9152
        ds_load_b32 v83, v5 offset:9160
        s_cmp_le_u32 s32, 40
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v84, v5 offset:9168
        ds_load_b32 v85, v5 offset:9176
        ds_load_b32 v86, v5 offset:9184
        ds_load_b32 v87, v5 offset:9192
        s_cmp_le_u32 s32, 44
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v88, v5 offset:9200
        ds_load_b32 v89, v5 offset:9208
        ds_load_b32 v90, v5 offset:9216
        ds_load_b32 v91, v5 offset:9224
        s_cmp_le_u32 s32, 48
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v92, v5 offset:9232
        ds_load_b32 v93, v5 offset:9240
        ds_load_b32 v94, v5 offset:9248
        ds_load_b32 v95, v5 offset:9256
        s_cmp_le_u32 s32, 52
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v96, v5 offset:9264
        ds_load_b32 v97, v5 offset:9272
        ds_load_b32 v98, v5 offset:9280
        ds_load_b32 v99, v5 offset:9288
        s_cmp_le_u32 s32, 56
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v100, v5 offset:9296
        ds_load_b32 v101, v5 offset:9304
        ds_load_b32 v102, v5 offset:9312
        ds_load_b32 v103, v5 offset:9320
        s_cmp_le_u32 s32, 60
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v104, v5 offset:9328
        ds_load_b32 v105, v5 offset:9336
        ds_load_b32 v106, v5 offset:9344
        ds_load_b32 v107, v5 offset:9352
        s_cmp_le_u32 s32, 64
        s_cbranch_scc1 .Lown_named
        ds_load_b32 v108, v5 offset:9360
        ds_load_b32 v109, v5 offset:9368
        ds_load_b32 v110, v5 offset:9376
        ds_load_b32 v111, v5 offset:9384
.Lown_named:
        s_wait_dscnt 0x0
        s_cmp_le_u32 s23, 2048
        s_cselect_b32 s60, -1, 0
        v_lshl_or_b32 v44, v44, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v44
        v_lshlrev_b32 v4, 2, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v44, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v44, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v45, v45, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v45
        v_lshlrev_b32 v4, 2, v45
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v45, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v46, v46, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v46
        v_lshlrev_b32 v4, 2, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v46, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v47, v47, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v47
        v_lshlrev_b32 v4, 2, v47
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v47, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v48, v48, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v48
        v_lshlrev_b32 v4, 2, v48
        s_wait_alu 0xfffd
        v_cndmask_b32 v48, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v48, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v49, v49, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v49
        v_lshlrev_b32 v4, 2, v49
        s_wait_alu 0xfffd
        v_cndmask_b32 v49, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v49, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v50, v50, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v50
        v_lshlrev_b32 v4, 2, v50
        s_wait_alu 0xfffd
        v_cndmask_b32 v50, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v50, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v51, v51, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v51
        v_lshlrev_b32 v4, 2, v51
        s_wait_alu 0xfffd
        v_cndmask_b32 v51, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v51, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v52, v52, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v52
        v_lshlrev_b32 v4, 2, v52
        s_wait_alu 0xfffd
        v_cndmask_b32 v52, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v52, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v53, v53, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v53
        v_lshlrev_b32 v4, 2, v53
        s_wait_alu 0xfffd
        v_cndmask_b32 v53, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v53, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v54, v54, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v54
        v_lshlrev_b32 v4, 2, v54
        s_wait_alu 0xfffd
        v_cndmask_b32 v54, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v54, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v55, v55, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v55
        v_lshlrev_b32 v4, 2, v55
        s_wait_alu 0xfffd
        v_cndmask_b32 v55, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v55, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v56, v56, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v56
        v_lshlrev_b32 v4, 2, v56
        s_wait_alu 0xfffd
        v_cndmask_b32 v56, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v56, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v57, v57, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v57
        v_lshlrev_b32 v4, 2, v57
        s_wait_alu 0xfffd
        v_cndmask_b32 v57, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v57, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v58, v58, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v58
        v_lshlrev_b32 v4, 2, v58
        s_wait_alu 0xfffd
        v_cndmask_b32 v58, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v58, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v59, v59, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v59
        v_lshlrev_b32 v4, 2, v59
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v59, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v60, v60, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v60
        v_lshlrev_b32 v4, 2, v60
        s_wait_alu 0xfffd
        v_cndmask_b32 v60, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v60, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v61, v61, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v61
        v_lshlrev_b32 v4, 2, v61
        s_wait_alu 0xfffd
        v_cndmask_b32 v61, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v61, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v62, v62, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v62
        v_lshlrev_b32 v4, 2, v62
        s_wait_alu 0xfffd
        v_cndmask_b32 v62, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v62, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v63, v63, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v63
        v_lshlrev_b32 v4, 2, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v63, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v63, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v64, v64, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v64
        v_lshlrev_b32 v4, 2, v64
        s_wait_alu 0xfffd
        v_cndmask_b32 v64, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v64, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v65, v65, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v65
        v_lshlrev_b32 v4, 2, v65
        s_wait_alu 0xfffd
        v_cndmask_b32 v65, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v65, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v66, v66, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v66
        v_lshlrev_b32 v4, 2, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v66, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v67, v67, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v67
        v_lshlrev_b32 v4, 2, v67
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v67, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v68, v68, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v68
        v_lshlrev_b32 v4, 2, v68
        s_wait_alu 0xfffd
        v_cndmask_b32 v68, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v68, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v69, v69, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v69
        v_lshlrev_b32 v4, 2, v69
        s_wait_alu 0xfffd
        v_cndmask_b32 v69, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v69, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v70, v70, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v70
        v_lshlrev_b32 v4, 2, v70
        s_wait_alu 0xfffd
        v_cndmask_b32 v70, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v70, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v71, v71, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v71
        v_lshlrev_b32 v4, 2, v71
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v71, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v72, v72, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v72
        v_lshlrev_b32 v4, 2, v72
        s_wait_alu 0xfffd
        v_cndmask_b32 v72, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v72, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v73, v73, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v73
        v_lshlrev_b32 v4, 2, v73
        s_wait_alu 0xfffd
        v_cndmask_b32 v73, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v73, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v74, v74, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v74
        v_lshlrev_b32 v4, 2, v74
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v74, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v75, v75, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v75
        v_lshlrev_b32 v4, 2, v75
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v75, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 32
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v76, v76, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v76
        v_lshlrev_b32 v4, 2, v76
        s_wait_alu 0xfffd
        v_cndmask_b32 v76, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v76, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v77, v77, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v77
        v_lshlrev_b32 v4, 2, v77
        s_wait_alu 0xfffd
        v_cndmask_b32 v77, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v77, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v78, v78, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v78
        v_lshlrev_b32 v4, 2, v78
        s_wait_alu 0xfffd
        v_cndmask_b32 v78, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v78, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v79, v79, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v79
        v_lshlrev_b32 v4, 2, v79
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v79, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 36
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v80, v80, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v80
        v_lshlrev_b32 v4, 2, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v80, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v80, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v81, v81, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v81
        v_lshlrev_b32 v4, 2, v81
        s_wait_alu 0xfffd
        v_cndmask_b32 v81, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v81, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v82, v82, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v82
        v_lshlrev_b32 v4, 2, v82
        s_wait_alu 0xfffd
        v_cndmask_b32 v82, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v82, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v83, v83, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v83
        v_lshlrev_b32 v4, 2, v83
        s_wait_alu 0xfffd
        v_cndmask_b32 v83, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v83, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 40
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v84, v84, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v84
        v_lshlrev_b32 v4, 2, v84
        s_wait_alu 0xfffd
        v_cndmask_b32 v84, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v84, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v85, v85, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v85
        v_lshlrev_b32 v4, 2, v85
        s_wait_alu 0xfffd
        v_cndmask_b32 v85, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v85, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v86, v86, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v86
        v_lshlrev_b32 v4, 2, v86
        s_wait_alu 0xfffd
        v_cndmask_b32 v86, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v86, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v87, v87, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v87
        v_lshlrev_b32 v4, 2, v87
        s_wait_alu 0xfffd
        v_cndmask_b32 v87, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v87, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 44
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v88, v88, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v88
        v_lshlrev_b32 v4, 2, v88
        s_wait_alu 0xfffd
        v_cndmask_b32 v88, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v88, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v89, v89, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v89
        v_lshlrev_b32 v4, 2, v89
        s_wait_alu 0xfffd
        v_cndmask_b32 v89, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v89, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v90, v90, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v90
        v_lshlrev_b32 v4, 2, v90
        s_wait_alu 0xfffd
        v_cndmask_b32 v90, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v90, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v91, v91, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v91
        v_lshlrev_b32 v4, 2, v91
        s_wait_alu 0xfffd
        v_cndmask_b32 v91, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v91, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 48
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v92, v92, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v92
        v_lshlrev_b32 v4, 2, v92
        s_wait_alu 0xfffd
        v_cndmask_b32 v92, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v92, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v93, v93, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v93
        v_lshlrev_b32 v4, 2, v93
        s_wait_alu 0xfffd
        v_cndmask_b32 v93, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v93, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v94, v94, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v94
        v_lshlrev_b32 v4, 2, v94
        s_wait_alu 0xfffd
        v_cndmask_b32 v94, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v94, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v95, v95, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v95
        v_lshlrev_b32 v4, 2, v95
        s_wait_alu 0xfffd
        v_cndmask_b32 v95, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v95, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 52
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v96, v96, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v96
        v_lshlrev_b32 v4, 2, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v96, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v97, v97, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v97
        v_lshlrev_b32 v4, 2, v97
        s_wait_alu 0xfffd
        v_cndmask_b32 v97, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v97, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v98, v98, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v98
        v_lshlrev_b32 v4, 2, v98
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v98, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v99, v99, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v99
        v_lshlrev_b32 v4, 2, v99
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v99, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 56
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v100, v100, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v100
        v_lshlrev_b32 v4, 2, v100
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v100, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v101, v101, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v101
        v_lshlrev_b32 v4, 2, v101
        s_wait_alu 0xfffd
        v_cndmask_b32 v101, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v101, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v102, v102, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v102
        v_lshlrev_b32 v4, 2, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v102, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v102, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v103, v103, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v103
        v_lshlrev_b32 v4, 2, v103
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v103, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 60
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v104, v104, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v104
        v_lshlrev_b32 v4, 2, v104
        s_wait_alu 0xfffd
        v_cndmask_b32 v104, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v104, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v105, v105, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v105
        v_lshlrev_b32 v4, 2, v105
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v105, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v106, v106, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v106
        v_lshlrev_b32 v4, 2, v106
        s_wait_alu 0xfffd
        v_cndmask_b32 v106, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v106, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v107, v107, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v107
        v_lshlrev_b32 v4, 2, v107
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v107, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 64
        s_cbranch_scc1 .Lown
        v_lshl_or_b32 v108, v108, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v108
        v_lshlrev_b32 v4, 2, v108
        s_wait_alu 0xfffd
        v_cndmask_b32 v108, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v108, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v109, v109, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v109
        v_lshlrev_b32 v4, 2, v109
        s_wait_alu 0xfffd
        v_cndmask_b32 v109, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v109, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v110, v110, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v110
        v_lshlrev_b32 v4, 2, v110
        s_wait_alu 0xfffd
        v_cndmask_b32 v110, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v110, v4, s[4:5]
        s_mov_b32 exec_lo, -1
        v_lshl_or_b32 v111, v111, 4, v1
        v_cmp_gt_u32 vcc_lo, s23, v111
        v_lshlrev_b32 v4, 2, v111
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, -1, 0, vcc_lo
        s_andn2_b32 exec_lo, vcc_lo, s60
        global_load_dword v111, v4, s[4:5]
        s_mov_b32 exec_lo, -1
.Lown:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // a row that sees no more than it keeps has zeros for its positions, which lie below one
        s_mov_b32 s38, 1
        s_mov_b32 s39, 0
        s_cmp_lg_u32 s60, 0
        s_cbranch_scc1 .Lown_sifted
        s_mov_b32 s40, 0x7fffffff
        s_wait_alu 0xfffe
        v_xor_b32 v4, s40, v44
        v_cmp_gt_i32 vcc_lo, 0, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v44, v4, v44, vcc_lo
        v_xor_b32 v4, s40, v45
        v_cmp_gt_i32 vcc_lo, 0, v45
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, v4, v45, vcc_lo
        v_xor_b32 v4, s40, v46
        v_cmp_gt_i32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v4, v46, vcc_lo
        v_xor_b32 v4, s40, v47
        v_cmp_gt_i32 vcc_lo, 0, v47
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, v4, v47, vcc_lo
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v48
        v_cmp_gt_i32 vcc_lo, 0, v48
        s_wait_alu 0xfffd
        v_cndmask_b32 v48, v4, v48, vcc_lo
        v_xor_b32 v4, s40, v49
        v_cmp_gt_i32 vcc_lo, 0, v49
        s_wait_alu 0xfffd
        v_cndmask_b32 v49, v4, v49, vcc_lo
        v_xor_b32 v4, s40, v50
        v_cmp_gt_i32 vcc_lo, 0, v50
        s_wait_alu 0xfffd
        v_cndmask_b32 v50, v4, v50, vcc_lo
        v_xor_b32 v4, s40, v51
        v_cmp_gt_i32 vcc_lo, 0, v51
        s_wait_alu 0xfffd
        v_cndmask_b32 v51, v4, v51, vcc_lo
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v52
        v_cmp_gt_i32 vcc_lo, 0, v52
        s_wait_alu 0xfffd
        v_cndmask_b32 v52, v4, v52, vcc_lo
        v_xor_b32 v4, s40, v53
        v_cmp_gt_i32 vcc_lo, 0, v53
        s_wait_alu 0xfffd
        v_cndmask_b32 v53, v4, v53, vcc_lo
        v_xor_b32 v4, s40, v54
        v_cmp_gt_i32 vcc_lo, 0, v54
        s_wait_alu 0xfffd
        v_cndmask_b32 v54, v4, v54, vcc_lo
        v_xor_b32 v4, s40, v55
        v_cmp_gt_i32 vcc_lo, 0, v55
        s_wait_alu 0xfffd
        v_cndmask_b32 v55, v4, v55, vcc_lo
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v56
        v_cmp_gt_i32 vcc_lo, 0, v56
        s_wait_alu 0xfffd
        v_cndmask_b32 v56, v4, v56, vcc_lo
        v_xor_b32 v4, s40, v57
        v_cmp_gt_i32 vcc_lo, 0, v57
        s_wait_alu 0xfffd
        v_cndmask_b32 v57, v4, v57, vcc_lo
        v_xor_b32 v4, s40, v58
        v_cmp_gt_i32 vcc_lo, 0, v58
        s_wait_alu 0xfffd
        v_cndmask_b32 v58, v4, v58, vcc_lo
        v_xor_b32 v4, s40, v59
        v_cmp_gt_i32 vcc_lo, 0, v59
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, v4, v59, vcc_lo
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v60
        v_cmp_gt_i32 vcc_lo, 0, v60
        s_wait_alu 0xfffd
        v_cndmask_b32 v60, v4, v60, vcc_lo
        v_xor_b32 v4, s40, v61
        v_cmp_gt_i32 vcc_lo, 0, v61
        s_wait_alu 0xfffd
        v_cndmask_b32 v61, v4, v61, vcc_lo
        v_xor_b32 v4, s40, v62
        v_cmp_gt_i32 vcc_lo, 0, v62
        s_wait_alu 0xfffd
        v_cndmask_b32 v62, v4, v62, vcc_lo
        v_xor_b32 v4, s40, v63
        v_cmp_gt_i32 vcc_lo, 0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v63, v4, v63, vcc_lo
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v64
        v_cmp_gt_i32 vcc_lo, 0, v64
        s_wait_alu 0xfffd
        v_cndmask_b32 v64, v4, v64, vcc_lo
        v_xor_b32 v4, s40, v65
        v_cmp_gt_i32 vcc_lo, 0, v65
        s_wait_alu 0xfffd
        v_cndmask_b32 v65, v4, v65, vcc_lo
        v_xor_b32 v4, s40, v66
        v_cmp_gt_i32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v4, v66, vcc_lo
        v_xor_b32 v4, s40, v67
        v_cmp_gt_i32 vcc_lo, 0, v67
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, v4, v67, vcc_lo
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v68
        v_cmp_gt_i32 vcc_lo, 0, v68
        s_wait_alu 0xfffd
        v_cndmask_b32 v68, v4, v68, vcc_lo
        v_xor_b32 v4, s40, v69
        v_cmp_gt_i32 vcc_lo, 0, v69
        s_wait_alu 0xfffd
        v_cndmask_b32 v69, v4, v69, vcc_lo
        v_xor_b32 v4, s40, v70
        v_cmp_gt_i32 vcc_lo, 0, v70
        s_wait_alu 0xfffd
        v_cndmask_b32 v70, v4, v70, vcc_lo
        v_xor_b32 v4, s40, v71
        v_cmp_gt_i32 vcc_lo, 0, v71
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, v4, v71, vcc_lo
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v72
        v_cmp_gt_i32 vcc_lo, 0, v72
        s_wait_alu 0xfffd
        v_cndmask_b32 v72, v4, v72, vcc_lo
        v_xor_b32 v4, s40, v73
        v_cmp_gt_i32 vcc_lo, 0, v73
        s_wait_alu 0xfffd
        v_cndmask_b32 v73, v4, v73, vcc_lo
        v_xor_b32 v4, s40, v74
        v_cmp_gt_i32 vcc_lo, 0, v74
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v4, v74, vcc_lo
        v_xor_b32 v4, s40, v75
        v_cmp_gt_i32 vcc_lo, 0, v75
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, v4, v75, vcc_lo
        s_cmp_le_u32 s32, 32
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v76
        v_cmp_gt_i32 vcc_lo, 0, v76
        s_wait_alu 0xfffd
        v_cndmask_b32 v76, v4, v76, vcc_lo
        v_xor_b32 v4, s40, v77
        v_cmp_gt_i32 vcc_lo, 0, v77
        s_wait_alu 0xfffd
        v_cndmask_b32 v77, v4, v77, vcc_lo
        v_xor_b32 v4, s40, v78
        v_cmp_gt_i32 vcc_lo, 0, v78
        s_wait_alu 0xfffd
        v_cndmask_b32 v78, v4, v78, vcc_lo
        v_xor_b32 v4, s40, v79
        v_cmp_gt_i32 vcc_lo, 0, v79
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, v4, v79, vcc_lo
        s_cmp_le_u32 s32, 36
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v80
        v_cmp_gt_i32 vcc_lo, 0, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v80, v4, v80, vcc_lo
        v_xor_b32 v4, s40, v81
        v_cmp_gt_i32 vcc_lo, 0, v81
        s_wait_alu 0xfffd
        v_cndmask_b32 v81, v4, v81, vcc_lo
        v_xor_b32 v4, s40, v82
        v_cmp_gt_i32 vcc_lo, 0, v82
        s_wait_alu 0xfffd
        v_cndmask_b32 v82, v4, v82, vcc_lo
        v_xor_b32 v4, s40, v83
        v_cmp_gt_i32 vcc_lo, 0, v83
        s_wait_alu 0xfffd
        v_cndmask_b32 v83, v4, v83, vcc_lo
        s_cmp_le_u32 s32, 40
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v84
        v_cmp_gt_i32 vcc_lo, 0, v84
        s_wait_alu 0xfffd
        v_cndmask_b32 v84, v4, v84, vcc_lo
        v_xor_b32 v4, s40, v85
        v_cmp_gt_i32 vcc_lo, 0, v85
        s_wait_alu 0xfffd
        v_cndmask_b32 v85, v4, v85, vcc_lo
        v_xor_b32 v4, s40, v86
        v_cmp_gt_i32 vcc_lo, 0, v86
        s_wait_alu 0xfffd
        v_cndmask_b32 v86, v4, v86, vcc_lo
        v_xor_b32 v4, s40, v87
        v_cmp_gt_i32 vcc_lo, 0, v87
        s_wait_alu 0xfffd
        v_cndmask_b32 v87, v4, v87, vcc_lo
        s_cmp_le_u32 s32, 44
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v88
        v_cmp_gt_i32 vcc_lo, 0, v88
        s_wait_alu 0xfffd
        v_cndmask_b32 v88, v4, v88, vcc_lo
        v_xor_b32 v4, s40, v89
        v_cmp_gt_i32 vcc_lo, 0, v89
        s_wait_alu 0xfffd
        v_cndmask_b32 v89, v4, v89, vcc_lo
        v_xor_b32 v4, s40, v90
        v_cmp_gt_i32 vcc_lo, 0, v90
        s_wait_alu 0xfffd
        v_cndmask_b32 v90, v4, v90, vcc_lo
        v_xor_b32 v4, s40, v91
        v_cmp_gt_i32 vcc_lo, 0, v91
        s_wait_alu 0xfffd
        v_cndmask_b32 v91, v4, v91, vcc_lo
        s_cmp_le_u32 s32, 48
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v92
        v_cmp_gt_i32 vcc_lo, 0, v92
        s_wait_alu 0xfffd
        v_cndmask_b32 v92, v4, v92, vcc_lo
        v_xor_b32 v4, s40, v93
        v_cmp_gt_i32 vcc_lo, 0, v93
        s_wait_alu 0xfffd
        v_cndmask_b32 v93, v4, v93, vcc_lo
        v_xor_b32 v4, s40, v94
        v_cmp_gt_i32 vcc_lo, 0, v94
        s_wait_alu 0xfffd
        v_cndmask_b32 v94, v4, v94, vcc_lo
        v_xor_b32 v4, s40, v95
        v_cmp_gt_i32 vcc_lo, 0, v95
        s_wait_alu 0xfffd
        v_cndmask_b32 v95, v4, v95, vcc_lo
        s_cmp_le_u32 s32, 52
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v96
        v_cmp_gt_i32 vcc_lo, 0, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v4, v96, vcc_lo
        v_xor_b32 v4, s40, v97
        v_cmp_gt_i32 vcc_lo, 0, v97
        s_wait_alu 0xfffd
        v_cndmask_b32 v97, v4, v97, vcc_lo
        v_xor_b32 v4, s40, v98
        v_cmp_gt_i32 vcc_lo, 0, v98
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, v4, v98, vcc_lo
        v_xor_b32 v4, s40, v99
        v_cmp_gt_i32 vcc_lo, 0, v99
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, v4, v99, vcc_lo
        s_cmp_le_u32 s32, 56
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v100
        v_cmp_gt_i32 vcc_lo, 0, v100
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v4, v100, vcc_lo
        v_xor_b32 v4, s40, v101
        v_cmp_gt_i32 vcc_lo, 0, v101
        s_wait_alu 0xfffd
        v_cndmask_b32 v101, v4, v101, vcc_lo
        v_xor_b32 v4, s40, v102
        v_cmp_gt_i32 vcc_lo, 0, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v102, v4, v102, vcc_lo
        v_xor_b32 v4, s40, v103
        v_cmp_gt_i32 vcc_lo, 0, v103
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, v4, v103, vcc_lo
        s_cmp_le_u32 s32, 60
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v104
        v_cmp_gt_i32 vcc_lo, 0, v104
        s_wait_alu 0xfffd
        v_cndmask_b32 v104, v4, v104, vcc_lo
        v_xor_b32 v4, s40, v105
        v_cmp_gt_i32 vcc_lo, 0, v105
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v4, v105, vcc_lo
        v_xor_b32 v4, s40, v106
        v_cmp_gt_i32 vcc_lo, 0, v106
        s_wait_alu 0xfffd
        v_cndmask_b32 v106, v4, v106, vcc_lo
        v_xor_b32 v4, s40, v107
        v_cmp_gt_i32 vcc_lo, 0, v107
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, v4, v107, vcc_lo
        s_cmp_le_u32 s32, 64
        s_cbranch_scc1 .Lown_ordered
        v_xor_b32 v4, s40, v108
        v_cmp_gt_i32 vcc_lo, 0, v108
        s_wait_alu 0xfffd
        v_cndmask_b32 v108, v4, v108, vcc_lo
        v_xor_b32 v4, s40, v109
        v_cmp_gt_i32 vcc_lo, 0, v109
        s_wait_alu 0xfffd
        v_cndmask_b32 v109, v4, v109, vcc_lo
        v_xor_b32 v4, s40, v110
        v_cmp_gt_i32 vcc_lo, 0, v110
        s_wait_alu 0xfffd
        v_cndmask_b32 v110, v4, v110, vcc_lo
        v_xor_b32 v4, s40, v111
        v_cmp_gt_i32 vcc_lo, 0, v111
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, v4, v111, vcc_lo
.Lown_ordered:
        v_mov_b32 v42, -1
        v_mov_b32 v43, 0
        v_min_u32 v42, v42, v44
        v_add_nc_u32 v4, 1, v44
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v45
        v_add_nc_u32 v4, 1, v45
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v46
        v_add_nc_u32 v4, 1, v46
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v47
        v_add_nc_u32 v4, 1, v47
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v48
        v_add_nc_u32 v4, 1, v48
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v49
        v_add_nc_u32 v4, 1, v49
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v50
        v_add_nc_u32 v4, 1, v50
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v51
        v_add_nc_u32 v4, 1, v51
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v52
        v_add_nc_u32 v4, 1, v52
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v53
        v_add_nc_u32 v4, 1, v53
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v54
        v_add_nc_u32 v4, 1, v54
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v55
        v_add_nc_u32 v4, 1, v55
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v56
        v_add_nc_u32 v4, 1, v56
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v57
        v_add_nc_u32 v4, 1, v57
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v58
        v_add_nc_u32 v4, 1, v58
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v59
        v_add_nc_u32 v4, 1, v59
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v60
        v_add_nc_u32 v4, 1, v60
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v61
        v_add_nc_u32 v4, 1, v61
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v62
        v_add_nc_u32 v4, 1, v62
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v63
        v_add_nc_u32 v4, 1, v63
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v64
        v_add_nc_u32 v4, 1, v64
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v65
        v_add_nc_u32 v4, 1, v65
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v66
        v_add_nc_u32 v4, 1, v66
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v67
        v_add_nc_u32 v4, 1, v67
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v68
        v_add_nc_u32 v4, 1, v68
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v69
        v_add_nc_u32 v4, 1, v69
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v70
        v_add_nc_u32 v4, 1, v70
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v71
        v_add_nc_u32 v4, 1, v71
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v72
        v_add_nc_u32 v4, 1, v72
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v73
        v_add_nc_u32 v4, 1, v73
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v74
        v_add_nc_u32 v4, 1, v74
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v75
        v_add_nc_u32 v4, 1, v75
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 32
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v76
        v_add_nc_u32 v4, 1, v76
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v77
        v_add_nc_u32 v4, 1, v77
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v78
        v_add_nc_u32 v4, 1, v78
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v79
        v_add_nc_u32 v4, 1, v79
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 36
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v80
        v_add_nc_u32 v4, 1, v80
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v81
        v_add_nc_u32 v4, 1, v81
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v82
        v_add_nc_u32 v4, 1, v82
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v83
        v_add_nc_u32 v4, 1, v83
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 40
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v84
        v_add_nc_u32 v4, 1, v84
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v85
        v_add_nc_u32 v4, 1, v85
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v86
        v_add_nc_u32 v4, 1, v86
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v87
        v_add_nc_u32 v4, 1, v87
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 44
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v88
        v_add_nc_u32 v4, 1, v88
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v89
        v_add_nc_u32 v4, 1, v89
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v90
        v_add_nc_u32 v4, 1, v90
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v91
        v_add_nc_u32 v4, 1, v91
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 48
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v92
        v_add_nc_u32 v4, 1, v92
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v93
        v_add_nc_u32 v4, 1, v93
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v94
        v_add_nc_u32 v4, 1, v94
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v95
        v_add_nc_u32 v4, 1, v95
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 52
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v96
        v_add_nc_u32 v4, 1, v96
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v97
        v_add_nc_u32 v4, 1, v97
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v98
        v_add_nc_u32 v4, 1, v98
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v99
        v_add_nc_u32 v4, 1, v99
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 56
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v100
        v_add_nc_u32 v4, 1, v100
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v101
        v_add_nc_u32 v4, 1, v101
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v102
        v_add_nc_u32 v4, 1, v102
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v103
        v_add_nc_u32 v4, 1, v103
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 60
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v104
        v_add_nc_u32 v4, 1, v104
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v105
        v_add_nc_u32 v4, 1, v105
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v106
        v_add_nc_u32 v4, 1, v106
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v107
        v_add_nc_u32 v4, 1, v107
        v_max_u32 v43, v43, v4
        s_cmp_le_u32 s32, 64
        s_cbranch_scc1 .Lown_ranged
        v_min_u32 v42, v42, v108
        v_add_nc_u32 v4, 1, v108
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v109
        v_add_nc_u32 v4, 1, v109
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v110
        v_add_nc_u32 v4, 1, v110
        v_max_u32 v43, v43, v4
        v_min_u32 v42, v42, v111
        v_add_nc_u32 v4, 1, v111
        v_max_u32 v43, v43, v4
.Lown_ranged:
        v_permlanex16_b32 v4, v42, s24, s25
        v_min_u32 v42, v4, v42
        v_min_u32_dpp v42, v42, v42 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v42, v42, v42 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v42, v42, v42 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v42, v42, v42 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v4, v43, s24, s25
        v_max_u32 v43, v4, v43
        v_max_u32_dpp v43, v43, v43 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_u32_dpp v43, v43, v43 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_u32_dpp v43, v43, v43 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_u32_dpp v43, v43, v43 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, 1
        v_not_b32 v42, v42
        v_mov_b32 v4, 0
        ds_max_u32 v4, v42 offset:8200
        ds_max_u32 v4, v43 offset:8204
        s_mov_b32 exec_lo, -1
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v4, 0
        ds_load_b64 v[42:43], v4 offset:8200
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s26, v42
        v_readfirstlane_b32 s40, v43
        s_not_b32 s26, s26
        s_min_u32 s40, s40, s57
        s_wait_alu 0xfffe
        s_sub_u32 s40, s40, 1
        s_wait_alu 0xfffe
        s_sub_u32 s40, s40, s26
        s_wait_alu 0xfffe
        s_or_b32 s40, s40, 1
        s_wait_alu 0xfffe
        s_clz_i32_u32 s40, s40
        s_wait_alu 0xfffe
        s_sub_u32 s27, 24, s40
        s_wait_alu 0xfffe
        s_max_i32 s27, s27, 0
        s_mov_b32 s37, 4096
.Lown_round:
        v_subrev_nc_u32 v4, s26, v44
        s_wait_alu 0xfffe
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v45
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v46
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v47
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v48
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v49
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v50
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v51
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v52
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v53
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v54
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v55
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v56
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v57
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v58
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v59
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v60
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v61
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v62
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v63
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v64
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v65
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v66
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v67
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v68
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v69
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v70
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v71
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v72
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v73
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v74
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v75
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 32
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v76
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v77
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v78
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v79
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 36
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v80
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v81
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v82
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v83
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 40
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v84
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v85
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v86
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v87
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 44
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v88
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v89
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v90
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v91
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 48
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v92
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v93
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v94
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v95
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 52
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v96
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v97
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v98
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v99
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 56
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v100
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v101
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v102
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v103
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 60
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v104
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v105
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v106
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v107
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s32, 64
        s_cbranch_scc1 .Lown_binned
        v_subrev_nc_u32 v4, s26, v108
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v109
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v110
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
        v_subrev_nc_u32 v4, s26, v111
        v_lshrrev_b32 v4, s27, v4
        v_cmpx_gt_u32 256, v4
        v_lshl_add_u32 v4, v4, 2, s37
        ds_add_u32 v4, v3
        s_mov_b32 exec_lo, -1
.Lown_binned:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        s_mov_b32 s41, 0
        v_add_nc_u32 v5, s37, v10
        ds_load_b32 v12, v5 offset:0
        ds_load_b32 v13, v5 offset:128
        ds_load_b32 v14, v5 offset:256
        ds_load_b32 v15, v5 offset:384
        ds_load_b32 v16, v5 offset:512
        ds_load_b32 v17, v5 offset:640
        ds_load_b32 v18, v5 offset:768
        ds_load_b32 v19, v5 offset:896
        s_wait_dscnt 0x0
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
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s41, v4
        v_cmp_le_u32 vcc_lo, s28, v4
        s_cmp_lg_u32 vcc_lo, 0
        s_cbranch_scc1 .Lown_found0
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
        s_cbranch_scc1 .Lown_found1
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
        s_cbranch_scc1 .Lown_found2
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
        s_cbranch_scc1 .Lown_found3
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v16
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
        s_cbranch_scc1 .Lown_found4
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v17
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
        s_cbranch_scc1 .Lown_found5
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v18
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
        s_cbranch_scc1 .Lown_found6
        v_readlane_b32 s41, v4, 31
        v_mov_b32 v4, v19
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
        s_cbranch_scc1 .Lown_found7
        v_readlane_b32 s41, v4, 31
        s_endpgm
.Lown_found0:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v12, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 0
        s_branch .Lown_taken
.Lown_found1:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v13, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 32
        s_branch .Lown_taken
.Lown_found2:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v14, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 64
        s_branch .Lown_taken
.Lown_found3:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v15, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 96
        s_branch .Lown_taken
.Lown_found4:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v16, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 128
        s_branch .Lown_taken
.Lown_found5:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v17, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 160
        s_branch .Lown_taken
.Lown_found6:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v18, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 192
        s_branch .Lown_taken
.Lown_found7:
        s_ff1_i32_b32 s43, vcc_lo
        s_wait_alu 0xfffe
        v_readlane_b32 s44, v4, s43
        v_readlane_b32 s45, v19, s43
        s_sub_u32 s44, s44, s45
        s_sub_u32 s28, s28, s44
        s_add_u32 s43, s43, 224
        s_branch .Lown_taken
.Lown_taken:
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s43, s27
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s43
        s_cmp_eq_u32 s45, s28
        s_cbranch_scc1 .Lown_whole
        s_cmp_eq_u32 s27, 0
        s_cbranch_scc1 .Lown_one
        s_sub_u32 s27, s27, 8
        s_wait_alu 0xfffe
        s_max_i32 s27, s27, 0
        s_add_u32 s37, s37, 1024
        s_branch .Lown_round
.Lown_whole:
        s_lshl_b32 s40, 1, s27
        s_wait_alu 0xfffe
        s_add_u32 s38, s26, s40
        s_wait_alu 0xfffe
        s_cselect_b32 s38, -1, s38
        s_mov_b32 s39, 0
        s_branch .Lown_sifted
.Lown_one:
        s_wait_alu 0xfffe
        s_mov_b32 s38, s26
        s_mov_b32 s39, s28
.Lown_sifted:
        v_mov_b32 v4, 0
        ds_load_b32 v4, v4 offset:8200
        s_wait_dscnt 0x0
        v_not_b32 v4, v4
        v_readfirstlane_b32 s40, v4
        s_cmp_gt_u32 s40, 0x7fffff
        s_cbranch_scc1 .Lsound
        s_mov_b32 exec_lo, 1
        v_mov_b32 v4, s30
        global_store_dword v4, v3, s[16:17]
        s_mov_b32 exec_lo, -1
.Lsound:
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s39, 0
        s_cbranch_scc1 .Lown_settled
        s_mov_b32 s34, 0
        s_mov_b32 s35, 0
        v_cmp_eq_u32 vcc_lo, s38, v44
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v45
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v46
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v47
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v48
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v49
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v50
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v51
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v52
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v53
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v54
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v55
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v56
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v57
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v58
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v59
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v60
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v61
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v62
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v63
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v64
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v65
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v66
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v67
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v68
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v69
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v70
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v71
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v72
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v73
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v74
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v75
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 32
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v76
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v77
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v78
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v79
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 36
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v80
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v81
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v82
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v83
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 40
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v84
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v85
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v86
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v87
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 44
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v88
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v89
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v90
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v91
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 48
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v92
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v93
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v94
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v95
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 52
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v96
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v97
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v98
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v99
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 56
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v100
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v101
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v102
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v103
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 60
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v104
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v105
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v106
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v107
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 64
        s_cbranch_scc1 .Lown_tied
        v_cmp_eq_u32 vcc_lo, s38, v108
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v109
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v110
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_eq_u32 vcc_lo, s38, v111
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
.Lown_tied:
        s_mov_b32 exec_lo, 1
        v_mov_b32 v4, s29
        v_lshlrev_b32 v4, 3, v4
        s_wait_alu 0xfffe
        v_mov_b32 v6, s34
        v_mov_b32 v7, s35
        ds_store_b64 v4, v[6:7] offset:8464
        s_mov_b32 exec_lo, -1
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0
        s_mov_b32 exec_lo, 0xffff
        v_lshlrev_b32 v4, 3, v0
        ds_load_b64 v[6:7], v4 offset:8464
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, -1
        v_cmp_gt_u32 vcc_lo, s29, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, 0, v6, vcc_lo
        v_cndmask_b32 v9, 0, v7, vcc_lo
        v_permlanex16_b32 v4, v6, s24, s25
        v_add_nc_u32 v6, v4, v6
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v4, v7, s24, s25
        v_add_nc_u32 v7, v4, v7
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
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
        v_readfirstlane_b32 s34, v8
        v_readfirstlane_b32 s35, v9
        s_sub_u32 s36, s39, s34
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v44
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v44, v44, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v45
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v45, v45, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v46
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v46, v46, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v47
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v47, v47, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v48
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v48, v48, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v49
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v49, v49, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v50
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v50, v50, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v51
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v51, v51, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v52
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v52, v52, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v53
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v53, v53, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v54
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v54, v54, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v55
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v55, v55, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v56
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v56, v56, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v57
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v57, v57, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v58
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v58, v58, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v59
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v59, v59, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v60
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v60, v60, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v61
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v61, v61, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v62
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v62, v62, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v63
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v63, v63, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v64
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v64, v64, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v65
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v65, v65, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v66
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v66, v66, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v67
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v67, v67, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v68
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v68, v68, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v69
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v69, v69, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v70
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v70, v70, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v71
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v71, v71, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v72
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v72, v72, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v73
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v73, v73, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v74
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v74, v74, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v75
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v75, v75, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 32
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v76
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v76, v76, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v77
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v77, v77, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v78
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v78, v78, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v79
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v79, v79, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 36
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v80
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v80, v80, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v81
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v81, v81, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v82
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v82, v82, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v83
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v83, v83, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 40
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v84
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v84, v84, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v85
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v85, v85, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v86
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v86, v86, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v87
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v87, v87, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 44
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v88
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v88, v88, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v89
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v89, v89, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v90
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v90, v90, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v91
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v91, v91, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 48
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v92
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v92, v92, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v93
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v93, v93, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v94
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v94, v94, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v95
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v95, v95, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 52
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v96
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v96, v96, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v97
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v97, v97, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v98
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v98, v98, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v99
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v99, v99, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 56
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v100
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v100, v100, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v101
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v101, v101, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v102
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v102, v102, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v103
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v103, v103, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 60
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v104
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v104, v104, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v105
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v105, v105, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v106
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v106, v106, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v107
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v107, v107, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        s_cmp_le_u32 s32, 64
        s_cbranch_scc1 .Lown_shared
        v_cmp_eq_u32 s46, s38, v108
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v108, v108, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v109
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v109, v109, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v110
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v110, v110, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
        v_cmp_eq_u32 s46, s38, v111
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v4, s46, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s36, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, -1, 0, vcc_lo
        v_cndmask_b32 v111, v111, v4, s46
        s_bcnt1_i32_b32 s46, s46
        s_wait_alu 0xfffe
        s_sub_u32 s36, s36, s46
        s_wait_alu 0xfffe
        s_max_i32 s36, s36, 0
.Lown_shared:
        s_max_u32 s38, s38, 1
.Lown_settled:
        s_mov_b32 s34, 0
        s_mov_b32 s35, 0
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s38, v44
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v45
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v46
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v47
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v48
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v49
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v50
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v51
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v52
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v53
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v54
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v55
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v56
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v57
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v58
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v59
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v60
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v61
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v62
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v63
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v64
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v65
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v66
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v67
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v68
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v69
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v70
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v71
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v72
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v73
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v74
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v75
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 32
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v76
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v77
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v78
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v79
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 36
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v80
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v81
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v82
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v83
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 40
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v84
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v85
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v86
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v87
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 44
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v88
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v89
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v90
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v91
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 48
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v92
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v93
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v94
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v95
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 52
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v96
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v97
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v98
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v99
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 56
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v100
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v101
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v102
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v103
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 60
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v104
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v105
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v106
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v107
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        s_cmp_le_u32 s32, 64
        s_cbranch_scc1 .Lown_counted
        v_cmp_gt_u32 vcc_lo, s38, v108
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v109
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v110
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
        v_cmp_gt_u32 vcc_lo, s38, v111
        s_bcnt1_i32_b32 s40, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s40
.Lown_counted:
        s_mov_b32 exec_lo, 1
        v_mov_b32 v4, s29
        v_lshlrev_b32 v4, 3, v4
        s_wait_alu 0xfffe
        v_mov_b32 v6, s34
        v_mov_b32 v7, s35
        ds_store_b64 v4, v[6:7] offset:8592
        s_mov_b32 exec_lo, -1
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0
        s_mov_b32 exec_lo, 0xffff
        v_lshlrev_b32 v4, 3, v0
        ds_load_b64 v[6:7], v4 offset:8592
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, -1
        v_cmp_gt_u32 vcc_lo, s29, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, 0, v6, vcc_lo
        v_cndmask_b32 v9, 0, v7, vcc_lo
        v_permlanex16_b32 v4, v6, s24, s25
        v_add_nc_u32 v6, v4, v6
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v4, v7, s24, s25
        v_add_nc_u32 v7, v4, v7
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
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
        v_readfirstlane_b32 s34, v8
        v_readfirstlane_b32 s35, v9
        // the kept positions in their order, where the histograms were
        v_add_nc_u32 v5, s33, v2
        v_lshlrev_b32 v5, 2, v5
        v_cmp_gt_u32 vcc_lo, s38, v44
        s_cbranch_vccz .Lnone0
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8848
        s_wait_alu 0xf1fd
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone0:
        v_cmp_gt_u32 vcc_lo, s38, v45
        s_cbranch_vccz .Lnone1
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8856
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone1:
        v_cmp_gt_u32 vcc_lo, s38, v46
        s_cbranch_vccz .Lnone2
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8864
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone2:
        v_cmp_gt_u32 vcc_lo, s38, v47
        s_cbranch_vccz .Lnone3
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8872
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone3:
        s_cmp_le_u32 s32, 4
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v48
        s_cbranch_vccz .Lnone4
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8880
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone4:
        v_cmp_gt_u32 vcc_lo, s38, v49
        s_cbranch_vccz .Lnone5
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8888
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone5:
        v_cmp_gt_u32 vcc_lo, s38, v50
        s_cbranch_vccz .Lnone6
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8896
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone6:
        v_cmp_gt_u32 vcc_lo, s38, v51
        s_cbranch_vccz .Lnone7
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8904
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone7:
        s_cmp_le_u32 s32, 8
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v52
        s_cbranch_vccz .Lnone8
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8912
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone8:
        v_cmp_gt_u32 vcc_lo, s38, v53
        s_cbranch_vccz .Lnone9
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8920
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone9:
        v_cmp_gt_u32 vcc_lo, s38, v54
        s_cbranch_vccz .Lnone10
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8928
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone10:
        v_cmp_gt_u32 vcc_lo, s38, v55
        s_cbranch_vccz .Lnone11
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8936
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone11:
        s_cmp_le_u32 s32, 12
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v56
        s_cbranch_vccz .Lnone12
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8944
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone12:
        v_cmp_gt_u32 vcc_lo, s38, v57
        s_cbranch_vccz .Lnone13
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8952
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone13:
        v_cmp_gt_u32 vcc_lo, s38, v58
        s_cbranch_vccz .Lnone14
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8960
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone14:
        v_cmp_gt_u32 vcc_lo, s38, v59
        s_cbranch_vccz .Lnone15
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8968
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone15:
        s_cmp_le_u32 s32, 16
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v60
        s_cbranch_vccz .Lnone16
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8976
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone16:
        v_cmp_gt_u32 vcc_lo, s38, v61
        s_cbranch_vccz .Lnone17
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8984
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone17:
        v_cmp_gt_u32 vcc_lo, s38, v62
        s_cbranch_vccz .Lnone18
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:8992
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone18:
        v_cmp_gt_u32 vcc_lo, s38, v63
        s_cbranch_vccz .Lnone19
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9000
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone19:
        s_cmp_le_u32 s32, 20
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v64
        s_cbranch_vccz .Lnone20
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9008
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone20:
        v_cmp_gt_u32 vcc_lo, s38, v65
        s_cbranch_vccz .Lnone21
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9016
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone21:
        v_cmp_gt_u32 vcc_lo, s38, v66
        s_cbranch_vccz .Lnone22
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9024
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone22:
        v_cmp_gt_u32 vcc_lo, s38, v67
        s_cbranch_vccz .Lnone23
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9032
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone23:
        s_cmp_le_u32 s32, 24
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v68
        s_cbranch_vccz .Lnone24
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9040
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone24:
        v_cmp_gt_u32 vcc_lo, s38, v69
        s_cbranch_vccz .Lnone25
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9048
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone25:
        v_cmp_gt_u32 vcc_lo, s38, v70
        s_cbranch_vccz .Lnone26
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9056
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone26:
        v_cmp_gt_u32 vcc_lo, s38, v71
        s_cbranch_vccz .Lnone27
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9064
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone27:
        s_cmp_le_u32 s32, 28
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v72
        s_cbranch_vccz .Lnone28
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9072
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone28:
        v_cmp_gt_u32 vcc_lo, s38, v73
        s_cbranch_vccz .Lnone29
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9080
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone29:
        v_cmp_gt_u32 vcc_lo, s38, v74
        s_cbranch_vccz .Lnone30
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9088
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone30:
        v_cmp_gt_u32 vcc_lo, s38, v75
        s_cbranch_vccz .Lnone31
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9096
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone31:
        s_cmp_le_u32 s32, 32
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v76
        s_cbranch_vccz .Lnone32
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9104
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone32:
        v_cmp_gt_u32 vcc_lo, s38, v77
        s_cbranch_vccz .Lnone33
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9112
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone33:
        v_cmp_gt_u32 vcc_lo, s38, v78
        s_cbranch_vccz .Lnone34
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9120
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone34:
        v_cmp_gt_u32 vcc_lo, s38, v79
        s_cbranch_vccz .Lnone35
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9128
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone35:
        s_cmp_le_u32 s32, 36
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v80
        s_cbranch_vccz .Lnone36
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9136
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone36:
        v_cmp_gt_u32 vcc_lo, s38, v81
        s_cbranch_vccz .Lnone37
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9144
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone37:
        v_cmp_gt_u32 vcc_lo, s38, v82
        s_cbranch_vccz .Lnone38
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9152
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone38:
        v_cmp_gt_u32 vcc_lo, s38, v83
        s_cbranch_vccz .Lnone39
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9160
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone39:
        s_cmp_le_u32 s32, 40
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v84
        s_cbranch_vccz .Lnone40
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9168
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone40:
        v_cmp_gt_u32 vcc_lo, s38, v85
        s_cbranch_vccz .Lnone41
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9176
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone41:
        v_cmp_gt_u32 vcc_lo, s38, v86
        s_cbranch_vccz .Lnone42
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9184
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone42:
        v_cmp_gt_u32 vcc_lo, s38, v87
        s_cbranch_vccz .Lnone43
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9192
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone43:
        s_cmp_le_u32 s32, 44
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v88
        s_cbranch_vccz .Lnone44
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9200
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone44:
        v_cmp_gt_u32 vcc_lo, s38, v89
        s_cbranch_vccz .Lnone45
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9208
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone45:
        v_cmp_gt_u32 vcc_lo, s38, v90
        s_cbranch_vccz .Lnone46
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9216
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone46:
        v_cmp_gt_u32 vcc_lo, s38, v91
        s_cbranch_vccz .Lnone47
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9224
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone47:
        s_cmp_le_u32 s32, 48
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v92
        s_cbranch_vccz .Lnone48
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9232
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone48:
        v_cmp_gt_u32 vcc_lo, s38, v93
        s_cbranch_vccz .Lnone49
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9240
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone49:
        v_cmp_gt_u32 vcc_lo, s38, v94
        s_cbranch_vccz .Lnone50
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9248
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone50:
        v_cmp_gt_u32 vcc_lo, s38, v95
        s_cbranch_vccz .Lnone51
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9256
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone51:
        s_cmp_le_u32 s32, 52
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v96
        s_cbranch_vccz .Lnone52
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9264
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone52:
        v_cmp_gt_u32 vcc_lo, s38, v97
        s_cbranch_vccz .Lnone53
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9272
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone53:
        v_cmp_gt_u32 vcc_lo, s38, v98
        s_cbranch_vccz .Lnone54
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9280
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone54:
        v_cmp_gt_u32 vcc_lo, s38, v99
        s_cbranch_vccz .Lnone55
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9288
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone55:
        s_cmp_le_u32 s32, 56
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v100
        s_cbranch_vccz .Lnone56
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9296
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone56:
        v_cmp_gt_u32 vcc_lo, s38, v101
        s_cbranch_vccz .Lnone57
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9304
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone57:
        v_cmp_gt_u32 vcc_lo, s38, v102
        s_cbranch_vccz .Lnone58
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9312
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone58:
        v_cmp_gt_u32 vcc_lo, s38, v103
        s_cbranch_vccz .Lnone59
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9320
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone59:
        s_cmp_le_u32 s32, 60
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v104
        s_cbranch_vccz .Lnone60
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9328
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone60:
        v_cmp_gt_u32 vcc_lo, s38, v105
        s_cbranch_vccz .Lnone61
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9336
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone61:
        v_cmp_gt_u32 vcc_lo, s38, v106
        s_cbranch_vccz .Lnone62
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9344
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone62:
        v_cmp_gt_u32 vcc_lo, s38, v107
        s_cbranch_vccz .Lnone63
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9352
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone63:
        s_cmp_le_u32 s32, 64
        s_cbranch_scc1 .Lown_listed
        v_cmp_gt_u32 vcc_lo, s38, v108
        s_cbranch_vccz .Lnone64
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9360
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone64:
        v_cmp_gt_u32 vcc_lo, s38, v109
        s_cbranch_vccz .Lnone65
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9368
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone65:
        v_cmp_gt_u32 vcc_lo, s38, v110
        s_cbranch_vccz .Lnone66
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9376
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone66:
        v_cmp_gt_u32 vcc_lo, s38, v111
        s_cbranch_vccz .Lnone67
        s_mov_b32 exec_lo, vcc_lo
        ds_load_b32 v6, v5 offset:9384
        s_wait_alu 0xf1fc
        v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
        v_lshlrev_b32 v4, 2, v4
        s_bcnt1_i32_b32 s46, vcc_lo
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_wait_dscnt 0x0
        v_lshl_or_b32 v6, v6, 4, v1
        ds_store_b32 v4, v6
        s_mov_b32 exec_lo, -1
.Lnone67:
.Lown_listed:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // a wave takes 128 of them behind each other: s60 how many there are, s46 the first one's place
        s_min_u32 s60, s23, 2048
        s_lshl_b32 s46, s29, 7
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s46, v0
        v_lshlrev_b32 v4, 2, v5
        s_mov_b32 s34, 0
        s_mov_b32 s35, 0
        ds_load_b32 v12, v4 offset:0
        ds_load_b32 v13, v4 offset:128
        ds_load_b32 v14, v4 offset:256
        ds_load_b32 v15, v4 offset:384
        s_wait_dscnt 0x0
        v_cmp_gt_u32 s64, s60, v5
        v_add_nc_u32 v5, 32, v5
        v_bfe_u32 v6, v12, 4, 1
        v_cmp_eq_u32 vcc_lo, 0, v6
        s_and_b32 s40, s64, vcc_lo
        s_andn2_b32 s64, s64, vcc_lo
        s_wait_alu 0xfffe
        s_bcnt1_i32_b32 s47, s40
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s47
        s_bcnt1_i32_b32 s47, s64
        s_wait_alu 0xfffe
        s_add_u32 s35, s35, s47
        s_or_b32 exec_lo, s40, s64
        v_lshrrev_b32 v6, 5, v12
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v16, v6, s[52:53]
        s_mov_b32 exec_lo, -1
        v_and_b32 v12, 15, v12
        v_cmp_gt_u32 s65, s60, v5
        v_add_nc_u32 v5, 32, v5
        v_bfe_u32 v6, v13, 4, 1
        v_cmp_eq_u32 vcc_lo, 0, v6
        s_and_b32 s41, s65, vcc_lo
        s_andn2_b32 s65, s65, vcc_lo
        s_wait_alu 0xfffe
        s_bcnt1_i32_b32 s47, s41
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s47
        s_bcnt1_i32_b32 s47, s65
        s_wait_alu 0xfffe
        s_add_u32 s35, s35, s47
        s_or_b32 exec_lo, s41, s65
        v_lshrrev_b32 v6, 5, v13
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v17, v6, s[52:53]
        s_mov_b32 exec_lo, -1
        v_and_b32 v13, 15, v13
        v_cmp_gt_u32 s66, s60, v5
        v_add_nc_u32 v5, 32, v5
        v_bfe_u32 v6, v14, 4, 1
        v_cmp_eq_u32 vcc_lo, 0, v6
        s_and_b32 s42, s66, vcc_lo
        s_andn2_b32 s66, s66, vcc_lo
        s_wait_alu 0xfffe
        s_bcnt1_i32_b32 s47, s42
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s47
        s_bcnt1_i32_b32 s47, s66
        s_wait_alu 0xfffe
        s_add_u32 s35, s35, s47
        s_or_b32 exec_lo, s42, s66
        v_lshrrev_b32 v6, 5, v14
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v18, v6, s[52:53]
        s_mov_b32 exec_lo, -1
        v_and_b32 v14, 15, v14
        v_cmp_gt_u32 s67, s60, v5
        v_add_nc_u32 v5, 32, v5
        v_bfe_u32 v6, v15, 4, 1
        v_cmp_eq_u32 vcc_lo, 0, v6
        s_and_b32 s43, s67, vcc_lo
        s_andn2_b32 s67, s67, vcc_lo
        s_wait_alu 0xfffe
        s_bcnt1_i32_b32 s47, s43
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s47
        s_bcnt1_i32_b32 s47, s67
        s_wait_alu 0xfffe
        s_add_u32 s35, s35, s47
        s_or_b32 exec_lo, s43, s67
        v_lshrrev_b32 v6, 5, v15
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v19, v6, s[52:53]
        s_mov_b32 exec_lo, -1
        v_and_b32 v15, 15, v15
        s_mov_b32 exec_lo, 1
        v_mov_b32 v4, s29
        v_lshlrev_b32 v4, 3, v4
        v_mov_b32 v6, s34
        s_wait_alu 0xfffe
        v_mov_b32 v7, s35
        ds_store_b64 v4, v[6:7] offset:8720
        s_mov_b32 exec_lo, -1
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0
        s_mov_b32 exec_lo, 0xffff
        v_lshlrev_b32 v4, 3, v0
        ds_load_b64 v[6:7], v4 offset:8720
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, -1
        v_cmp_gt_u32 vcc_lo, s29, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, 0, v6, vcc_lo
        v_cndmask_b32 v9, 0, v7, vcc_lo
        v_permlanex16_b32 v4, v6, s24, s25
        v_add_nc_u32 v6, v4, v6
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v4, v7, s24, s25
        v_add_nc_u32 v7, v4, v7
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32_dpp v7, v7, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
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
        v_readfirstlane_b32 s34, v8
        v_readfirstlane_b32 s35, v9
        s_cmp_lg_u32 s29, 0
        s_cbranch_scc1 .Lcounted
        s_mov_b32 exec_lo, 1
        v_mov_b32 v4, s30
        global_store_dword v4, v6, s[12:13]
        global_store_dword v4, v7, s[14:15]
        s_mov_b32 exec_lo, -1
.Lcounted:
        s_mul_i32 s31, ttmp9, 8192
        s_wait_alu 0xfffe
        s_add_u32 s8, s8, s31
        s_addc_u32 s9, s9, 0
        s_add_u32 s10, s10, s31
        s_addc_u32 s11, s11, 0
        s_wait_loadcnt 0x0
        s_mov_b32 exec_lo, s40
        v_mul_lo_u32 v4, v16, s54
        v_add_nc_u32 v4, v4, v12
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v6, s40, s34
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v4, s[8:9]
        s_bcnt1_i32_b32 s46, s40
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_mov_b32 exec_lo, s64
        v_mul_lo_u32 v4, v16, s55
        v_add_nc_u32 v4, v4, v12
        v_mbcnt_lo_u32_b32 v6, s64, s35
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v4, s[10:11]
        s_bcnt1_i32_b32 s46, s64
        s_wait_alu 0xfffe
        s_add_u32 s35, s35, s46
        s_mov_b32 exec_lo, s41
        v_mul_lo_u32 v4, v17, s54
        v_add_nc_u32 v4, v4, v13
        v_mbcnt_lo_u32_b32 v6, s41, s34
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v4, s[8:9]
        s_bcnt1_i32_b32 s46, s41
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_mov_b32 exec_lo, s65
        v_mul_lo_u32 v4, v17, s55
        v_add_nc_u32 v4, v4, v13
        v_mbcnt_lo_u32_b32 v6, s65, s35
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v4, s[10:11]
        s_bcnt1_i32_b32 s46, s65
        s_wait_alu 0xfffe
        s_add_u32 s35, s35, s46
        s_mov_b32 exec_lo, s42
        v_mul_lo_u32 v4, v18, s54
        v_add_nc_u32 v4, v4, v14
        v_mbcnt_lo_u32_b32 v6, s42, s34
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v4, s[8:9]
        s_bcnt1_i32_b32 s46, s42
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_mov_b32 exec_lo, s66
        v_mul_lo_u32 v4, v18, s55
        v_add_nc_u32 v4, v4, v14
        v_mbcnt_lo_u32_b32 v6, s66, s35
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v4, s[10:11]
        s_bcnt1_i32_b32 s46, s66
        s_wait_alu 0xfffe
        s_add_u32 s35, s35, s46
        s_mov_b32 exec_lo, s43
        v_mul_lo_u32 v4, v19, s54
        v_add_nc_u32 v4, v4, v15
        v_mbcnt_lo_u32_b32 v6, s43, s34
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v4, s[8:9]
        s_bcnt1_i32_b32 s46, s43
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s46
        s_mov_b32 exec_lo, s67
        v_mul_lo_u32 v4, v19, s55
        v_add_nc_u32 v4, v4, v15
        v_mbcnt_lo_u32_b32 v6, s67, s35
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v4, s[10:11]
        s_bcnt1_i32_b32 s46, s67
        s_wait_alu 0xfffe
        s_add_u32 s35, s35, s46
        s_endpgm
