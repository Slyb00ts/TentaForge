// =============================================================================
// File: nano_sample_peak_gfx1201_v1.s
// Description: The peak of a Nano sampling row, shared with the ranks before either pass over weights.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sample_peak_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0
        s_load_dwordx4 s[12:15], s[0:1], 32
        s_load_dwordx4 s[28:31], s[0:1], 48
        s_mov_b32 s16, ttmp9
        s_lshl_b32 s19, s16, 10
        v_lshlrev_b32_e32 v1, 3, v0
        v_add_nc_u32_e32 v1, s19, v1
        s_wait_kmcnt 0
        s_bitcmp1_b32 s16, 5
        s_cselect_b32 s17, s13, s12
        s_cselect_b32 s18, s15, s14
        s_bitcmp1_b32 s16, 6
        s_wait_alu 0xfffe
        s_cselect_b32 s17, s18, s17
        s_and_b32 s18, s16, 31
        s_wait_alu 0xfffe
        s_bitcmp1_b32 s17, s18
        s_cbranch_scc0 .Lend
        global_load_dwordx2 v[24:25], v1, s[4:5] offset:0
        global_load_dwordx2 v[26:27], v1, s[4:5] offset:256
        global_load_dwordx2 v[28:29], v1, s[4:5] offset:512
        global_load_dwordx2 v[30:31], v1, s[4:5] offset:768
        s_wait_loadcnt 0
        v_lshrrev_b32_e32 v12, 31, v24
        v_and_b32_e32 v8, 0x7ffff, v24
        v_mov_b32_e32 v4, v25
        v_lshrrev_b32_e32 v13, 31, v26
        v_and_b32_e32 v9, 0x7ffff, v26
        v_mov_b32_e32 v5, v27
        v_lshrrev_b32_e32 v14, 31, v28
        v_and_b32_e32 v10, 0x7ffff, v28
        v_mov_b32_e32 v6, v29
        v_lshrrev_b32_e32 v15, 31, v30
        v_and_b32_e32 v11, 0x7ffff, v30
        v_mov_b32_e32 v7, v31
        v_cmp_lt_f32_e64 s24, v4, v5
        v_cmp_eq_f32_e64 s25, v4, v5
        v_cmp_gt_u32_e64 s26, v8, v9
        v_add_nc_u32_e32 v12, v12, v13
        s_and_b32 s25, s25, s26
        s_or_b32 s24, s24, s25
        v_cndmask_b32_e64 v4, v4, v5, s24
        v_cndmask_b32_e64 v8, v8, v9, s24
        v_cmp_lt_f32_e64 s24, v4, v6
        v_cmp_eq_f32_e64 s25, v4, v6
        v_cmp_gt_u32_e64 s26, v8, v10
        v_add_nc_u32_e32 v12, v12, v14
        s_and_b32 s25, s25, s26
        s_wait_alu 0xfffe
        s_or_b32 s24, s24, s25
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v4, v4, v6, s24
        v_cndmask_b32_e64 v8, v8, v10, s24
        v_cmp_lt_f32_e64 s24, v4, v7
        v_cmp_eq_f32_e64 s25, v4, v7
        v_cmp_gt_u32_e64 s26, v8, v11
        v_add_nc_u32_e32 v12, v12, v15
        s_and_b32 s25, s25, s26
        s_wait_alu 0xfffe
        s_or_b32 s24, s24, s25
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v4, v4, v7, s24
        v_cndmask_b32_e64 v8, v8, v11, s24
        v_mov_b32 v5, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_mov_b32 v9, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_mov_b32 v13, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e64 s24, v4, v5
        v_cmp_eq_f32_e64 s25, v4, v5
        v_cmp_gt_u32_e64 s26, v8, v9
        v_add_nc_u32_e32 v12, v12, v13
        s_and_b32 s25, s25, s26
        s_wait_alu 0xfffe
        s_or_b32 s24, s24, s25
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v4, v4, v5, s24
        v_cndmask_b32_e64 v8, v8, v9, s24
        v_mov_b32 v5, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_mov_b32 v9, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_mov_b32 v13, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e64 s24, v4, v5
        v_cmp_eq_f32_e64 s25, v4, v5
        v_cmp_gt_u32_e64 s26, v8, v9
        v_add_nc_u32_e32 v12, v12, v13
        s_and_b32 s25, s25, s26
        s_wait_alu 0xfffe
        s_or_b32 s24, s24, s25
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v4, v4, v5, s24
        v_cndmask_b32_e64 v8, v8, v9, s24
        v_mov_b32 v5, v4 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v9, v8 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v13, v12 row_half_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e64 s24, v4, v5
        v_cmp_eq_f32_e64 s25, v4, v5
        v_cmp_gt_u32_e64 s26, v8, v9
        v_add_nc_u32_e32 v12, v12, v13
        s_and_b32 s25, s25, s26
        s_wait_alu 0xfffe
        s_or_b32 s24, s24, s25
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v4, v4, v5, s24
        v_cndmask_b32_e64 v8, v8, v9, s24
        v_mov_b32 v5, v4 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v9, v8 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v13, v12 row_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e64 s24, v4, v5
        v_cmp_eq_f32_e64 s25, v4, v5
        v_cmp_gt_u32_e64 s26, v8, v9
        v_add_nc_u32_e32 v12, v12, v13
        s_and_b32 s25, s25, s26
        s_wait_alu 0xfffe
        s_or_b32 s24, s24, s25
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v4, v4, v5, s24
        v_cndmask_b32_e64 v8, v8, v9, s24
        v_permlanex16_b32 v5, v4, 0, 0
        v_permlanex16_b32 v9, v8, 0, 0
        v_permlanex16_b32 v13, v12, 0, 0
        v_cmp_lt_f32_e64 s24, v4, v5
        v_cmp_eq_f32_e64 s25, v4, v5
        v_cmp_gt_u32_e64 s26, v8, v9
        v_add_nc_u32_e32 v12, v12, v13
        s_and_b32 s25, s25, s26
        s_wait_alu 0xfffe
        s_or_b32 s24, s24, s25
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v4, v4, v5, s24
        v_cndmask_b32_e64 v8, v8, v9, s24
        s_mov_b32 exec_lo, 1
        s_lshl_b32 s19, s16, 5
        s_wait_alu 0xfffe
        v_mov_b32_e32 v1, s19
        v_mov_b32_e32 v2, 0xff800000
        v_cmp_ne_u32_e64 s24, 0, v12
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v4, v4, v2, s24
        global_store_dword v1, v4, s[8:9]
        s_cmp_eq_u32 s6, 1
        s_cbranch_scc1 .Lstored
        global_store_dword v1, v4, s[10:11]
        s_cmp_eq_u32 s6, 2
        s_cbranch_scc1 .Lstored
        global_store_dword v1, v4, s[28:29]
        s_cmp_eq_u32 s6, 3
        s_cbranch_scc1 .Lstored
        global_store_dword v1, v4, s[30:31]
.Lstored:
        s_wait_storecnt 0
.Lend:
        s_endpgm
