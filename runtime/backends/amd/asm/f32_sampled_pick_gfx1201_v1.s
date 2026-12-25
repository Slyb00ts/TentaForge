// =============================================================================
// File: f32_sampled_pick_gfx1201_v1.s
// Description: Project-owned gfx1201 sampled pick over a row of logits (ABI 45 group 42): SampledPickRepr::of_row on the card, one workgroup of eight waves, integer weights and sums, the selection word and a sixteen-byte record.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj f32_sampled_pick_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] the row, s6 its length, s7 top-k, s8 the scale, s9 the mass, s[10:11] the seed,
        // s[12:13] the position, s[14:15] the selection word, s[16:17] the record
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_wait_kmcnt 0x0
        s_mov_b32 s23, 0x3f31725d
        s_mov_b32 s24, 0x3e75edb4
        s_mov_b32 s25, 0x3d648e33
        s_mov_b32 s26, 0x3c13bcbc
        s_mov_b32 s27, 0x3af4ba64
        v_lshlrev_b32_e32 v1, 2, v0
        v_mov_b32_e32 v8, 0
        // the accumulators start at zero, before any wave adds to them
        v_cmp_eq_u32_e64 s56, 0, v0
        s_and_saveexec_b32 s57, s56
        v_mov_b32_e32 v18, 0
        v_mov_b32_e32 v19, 0
        ds_store_b32 v8, v18 offset:2080
        ds_store_b32 v8, v18 offset:2076
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s57
        s_barrier_signal -1
        s_barrier_wait -1
        // ---- the peak, the lowest index holding it, and a NaN or +inf anywhere ----
        v_mov_b32_e32 v5, 0xff800000
        v_mov_b32_e32 v6, -1
        v_mov_b32_e32 v7, 0
        s_mov_b32 s54, 0
.Lpeak_turn:
        s_wait_alu 0xfffe
        s_add_u32 s55, s54, 2048
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s55, s6
        s_cbranch_scc1 .Lpeak_tail
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 0, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v32, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 256, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v33, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 512, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v34, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 768, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v35, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 1024, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v36, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 1280, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v37, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 1536, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v38, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 1792, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v39, v16, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 0, v9
        v_cmp_lt_f32_e64 s56, v5, v32
        v_cmp_eq_f32_e64 s57, v5, v32
        v_cmp_gt_u32_e64 s59, v6, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v32, s56
        v_cndmask_b32_e64 v6, v6, v9, s56
        v_cmp_u_f32_e64 s56, v32, v32
        v_cmp_eq_f32_e64 s57, 0x7f800000, v32
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_or_b32_e32 v7, v7, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 256, v9
        v_cmp_lt_f32_e64 s56, v5, v33
        v_cmp_eq_f32_e64 s57, v5, v33
        v_cmp_gt_u32_e64 s59, v6, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v33, s56
        v_cndmask_b32_e64 v6, v6, v9, s56
        v_cmp_u_f32_e64 s56, v33, v33
        v_cmp_eq_f32_e64 s57, 0x7f800000, v33
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_or_b32_e32 v7, v7, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 512, v9
        v_cmp_lt_f32_e64 s56, v5, v34
        v_cmp_eq_f32_e64 s57, v5, v34
        v_cmp_gt_u32_e64 s59, v6, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v34, s56
        v_cndmask_b32_e64 v6, v6, v9, s56
        v_cmp_u_f32_e64 s56, v34, v34
        v_cmp_eq_f32_e64 s57, 0x7f800000, v34
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_or_b32_e32 v7, v7, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 768, v9
        v_cmp_lt_f32_e64 s56, v5, v35
        v_cmp_eq_f32_e64 s57, v5, v35
        v_cmp_gt_u32_e64 s59, v6, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v35, s56
        v_cndmask_b32_e64 v6, v6, v9, s56
        v_cmp_u_f32_e64 s56, v35, v35
        v_cmp_eq_f32_e64 s57, 0x7f800000, v35
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_or_b32_e32 v7, v7, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1024, v9
        v_cmp_lt_f32_e64 s56, v5, v36
        v_cmp_eq_f32_e64 s57, v5, v36
        v_cmp_gt_u32_e64 s59, v6, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v36, s56
        v_cndmask_b32_e64 v6, v6, v9, s56
        v_cmp_u_f32_e64 s56, v36, v36
        v_cmp_eq_f32_e64 s57, 0x7f800000, v36
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_or_b32_e32 v7, v7, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1280, v9
        v_cmp_lt_f32_e64 s56, v5, v37
        v_cmp_eq_f32_e64 s57, v5, v37
        v_cmp_gt_u32_e64 s59, v6, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v37, s56
        v_cndmask_b32_e64 v6, v6, v9, s56
        v_cmp_u_f32_e64 s56, v37, v37
        v_cmp_eq_f32_e64 s57, 0x7f800000, v37
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_or_b32_e32 v7, v7, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1536, v9
        v_cmp_lt_f32_e64 s56, v5, v38
        v_cmp_eq_f32_e64 s57, v5, v38
        v_cmp_gt_u32_e64 s59, v6, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v38, s56
        v_cndmask_b32_e64 v6, v6, v9, s56
        v_cmp_u_f32_e64 s56, v38, v38
        v_cmp_eq_f32_e64 s57, 0x7f800000, v38
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_or_b32_e32 v7, v7, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1792, v9
        v_cmp_lt_f32_e64 s56, v5, v39
        v_cmp_eq_f32_e64 s57, v5, v39
        v_cmp_gt_u32_e64 s59, v6, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v39, s56
        v_cndmask_b32_e64 v6, v6, v9, s56
        v_cmp_u_f32_e64 s56, v39, v39
        v_cmp_eq_f32_e64 s57, 0x7f800000, v39
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_or_b32_e32 v7, v7, v17
        s_mov_b32 s54, s55
        s_branch .Lpeak_turn
.Lpeak_tail:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s54, s6
        s_cbranch_scc1 .Lpeak_done
        v_add_nc_u32_e32 v9, s54, v0
        v_cmp_gt_u32_e64 s60, s6, v9
        s_and_saveexec_b32 s61, s60
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v32, v16, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_lt_f32_e64 s56, v5, v32
        v_cmp_eq_f32_e64 s57, v5, v32
        v_cmp_gt_u32_e64 s59, v6, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v32, s56
        v_cndmask_b32_e64 v6, v6, v9, s56
        v_cmp_u_f32_e64 s56, v32, v32
        v_cmp_eq_f32_e64 s57, 0x7f800000, v32
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_or_b32_e32 v7, v7, v17
        s_mov_b32 exec_lo, s61
        s_add_u32 s54, s54, 256
        s_branch .Lpeak_tail
.Lpeak_done:
        v_mov_b32 v18, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_mov_b32 v19, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e64 s56, v5, v18
        v_cmp_eq_f32_e64 s57, v5, v18
        v_cmp_gt_u32_e64 s59, v6, v19
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v18, s56
        v_cndmask_b32_e64 v6, v6, v19, s56
        v_mov_b32 v18, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_mov_b32 v19, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e64 s56, v5, v18
        v_cmp_eq_f32_e64 s57, v5, v18
        v_cmp_gt_u32_e64 s59, v6, v19
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v18, s56
        v_cndmask_b32_e64 v6, v6, v19, s56
        v_mov_b32 v18, v5 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v19, v6 row_half_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e64 s56, v5, v18
        v_cmp_eq_f32_e64 s57, v5, v18
        v_cmp_gt_u32_e64 s59, v6, v19
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v18, s56
        v_cndmask_b32_e64 v6, v6, v19, s56
        v_mov_b32 v18, v5 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v19, v6 row_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e64 s56, v5, v18
        v_cmp_eq_f32_e64 s57, v5, v18
        v_cmp_gt_u32_e64 s59, v6, v19
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v18, s56
        v_cndmask_b32_e64 v6, v6, v19, s56
        v_permlanex16_b32 v18, v5, 0, 0
        v_permlanex16_b32 v19, v6, 0, 0
        v_cmp_lt_f32_e64 s56, v5, v18
        v_cmp_eq_f32_e64 s57, v5, v18
        v_cmp_gt_u32_e64 s59, v6, v19
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v18, s56
        v_cndmask_b32_e64 v6, v6, v19, s56
        ds_or_b32 v8, v7 offset:2080
        v_lshrrev_b32_e32 v16, 5, v0
        v_lshlrev_b32_e32 v16, 3, v16
        v_and_b32_e32 v17, 31, v0
        v_cmp_eq_u32_e64 s56, 0, v17
        s_and_saveexec_b32 s57, s56
        ds_store_b64 v16, v[5:6] offset:2088
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32_e32 v5, 0xff800000
        v_mov_b32_e32 v6, -1
        ds_load_b64 v[18:19], v8 offset:2088
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e64 s56, v5, v18
        v_cmp_eq_f32_e64 s57, v5, v18
        v_cmp_gt_u32_e64 s59, v6, v19
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v18, s56
        v_cndmask_b32_e64 v6, v6, v19, s56
        ds_load_b64 v[18:19], v8 offset:2096
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e64 s56, v5, v18
        v_cmp_eq_f32_e64 s57, v5, v18
        v_cmp_gt_u32_e64 s59, v6, v19
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v18, s56
        v_cndmask_b32_e64 v6, v6, v19, s56
        ds_load_b64 v[18:19], v8 offset:2104
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e64 s56, v5, v18
        v_cmp_eq_f32_e64 s57, v5, v18
        v_cmp_gt_u32_e64 s59, v6, v19
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v18, s56
        v_cndmask_b32_e64 v6, v6, v19, s56
        ds_load_b64 v[18:19], v8 offset:2112
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e64 s56, v5, v18
        v_cmp_eq_f32_e64 s57, v5, v18
        v_cmp_gt_u32_e64 s59, v6, v19
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v18, s56
        v_cndmask_b32_e64 v6, v6, v19, s56
        ds_load_b64 v[18:19], v8 offset:2120
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e64 s56, v5, v18
        v_cmp_eq_f32_e64 s57, v5, v18
        v_cmp_gt_u32_e64 s59, v6, v19
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v18, s56
        v_cndmask_b32_e64 v6, v6, v19, s56
        ds_load_b64 v[18:19], v8 offset:2128
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e64 s56, v5, v18
        v_cmp_eq_f32_e64 s57, v5, v18
        v_cmp_gt_u32_e64 s59, v6, v19
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v18, s56
        v_cndmask_b32_e64 v6, v6, v19, s56
        ds_load_b64 v[18:19], v8 offset:2136
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e64 s56, v5, v18
        v_cmp_eq_f32_e64 s57, v5, v18
        v_cmp_gt_u32_e64 s59, v6, v19
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v18, s56
        v_cndmask_b32_e64 v6, v6, v19, s56
        ds_load_b64 v[18:19], v8 offset:2144
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e64 s56, v5, v18
        v_cmp_eq_f32_e64 s57, v5, v18
        v_cmp_gt_u32_e64 s59, v6, v19
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v18, s56
        v_cndmask_b32_e64 v6, v6, v19, s56
        ds_load_b32 v7, v8 offset:2080
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s20, v5
        v_readfirstlane_b32 s21, v6
        v_readfirstlane_b32 s22, v7
        // a NaN or +inf anywhere, or no number above -inf: no token
        s_mov_b32 s52, -1
        s_mov_b32 s44, 0
        s_mov_b32 s53, 0
        s_cmp_lg_u32 s22, 0
        s_cbranch_scc1 .Lanswer
        s_cmp_eq_u32 s20, 0xff800000
        s_cbranch_scc1 .Lanswer
        // ---- the rounds of the draw ----
        // round zero's eligible elements are every element: ranked before (-inf, u32::MAX)
        s_mov_b32 s28, 0xff800000
        s_mov_b32 s29, -1
        s_mov_b32 s31, 0
.Lround:
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_eq_u32_e64 s56, 0, v0
        s_and_saveexec_b32 s57, s56
        v_mov_b32_e32 v18, 0
        v_mov_b32_e32 v19, 0
        ds_store_b64 v8, v[18:19] offset:2064
        ds_store_b32 v8, v18 offset:2072
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_mov_b32_e32 v2, 0
        v_mov_b32_e32 v3, 0
        v_mov_b32_e32 v4, 0
        s_mov_b32 s54, 0
.Leligible_turn:
        s_wait_alu 0xfffe
        s_add_u32 s55, s54, 2048
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s55, s6
        s_cbranch_scc1 .Leligible_tail
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 0, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v32, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 256, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v33, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 512, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v34, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 768, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v35, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 1024, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v36, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 1280, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v37, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 1536, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v38, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 1792, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v39, v16, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 0, v9
        v_sub_f32_e64 v10, v32, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v32, s28
        v_cmp_eq_f32_e64 s57, v32, s28
        v_cmp_gt_u32_e64 s59, s29, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cmp_ne_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v4, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 256, v9
        v_sub_f32_e64 v10, v33, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v33, s28
        v_cmp_eq_f32_e64 s57, v33, s28
        v_cmp_gt_u32_e64 s59, s29, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cmp_ne_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v4, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 512, v9
        v_sub_f32_e64 v10, v34, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v34, s28
        v_cmp_eq_f32_e64 s57, v34, s28
        v_cmp_gt_u32_e64 s59, s29, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cmp_ne_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v4, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 768, v9
        v_sub_f32_e64 v10, v35, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v35, s28
        v_cmp_eq_f32_e64 s57, v35, s28
        v_cmp_gt_u32_e64 s59, s29, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cmp_ne_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v4, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1024, v9
        v_sub_f32_e64 v10, v36, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v36, s28
        v_cmp_eq_f32_e64 s57, v36, s28
        v_cmp_gt_u32_e64 s59, s29, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cmp_ne_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v4, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1280, v9
        v_sub_f32_e64 v10, v37, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v37, s28
        v_cmp_eq_f32_e64 s57, v37, s28
        v_cmp_gt_u32_e64 s59, s29, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cmp_ne_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v4, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1536, v9
        v_sub_f32_e64 v10, v38, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v38, s28
        v_cmp_eq_f32_e64 s57, v38, s28
        v_cmp_gt_u32_e64 s59, s29, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cmp_ne_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v4, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1792, v9
        v_sub_f32_e64 v10, v39, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v39, s28
        v_cmp_eq_f32_e64 s57, v39, s28
        v_cmp_gt_u32_e64 s59, s29, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cmp_ne_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v4, v17
        s_mov_b32 s54, s55
        s_branch .Leligible_turn
.Leligible_tail:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s54, s6
        s_cbranch_scc1 .Leligible_done
        v_add_nc_u32_e32 v9, s54, v0
        v_cmp_gt_u32_e64 s60, s6, v9
        s_and_saveexec_b32 s61, s60
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v32, v16, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_sub_f32_e64 v10, v32, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v32, s28
        v_cmp_eq_f32_e64 s57, v32, s28
        v_cmp_gt_u32_e64 s59, s29, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cmp_ne_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v4, v17
        s_mov_b32 exec_lo, s61
        s_add_u32 s54, s54, 256
        s_branch .Leligible_tail
.Leligible_done:
        // round zero counts the candidates
        s_cmp_lg_u32 s31, 0
        s_cbranch_scc1 .Lcounted
        ds_add_u32 v8, v4 offset:2076
.Lcounted:
        v_mov_b32_e32 v20, v2
        v_mov_b32_e32 v21, v3
        v_lshlrev_b32_e32 v16, 3, v0
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 1, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 8, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 2, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 16, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 4, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 32, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 8, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 64, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 16, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 128, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 32, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 256, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 64, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 512, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 128, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 1024, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[18:19], v8 offset:2040
        ds_load_b32 v17, v8 offset:2076
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s36, v18
        v_readfirstlane_b32 s37, v19
        s_cmp_lg_u32 s31, 0
        s_cbranch_scc1 .Ltargeted
        v_readfirstlane_b32 s44, v17
        s_mov_b64 s[32:33], s[36:37]
        s_lshr_b64 s[56:57], s[32:33], 24
        s_wait_alu 0xfffe
        s_mul_i32 s34, s56, s9
        s_mul_hi_u32 s35, s56, s9
        s_mul_i32 s58, s57, s9
        s_wait_alu 0xfffe
        s_add_u32 s35, s35, s58
        s_and_b32 s60, s32, 0xffffff
        s_wait_alu 0xfffe
        s_mul_i32 s62, s60, s9
        s_mul_hi_u32 s63, s60, s9
        s_add_u32 s62, s62, 0xffffff
        s_addc_u32 s63, s63, 0
        s_lshr_b64 s[62:63], s[62:63], 24
        s_add_u32 s34, s34, s62
        s_addc_u32 s35, s35, s63
.Ltargeted:
        // no eligible weight: the peak
        s_cmp_eq_u64 s[36:37], 0
        s_cbranch_scc1 .Lpeak
        s_mov_b64 s[40:41], s[12:13]
        s_mov_b32 s64, 0x7f4a7c15
        s_mov_b32 s65, 0x9e3779b9
        s_mul_hi_u32 s66, s40, s64
        s_mul_i32 s67, s40, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s41, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s40, s40, s64
        s_mov_b32 s41, s66
        s_add_u32 s40, s40, s10
        s_addc_u32 s41, s41, s11
        s_add_u32 s40, s40, s31
        s_addc_u32 s41, s41, 0
        s_lshr_b64 s[62:63], s[40:41], 30
        s_xor_b64 s[40:41], s[40:41], s[62:63]
        s_mov_b32 s64, 0x1ce4e5b9
        s_mov_b32 s65, 0xbf58476d
        s_mul_hi_u32 s66, s40, s64
        s_mul_i32 s67, s40, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s41, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s40, s40, s64
        s_mov_b32 s41, s66
        s_lshr_b64 s[62:63], s[40:41], 27
        s_xor_b64 s[40:41], s[40:41], s[62:63]
        s_mov_b32 s64, 0x133111eb
        s_mov_b32 s65, 0x94d049bb
        s_mul_hi_u32 s66, s40, s64
        s_mul_i32 s67, s40, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s41, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s40, s40, s64
        s_mov_b32 s41, s66
        s_lshr_b64 s[62:63], s[40:41], 31
        s_xor_b64 s[40:41], s[40:41], s[62:63]
        s_xor_b32 s40, s40, s31
        s_lshr_b64 s[62:63], s[40:41], 30
        s_xor_b64 s[40:41], s[40:41], s[62:63]
        s_mov_b32 s64, 0x1ce4e5b9
        s_mov_b32 s65, 0xbf58476d
        s_mul_hi_u32 s66, s40, s64
        s_mul_i32 s67, s40, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s41, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s40, s40, s64
        s_mov_b32 s41, s66
        s_lshr_b64 s[62:63], s[40:41], 27
        s_xor_b64 s[40:41], s[40:41], s[62:63]
        s_mov_b32 s64, 0x133111eb
        s_mov_b32 s65, 0x94d049bb
        s_mul_hi_u32 s66, s40, s64
        s_mul_i32 s67, s40, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s41, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s40, s40, s64
        s_mov_b32 s41, s66
        s_lshr_b64 s[62:63], s[40:41], 31
        s_xor_b64 s[40:41], s[40:41], s[62:63]
        s_mul_hi_u32 s56, s40, s36
        s_mul_i32 s57, s40, s37
        s_mul_hi_u32 s58, s40, s37
        s_mul_i32 s59, s41, s36
        s_mul_hi_u32 s60, s41, s36
        s_mul_i32 s61, s41, s37
        s_mul_hi_u32 s62, s41, s37
        // the middle word and its carries
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s57
        s_addc_u32 s63, 0, 0
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s59
        s_addc_u32 s63, s63, 0
        // the high word
        s_add_u32 s38, s61, s58
        s_addc_u32 s39, s62, 0
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s60
        s_addc_u32 s39, s39, 0
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s63
        s_addc_u32 s39, s39, 0
        // the thread whose span of the scan holds the point
        v_sub_co_u32 v22, vcc_lo, v2, v20
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v23, vcc_lo, v3, v21, vcc_lo
        s_wait_alu 0xfffe
        v_cmp_le_u64_e64 s56, v[22:23], s[38:39]
        v_cmp_lt_u64_e64 s57, s[38:39], v[2:3]
        s_and_b32 s56, s56, s57
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v22, vcc_lo, s38, v22
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v23, vcc_lo, s39, v23, vcc_lo
        ds_store_b32 v8, v0 offset:2048
        ds_store_b64 v8, v[22:23] offset:2056
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v17, v8 offset:2048
        ds_load_b64 v[18:19], v8 offset:2056
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s49, v17
        v_readfirstlane_b32 s50, v18
        v_readfirstlane_b32 s51, v19
        // ---- that thread's elements, four a thread in order ----
        v_mov_b32_e32 v2, 0
        v_mov_b32_e32 v3, 0
        v_mov_b32_e32 v44, 0
        v_lshlrev_b32_e32 v9, 10, v0
        s_wait_alu 0xf1ff
        v_add_nc_u32_e32 v9, s49, v9
        v_cmp_gt_u32_e64 s60, s6, v9
        s_and_saveexec_b32 s61, s60
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v40, v16, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_sub_f32_e64 v10, v40, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v40, s28
        v_cmp_eq_f32_e64 s57, v40, s28
        v_cmp_gt_u32_e64 s59, s29, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v44, 0, v15, s57
        s_mov_b32 exec_lo, s61
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_mov_b32_e32 v45, 0
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s49, v9
        v_add_nc_u32_e32 v9, 256, v9
        v_cmp_gt_u32_e64 s60, s6, v9
        s_and_saveexec_b32 s61, s60
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v41, v16, s[4:5]
        s_wait_loadcnt 0x0
        v_sub_f32_e64 v10, v41, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v41, s28
        v_cmp_eq_f32_e64 s57, v41, s28
        v_cmp_gt_u32_e64 s59, s29, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v45, 0, v15, s57
        s_mov_b32 exec_lo, s61
        v_add_co_u32 v2, vcc_lo, v2, v45
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_mov_b32_e32 v46, 0
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s49, v9
        v_add_nc_u32_e32 v9, 512, v9
        v_cmp_gt_u32_e64 s60, s6, v9
        s_and_saveexec_b32 s61, s60
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v42, v16, s[4:5]
        s_wait_loadcnt 0x0
        v_sub_f32_e64 v10, v42, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v42, s28
        v_cmp_eq_f32_e64 s57, v42, s28
        v_cmp_gt_u32_e64 s59, s29, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v46, 0, v15, s57
        s_mov_b32 exec_lo, s61
        v_add_co_u32 v2, vcc_lo, v2, v46
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_mov_b32_e32 v47, 0
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s49, v9
        v_add_nc_u32_e32 v9, 768, v9
        v_cmp_gt_u32_e64 s60, s6, v9
        s_and_saveexec_b32 s61, s60
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v43, v16, s[4:5]
        s_wait_loadcnt 0x0
        v_sub_f32_e64 v10, v43, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v43, s28
        v_cmp_eq_f32_e64 s57, v43, s28
        v_cmp_gt_u32_e64 s59, s29, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, 0, v15, s57
        s_mov_b32 exec_lo, s61
        v_add_co_u32 v2, vcc_lo, v2, v47
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_mov_b32_e32 v20, v2
        v_mov_b32_e32 v21, v3
        v_lshlrev_b32_e32 v16, 3, v0
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 1, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 8, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 2, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 16, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 4, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 32, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 8, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 64, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 16, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 128, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 32, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 256, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 64, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 512, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 128, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 1024, v16
        ds_load_b64 v[18:19], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_store_b64 v16, v[2:3] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_sub_co_u32 v22, vcc_lo, v2, v20
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v23, vcc_lo, v3, v21, vcc_lo
        v_cmp_le_u64_e64 s56, v[22:23], s[50:51]
        v_cmp_lt_u64_e64 s57, s[50:51], v[2:3]
        s_and_b32 s56, s56, s57
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        v_mov_b32_e32 v24, -1
        v_add_co_u32 v22, vcc_lo, v22, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v23, vcc_lo, 0, v23, vcc_lo
        v_cmp_lt_u64_e64 s58, s[50:51], v[22:23]
        v_cmp_eq_u32_e64 s59, -1, v24
        s_and_b32 s58, s58, s59
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s49, v9
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v24, v24, v9, s58
        v_add_co_u32 v22, vcc_lo, v22, v45
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v23, vcc_lo, 0, v23, vcc_lo
        v_cmp_lt_u64_e64 s58, s[50:51], v[22:23]
        v_cmp_eq_u32_e64 s59, -1, v24
        s_and_b32 s58, s58, s59
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s49, v9
        v_add_nc_u32_e32 v9, 256, v9
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v24, v24, v9, s58
        v_add_co_u32 v22, vcc_lo, v22, v46
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v23, vcc_lo, 0, v23, vcc_lo
        v_cmp_lt_u64_e64 s58, s[50:51], v[22:23]
        v_cmp_eq_u32_e64 s59, -1, v24
        s_and_b32 s58, s58, s59
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s49, v9
        v_add_nc_u32_e32 v9, 512, v9
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v24, v24, v9, s58
        v_add_co_u32 v22, vcc_lo, v22, v47
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v23, vcc_lo, 0, v23, vcc_lo
        v_cmp_lt_u64_e64 s58, s[50:51], v[22:23]
        v_cmp_eq_u32_e64 s59, -1, v24
        s_and_b32 s58, s58, s59
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s49, v9
        v_add_nc_u32_e32 v9, 768, v9
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v24, v24, v9, s58
        ds_store_b32 v8, v24 offset:2052
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s57
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v17, v8 offset:2052
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s42, v17
        // its value, through the vector path every sweep reads the row by
        s_lshl_b32 s60, s42, 2
        s_wait_alu 0xfffe
        v_mov_b32_e32 v16, s60
        global_load_dword v17, v16, s[4:5]
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s43, v17
        // ---- the weight and the count ranked before the drawn element ----
        v_mov_b32_e32 v2, 0
        v_mov_b32_e32 v3, 0
        v_mov_b32_e32 v4, 0
        s_mov_b32 s54, 0
.Lbefore_turn:
        s_wait_alu 0xfffe
        s_add_u32 s55, s54, 2048
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s55, s6
        s_cbranch_scc1 .Lbefore_tail
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 0, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v32, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 256, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v33, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 512, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v34, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 768, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v35, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 1024, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v36, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 1280, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v37, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 1536, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v38, v16, s[4:5]
        v_add_nc_u32_e32 v16, s54, v0
        v_add_nc_u32_e32 v16, 1792, v16
        v_lshlrev_b32_e32 v16, 2, v16
        global_load_dword v39, v16, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 0, v9
        v_sub_f32_e64 v10, v32, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v32, s43
        v_cmp_eq_f32_e64 s57, v32, s43
        v_cmp_gt_u32_e64 s59, s42, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cndmask_b32_e64 v17, 0, 1, s57
        v_add_nc_u32_e32 v4, v4, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 256, v9
        v_sub_f32_e64 v10, v33, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v33, s43
        v_cmp_eq_f32_e64 s57, v33, s43
        v_cmp_gt_u32_e64 s59, s42, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cndmask_b32_e64 v17, 0, 1, s57
        v_add_nc_u32_e32 v4, v4, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 512, v9
        v_sub_f32_e64 v10, v34, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v34, s43
        v_cmp_eq_f32_e64 s57, v34, s43
        v_cmp_gt_u32_e64 s59, s42, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cndmask_b32_e64 v17, 0, 1, s57
        v_add_nc_u32_e32 v4, v4, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 768, v9
        v_sub_f32_e64 v10, v35, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v35, s43
        v_cmp_eq_f32_e64 s57, v35, s43
        v_cmp_gt_u32_e64 s59, s42, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cndmask_b32_e64 v17, 0, 1, s57
        v_add_nc_u32_e32 v4, v4, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1024, v9
        v_sub_f32_e64 v10, v36, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v36, s43
        v_cmp_eq_f32_e64 s57, v36, s43
        v_cmp_gt_u32_e64 s59, s42, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cndmask_b32_e64 v17, 0, 1, s57
        v_add_nc_u32_e32 v4, v4, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1280, v9
        v_sub_f32_e64 v10, v37, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v37, s43
        v_cmp_eq_f32_e64 s57, v37, s43
        v_cmp_gt_u32_e64 s59, s42, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cndmask_b32_e64 v17, 0, 1, s57
        v_add_nc_u32_e32 v4, v4, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1536, v9
        v_sub_f32_e64 v10, v38, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v38, s43
        v_cmp_eq_f32_e64 s57, v38, s43
        v_cmp_gt_u32_e64 s59, s42, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cndmask_b32_e64 v17, 0, 1, s57
        v_add_nc_u32_e32 v4, v4, v17
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1792, v9
        v_sub_f32_e64 v10, v39, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v39, s43
        v_cmp_eq_f32_e64 s57, v39, s43
        v_cmp_gt_u32_e64 s59, s42, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cndmask_b32_e64 v17, 0, 1, s57
        v_add_nc_u32_e32 v4, v4, v17
        s_mov_b32 s54, s55
        s_branch .Lbefore_turn
.Lbefore_tail:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s54, s6
        s_cbranch_scc1 .Lbefore_done
        v_add_nc_u32_e32 v9, s54, v0
        v_cmp_gt_u32_e64 s60, s6, v9
        s_and_saveexec_b32 s61, s60
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v32, v16, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_sub_f32_e64 v10, v32, s20
        v_mul_f32_e64 v10, v10, s8
        v_cmp_le_f32_e64 s58, 0xc1f80000, v10
        v_floor_f32_e32 v11, v10
        v_sub_f32_e32 v12, v10, v11
        v_fma_f32 v13, s27, v12, s26
        v_fma_f32 v13, v13, v12, s25
        v_fma_f32 v13, v13, v12, s24
        v_fma_f32 v13, v13, v12, s23
        v_fma_f32 v13, v13, v12, 1.0
        v_cvt_i32_f32_e32 v14, v11
        v_add_nc_u32_e32 v14, 31, v14
        v_ldexp_f32 v13, v13, v14
        v_cvt_u32_f32_e32 v15, v13
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_cmp_gt_f32_e64 s56, v32, s43
        v_cmp_eq_f32_e64 s57, v32, s43
        v_cmp_gt_u32_e64 s59, s42, v9
        s_and_b32 s57, s57, s59
        s_wait_alu 0xfffe
        s_or_b32 s57, s56, s57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s57
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cndmask_b32_e64 v17, 0, 1, s57
        v_add_nc_u32_e32 v4, v4, v17
        s_mov_b32 exec_lo, s61
        s_add_u32 s54, s54, 256
        s_branch .Lbefore_tail
.Lbefore_done:
        ds_add_u64 v8, v[2:3] offset:2064
        ds_add_u32 v8, v4 offset:2072
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[18:19], v8 offset:2064
        ds_load_b32 v17, v8 offset:2072
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s46, v18
        v_readfirstlane_b32 s47, v19
        v_readfirstlane_b32 s48, v17
        // kept when the weight before it is below the target and, under a bound, the count is below it
        s_mov_b32 s52, s42
        s_add_u32 s53, s31, 1
        s_wait_alu 0xf1ff
        v_cmp_lt_u64_e64 s56, s[46:47], s[34:35]
        s_cmp_eq_u32 s56, 0
        s_cbranch_scc1 .Lrefused
        s_cmp_eq_u32 s7, 0
        s_cbranch_scc1 .Lanswer
        s_cmp_lt_u32 s48, s7
        s_cbranch_scc1 .Lanswer
.Lrefused:
        s_mov_b32 s28, s43
        s_mov_b32 s29, s42
        s_add_u32 s31, s31, 1
        s_cmp_lt_u32 s31, 32
        s_cbranch_scc1 .Lround
.Lpeak:
        s_mov_b32 s52, s21
        s_mov_b32 s53, 33
        // ---- one thread writes the word and the record ----
.Lanswer:
        v_cmp_eq_u32_e64 s56, 0, v0
        s_and_saveexec_b32 s57, s56
        v_mov_b32_e32 v52, s52
        v_mov_b32_e32 v53, s44
        v_mov_b32_e32 v54, s53
        v_mov_b32_e32 v55, 0
        global_store_dword v8, v52, s[14:15]
        global_store_dwordx4 v8, v[52:55], s[16:17]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_endpgm
