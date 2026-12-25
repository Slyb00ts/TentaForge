// =============================================================================
// File: f32_speculative_pick_gfx1201_v1.s
// Description: Project-owned gfx1201 speculative pick over a row of logits judging one drafted token (ABI 46 group 42): SpeculativePickRepr::of_row on the card, one workgroup of eight waves, the nucleus by an exact weighted radix select, the acceptance test and the residual draw in integers, the selection word and a sixteen-byte record.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj f32_speculative_pick_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] the row, s6 its length, s7 top-k, s8 the scale, s9 the mass, s[10:11] the seed,
        // s[12:13] the position, s[14:15] the selection word, s[16:17] the record, s18 the draft lane;
        // the sixteen candidate ids at byte 64, their drafter weights at byte 128
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx16 s[68:83], s[0:1], 0x40
        s_load_dwordx16 s[84:99], s[0:1], 0x80
        s_wait_kmcnt 0x0
        s_mov_b32 s23, 0x3f31725d
        s_mov_b32 s24, 0x3e75edb4
        s_mov_b32 s25, 0x3d648e33
        s_mov_b32 s26, 0x3c13bcbc
        s_mov_b32 s27, 0x3af4ba64
        v_lshlrev_b32_e32 v1, 2, v0
        v_mov_b32_e32 v8, 0
        // the candidates into lanes, M_d their weights' sum, x and V(x) the draft lane's
        v_writelane_b32 v41, s68, 0
        v_writelane_b32 v42, s84, 0
        v_writelane_b32 v41, s69, 1
        v_writelane_b32 v42, s85, 1
        v_writelane_b32 v41, s70, 2
        v_writelane_b32 v42, s86, 2
        v_writelane_b32 v41, s71, 3
        v_writelane_b32 v42, s87, 3
        v_writelane_b32 v41, s72, 4
        v_writelane_b32 v42, s88, 4
        v_writelane_b32 v41, s73, 5
        v_writelane_b32 v42, s89, 5
        v_writelane_b32 v41, s74, 6
        v_writelane_b32 v42, s90, 6
        v_writelane_b32 v41, s75, 7
        v_writelane_b32 v42, s91, 7
        v_writelane_b32 v41, s76, 8
        v_writelane_b32 v42, s92, 8
        v_writelane_b32 v41, s77, 9
        v_writelane_b32 v42, s93, 9
        v_writelane_b32 v41, s78, 10
        v_writelane_b32 v42, s94, 10
        v_writelane_b32 v41, s79, 11
        v_writelane_b32 v42, s95, 11
        v_writelane_b32 v41, s80, 12
        v_writelane_b32 v42, s96, 12
        v_writelane_b32 v41, s81, 13
        v_writelane_b32 v42, s97, 13
        v_writelane_b32 v41, s82, 14
        v_writelane_b32 v42, s98, 14
        v_writelane_b32 v41, s83, 15
        v_writelane_b32 v42, s99, 15
        s_mov_b32 s72, 0
        s_mov_b32 s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s84
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s85
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s86
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s87
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s88
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s89
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s90
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s91
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s92
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s93
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s94
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s95
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s96
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s97
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s98
        s_addc_u32 s73, s73, 0
        s_wait_alu 0xfffe
        s_add_u32 s72, s72, s99
        s_addc_u32 s73, s73, 0
        v_readlane_b32 s70, v41, s18
        v_readlane_b32 s71, v42, s18
        // the accumulators and the buckets start empty, before any wave adds to them
        v_cmp_gt_u32_e64 s56, 16, v0
        s_and_saveexec_b32 s57, s56
        ds_store_b32 v1, v41 offset:9328
        ds_store_b32 v1, v42 offset:9392
        s_mov_b32 exec_lo, s57
        v_cmp_eq_u32_e64 s56, 0, v0
        s_and_saveexec_b32 s57, s56
        v_mov_b32_e32 v18, 0
        v_mov_b32_e32 v19, 0
        ds_store_b64 v8, v[18:19] offset:9216
        ds_store_b32 v8, v18 offset:9228
        ds_store_b32 v8, v18 offset:9224
        s_mov_b32 exec_lo, s57
        v_lshlrev_b32_e32 v16, 3, v0
        v_mov_b32_e32 v18, 0
        v_mov_b32_e32 v19, 0
        ds_store_b64 v16, v[18:19] offset:4096
        ds_store_b32 v1, v18 offset:6144
        ds_store_b32 v1, v18 offset:8192
        ds_store_b32 v8, v18 offset:9232
        v_mov_b32_e32 v19, -1
        ds_store_b32 v1, v19 offset:7168
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // ---- the peak, the lowest index holding it, and a NaN or +inf anywhere ----
        v_mov_b32_e32 v5, 0xff800000
        v_mov_b32_e32 v6, -1
        v_mov_b32_e32 v7, 0
        s_mov_b32 s54, 0
.Lpeak_turn_1:
        s_wait_alu 0xfffe
        s_add_u32 s55, s54, 2048
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s55, s6
        s_cbranch_scc1 .Lpeak_tail_2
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
        s_branch .Lpeak_turn_1
.Lpeak_tail_2:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s54, s6
        s_cbranch_scc1 .Lpeak_done_3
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
        s_branch .Lpeak_tail_2
.Lpeak_done_3:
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
        ds_or_b32 v8, v7 offset:9228
        v_lshrrev_b32_e32 v16, 5, v0
        v_lshlrev_b32_e32 v16, 3, v16
        v_and_b32_e32 v17, 31, v0
        v_cmp_eq_u32_e64 s56, 0, v17
        s_and_saveexec_b32 s57, s56
        ds_store_b64 v16, v[5:6] offset:9264
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32_e32 v5, 0xff800000
        v_mov_b32_e32 v6, -1
        ds_load_b64 v[18:19], v8 offset:9264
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
        ds_load_b64 v[18:19], v8 offset:9272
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
        ds_load_b64 v[18:19], v8 offset:9280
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
        ds_load_b64 v[18:19], v8 offset:9288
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
        ds_load_b64 v[18:19], v8 offset:9296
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
        ds_load_b64 v[18:19], v8 offset:9304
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
        ds_load_b64 v[18:19], v8 offset:9312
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
        ds_load_b64 v[18:19], v8 offset:9320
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
        ds_load_b32 v7, v8 offset:9228
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s20, v5
        v_readfirstlane_b32 s21, v6
        v_readfirstlane_b32 s22, v7
        // a NaN or +inf anywhere, or no number above -inf: no token
        s_mov_b32 s88, -1
        s_mov_b32 s89, -1
        s_mov_b32 s44, 0
        s_cmp_lg_u32 s22, 0
        s_cbranch_scc1 .Lanswer
        s_cmp_eq_u32 s20, 0xff800000
        s_cbranch_scc1 .Lanswer
        // ---- the first level: every weight, the total, the candidates, buckets by z ----
        v_mov_b32_e32 v2, 0
        v_mov_b32_e32 v3, 0
        v_mov_b32_e32 v4, 0
        s_mov_b32 s54, 0
.Llevel_turn_4:
        s_wait_alu 0xfffe
        s_add_u32 s55, s54, 2048
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s55, s6
        s_cbranch_scc1 .Llevel_tail_5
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
        v_cmp_ne_u32_e64 s56, 0, v15
        s_and_saveexec_b32 s57, s56
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_add_nc_u32_e32 v4, 1, v4
        v_mul_f32_e32 v26, -8.0, v10
        v_floor_f32_e32 v26, v26
        v_cvt_u32_f32_e32 v26, v26
        v_cmp_eq_f32_e64 s56, 0, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v32, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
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
        v_cmp_ne_u32_e64 s56, 0, v15
        s_and_saveexec_b32 s57, s56
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_add_nc_u32_e32 v4, 1, v4
        v_mul_f32_e32 v26, -8.0, v10
        v_floor_f32_e32 v26, v26
        v_cvt_u32_f32_e32 v26, v26
        v_cmp_eq_f32_e64 s56, 0, v33
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v33, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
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
        v_cmp_ne_u32_e64 s56, 0, v15
        s_and_saveexec_b32 s57, s56
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_add_nc_u32_e32 v4, 1, v4
        v_mul_f32_e32 v26, -8.0, v10
        v_floor_f32_e32 v26, v26
        v_cvt_u32_f32_e32 v26, v26
        v_cmp_eq_f32_e64 s56, 0, v34
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v34, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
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
        v_cmp_ne_u32_e64 s56, 0, v15
        s_and_saveexec_b32 s57, s56
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_add_nc_u32_e32 v4, 1, v4
        v_mul_f32_e32 v26, -8.0, v10
        v_floor_f32_e32 v26, v26
        v_cvt_u32_f32_e32 v26, v26
        v_cmp_eq_f32_e64 s56, 0, v35
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v35, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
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
        v_cmp_ne_u32_e64 s56, 0, v15
        s_and_saveexec_b32 s57, s56
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_add_nc_u32_e32 v4, 1, v4
        v_mul_f32_e32 v26, -8.0, v10
        v_floor_f32_e32 v26, v26
        v_cvt_u32_f32_e32 v26, v26
        v_cmp_eq_f32_e64 s56, 0, v36
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v36, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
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
        v_cmp_ne_u32_e64 s56, 0, v15
        s_and_saveexec_b32 s57, s56
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_add_nc_u32_e32 v4, 1, v4
        v_mul_f32_e32 v26, -8.0, v10
        v_floor_f32_e32 v26, v26
        v_cvt_u32_f32_e32 v26, v26
        v_cmp_eq_f32_e64 s56, 0, v37
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v37, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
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
        v_cmp_ne_u32_e64 s56, 0, v15
        s_and_saveexec_b32 s57, s56
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_add_nc_u32_e32 v4, 1, v4
        v_mul_f32_e32 v26, -8.0, v10
        v_floor_f32_e32 v26, v26
        v_cvt_u32_f32_e32 v26, v26
        v_cmp_eq_f32_e64 s56, 0, v38
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v38, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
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
        v_cmp_ne_u32_e64 s56, 0, v15
        s_and_saveexec_b32 s57, s56
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_add_nc_u32_e32 v4, 1, v4
        v_mul_f32_e32 v26, -8.0, v10
        v_floor_f32_e32 v26, v26
        v_cvt_u32_f32_e32 v26, v26
        v_cmp_eq_f32_e64 s56, 0, v39
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v39, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_mov_b32 s54, s55
        s_branch .Llevel_turn_4
.Llevel_tail_5:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s54, s6
        s_cbranch_scc1 .Llevel_done_6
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
        v_cmp_ne_u32_e64 s56, 0, v15
        s_and_saveexec_b32 s57, s56
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_add_nc_u32_e32 v4, 1, v4
        v_mul_f32_e32 v26, -8.0, v10
        v_floor_f32_e32 v26, v26
        v_cvt_u32_f32_e32 v26, v26
        v_cmp_eq_f32_e64 s56, 0, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v32, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_mov_b32 exec_lo, s61
        s_add_u32 s54, s54, 256
        s_branch .Llevel_tail_5
.Llevel_done_6:
        ds_add_u64 v8, v[2:3] offset:9216
        ds_add_u32 v8, v4 offset:9224
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[18:19], v8 offset:9216
        ds_load_b32 v17, v8 offset:9224
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s32, v18
        v_readfirstlane_b32 s33, v19
        v_readfirstlane_b32 s44, v17
        s_lshr_b64 s[56:57], s[32:33], 24
        s_wait_alu 0xfffe
        s_mul_i32 s34, s56, s9
        s_mul_hi_u32 s35, s56, s9
        s_mul_i32 s58, s57, s9
        s_wait_alu 0xfffe
        s_add_u32 s35, s35, s58
        s_and_b32 s60, s32, 0xffffff
        s_mul_i32 s62, s60, s9
        s_mul_hi_u32 s63, s60, s9
        s_add_u32 s62, s62, 0xffffff
        s_addc_u32 s63, s63, 0
        s_lshr_b64 s[62:63], s[62:63], 24
        s_add_u32 s34, s34, s62
        s_addc_u32 s35, s35, s63
        // nothing ranked before the row's first element; the bound, or none
        s_mov_b32 s36, 0
        s_mov_b32 s37, 0
        s_mov_b32 s38, 0
        s_mov_b32 s39, s7
        s_cmp_eq_u32 s7, 0
        s_cselect_b32 s39, -1, s7
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_lshlrev_b32_e32 v16, 3, v0
        ds_load_b64 v[2:3], v16 offset:4096
        ds_load_b32 v4, v1 offset:6144
        s_wait_dscnt 0x0
        v_mov_b32_e32 v20, v2
        v_mov_b32_e32 v21, v3
        v_mov_b32_e32 v22, v4
        v_lshlrev_b32_e32 v16, 4, v0
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 1, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 16, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 2, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 32, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 4, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 64, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 8, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 128, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 16, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 256, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 32, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 512, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 64, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 1024, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 128, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 2048, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_sub_co_u32 v24, vcc_lo, v2, v20
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v25, vcc_lo, v3, v21, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v26, vcc_lo, v4, v22, vcc_lo
        // the slot's first element: the weight before it below the target, its count below the bound
        v_add_co_u32 v28, vcc_lo, s36, v24
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v29, vcc_lo, s37, v25, vcc_lo
        v_cmp_lt_u64_e64 s56, v[28:29], s[34:35]
        v_add_nc_u32_e32 v30, s38, v26
        v_cmp_gt_u32_e64 s59, s39, v30
        s_and_b32 s56, s56, s59
        v_cmp_ne_u32_e64 s59, 0, v22
        s_wait_alu 0xfffe
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        ds_max_u32 v8, v0 offset:9232
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v17, v8 offset:9232
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s47, v17
        s_lshl_b32 s56, s47, 4
        s_wait_alu 0xfffe
        v_mov_b32_e32 v17, s56
        ds_load_b96 v[44:46], v17 offset:0
        s_lshl_b32 s56, s47, 3
        s_wait_alu 0xfffe
        v_mov_b32_e32 v18, s56
        ds_load_b64 v[28:29], v18 offset:4096
        s_lshl_b32 s56, s47, 2
        s_wait_alu 0xfffe
        v_mov_b32_e32 v19, s56
        ds_load_b32 v30, v19 offset:6144
        ds_load_b32 v31, v19 offset:7168
        ds_load_b32 v23, v19 offset:8192
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s56, v44
        v_readfirstlane_b32 s57, v45
        v_readfirstlane_b32 s58, v46
        v_readfirstlane_b32 s48, v28
        v_readfirstlane_b32 s49, v29
        v_readfirstlane_b32 s50, v30
        v_readfirstlane_b32 s42, v31
        v_readfirstlane_b32 s43, v23
        // move past the slots before the chosen one
        s_sub_u32 s56, s56, s48
        s_subb_u32 s57, s57, s49
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s56
        s_addc_u32 s37, s37, s57
        s_sub_u32 s58, s58, s50
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s58
        s_barrier_signal -1
        s_barrier_wait -1
        v_lshlrev_b32_e32 v16, 3, v0
        v_mov_b32_e32 v18, 0
        v_mov_b32_e32 v19, 0
        ds_store_b64 v16, v[18:19] offset:4096
        ds_store_b32 v1, v18 offset:6144
        ds_store_b32 v1, v18 offset:8192
        ds_store_b32 v8, v18 offset:9232
        v_mov_b32_e32 v19, -1
        ds_store_b32 v1, v19 offset:7168
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // ---- further levels over the chosen bucket's keys, to one key ----
.Lrefine:
        s_cmp_eq_u32 s42, s43
        s_cbranch_scc1 .Ltied
        s_sub_u32 s56, s43, s42
        s_mov_b32 s45, 0
.Lshift_7:
        s_wait_alu 0xfffe
        s_lshr_b32 s57, s56, s45
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s57, 255
        s_cbranch_scc0 .Lshifted_8
        s_add_u32 s45, s45, 1
        s_branch .Lshift_7
.Lshifted_8:
        s_mov_b32 s54, 0
.Lkeys_turn_9:
        s_wait_alu 0xfffe
        s_add_u32 s55, s54, 2048
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s55, s6
        s_cbranch_scc1 .Lkeys_tail_10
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
        v_cmp_eq_f32_e64 s56, 0, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v32, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_le_u32_e64 s56, s42, v27
        v_cmp_ge_u32_e64 s59, s43, v27
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lkeys_skip_12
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
        v_subrev_nc_u32_e32 v26, s42, v27
        v_lshrrev_b32_e32 v26, s45, v26
        v_sub_nc_u32_e32 v26, 255, v26
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
.Lkeys_skip_12:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 256, v9
        v_cmp_eq_f32_e64 s56, 0, v33
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v33, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_le_u32_e64 s56, s42, v27
        v_cmp_ge_u32_e64 s59, s43, v27
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lkeys_skip_13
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
        v_subrev_nc_u32_e32 v26, s42, v27
        v_lshrrev_b32_e32 v26, s45, v26
        v_sub_nc_u32_e32 v26, 255, v26
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
.Lkeys_skip_13:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 512, v9
        v_cmp_eq_f32_e64 s56, 0, v34
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v34, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_le_u32_e64 s56, s42, v27
        v_cmp_ge_u32_e64 s59, s43, v27
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lkeys_skip_14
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
        v_subrev_nc_u32_e32 v26, s42, v27
        v_lshrrev_b32_e32 v26, s45, v26
        v_sub_nc_u32_e32 v26, 255, v26
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
.Lkeys_skip_14:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 768, v9
        v_cmp_eq_f32_e64 s56, 0, v35
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v35, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_le_u32_e64 s56, s42, v27
        v_cmp_ge_u32_e64 s59, s43, v27
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lkeys_skip_15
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
        v_subrev_nc_u32_e32 v26, s42, v27
        v_lshrrev_b32_e32 v26, s45, v26
        v_sub_nc_u32_e32 v26, 255, v26
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
.Lkeys_skip_15:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1024, v9
        v_cmp_eq_f32_e64 s56, 0, v36
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v36, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_le_u32_e64 s56, s42, v27
        v_cmp_ge_u32_e64 s59, s43, v27
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lkeys_skip_16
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
        v_subrev_nc_u32_e32 v26, s42, v27
        v_lshrrev_b32_e32 v26, s45, v26
        v_sub_nc_u32_e32 v26, 255, v26
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
.Lkeys_skip_16:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1280, v9
        v_cmp_eq_f32_e64 s56, 0, v37
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v37, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_le_u32_e64 s56, s42, v27
        v_cmp_ge_u32_e64 s59, s43, v27
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lkeys_skip_17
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
        v_subrev_nc_u32_e32 v26, s42, v27
        v_lshrrev_b32_e32 v26, s45, v26
        v_sub_nc_u32_e32 v26, 255, v26
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
.Lkeys_skip_17:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1536, v9
        v_cmp_eq_f32_e64 s56, 0, v38
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v38, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_le_u32_e64 s56, s42, v27
        v_cmp_ge_u32_e64 s59, s43, v27
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lkeys_skip_18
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
        v_subrev_nc_u32_e32 v26, s42, v27
        v_lshrrev_b32_e32 v26, s45, v26
        v_sub_nc_u32_e32 v26, 255, v26
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
.Lkeys_skip_18:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1792, v9
        v_cmp_eq_f32_e64 s56, 0, v39
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v39, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_le_u32_e64 s56, s42, v27
        v_cmp_ge_u32_e64 s59, s43, v27
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lkeys_skip_19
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
        v_subrev_nc_u32_e32 v26, s42, v27
        v_lshrrev_b32_e32 v26, s45, v26
        v_sub_nc_u32_e32 v26, 255, v26
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
.Lkeys_skip_19:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_mov_b32 s54, s55
        s_branch .Lkeys_turn_9
.Lkeys_tail_10:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s54, s6
        s_cbranch_scc1 .Lkeys_done_11
        v_add_nc_u32_e32 v9, s54, v0
        v_cmp_gt_u32_e64 s60, s6, v9
        s_and_saveexec_b32 s61, s60
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v32, v16, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_eq_f32_e64 s56, 0, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v32, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_le_u32_e64 s56, s42, v27
        v_cmp_ge_u32_e64 s59, s43, v27
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lkeys_skip_20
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
        v_subrev_nc_u32_e32 v26, s42, v27
        v_lshrrev_b32_e32 v26, s45, v26
        v_sub_nc_u32_e32 v26, 255, v26
        v_lshlrev_b32_e32 v28, 3, v26
        v_mov_b32_e32 v30, v15
        v_mov_b32_e32 v31, 0
        ds_add_u64 v28, v[30:31] offset:4096
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v27 offset:7168
        ds_max_u32 v28, v27 offset:8192
.Lkeys_skip_20:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_mov_b32 exec_lo, s61
        s_add_u32 s54, s54, 256
        s_branch .Lkeys_tail_10
.Lkeys_done_11:
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_lshlrev_b32_e32 v16, 3, v0
        ds_load_b64 v[2:3], v16 offset:4096
        ds_load_b32 v4, v1 offset:6144
        s_wait_dscnt 0x0
        v_mov_b32_e32 v20, v2
        v_mov_b32_e32 v21, v3
        v_mov_b32_e32 v22, v4
        v_lshlrev_b32_e32 v16, 4, v0
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 1, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 16, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 2, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 32, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 4, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 64, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 8, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 128, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 16, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 256, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 32, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 512, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 64, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 1024, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 128, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 2048, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_sub_co_u32 v24, vcc_lo, v2, v20
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v25, vcc_lo, v3, v21, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v26, vcc_lo, v4, v22, vcc_lo
        // the slot's first element: the weight before it below the target, its count below the bound
        v_add_co_u32 v28, vcc_lo, s36, v24
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v29, vcc_lo, s37, v25, vcc_lo
        v_cmp_lt_u64_e64 s56, v[28:29], s[34:35]
        v_add_nc_u32_e32 v30, s38, v26
        v_cmp_gt_u32_e64 s59, s39, v30
        s_and_b32 s56, s56, s59
        v_cmp_ne_u32_e64 s59, 0, v22
        s_wait_alu 0xfffe
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        ds_max_u32 v8, v0 offset:9232
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v17, v8 offset:9232
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s47, v17
        s_lshl_b32 s56, s47, 4
        s_wait_alu 0xfffe
        v_mov_b32_e32 v17, s56
        ds_load_b96 v[44:46], v17 offset:0
        s_lshl_b32 s56, s47, 3
        s_wait_alu 0xfffe
        v_mov_b32_e32 v18, s56
        ds_load_b64 v[28:29], v18 offset:4096
        s_lshl_b32 s56, s47, 2
        s_wait_alu 0xfffe
        v_mov_b32_e32 v19, s56
        ds_load_b32 v30, v19 offset:6144
        ds_load_b32 v31, v19 offset:7168
        ds_load_b32 v23, v19 offset:8192
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s56, v44
        v_readfirstlane_b32 s57, v45
        v_readfirstlane_b32 s58, v46
        v_readfirstlane_b32 s48, v28
        v_readfirstlane_b32 s49, v29
        v_readfirstlane_b32 s50, v30
        v_readfirstlane_b32 s42, v31
        v_readfirstlane_b32 s43, v23
        // move past the slots before the chosen one
        s_sub_u32 s56, s56, s48
        s_subb_u32 s57, s57, s49
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s56
        s_addc_u32 s37, s37, s57
        s_sub_u32 s58, s58, s50
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s58
        s_barrier_signal -1
        s_barrier_wait -1
        v_lshlrev_b32_e32 v16, 3, v0
        v_mov_b32_e32 v18, 0
        v_mov_b32_e32 v19, 0
        ds_store_b64 v16, v[18:19] offset:4096
        ds_store_b32 v1, v18 offset:6144
        ds_store_b32 v1, v18 offset:8192
        ds_store_b32 v8, v18 offset:9232
        v_mov_b32_e32 v19, -1
        ds_store_b32 v1, v19 offset:7168
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_branch .Lrefine
        // ---- the boundary value V*: how many of its ties are inside ----
.Ltied:
        s_mov_b32 s51, s42
        // the value back from its key, and its weight
        s_and_b32 s56, s51, 0x80000000
        s_cbranch_scc0 .Lnegative
        s_xor_b32 s57, s51, 0x80000000
        s_branch .Lvalued
.Lnegative:
        s_not_b32 s57, s51
.Lvalued:
        s_wait_alu 0xfffe
        v_mov_b32_e32 v40, s57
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
        v_readfirstlane_b32 s87, v15
        // the ties i in 0..c with W_above + i w* below the target: a binary search
        s_mov_b32 s90, 1
        s_mov_b32 s91, s50
.Lsearch:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s90, s91
        s_cbranch_scc1 .Lsearched
        s_add_u32 s92, s90, s91
        s_wait_alu 0xfffe
        s_add_u32 s92, s92, 1
        s_wait_alu 0xfffe
        s_lshr_b32 s92, s92, 1
        s_wait_alu 0xfffe
        s_sub_u32 s93, s92, 1
        s_wait_alu 0xfffe
        s_mul_i32 s94, s93, s87
        s_mul_hi_u32 s95, s93, s87
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s36
        s_addc_u32 s95, s95, s37
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s95, s35
        s_cbranch_scc1 .Lbelow
        s_cmp_gt_u32 s95, s35
        s_cbranch_scc1 .Labove
        s_cmp_lt_u32 s94, s34
        s_cbranch_scc1 .Lbelow
        s_branch .Labove
.Lbelow:
        s_mov_b32 s90, s92
        s_branch .Lsearch
.Labove:
        s_sub_u32 s91, s92, 1
        s_branch .Lsearch
.Lsearched:
        // and under the bound; M_t is the weight before V* and the ties inside
        s_sub_u32 s93, s39, s38
        s_wait_alu 0xfffe
        s_min_u32 s53, s90, s93
        s_mul_i32 s68, s53, s87
        s_mul_hi_u32 s69, s53, s87
        s_wait_alu 0xfffe
        s_add_u32 s68, s68, s36
        s_addc_u32 s69, s69, s37
        s_mov_b32 s52, -1
        s_cmp_eq_u32 s53, s50
        s_cbranch_scc1 .Lnucleus
        // ---- only some ties are inside: the last of them by index ----
        s_mov_b32 s34, -1
        s_mov_b32 s35, -1
        s_add_u32 s39, s38, s53
        s_mov_b32 s42, 0
        s_sub_u32 s43, s6, 1
.Lindex:
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s42, s43
        s_cbranch_scc1 .Lindexed
        s_sub_u32 s56, s43, s42
        s_mov_b32 s45, 0
.Lshift_21:
        s_wait_alu 0xfffe
        s_lshr_b32 s57, s56, s45
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s57, 255
        s_cbranch_scc0 .Lshifted_22
        s_add_u32 s45, s45, 1
        s_branch .Lshift_21
.Lshifted_22:
        s_mov_b32 s54, 0
.Lties_turn_23:
        s_wait_alu 0xfffe
        s_add_u32 s55, s54, 2048
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s55, s6
        s_cbranch_scc1 .Lties_tail_24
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
        v_cmp_eq_f32_e64 s56, 0, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v32, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_eq_u32_e64 s56, s51, v27
        v_cmp_le_u32_e64 s59, s42, v9
        s_and_b32 s56, s56, s59
        v_cmp_ge_u32_e64 s59, s43, v9
        s_wait_alu 0xfffe
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lties_skip_26
        v_subrev_nc_u32_e32 v26, s42, v9
        v_lshrrev_b32_e32 v26, s45, v26
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v9 offset:7168
        ds_max_u32 v28, v9 offset:8192
.Lties_skip_26:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 256, v9
        v_cmp_eq_f32_e64 s56, 0, v33
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v33, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_eq_u32_e64 s56, s51, v27
        v_cmp_le_u32_e64 s59, s42, v9
        s_and_b32 s56, s56, s59
        v_cmp_ge_u32_e64 s59, s43, v9
        s_wait_alu 0xfffe
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lties_skip_27
        v_subrev_nc_u32_e32 v26, s42, v9
        v_lshrrev_b32_e32 v26, s45, v26
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v9 offset:7168
        ds_max_u32 v28, v9 offset:8192
.Lties_skip_27:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 512, v9
        v_cmp_eq_f32_e64 s56, 0, v34
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v34, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_eq_u32_e64 s56, s51, v27
        v_cmp_le_u32_e64 s59, s42, v9
        s_and_b32 s56, s56, s59
        v_cmp_ge_u32_e64 s59, s43, v9
        s_wait_alu 0xfffe
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lties_skip_28
        v_subrev_nc_u32_e32 v26, s42, v9
        v_lshrrev_b32_e32 v26, s45, v26
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v9 offset:7168
        ds_max_u32 v28, v9 offset:8192
.Lties_skip_28:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 768, v9
        v_cmp_eq_f32_e64 s56, 0, v35
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v35, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_eq_u32_e64 s56, s51, v27
        v_cmp_le_u32_e64 s59, s42, v9
        s_and_b32 s56, s56, s59
        v_cmp_ge_u32_e64 s59, s43, v9
        s_wait_alu 0xfffe
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lties_skip_29
        v_subrev_nc_u32_e32 v26, s42, v9
        v_lshrrev_b32_e32 v26, s45, v26
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v9 offset:7168
        ds_max_u32 v28, v9 offset:8192
.Lties_skip_29:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1024, v9
        v_cmp_eq_f32_e64 s56, 0, v36
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v36, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_eq_u32_e64 s56, s51, v27
        v_cmp_le_u32_e64 s59, s42, v9
        s_and_b32 s56, s56, s59
        v_cmp_ge_u32_e64 s59, s43, v9
        s_wait_alu 0xfffe
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lties_skip_30
        v_subrev_nc_u32_e32 v26, s42, v9
        v_lshrrev_b32_e32 v26, s45, v26
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v9 offset:7168
        ds_max_u32 v28, v9 offset:8192
.Lties_skip_30:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1280, v9
        v_cmp_eq_f32_e64 s56, 0, v37
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v37, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_eq_u32_e64 s56, s51, v27
        v_cmp_le_u32_e64 s59, s42, v9
        s_and_b32 s56, s56, s59
        v_cmp_ge_u32_e64 s59, s43, v9
        s_wait_alu 0xfffe
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lties_skip_31
        v_subrev_nc_u32_e32 v26, s42, v9
        v_lshrrev_b32_e32 v26, s45, v26
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v9 offset:7168
        ds_max_u32 v28, v9 offset:8192
.Lties_skip_31:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1536, v9
        v_cmp_eq_f32_e64 s56, 0, v38
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v38, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_eq_u32_e64 s56, s51, v27
        v_cmp_le_u32_e64 s59, s42, v9
        s_and_b32 s56, s56, s59
        v_cmp_ge_u32_e64 s59, s43, v9
        s_wait_alu 0xfffe
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lties_skip_32
        v_subrev_nc_u32_e32 v26, s42, v9
        v_lshrrev_b32_e32 v26, s45, v26
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v9 offset:7168
        ds_max_u32 v28, v9 offset:8192
.Lties_skip_32:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1792, v9
        v_cmp_eq_f32_e64 s56, 0, v39
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v39, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_eq_u32_e64 s56, s51, v27
        v_cmp_le_u32_e64 s59, s42, v9
        s_and_b32 s56, s56, s59
        v_cmp_ge_u32_e64 s59, s43, v9
        s_wait_alu 0xfffe
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lties_skip_33
        v_subrev_nc_u32_e32 v26, s42, v9
        v_lshrrev_b32_e32 v26, s45, v26
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v9 offset:7168
        ds_max_u32 v28, v9 offset:8192
.Lties_skip_33:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_mov_b32 s54, s55
        s_branch .Lties_turn_23
.Lties_tail_24:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s54, s6
        s_cbranch_scc1 .Lties_done_25
        v_add_nc_u32_e32 v9, s54, v0
        v_cmp_gt_u32_e64 s60, s6, v9
        s_and_saveexec_b32 s61, s60
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v32, v16, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_eq_f32_e64 s56, 0, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v32, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_eq_u32_e64 s56, s51, v27
        v_cmp_le_u32_e64 s59, s42, v9
        s_and_b32 s56, s56, s59
        v_cmp_ge_u32_e64 s59, s43, v9
        s_wait_alu 0xfffe
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lties_skip_34
        v_subrev_nc_u32_e32 v26, s42, v9
        v_lshrrev_b32_e32 v26, s45, v26
        v_lshlrev_b32_e32 v28, 2, v26
        v_mov_b32_e32 v29, 1
        ds_add_u32 v28, v29 offset:6144
        ds_min_u32 v28, v9 offset:7168
        ds_max_u32 v28, v9 offset:8192
.Lties_skip_34:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_mov_b32 exec_lo, s61
        s_add_u32 s54, s54, 256
        s_branch .Lties_tail_24
.Lties_done_25:
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_lshlrev_b32_e32 v16, 3, v0
        ds_load_b64 v[2:3], v16 offset:4096
        ds_load_b32 v4, v1 offset:6144
        s_wait_dscnt 0x0
        v_mov_b32_e32 v20, v2
        v_mov_b32_e32 v21, v3
        v_mov_b32_e32 v22, v4
        v_lshlrev_b32_e32 v16, 4, v0
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 1, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 16, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 2, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 32, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 4, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 64, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 8, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 128, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 16, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 256, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 32, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 512, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 64, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 1024, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 128, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 2048, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_sub_co_u32 v24, vcc_lo, v2, v20
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v25, vcc_lo, v3, v21, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v26, vcc_lo, v4, v22, vcc_lo
        // the slot's first element: the weight before it below the target, its count below the bound
        v_add_co_u32 v28, vcc_lo, s36, v24
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v29, vcc_lo, s37, v25, vcc_lo
        v_cmp_lt_u64_e64 s56, v[28:29], s[34:35]
        v_add_nc_u32_e32 v30, s38, v26
        v_cmp_gt_u32_e64 s59, s39, v30
        s_and_b32 s56, s56, s59
        v_cmp_ne_u32_e64 s59, 0, v22
        s_wait_alu 0xfffe
        s_and_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        ds_max_u32 v8, v0 offset:9232
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v17, v8 offset:9232
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s47, v17
        s_lshl_b32 s56, s47, 4
        s_wait_alu 0xfffe
        v_mov_b32_e32 v17, s56
        ds_load_b96 v[44:46], v17 offset:0
        s_lshl_b32 s56, s47, 3
        s_wait_alu 0xfffe
        v_mov_b32_e32 v18, s56
        ds_load_b64 v[28:29], v18 offset:4096
        s_lshl_b32 s56, s47, 2
        s_wait_alu 0xfffe
        v_mov_b32_e32 v19, s56
        ds_load_b32 v30, v19 offset:6144
        ds_load_b32 v31, v19 offset:7168
        ds_load_b32 v23, v19 offset:8192
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s56, v44
        v_readfirstlane_b32 s57, v45
        v_readfirstlane_b32 s58, v46
        v_readfirstlane_b32 s48, v28
        v_readfirstlane_b32 s49, v29
        v_readfirstlane_b32 s50, v30
        v_readfirstlane_b32 s42, v31
        v_readfirstlane_b32 s43, v23
        // move past the slots before the chosen one
        s_sub_u32 s56, s56, s48
        s_subb_u32 s57, s57, s49
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s56
        s_addc_u32 s37, s37, s57
        s_sub_u32 s58, s58, s50
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s58
        s_barrier_signal -1
        s_barrier_wait -1
        v_lshlrev_b32_e32 v16, 3, v0
        v_mov_b32_e32 v18, 0
        v_mov_b32_e32 v19, 0
        ds_store_b64 v16, v[18:19] offset:4096
        ds_store_b32 v1, v18 offset:6144
        ds_store_b32 v1, v18 offset:8192
        ds_store_b32 v8, v18 offset:9232
        v_mov_b32_e32 v19, -1
        ds_store_b32 v1, v19 offset:7168
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_branch .Lindex
.Lindexed:
        s_mov_b32 s52, s42
        // ---- the draft token: W_t(x), and the acceptance test ----
.Lnucleus:
        v_mov_b32_e32 v9, s70
        s_lshl_b32 s56, s70, 2
        s_wait_alu 0xfffe
        v_mov_b32_e32 v16, s56
        global_load_dword v40, v16, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_eq_f32_e64 s56, 0, v40
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v40, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_mov_b32 s60, s56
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
        v_cndmask_b32_e64 v15, 0, v15, s60
        v_readfirstlane_b32 s75, v15
        s_mov_b32 s76, s12
        s_mov_b32 s77, s13
        s_mov_b32 s64, 0x7f4a7c15
        s_mov_b32 s65, 0x9e3779b9
        s_wait_alu 0xfffe
        s_mul_hi_u32 s66, s76, s64
        s_mul_i32 s67, s76, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s77, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s76, s76, s64
        s_mov_b32 s77, s66
        s_wait_alu 0xfffe
        s_add_u32 s76, s76, s10
        s_addc_u32 s77, s77, s11
        s_wait_alu 0xfffe
        s_add_u32 s77, s77, 2
        s_wait_alu 0xfffe
        s_lshr_b64 s[62:63], s[76:77], 30
        s_xor_b64 s[76:77], s[76:77], s[62:63]
        s_mov_b32 s64, 0x1ce4e5b9
        s_mov_b32 s65, 0xbf58476d
        s_wait_alu 0xfffe
        s_mul_hi_u32 s66, s76, s64
        s_mul_i32 s67, s76, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s77, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s76, s76, s64
        s_mov_b32 s77, s66
        s_wait_alu 0xfffe
        s_lshr_b64 s[62:63], s[76:77], 27
        s_xor_b64 s[76:77], s[76:77], s[62:63]
        s_mov_b32 s64, 0x133111eb
        s_mov_b32 s65, 0x94d049bb
        s_wait_alu 0xfffe
        s_mul_hi_u32 s66, s76, s64
        s_mul_i32 s67, s76, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s77, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s76, s76, s64
        s_mov_b32 s77, s66
        s_wait_alu 0xfffe
        s_lshr_b64 s[62:63], s[76:77], 31
        s_xor_b64 s[76:77], s[76:77], s[62:63]
        s_wait_alu 0xfffe
        s_xor_b32 s77, s77, 2
        s_wait_alu 0xfffe
        s_lshr_b64 s[62:63], s[76:77], 30
        s_xor_b64 s[76:77], s[76:77], s[62:63]
        s_mov_b32 s64, 0x1ce4e5b9
        s_mov_b32 s65, 0xbf58476d
        s_wait_alu 0xfffe
        s_mul_hi_u32 s66, s76, s64
        s_mul_i32 s67, s76, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s77, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s76, s76, s64
        s_mov_b32 s77, s66
        s_wait_alu 0xfffe
        s_lshr_b64 s[62:63], s[76:77], 27
        s_xor_b64 s[76:77], s[76:77], s[62:63]
        s_mov_b32 s64, 0x133111eb
        s_mov_b32 s65, 0x94d049bb
        s_wait_alu 0xfffe
        s_mul_hi_u32 s66, s76, s64
        s_mul_i32 s67, s76, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s77, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s76, s76, s64
        s_mov_b32 s77, s66
        s_wait_alu 0xfffe
        s_lshr_b64 s[62:63], s[76:77], 31
        s_xor_b64 s[76:77], s[76:77], s[62:63]
        // u V(x) M_t, 160 bits, against W_t(x) M_d 2^64: words two to four against W_t(x) M_d
        s_mov_b32 s96, 0
        s_mov_b32 s97, 0
        s_mov_b32 s98, 0
        s_wait_alu 0xfffe
        s_mul_i32 s102, s76, s71
        s_mul_hi_u32 s103, s76, s71
        s_add_u32 s96, s96, s102
        s_addc_u32 s97, s97, s103
        s_addc_u32 s98, s98, 0
        s_mul_i32 s102, s77, s71
        s_mul_hi_u32 s103, s77, s71
        s_wait_alu 0xfffe
        s_add_u32 s97, s97, s102
        s_addc_u32 s98, s98, s103
        s_mov_b32 s78, 0
        s_mov_b32 s79, 0
        s_mov_b32 s80, 0
        s_mov_b32 s81, 0
        s_mov_b32 s82, 0
        s_mul_i32 s102, s96, s68
        s_mul_hi_u32 s103, s96, s68
        s_wait_alu 0xfffe
        s_add_u32 s78, s78, s102
        s_addc_u32 s79, s79, s103
        s_addc_u32 s80, s80, 0
        s_addc_u32 s81, s81, 0
        s_addc_u32 s82, s82, 0
        s_mul_i32 s102, s96, s69
        s_mul_hi_u32 s103, s96, s69
        s_wait_alu 0xfffe
        s_add_u32 s79, s79, s102
        s_addc_u32 s80, s80, s103
        s_addc_u32 s81, s81, 0
        s_addc_u32 s82, s82, 0
        s_mul_i32 s102, s97, s68
        s_mul_hi_u32 s103, s97, s68
        s_wait_alu 0xfffe
        s_add_u32 s79, s79, s102
        s_addc_u32 s80, s80, s103
        s_addc_u32 s81, s81, 0
        s_addc_u32 s82, s82, 0
        s_mul_i32 s102, s97, s69
        s_mul_hi_u32 s103, s97, s69
        s_wait_alu 0xfffe
        s_add_u32 s80, s80, s102
        s_addc_u32 s81, s81, s103
        s_addc_u32 s82, s82, 0
        s_mul_i32 s102, s98, s68
        s_mul_hi_u32 s103, s98, s68
        s_wait_alu 0xfffe
        s_add_u32 s80, s80, s102
        s_addc_u32 s81, s81, s103
        s_addc_u32 s82, s82, 0
        s_mul_i32 s102, s98, s69
        s_mul_hi_u32 s103, s98, s69
        s_wait_alu 0xfffe
        s_add_u32 s81, s81, s102
        s_addc_u32 s82, s82, s103
        s_mov_b32 s92, 0
        s_mov_b32 s93, 0
        s_mov_b32 s94, 0
        s_mul_i32 s102, s75, s72
        s_mul_hi_u32 s103, s75, s72
        s_wait_alu 0xfffe
        s_add_u32 s92, s92, s102
        s_addc_u32 s93, s93, s103
        s_addc_u32 s94, s94, 0
        s_mul_i32 s102, s75, s73
        s_mul_hi_u32 s103, s75, s73
        s_wait_alu 0xfffe
        s_add_u32 s93, s93, s102
        s_addc_u32 s94, s94, s103
        s_mov_b32 s88, s70
        s_mov_b32 s89, 0
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s82, s94
        s_cbranch_scc1 .Lanswer
        s_cmp_gt_u32 s82, s94
        s_cbranch_scc1 .Lresidual
        s_cmp_lt_u32 s81, s93
        s_cbranch_scc1 .Lanswer
        s_cmp_gt_u32 s81, s93
        s_cbranch_scc1 .Lresidual
        s_cmp_lt_u32 s80, s92
        s_cbranch_scc1 .Lanswer
        s_branch .Lresidual
        // ---- refused: each candidate's correction min(W_t M_d, V M_t) ----
.Lresidual:
        v_cmp_gt_u32_e64 s56, 16, v0
        s_and_saveexec_b32 s57, s56
        ds_load_b32 v9, v1 offset:9328
        ds_load_b32 v41, v1 offset:9392
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v43, v16, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_eq_f32_e64 s56, 0, v43
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v43, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_mov_b32 s60, s56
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
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s60
        v_mul_lo_u32 v48, v15, s72
        v_mul_hi_u32 v49, v15, s72
        v_mul_lo_u32 v28, v15, s73
        v_mul_hi_u32 v50, v15, s73
        v_add_co_u32 v49, vcc_lo, v49, v28
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
        v_mul_lo_u32 v51, v41, s68
        v_mul_hi_u32 v52, v41, s68
        v_mul_lo_u32 v28, v41, s69
        v_mul_hi_u32 v53, v41, s69
        v_add_co_u32 v52, vcc_lo, v52, v28
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v53, vcc_lo, 0, v53, vcc_lo
        v_cmp_lt_u32_e64 s60, v48, v51
        v_cmp_eq_u32_e64 s59, v49, v52
        s_and_b32 s60, s60, s59
        v_cmp_lt_u32_e64 s59, v49, v52
        s_wait_alu 0xfffe
        s_or_b32 s60, s60, s59
        v_cmp_eq_u32_e64 s59, v50, v53
        s_wait_alu 0xfffe
        s_and_b32 s60, s60, s59
        v_cmp_lt_u32_e64 s59, v50, v53
        s_wait_alu 0xfffe
        s_or_b32 s60, s60, s59
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v44, v51, v48, s60
        v_cndmask_b32_e64 v45, v52, v49, s60
        v_cndmask_b32_e64 v46, v53, v50, s60
        v_lshlrev_b32_e32 v16, 4, v0
        ds_store_b96 v16, v[44:46] offset:9456
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s57
        s_barrier_signal -1
        s_barrier_wait -1
        // ---- each thread's residual: M_d times its weight inside, less its candidates' corrections ----
        v_mov_b32_e32 v2, 0
        v_mov_b32_e32 v3, 0
        s_mov_b32 s54, 0
.Lmembers_turn_35:
        s_wait_alu 0xfffe
        s_add_u32 s55, s54, 2048
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s55, s6
        s_cbranch_scc1 .Lmembers_tail_36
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
        v_cmp_eq_f32_e64 s56, 0, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v32, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lmembers_skip_38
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
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
.Lmembers_skip_38:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 256, v9
        v_cmp_eq_f32_e64 s56, 0, v33
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v33, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lmembers_skip_39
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
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
.Lmembers_skip_39:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 512, v9
        v_cmp_eq_f32_e64 s56, 0, v34
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v34, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lmembers_skip_40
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
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
.Lmembers_skip_40:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 768, v9
        v_cmp_eq_f32_e64 s56, 0, v35
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v35, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lmembers_skip_41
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
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
.Lmembers_skip_41:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1024, v9
        v_cmp_eq_f32_e64 s56, 0, v36
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v36, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lmembers_skip_42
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
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
.Lmembers_skip_42:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1280, v9
        v_cmp_eq_f32_e64 s56, 0, v37
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v37, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lmembers_skip_43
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
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
.Lmembers_skip_43:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1536, v9
        v_cmp_eq_f32_e64 s56, 0, v38
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v38, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lmembers_skip_44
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
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
.Lmembers_skip_44:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_add_nc_u32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, 1792, v9
        v_cmp_eq_f32_e64 s56, 0, v39
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v39, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lmembers_skip_45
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
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
.Lmembers_skip_45:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_mov_b32 s54, s55
        s_branch .Lmembers_turn_35
.Lmembers_tail_36:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s54, s6
        s_cbranch_scc1 .Lmembers_done_37
        v_add_nc_u32_e32 v9, s54, v0
        v_cmp_gt_u32_e64 s60, s6, v9
        s_and_saveexec_b32 s61, s60
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v32, v16, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_eq_f32_e64 s56, 0, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v32, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        s_cbranch_execz .Lmembers_skip_46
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
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
.Lmembers_skip_46:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_mov_b32 exec_lo, s61
        s_add_u32 s54, s54, 256
        s_branch .Lmembers_tail_36
.Lmembers_done_37:
        // v[2:4] = v[2:3] * s[72:73], three words
        v_mul_lo_u32 v20, v2, s72
        v_mul_hi_u32 v21, v2, s72
        v_mul_hi_u32 v22, v2, s73
        v_mul_lo_u32 v28, v2, s73
        v_add_co_u32 v21, vcc_lo, v21, v28
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v22, vcc_lo, 0, v22, vcc_lo
        v_mul_lo_u32 v28, v3, s72
        v_add_co_u32 v21, vcc_lo, v21, v28
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v22, vcc_lo, 0, v22, vcc_lo
        v_mul_hi_u32 v28, v3, s72
        v_add_nc_u32_e32 v22, v22, v28
        v_mul_lo_u32 v28, v3, s73
        v_add_nc_u32_e32 v22, v22, v28
        v_mov_b32_e32 v2, v20
        v_mov_b32_e32 v3, v21
        v_mov_b32_e32 v4, v22
        ds_load_b32 v17, v8 offset:9328
        ds_load_b96 v[44:46], v8 offset:9456
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9332
        ds_load_b96 v[44:46], v8 offset:9472
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9336
        ds_load_b96 v[44:46], v8 offset:9488
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9340
        ds_load_b96 v[44:46], v8 offset:9504
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9344
        ds_load_b96 v[44:46], v8 offset:9520
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9348
        ds_load_b96 v[44:46], v8 offset:9536
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9352
        ds_load_b96 v[44:46], v8 offset:9552
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9356
        ds_load_b96 v[44:46], v8 offset:9568
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9360
        ds_load_b96 v[44:46], v8 offset:9584
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9364
        ds_load_b96 v[44:46], v8 offset:9600
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9368
        ds_load_b96 v[44:46], v8 offset:9616
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9372
        ds_load_b96 v[44:46], v8 offset:9632
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9376
        ds_load_b96 v[44:46], v8 offset:9648
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9380
        ds_load_b96 v[44:46], v8 offset:9664
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9384
        ds_load_b96 v[44:46], v8 offset:9680
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        ds_load_b32 v17, v8 offset:9388
        ds_load_b96 v[44:46], v8 offset:9696
        s_wait_dscnt 0x0
        v_and_b32_e32 v17, 255, v17
        v_cmp_eq_u32_e64 s56, v17, v0
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        v_mov_b32_e32 v20, v2
        v_mov_b32_e32 v21, v3
        v_mov_b32_e32 v22, v4
        v_lshlrev_b32_e32 v16, 4, v0
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 1, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 16, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 2, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 32, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 4, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 64, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 8, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 128, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 16, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 256, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 32, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 512, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 64, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 1024, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 128, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 2048, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_sub_co_u32 v24, vcc_lo, v2, v20
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v25, vcc_lo, v3, v21, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v26, vcc_lo, v4, v22, vcc_lo
        // S, the last thread's inclusive sum; the point (u S) >> 64
        ds_load_b96 v[44:46], v8 offset:4080
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s78, v44
        v_readfirstlane_b32 s79, v45
        v_readfirstlane_b32 s80, v46
        s_mov_b32 s76, s12
        s_mov_b32 s77, s13
        s_mov_b32 s64, 0x7f4a7c15
        s_mov_b32 s65, 0x9e3779b9
        s_wait_alu 0xfffe
        s_mul_hi_u32 s66, s76, s64
        s_mul_i32 s67, s76, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s77, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s76, s76, s64
        s_mov_b32 s77, s66
        s_wait_alu 0xfffe
        s_add_u32 s76, s76, s10
        s_addc_u32 s77, s77, s11
        s_wait_alu 0xfffe
        s_add_u32 s77, s77, 3
        s_wait_alu 0xfffe
        s_lshr_b64 s[62:63], s[76:77], 30
        s_xor_b64 s[76:77], s[76:77], s[62:63]
        s_mov_b32 s64, 0x1ce4e5b9
        s_mov_b32 s65, 0xbf58476d
        s_wait_alu 0xfffe
        s_mul_hi_u32 s66, s76, s64
        s_mul_i32 s67, s76, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s77, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s76, s76, s64
        s_mov_b32 s77, s66
        s_wait_alu 0xfffe
        s_lshr_b64 s[62:63], s[76:77], 27
        s_xor_b64 s[76:77], s[76:77], s[62:63]
        s_mov_b32 s64, 0x133111eb
        s_mov_b32 s65, 0x94d049bb
        s_wait_alu 0xfffe
        s_mul_hi_u32 s66, s76, s64
        s_mul_i32 s67, s76, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s77, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s76, s76, s64
        s_mov_b32 s77, s66
        s_wait_alu 0xfffe
        s_lshr_b64 s[62:63], s[76:77], 31
        s_xor_b64 s[76:77], s[76:77], s[62:63]
        s_wait_alu 0xfffe
        s_xor_b32 s77, s77, 3
        s_wait_alu 0xfffe
        s_lshr_b64 s[62:63], s[76:77], 30
        s_xor_b64 s[76:77], s[76:77], s[62:63]
        s_mov_b32 s64, 0x1ce4e5b9
        s_mov_b32 s65, 0xbf58476d
        s_wait_alu 0xfffe
        s_mul_hi_u32 s66, s76, s64
        s_mul_i32 s67, s76, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s77, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s76, s76, s64
        s_mov_b32 s77, s66
        s_wait_alu 0xfffe
        s_lshr_b64 s[62:63], s[76:77], 27
        s_xor_b64 s[76:77], s[76:77], s[62:63]
        s_mov_b32 s64, 0x133111eb
        s_mov_b32 s65, 0x94d049bb
        s_wait_alu 0xfffe
        s_mul_hi_u32 s66, s76, s64
        s_mul_i32 s67, s76, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s77, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s76, s76, s64
        s_mov_b32 s77, s66
        s_wait_alu 0xfffe
        s_lshr_b64 s[62:63], s[76:77], 31
        s_xor_b64 s[76:77], s[76:77], s[62:63]
        s_mov_b32 s96, 0
        s_mov_b32 s97, 0
        s_mov_b32 s98, 0
        s_mov_b32 s99, 0
        s_mov_b32 s100, 0
        s_wait_alu 0xfffe
        s_mul_i32 s102, s76, s78
        s_mul_hi_u32 s103, s76, s78
        s_add_u32 s96, s96, s102
        s_addc_u32 s97, s97, s103
        s_addc_u32 s98, s98, 0
        s_addc_u32 s99, s99, 0
        s_addc_u32 s100, s100, 0
        s_mul_i32 s102, s76, s79
        s_mul_hi_u32 s103, s76, s79
        s_wait_alu 0xfffe
        s_add_u32 s97, s97, s102
        s_addc_u32 s98, s98, s103
        s_addc_u32 s99, s99, 0
        s_addc_u32 s100, s100, 0
        s_mul_i32 s102, s76, s80
        s_mul_hi_u32 s103, s76, s80
        s_wait_alu 0xfffe
        s_add_u32 s98, s98, s102
        s_addc_u32 s99, s99, s103
        s_addc_u32 s100, s100, 0
        s_mul_i32 s102, s77, s78
        s_mul_hi_u32 s103, s77, s78
        s_add_u32 s97, s97, s102
        s_wait_alu 0xfffe
        s_addc_u32 s98, s98, s103
        s_addc_u32 s99, s99, 0
        s_addc_u32 s100, s100, 0
        s_mul_i32 s102, s77, s79
        s_mul_hi_u32 s103, s77, s79
        s_wait_alu 0xfffe
        s_add_u32 s98, s98, s102
        s_addc_u32 s99, s99, s103
        s_addc_u32 s100, s100, 0
        s_mul_i32 s102, s77, s80
        s_mul_hi_u32 s103, s77, s80
        s_wait_alu 0xfffe
        s_add_u32 s99, s99, s102
        s_addc_u32 s100, s100, s103
        s_mov_b32 s84, s98
        s_wait_alu 0xfffe
        s_mov_b32 s85, s99
        s_mov_b32 s86, s100
        // the thread whose span holds the point: excl <= point < incl
        v_cmp_lt_u32_e64 s60, s84, v2
        s_wait_alu 0xfffe
        v_cmp_eq_u32_e64 s59, s85, v3
        s_and_b32 s60, s60, s59
        v_cmp_lt_u32_e64 s59, s85, v3
        s_wait_alu 0xfffe
        s_or_b32 s60, s60, s59
        v_cmp_eq_u32_e64 s59, s86, v4
        s_wait_alu 0xfffe
        s_and_b32 s60, s60, s59
        v_cmp_lt_u32_e64 s59, s86, v4
        s_wait_alu 0xfffe
        s_or_b32 s60, s60, s59
        v_cmp_lt_u32_e64 s61, s84, v24
        v_cmp_eq_u32_e64 s59, s85, v25
        s_and_b32 s61, s61, s59
        v_cmp_lt_u32_e64 s59, s85, v25
        s_wait_alu 0xfffe
        s_or_b32 s61, s61, s59
        v_cmp_eq_u32_e64 s59, s86, v26
        s_wait_alu 0xfffe
        s_and_b32 s61, s61, s59
        v_cmp_lt_u32_e64 s59, s86, v26
        s_wait_alu 0xfffe
        s_or_b32 s61, s61, s59
        s_wait_alu 0xfffe
        s_and_not1_b32 s60, s60, s61
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s60
        v_sub_co_u32 v24, vcc_lo, s84, v24
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v25, vcc_lo, s85, v25, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v26, vcc_lo, s86, v26, vcc_lo
        ds_store_b32 v8, v0 offset:9236
        ds_store_b96 v8, v[24:26] offset:9248
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v17, v8 offset:9236
        ds_load_b96 v[44:46], v8 offset:9248
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s47, v17
        v_readfirstlane_b32 s84, v44
        v_readfirstlane_b32 s85, v45
        v_readfirstlane_b32 s86, v46
        // ---- that thread's elements, four a thread in order: each one's residual ----
        v_mov_b32_e32 v2, 0
        v_mov_b32_e32 v3, 0
        v_mov_b32_e32 v4, 0
        v_mov_b32_e32 v48, 0
        v_mov_b32_e32 v49, 0
        v_mov_b32_e32 v50, 0
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s47, v9
        v_cmp_gt_u32_e64 s60, s6, v9
        s_and_saveexec_b32 s61, s60
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v40, v16, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_eq_f32_e64 s56, 0, v40
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v40, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_mov_b32 s62, s56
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
        v_cndmask_b32_e64 v15, 0, v15, s62
        v_mul_lo_u32 v48, v15, s72
        v_mul_hi_u32 v49, v15, s72
        v_mul_lo_u32 v28, v15, s73
        v_mul_hi_u32 v50, v15, s73
        v_add_co_u32 v49, vcc_lo, v49, v28
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
        ds_load_b32 v17, v8 offset:9328
        ds_load_b96 v[44:46], v8 offset:9456
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9332
        ds_load_b96 v[44:46], v8 offset:9472
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9336
        ds_load_b96 v[44:46], v8 offset:9488
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9340
        ds_load_b96 v[44:46], v8 offset:9504
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9344
        ds_load_b96 v[44:46], v8 offset:9520
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9348
        ds_load_b96 v[44:46], v8 offset:9536
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9352
        ds_load_b96 v[44:46], v8 offset:9552
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9356
        ds_load_b96 v[44:46], v8 offset:9568
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9360
        ds_load_b96 v[44:46], v8 offset:9584
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9364
        ds_load_b96 v[44:46], v8 offset:9600
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9368
        ds_load_b96 v[44:46], v8 offset:9616
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9372
        ds_load_b96 v[44:46], v8 offset:9632
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9376
        ds_load_b96 v[44:46], v8 offset:9648
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9380
        ds_load_b96 v[44:46], v8 offset:9664
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9384
        ds_load_b96 v[44:46], v8 offset:9680
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9388
        ds_load_b96 v[44:46], v8 offset:9696
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v48, vcc_lo, v48, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v49, vcc_lo, v49, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v50, vcc_lo, v50, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        s_mov_b32 exec_lo, s61
        v_add_co_u32 v2, vcc_lo, v2, v48
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v49, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v50, vcc_lo
        v_mov_b32_e32 v51, 0
        v_mov_b32_e32 v52, 0
        v_mov_b32_e32 v53, 0
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s47, v9
        v_add_nc_u32_e32 v9, 256, v9
        v_cmp_gt_u32_e64 s60, s6, v9
        s_and_saveexec_b32 s61, s60
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v41, v16, s[4:5]
        s_wait_loadcnt 0x0
        v_cmp_eq_f32_e64 s56, 0, v41
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v41, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_mov_b32 s62, s56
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
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s62
        v_mul_lo_u32 v51, v15, s72
        v_mul_hi_u32 v52, v15, s72
        v_mul_lo_u32 v28, v15, s73
        v_mul_hi_u32 v53, v15, s73
        v_add_co_u32 v52, vcc_lo, v52, v28
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v53, vcc_lo, 0, v53, vcc_lo
        ds_load_b32 v17, v8 offset:9328
        ds_load_b96 v[44:46], v8 offset:9456
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9332
        ds_load_b96 v[44:46], v8 offset:9472
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9336
        ds_load_b96 v[44:46], v8 offset:9488
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9340
        ds_load_b96 v[44:46], v8 offset:9504
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9344
        ds_load_b96 v[44:46], v8 offset:9520
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9348
        ds_load_b96 v[44:46], v8 offset:9536
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9352
        ds_load_b96 v[44:46], v8 offset:9552
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9356
        ds_load_b96 v[44:46], v8 offset:9568
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9360
        ds_load_b96 v[44:46], v8 offset:9584
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9364
        ds_load_b96 v[44:46], v8 offset:9600
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9368
        ds_load_b96 v[44:46], v8 offset:9616
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9372
        ds_load_b96 v[44:46], v8 offset:9632
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9376
        ds_load_b96 v[44:46], v8 offset:9648
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9380
        ds_load_b96 v[44:46], v8 offset:9664
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9384
        ds_load_b96 v[44:46], v8 offset:9680
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9388
        ds_load_b96 v[44:46], v8 offset:9696
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v51, vcc_lo, v51, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v52, vcc_lo, v52, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v53, vcc_lo, v53, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        s_mov_b32 exec_lo, s61
        v_add_co_u32 v2, vcc_lo, v2, v51
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v52, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v53, vcc_lo
        v_mov_b32_e32 v54, 0
        v_mov_b32_e32 v55, 0
        v_mov_b32_e32 v56, 0
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s47, v9
        v_add_nc_u32_e32 v9, 512, v9
        v_cmp_gt_u32_e64 s60, s6, v9
        s_and_saveexec_b32 s61, s60
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v42, v16, s[4:5]
        s_wait_loadcnt 0x0
        v_cmp_eq_f32_e64 s56, 0, v42
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v42, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_mov_b32 s62, s56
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
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s62
        v_mul_lo_u32 v54, v15, s72
        v_mul_hi_u32 v55, v15, s72
        v_mul_lo_u32 v28, v15, s73
        v_mul_hi_u32 v56, v15, s73
        v_add_co_u32 v55, vcc_lo, v55, v28
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v56, vcc_lo, 0, v56, vcc_lo
        ds_load_b32 v17, v8 offset:9328
        ds_load_b96 v[44:46], v8 offset:9456
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9332
        ds_load_b96 v[44:46], v8 offset:9472
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9336
        ds_load_b96 v[44:46], v8 offset:9488
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9340
        ds_load_b96 v[44:46], v8 offset:9504
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9344
        ds_load_b96 v[44:46], v8 offset:9520
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9348
        ds_load_b96 v[44:46], v8 offset:9536
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9352
        ds_load_b96 v[44:46], v8 offset:9552
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9356
        ds_load_b96 v[44:46], v8 offset:9568
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9360
        ds_load_b96 v[44:46], v8 offset:9584
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9364
        ds_load_b96 v[44:46], v8 offset:9600
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9368
        ds_load_b96 v[44:46], v8 offset:9616
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9372
        ds_load_b96 v[44:46], v8 offset:9632
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9376
        ds_load_b96 v[44:46], v8 offset:9648
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9380
        ds_load_b96 v[44:46], v8 offset:9664
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9384
        ds_load_b96 v[44:46], v8 offset:9680
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9388
        ds_load_b96 v[44:46], v8 offset:9696
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v54, vcc_lo, v54, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v55, vcc_lo, v55, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v56, vcc_lo, v56, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        s_mov_b32 exec_lo, s61
        v_add_co_u32 v2, vcc_lo, v2, v54
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v55, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v56, vcc_lo
        v_mov_b32_e32 v57, 0
        v_mov_b32_e32 v58, 0
        v_mov_b32_e32 v59, 0
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s47, v9
        v_add_nc_u32_e32 v9, 768, v9
        v_cmp_gt_u32_e64 s60, s6, v9
        s_and_saveexec_b32 s61, s60
        v_lshlrev_b32_e32 v16, 2, v9
        global_load_dword v43, v16, s[4:5]
        s_wait_loadcnt 0x0
        v_cmp_eq_f32_e64 s56, 0, v43
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v43, 0, s56
        v_ashrrev_i32_e32 v25, 31, v24
        v_or_b32_e32 v25, 0x80000000, v25
        v_xor_b32_e32 v27, v24, v25
        v_cmp_lt_u32_e64 s56, s51, v27
        v_cmp_eq_u32_e64 s59, s51, v27
        v_cmp_ge_u32_e64 s58, s52, v9
        s_and_b32 s59, s59, s58
        s_wait_alu 0xfffe
        s_or_b32 s56, s56, s59
        s_wait_alu 0xfffe
        s_mov_b32 s62, s56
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
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v15, 0, v15, s62
        v_mul_lo_u32 v57, v15, s72
        v_mul_hi_u32 v58, v15, s72
        v_mul_lo_u32 v28, v15, s73
        v_mul_hi_u32 v59, v15, s73
        v_add_co_u32 v58, vcc_lo, v58, v28
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v59, vcc_lo, 0, v59, vcc_lo
        ds_load_b32 v17, v8 offset:9328
        ds_load_b96 v[44:46], v8 offset:9456
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9332
        ds_load_b96 v[44:46], v8 offset:9472
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9336
        ds_load_b96 v[44:46], v8 offset:9488
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9340
        ds_load_b96 v[44:46], v8 offset:9504
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9344
        ds_load_b96 v[44:46], v8 offset:9520
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9348
        ds_load_b96 v[44:46], v8 offset:9536
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9352
        ds_load_b96 v[44:46], v8 offset:9552
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9356
        ds_load_b96 v[44:46], v8 offset:9568
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9360
        ds_load_b96 v[44:46], v8 offset:9584
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9364
        ds_load_b96 v[44:46], v8 offset:9600
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9368
        ds_load_b96 v[44:46], v8 offset:9616
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9372
        ds_load_b96 v[44:46], v8 offset:9632
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9376
        ds_load_b96 v[44:46], v8 offset:9648
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9380
        ds_load_b96 v[44:46], v8 offset:9664
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9384
        ds_load_b96 v[44:46], v8 offset:9680
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        ds_load_b32 v17, v8 offset:9388
        ds_load_b96 v[44:46], v8 offset:9696
        s_wait_dscnt 0x0
        v_cmp_eq_u32_e64 s56, v17, v9
        s_and_saveexec_b32 s59, s56
        v_sub_co_u32 v57, vcc_lo, v57, v44
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v58, vcc_lo, v58, v45, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v59, vcc_lo, v59, v46, vcc_lo
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
        s_mov_b32 exec_lo, s61
        v_add_co_u32 v2, vcc_lo, v2, v57
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v58, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v59, vcc_lo
        v_mov_b32_e32 v20, v2
        v_mov_b32_e32 v21, v3
        v_mov_b32_e32 v22, v4
        v_lshlrev_b32_e32 v16, 4, v0
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 1, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 16, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 2, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 32, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 4, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 64, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 8, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 128, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 16, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 256, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 32, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 512, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 64, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 1024, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_le_u32_e64 s62, 128, v0
        s_and_saveexec_b32 s63, s62
        v_subrev_nc_u32_e32 v17, 2048, v16
        ds_load_b96 v[44:46], v17 offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        s_and_saveexec_b32 s63, s62
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo
        ds_store_b96 v16, v[2:4] offset:0
        s_wait_dscnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s63
        s_barrier_signal -1
        s_barrier_wait -1
        v_sub_co_u32 v24, vcc_lo, v2, v20
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v25, vcc_lo, v3, v21, vcc_lo
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v26, vcc_lo, v4, v22, vcc_lo
        v_cmp_lt_u32_e64 s60, s84, v2
        v_cmp_eq_u32_e64 s59, s85, v3
        s_and_b32 s60, s60, s59
        v_cmp_lt_u32_e64 s59, s85, v3
        s_wait_alu 0xfffe
        s_or_b32 s60, s60, s59
        v_cmp_eq_u32_e64 s59, s86, v4
        s_wait_alu 0xfffe
        s_and_b32 s60, s60, s59
        v_cmp_lt_u32_e64 s59, s86, v4
        s_wait_alu 0xfffe
        s_or_b32 s60, s60, s59
        v_cmp_lt_u32_e64 s61, s84, v24
        v_cmp_eq_u32_e64 s59, s85, v25
        s_and_b32 s61, s61, s59
        v_cmp_lt_u32_e64 s59, s85, v25
        s_wait_alu 0xfffe
        s_or_b32 s61, s61, s59
        v_cmp_eq_u32_e64 s59, s86, v26
        s_wait_alu 0xfffe
        s_and_b32 s61, s61, s59
        v_cmp_lt_u32_e64 s59, s86, v26
        s_wait_alu 0xfffe
        s_or_b32 s61, s61, s59
        s_wait_alu 0xfffe
        s_and_not1_b32 s60, s60, s61
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s60
        // the first of its four at which the running residual passes the point
        v_mov_b32_e32 v30, -1
        v_add_co_u32 v24, vcc_lo, v24, v48
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v25, vcc_lo, v25, v49, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v26, vcc_lo, v26, v50, vcc_lo
        v_cmp_lt_u32_e64 s58, s84, v24
        v_cmp_eq_u32_e64 s59, s85, v25
        s_and_b32 s58, s58, s59
        v_cmp_lt_u32_e64 s59, s85, v25
        s_wait_alu 0xfffe
        s_or_b32 s58, s58, s59
        v_cmp_eq_u32_e64 s59, s86, v26
        s_wait_alu 0xfffe
        s_and_b32 s58, s58, s59
        v_cmp_lt_u32_e64 s59, s86, v26
        s_wait_alu 0xfffe
        s_or_b32 s58, s58, s59
        v_cmp_eq_u32_e64 s59, -1, v30
        s_wait_alu 0xfffe
        s_and_b32 s58, s58, s59
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s47, v9
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v30, v30, v9, s58
        v_add_co_u32 v24, vcc_lo, v24, v51
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v25, vcc_lo, v25, v52, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v26, vcc_lo, v26, v53, vcc_lo
        v_cmp_lt_u32_e64 s58, s84, v24
        v_cmp_eq_u32_e64 s59, s85, v25
        s_and_b32 s58, s58, s59
        v_cmp_lt_u32_e64 s59, s85, v25
        s_wait_alu 0xfffe
        s_or_b32 s58, s58, s59
        v_cmp_eq_u32_e64 s59, s86, v26
        s_wait_alu 0xfffe
        s_and_b32 s58, s58, s59
        v_cmp_lt_u32_e64 s59, s86, v26
        s_wait_alu 0xfffe
        s_or_b32 s58, s58, s59
        v_cmp_eq_u32_e64 s59, -1, v30
        s_wait_alu 0xfffe
        s_and_b32 s58, s58, s59
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s47, v9
        v_add_nc_u32_e32 v9, 256, v9
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v30, v30, v9, s58
        v_add_co_u32 v24, vcc_lo, v24, v54
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v25, vcc_lo, v25, v55, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v26, vcc_lo, v26, v56, vcc_lo
        v_cmp_lt_u32_e64 s58, s84, v24
        v_cmp_eq_u32_e64 s59, s85, v25
        s_and_b32 s58, s58, s59
        v_cmp_lt_u32_e64 s59, s85, v25
        s_wait_alu 0xfffe
        s_or_b32 s58, s58, s59
        v_cmp_eq_u32_e64 s59, s86, v26
        s_wait_alu 0xfffe
        s_and_b32 s58, s58, s59
        v_cmp_lt_u32_e64 s59, s86, v26
        s_wait_alu 0xfffe
        s_or_b32 s58, s58, s59
        v_cmp_eq_u32_e64 s59, -1, v30
        s_wait_alu 0xfffe
        s_and_b32 s58, s58, s59
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s47, v9
        v_add_nc_u32_e32 v9, 512, v9
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v30, v30, v9, s58
        v_add_co_u32 v24, vcc_lo, v24, v57
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v25, vcc_lo, v25, v58, vcc_lo
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v26, vcc_lo, v26, v59, vcc_lo
        v_cmp_lt_u32_e64 s58, s84, v24
        v_cmp_eq_u32_e64 s59, s85, v25
        s_and_b32 s58, s58, s59
        v_cmp_lt_u32_e64 s59, s85, v25
        s_wait_alu 0xfffe
        s_or_b32 s58, s58, s59
        v_cmp_eq_u32_e64 s59, s86, v26
        s_wait_alu 0xfffe
        s_and_b32 s58, s58, s59
        v_cmp_lt_u32_e64 s59, s86, v26
        s_wait_alu 0xfffe
        s_or_b32 s58, s58, s59
        v_cmp_eq_u32_e64 s59, -1, v30
        s_wait_alu 0xfffe
        s_and_b32 s58, s58, s59
        v_lshlrev_b32_e32 v9, 10, v0
        v_add_nc_u32_e32 v9, s47, v9
        v_add_nc_u32_e32 v9, 768, v9
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v30, v30, v9, s58
        ds_store_b32 v8, v30 offset:9240
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s57
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v17, v8 offset:9240
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s88, v17
        s_mov_b32 s89, 1
        // ---- one thread writes the word and the record ----
.Lanswer:
        v_cmp_eq_u32_e64 s56, 0, v0
        s_and_saveexec_b32 s57, s56
        s_wait_alu 0xf1fe
        v_mov_b32_e32 v52, s88
        s_wait_alu 0xfffe
        v_mov_b32_e32 v53, s89
        v_mov_b32_e32 v54, s44
        v_mov_b32_e32 v55, 0
        global_store_dword v8, v52, s[14:15]
        global_store_dwordx4 v8, v[52:55], s[16:17]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s57
        s_endpgm
