// =============================================================================
// File: nucleus_sampling_gfx1201_v1.s
// Description: gfx1201 nucleus sampler over a row of logits: one program dispatched once for the temperature and the peak, once for the total, once per distinct value the nucleus walk visits, and once for the draw. Sixty-four workgroups, five hundred and twelve reduction slots in token order, and no sort anywhere.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nucleus_sampling_gfx1201_v1.s
// =============================================================================

        .text
        // The argument block, one word per number the host hands the card.
        // s[4:5] logits  s[6:7] the scaled row  s[8:9] scratch  s[10:11] the answer
        // s12 vocabulary  s13 elements a workgroup owns  s14 pass  s15 walk | limit<<16
        // s16 temperature  s17 whether the mass narrows  s[18:19] the mass
        // s[20:21] the seed  s[22:23] the position
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx4 s[20:23], s[0:1], 0x40
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        // this wave's slot, and the contiguous run of the row it owns
        v_lshrrev_b32 v2, 5, v0
        v_readfirstlane_b32 s33, v2
        s_lshl_b32 s40, ttmp9, 3
        s_add_u32 s40, s40, s33
        s_lshr_b32 s41, s13, 3
        s_mul_i32 s26, ttmp9, s13
        s_mul_i32 s34, s33, s41
        s_add_u32 s26, s26, s34
        s_lshr_b32 s25, s41, 5
        s_add_u32 s24, s12, -1
        s_bfe_u32 s42, s15, 0x100000
        s_bfe_u32 s43, s15, 0x100010
        s_cmp_eq_u32 s14, 0
        s_cbranch_scc1 .Lscale
        s_cmp_eq_u32 s14, 1
        s_cbranch_scc1 .Ltotal
        s_cmp_eq_u32 s14, 2
        s_cbranch_scc1 .Lwalk
        s_branch .Lresolve
.Lscale:
        v_mov_b32 v36, 0xff800000
        v_mov_b32 v37, 0
        v_add_u32 v3, s26, v1
        s_mov_b32 s27, 0
        v_mov_b32 v55, s16
.Lscale_row:
        v_add_u32 v8, 0, v3
        v_min_u32 v12, s24, v8
        v_lshlrev_b32 v12, 2, v12
        global_load_dword v60, v12, s[4:5]
        v_add_u32 v9, 32, v3
        v_min_u32 v13, s24, v9
        v_lshlrev_b32 v13, 2, v13
        global_load_dword v61, v13, s[4:5]
        v_add_u32 v10, 64, v3
        v_min_u32 v14, s24, v10
        v_lshlrev_b32 v14, 2, v14
        global_load_dword v62, v14, s[4:5]
        v_add_u32 v11, 96, v3
        v_min_u32 v15, s24, v11
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v63, v15, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_div_scale_f32 v16, null, v55, v55, v60
        v_rcp_f32 v17, v16
        v_xor_b32 v16, 0x80000000, v16
        v_fma_f32 v18, v16, v17, 1.0
        v_fmac_f32 v17, v18, v17
        v_div_scale_f32 v18, vcc_lo, v60, v55, v60
        v_mul_f32 v19, v18, v17
        v_fma_f32 v20, v16, v19, v18
        v_fmac_f32 v19, v20, v17
        v_fmac_f32 v18, v16, v19
        s_wait_alu 0xfffd
        v_div_fmas_f32 v16, v18, v17, v19
        v_div_fixup_f32 v4, v16, v55, v60
        // in range, and what the division turned the logit into
        v_cmp_lt_u32 vcc_lo, v8, s12
        s_mov_b32 s30, vcc_lo
        v_cmp_class_f32 vcc_lo, v4, 0x203
        s_wait_alu 0xfffe
        s_and_b32 s31, vcc_lo, s30
        v_mov_b32 v5, 1
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, 0, v5, s31
        v_or_b32 v37, v37, v5
        v_mov_b32 v6, 0x7f800000
        v_cndmask_b32_e64 v7, v6, v4, s30
        v_mov_b32 v6, 0xff800000
        v_cndmask_b32_e64 v6, v6, v4, s30
        v_max_f32 v36, v36, v6
        v_lshlrev_b32 v5, 2, v8
        global_store_dword v5, v7, s[6:7]
        v_div_scale_f32 v16, null, v55, v55, v61
        v_rcp_f32 v17, v16
        v_xor_b32 v16, 0x80000000, v16
        v_fma_f32 v18, v16, v17, 1.0
        v_fmac_f32 v17, v18, v17
        v_div_scale_f32 v18, vcc_lo, v61, v55, v61
        v_mul_f32 v19, v18, v17
        v_fma_f32 v20, v16, v19, v18
        v_fmac_f32 v19, v20, v17
        v_fmac_f32 v18, v16, v19
        s_wait_alu 0xfffd
        v_div_fmas_f32 v16, v18, v17, v19
        v_div_fixup_f32 v4, v16, v55, v61
        // in range, and what the division turned the logit into
        v_cmp_lt_u32 vcc_lo, v9, s12
        s_mov_b32 s30, vcc_lo
        v_cmp_class_f32 vcc_lo, v4, 0x203
        s_wait_alu 0xfffe
        s_and_b32 s31, vcc_lo, s30
        v_mov_b32 v5, 1
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, 0, v5, s31
        v_or_b32 v37, v37, v5
        v_mov_b32 v6, 0x7f800000
        v_cndmask_b32_e64 v7, v6, v4, s30
        v_mov_b32 v6, 0xff800000
        v_cndmask_b32_e64 v6, v6, v4, s30
        v_max_f32 v36, v36, v6
        v_lshlrev_b32 v5, 2, v9
        global_store_dword v5, v7, s[6:7]
        v_div_scale_f32 v16, null, v55, v55, v62
        v_rcp_f32 v17, v16
        v_xor_b32 v16, 0x80000000, v16
        v_fma_f32 v18, v16, v17, 1.0
        v_fmac_f32 v17, v18, v17
        v_div_scale_f32 v18, vcc_lo, v62, v55, v62
        v_mul_f32 v19, v18, v17
        v_fma_f32 v20, v16, v19, v18
        v_fmac_f32 v19, v20, v17
        v_fmac_f32 v18, v16, v19
        s_wait_alu 0xfffd
        v_div_fmas_f32 v16, v18, v17, v19
        v_div_fixup_f32 v4, v16, v55, v62
        // in range, and what the division turned the logit into
        v_cmp_lt_u32 vcc_lo, v10, s12
        s_mov_b32 s30, vcc_lo
        v_cmp_class_f32 vcc_lo, v4, 0x203
        s_wait_alu 0xfffe
        s_and_b32 s31, vcc_lo, s30
        v_mov_b32 v5, 1
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, 0, v5, s31
        v_or_b32 v37, v37, v5
        v_mov_b32 v6, 0x7f800000
        v_cndmask_b32_e64 v7, v6, v4, s30
        v_mov_b32 v6, 0xff800000
        v_cndmask_b32_e64 v6, v6, v4, s30
        v_max_f32 v36, v36, v6
        v_lshlrev_b32 v5, 2, v10
        global_store_dword v5, v7, s[6:7]
        v_div_scale_f32 v16, null, v55, v55, v63
        v_rcp_f32 v17, v16
        v_xor_b32 v16, 0x80000000, v16
        v_fma_f32 v18, v16, v17, 1.0
        v_fmac_f32 v17, v18, v17
        v_div_scale_f32 v18, vcc_lo, v63, v55, v63
        v_mul_f32 v19, v18, v17
        v_fma_f32 v20, v16, v19, v18
        v_fmac_f32 v19, v20, v17
        v_fmac_f32 v18, v16, v19
        s_wait_alu 0xfffd
        v_div_fmas_f32 v16, v18, v17, v19
        v_div_fixup_f32 v4, v16, v55, v63
        // in range, and what the division turned the logit into
        v_cmp_lt_u32 vcc_lo, v11, s12
        s_mov_b32 s30, vcc_lo
        v_cmp_class_f32 vcc_lo, v4, 0x203
        s_wait_alu 0xfffe
        s_and_b32 s31, vcc_lo, s30
        v_mov_b32 v5, 1
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, 0, v5, s31
        v_or_b32 v37, v37, v5
        v_mov_b32 v6, 0x7f800000
        v_cndmask_b32_e64 v7, v6, v4, s30
        v_mov_b32 v6, 0xff800000
        v_cndmask_b32_e64 v6, v6, v4, s30
        v_max_f32 v36, v36, v6
        v_lshlrev_b32 v5, 2, v11
        global_store_dword v5, v7, s[6:7]
        v_add_u32 v3, 128, v3
        s_add_u32 s27, s27, 4
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s27, s25
        s_cbranch_scc1 .Lscale_row
        v_mov_b32 v34, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_mov_b32 v34, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_mov_b32 v34, v36 row_half_mirror row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_mov_b32 v34, v36 row_mirror row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_permlanex16_b32 v34, v36, 0, 0
        v_max_f32 v36, v36, v34
        v_mov_b32 v34, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_or_b32 v37, v37, v34
        v_mov_b32 v34, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_or_b32 v37, v37, v34
        v_mov_b32 v34, v37 row_half_mirror row_mask:0xf bank_mask:0xf
        v_or_b32 v37, v37, v34
        v_mov_b32 v34, v37 row_mirror row_mask:0xf bank_mask:0xf
        v_or_b32 v37, v37, v34
        v_permlanex16_b32 v34, v37, 0, 0
        v_or_b32 v37, v37, v34
        // one lane of the wave publishes the slot the wave owns
        s_lshl_b32 s30, s40, 2
        s_wait_alu 0xfffe
        v_mov_b32 v2, s30
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_and_saveexec_b32 s32, vcc_lo
        global_store_dword v2, v36, s[8:9] offset:0
        global_store_dword v2, v37, s[8:9] offset:2048
        s_mov_b32 exec_lo, s32
        s_branch .Ldone
.Ltotal:
        v_lshlrev_b32 v2, 2, v1
        v_add_u32 v2, 0, v2
        global_load_dword v56, v2, s[8:9] offset:0
        global_load_dword v57, v2, s[8:9] offset:128
        global_load_dword v58, v2, s[8:9] offset:256
        global_load_dword v59, v2, s[8:9] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v36, v56
        v_max_f32 v36, v36, v57
        v_max_f32 v36, v36, v58
        v_max_f32 v36, v36, v59
        global_load_dword v56, v2, s[8:9] offset:512
        global_load_dword v57, v2, s[8:9] offset:640
        global_load_dword v58, v2, s[8:9] offset:768
        global_load_dword v59, v2, s[8:9] offset:896
        s_wait_loadcnt 0x0
        v_max_f32 v36, v36, v56
        v_max_f32 v36, v36, v57
        v_max_f32 v36, v36, v58
        v_max_f32 v36, v36, v59
        global_load_dword v56, v2, s[8:9] offset:1024
        global_load_dword v57, v2, s[8:9] offset:1152
        global_load_dword v58, v2, s[8:9] offset:1280
        global_load_dword v59, v2, s[8:9] offset:1408
        s_wait_loadcnt 0x0
        v_max_f32 v36, v36, v56
        v_max_f32 v36, v36, v57
        v_max_f32 v36, v36, v58
        v_max_f32 v36, v36, v59
        global_load_dword v56, v2, s[8:9] offset:1536
        global_load_dword v57, v2, s[8:9] offset:1664
        global_load_dword v58, v2, s[8:9] offset:1792
        global_load_dword v59, v2, s[8:9] offset:1920
        s_wait_loadcnt 0x0
        v_max_f32 v36, v36, v56
        v_max_f32 v36, v36, v57
        v_max_f32 v36, v36, v58
        v_max_f32 v36, v36, v59
        v_mov_b32 v34, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_mov_b32 v34, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_mov_b32 v34, v36 row_half_mirror row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_mov_b32 v34, v36 row_mirror row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_permlanex16_b32 v34, v36, 0, 0
        v_max_f32 v36, v36, v34
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_add_u32 v3, s26, v1
        s_mov_b32 s27, 0
.Ltotal_row:
        v_add_u32 v8, 0, v3
        v_lshlrev_b32 v12, 2, v8
        global_load_dword v60, v12, s[6:7]
        v_add_u32 v9, 32, v3
        v_lshlrev_b32 v13, 2, v9
        global_load_dword v61, v13, s[6:7]
        v_add_u32 v10, 64, v3
        v_lshlrev_b32 v14, 2, v10
        global_load_dword v62, v14, s[6:7]
        v_add_u32 v11, 96, v3
        v_lshlrev_b32 v15, 2, v11
        global_load_dword v63, v15, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_sub_f32 v5, v60, v36
        v_mul_f32 v5, 0x3fb8aa3b, v5
        v_exp_f32 v4, v5
        s_nop 1
        // a padded element is the one value an admitted row's logits cannot be
        v_cmp_class_f32 vcc_lo, v60, 0x200
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v4, v4, 0, vcc_lo
        v_cvt_f64_f32 v[30:31], v4
        v_add_f64 v[28:29], v[28:29], v[30:31]
        v_sub_f32 v5, v61, v36
        v_mul_f32 v5, 0x3fb8aa3b, v5
        v_exp_f32 v4, v5
        s_nop 1
        // a padded element is the one value an admitted row's logits cannot be
        v_cmp_class_f32 vcc_lo, v61, 0x200
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v4, v4, 0, vcc_lo
        v_cvt_f64_f32 v[30:31], v4
        v_add_f64 v[28:29], v[28:29], v[30:31]
        v_sub_f32 v5, v62, v36
        v_mul_f32 v5, 0x3fb8aa3b, v5
        v_exp_f32 v4, v5
        s_nop 1
        // a padded element is the one value an admitted row's logits cannot be
        v_cmp_class_f32 vcc_lo, v62, 0x200
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v4, v4, 0, vcc_lo
        v_cvt_f64_f32 v[30:31], v4
        v_add_f64 v[28:29], v[28:29], v[30:31]
        v_sub_f32 v5, v63, v36
        v_mul_f32 v5, 0x3fb8aa3b, v5
        v_exp_f32 v4, v5
        s_nop 1
        // a padded element is the one value an admitted row's logits cannot be
        v_cmp_class_f32 vcc_lo, v63, 0x200
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v4, v4, 0, vcc_lo
        v_cvt_f64_f32 v[30:31], v4
        v_add_f64 v[28:29], v[28:29], v[30:31]
        v_add_u32 v3, 128, v3
        s_wait_alu 0xfffe
        s_add_u32 s27, s27, 4
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s27, s25
        s_cbranch_scc1 .Ltotal_row
        v_mov_b32 v34, v28 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_mov_b32 v35, v29 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f64 v[28:29], v[28:29], v[34:35]
        v_mov_b32 v34, v28 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_mov_b32 v35, v29 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f64 v[28:29], v[28:29], v[34:35]
        v_mov_b32 v34, v28 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v35, v29 row_half_mirror row_mask:0xf bank_mask:0xf
        v_add_f64 v[28:29], v[28:29], v[34:35]
        v_mov_b32 v34, v28 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v35, v29 row_mirror row_mask:0xf bank_mask:0xf
        v_add_f64 v[28:29], v[28:29], v[34:35]
        v_permlanex16_b32 v34, v28, 0, 0
        v_permlanex16_b32 v35, v29, 0, 0
        v_add_f64 v[28:29], v[28:29], v[34:35]
        s_lshl_b32 s30, s40, 3
        v_mov_b32 v2, s30
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_and_saveexec_b32 s32, vcc_lo
        global_store_dwordx2 v2, v[28:29], s[8:9] offset:4096
        s_mov_b32 exec_lo, s32
        s_branch .Ldone
.Lwalk:
        v_lshlrev_b32 v2, 2, v1
        v_add_u32 v2, 0, v2
        global_load_dword v56, v2, s[8:9] offset:0
        global_load_dword v57, v2, s[8:9] offset:128
        global_load_dword v58, v2, s[8:9] offset:256
        global_load_dword v59, v2, s[8:9] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v36, v56
        v_max_f32 v36, v36, v57
        v_max_f32 v36, v36, v58
        v_max_f32 v36, v36, v59
        global_load_dword v56, v2, s[8:9] offset:512
        global_load_dword v57, v2, s[8:9] offset:640
        global_load_dword v58, v2, s[8:9] offset:768
        global_load_dword v59, v2, s[8:9] offset:896
        s_wait_loadcnt 0x0
        v_max_f32 v36, v36, v56
        v_max_f32 v36, v36, v57
        v_max_f32 v36, v36, v58
        v_max_f32 v36, v36, v59
        global_load_dword v56, v2, s[8:9] offset:1024
        global_load_dword v57, v2, s[8:9] offset:1152
        global_load_dword v58, v2, s[8:9] offset:1280
        global_load_dword v59, v2, s[8:9] offset:1408
        s_wait_loadcnt 0x0
        v_max_f32 v36, v36, v56
        v_max_f32 v36, v36, v57
        v_max_f32 v36, v36, v58
        v_max_f32 v36, v36, v59
        global_load_dword v56, v2, s[8:9] offset:1536
        global_load_dword v57, v2, s[8:9] offset:1664
        global_load_dword v58, v2, s[8:9] offset:1792
        global_load_dword v59, v2, s[8:9] offset:1920
        s_wait_loadcnt 0x0
        v_max_f32 v36, v36, v56
        v_max_f32 v36, v36, v57
        v_max_f32 v36, v36, v58
        v_max_f32 v36, v36, v59
        v_mov_b32 v34, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_mov_b32 v34, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_mov_b32 v34, v36 row_half_mirror row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_mov_b32 v34, v36 row_mirror row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_permlanex16_b32 v34, v36, 0, 0
        v_max_f32 v36, v36, v34
        v_lshlrev_b32 v2, 3, v1
        v_add_u32 v2, 4096, v2
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        global_load_dwordx2 v[56:57], v2, s[8:9] offset:0
        global_load_dwordx2 v[58:59], v2, s[8:9] offset:256
        global_load_dwordx2 v[60:61], v2, s[8:9] offset:512
        global_load_dwordx2 v[62:63], v2, s[8:9] offset:768
        s_wait_loadcnt 0x0
        v_add_f64 v[38:39], v[38:39], v[56:57]
        v_add_f64 v[38:39], v[38:39], v[58:59]
        v_add_f64 v[38:39], v[38:39], v[60:61]
        v_add_f64 v[38:39], v[38:39], v[62:63]
        global_load_dwordx2 v[56:57], v2, s[8:9] offset:1024
        global_load_dwordx2 v[58:59], v2, s[8:9] offset:1280
        global_load_dwordx2 v[60:61], v2, s[8:9] offset:1536
        global_load_dwordx2 v[62:63], v2, s[8:9] offset:1792
        s_wait_loadcnt 0x0
        v_add_f64 v[38:39], v[38:39], v[56:57]
        v_add_f64 v[38:39], v[38:39], v[58:59]
        v_add_f64 v[38:39], v[38:39], v[60:61]
        v_add_f64 v[38:39], v[38:39], v[62:63]
        global_load_dwordx2 v[56:57], v2, s[8:9] offset:2048
        global_load_dwordx2 v[58:59], v2, s[8:9] offset:2304
        global_load_dwordx2 v[60:61], v2, s[8:9] offset:2560
        global_load_dwordx2 v[62:63], v2, s[8:9] offset:2816
        s_wait_loadcnt 0x0
        v_add_f64 v[38:39], v[38:39], v[56:57]
        v_add_f64 v[38:39], v[38:39], v[58:59]
        v_add_f64 v[38:39], v[38:39], v[60:61]
        v_add_f64 v[38:39], v[38:39], v[62:63]
        global_load_dwordx2 v[56:57], v2, s[8:9] offset:3072
        global_load_dwordx2 v[58:59], v2, s[8:9] offset:3328
        global_load_dwordx2 v[60:61], v2, s[8:9] offset:3584
        global_load_dwordx2 v[62:63], v2, s[8:9] offset:3840
        s_wait_loadcnt 0x0
        v_add_f64 v[38:39], v[38:39], v[56:57]
        v_add_f64 v[38:39], v[38:39], v[58:59]
        v_add_f64 v[38:39], v[38:39], v[60:61]
        v_add_f64 v[38:39], v[38:39], v[62:63]
        v_mov_b32 v34, v38 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_mov_b32 v35, v39 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f64 v[38:39], v[38:39], v[34:35]
        v_mov_b32 v34, v38 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_mov_b32 v35, v39 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f64 v[38:39], v[38:39], v[34:35]
        v_mov_b32 v34, v38 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v35, v39 row_half_mirror row_mask:0xf bank_mask:0xf
        v_add_f64 v[38:39], v[38:39], v[34:35]
        v_mov_b32 v34, v38 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v35, v39 row_mirror row_mask:0xf bank_mask:0xf
        v_add_f64 v[38:39], v[38:39], v[34:35]
        v_permlanex16_b32 v34, v38, 0, 0
        v_permlanex16_b32 v35, v39, 0, 0
        v_add_f64 v[38:39], v[38:39], v[34:35]
        s_mov_b32 s28, s42
        v_mov_b32 v42, 0x7f800000
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v49, 0
        s_mov_b32 s29, 0
        s_cmp_ge_u32 s29, s28
        s_cbranch_scc1 .Lwalkchain_end
.Lwalkchain_step:
        s_lshl_b32 s35, s29, 11
        s_add_u32 s36, s35, 8192
        s_add_u32 s37, s35, 24576
        v_lshlrev_b32 v2, 2, v1
        s_wait_alu 0xfffe
        v_add_u32 v3, s36, v2
        v_add_u32 v4, s37, v2
        v_mov_b32 v46, 0xff800000
        v_mov_b32 v47, 0
        global_load_dword v56, v3, s[8:9] offset:0
        global_load_dword v60, v4, s[8:9] offset:0
        global_load_dword v57, v3, s[8:9] offset:128
        global_load_dword v61, v4, s[8:9] offset:128
        global_load_dword v58, v3, s[8:9] offset:256
        global_load_dword v62, v4, s[8:9] offset:256
        global_load_dword v59, v3, s[8:9] offset:384
        global_load_dword v63, v4, s[8:9] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        global_load_dword v56, v3, s[8:9] offset:512
        global_load_dword v60, v4, s[8:9] offset:512
        global_load_dword v57, v3, s[8:9] offset:640
        global_load_dword v61, v4, s[8:9] offset:640
        global_load_dword v58, v3, s[8:9] offset:768
        global_load_dword v62, v4, s[8:9] offset:768
        global_load_dword v59, v3, s[8:9] offset:896
        global_load_dword v63, v4, s[8:9] offset:896
        s_wait_loadcnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        global_load_dword v56, v3, s[8:9] offset:1024
        global_load_dword v60, v4, s[8:9] offset:1024
        global_load_dword v57, v3, s[8:9] offset:1152
        global_load_dword v61, v4, s[8:9] offset:1152
        global_load_dword v58, v3, s[8:9] offset:1280
        global_load_dword v62, v4, s[8:9] offset:1280
        global_load_dword v59, v3, s[8:9] offset:1408
        global_load_dword v63, v4, s[8:9] offset:1408
        s_wait_loadcnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        global_load_dword v56, v3, s[8:9] offset:1536
        global_load_dword v60, v4, s[8:9] offset:1536
        global_load_dword v57, v3, s[8:9] offset:1664
        global_load_dword v61, v4, s[8:9] offset:1664
        global_load_dword v58, v3, s[8:9] offset:1792
        global_load_dword v62, v4, s[8:9] offset:1792
        global_load_dword v59, v3, s[8:9] offset:1920
        global_load_dword v63, v4, s[8:9] offset:1920
        s_wait_loadcnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        v_mov_b32 v56, v46 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 row_half_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 row_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_permlanex16_b32 v56, v46, 0, 0
        v_permlanex16_b32 v57, v47, 0, 0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        // a pass that found nothing is the row running out, which the host answers by
        // keeping every token that carries any probability
        v_cmp_eq_u32 vcc_lo, 0, v47
        s_cbranch_vccz .Lwalkchain_alive
        v_mov_b32 v49, 1
        s_branch .Lwalkchain_end
.Lwalkchain_alive:
        // one exponential, shared by every member of the group
        v_sub_f32 v5, v46, v36
        v_mul_f32 v5, 0x3fb8aa3b, v5
        v_exp_f32 v64, v5
        s_nop 1
        v_cvt_f64_f32 v[30:31], v64
        v_div_scale_f64 v[16:17], null, v[38:39], v[38:39], v[30:31]
        v_rcp_f64 v[18:19], v[16:17]
        s_nop 3
        v_fma_f64 v[20:21], -v[16:17], v[18:19], 1.0
        v_fma_f64 v[18:19], v[18:19], v[20:21], v[18:19]
        v_fma_f64 v[20:21], -v[16:17], v[18:19], 1.0
        v_fma_f64 v[18:19], v[18:19], v[20:21], v[18:19]
        v_div_scale_f64 v[22:23], vcc_lo, v[30:31], v[38:39], v[30:31]
        v_mul_f64 v[24:25], v[22:23], v[18:19]
        v_fma_f64 v[26:27], -v[16:17], v[24:25], v[22:23]
        v_fma_f64 v[24:25], v[26:27], v[18:19], v[24:25]
        v_fma_f64 v[26:27], -v[16:17], v[24:25], v[22:23]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[26:27], v[26:27], v[18:19], v[24:25]
        v_div_fixup_f64 v[32:33], v[26:27], v[38:39], v[30:31]
        // the mass admits members one at a time, because a running total that adds the same
        // number twice is not the running total that adds twice that number once
        v_mov_b32 v48, v47
        s_cmp_eq_u32 s17, 0
        s_cbranch_scc1 .Lwalkchain_whole
        v_mov_b32 v48, 0
.Lwalkchain_admit:
        v_add_f64 v[40:41], v[40:41], v[32:33]
        v_add_u32 v48, 1, v48
        v_cmp_ge_f64 vcc_lo, v[40:41], s[18:19]
        s_cbranch_vccnz .Lwalkchain_whole
        v_cmp_lt_u32 vcc_lo, v48, v47
        s_cbranch_vccnz .Lwalkchain_admit
.Lwalkchain_whole:
        v_add_u32 v43, v43, v48
        v_mov_b32 v42, v46
        s_add_u32 s29, s29, 1
        s_wait_alu 0xfffe
        v_mov_b32 v44, s29
        // the mass reached: the nucleus is closed and no further pass may widen it
        s_cmp_eq_u32 s17, 0
        s_cbranch_scc1 .Lwalkchain_next
        v_cmp_ge_f64 vcc_lo, v[40:41], s[18:19]
        s_cbranch_vccz .Lwalkchain_next
        v_mov_b32 v45, 1
        s_branch .Lwalkchain_end
.Lwalkchain_next:
        s_cmp_lt_u32 s29, s28
        s_cbranch_scc1 .Lwalkchain_step
.Lwalkchain_end:
        // a walk already answered publishes an empty group rather than another one
        v_mov_b32 v46, 0xff800000
        v_mov_b32 v47, 0
        v_or_b32 v2, v45, v49
        v_cmp_eq_u32 vcc_lo, 0, v2
        s_cbranch_vccz .Lwalk_publish
        v_add_u32 v3, s26, v1
        s_mov_b32 s27, 0
.Lwalk_row:
        v_add_u32 v8, 0, v3
        v_lshlrev_b32 v12, 2, v8
        global_load_dword v60, v12, s[6:7]
        v_add_u32 v9, 32, v3
        v_lshlrev_b32 v13, 2, v9
        global_load_dword v61, v13, s[6:7]
        v_add_u32 v10, 64, v3
        v_lshlrev_b32 v14, 2, v10
        global_load_dword v62, v14, s[6:7]
        v_add_u32 v11, 96, v3
        v_lshlrev_b32 v15, 2, v11
        global_load_dword v63, v15, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_lt_f32 vcc_lo, v60, v42
        s_mov_b32 s30, vcc_lo
        v_cmp_lt_f32 vcc_lo, v46, v60
        s_wait_alu 0xfffe
        s_and_b32 s31, s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v60
        s_and_b32 s32, s30, vcc_lo
        v_add_u32 v2, 1, v47
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s32
        v_mov_b32 v2, 1
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v46, v46, v60, s31
        v_cmp_lt_f32 vcc_lo, v61, v42
        s_mov_b32 s30, vcc_lo
        v_cmp_lt_f32 vcc_lo, v46, v61
        s_wait_alu 0xfffe
        s_and_b32 s31, s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v61
        s_and_b32 s32, s30, vcc_lo
        v_add_u32 v2, 1, v47
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s32
        v_mov_b32 v2, 1
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v46, v46, v61, s31
        v_cmp_lt_f32 vcc_lo, v62, v42
        s_mov_b32 s30, vcc_lo
        v_cmp_lt_f32 vcc_lo, v46, v62
        s_wait_alu 0xfffe
        s_and_b32 s31, s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v62
        s_and_b32 s32, s30, vcc_lo
        v_add_u32 v2, 1, v47
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s32
        v_mov_b32 v2, 1
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v46, v46, v62, s31
        v_cmp_lt_f32 vcc_lo, v63, v42
        s_mov_b32 s30, vcc_lo
        v_cmp_lt_f32 vcc_lo, v46, v63
        s_wait_alu 0xfffe
        s_and_b32 s31, s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v63
        s_and_b32 s32, s30, vcc_lo
        v_add_u32 v2, 1, v47
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s32
        v_mov_b32 v2, 1
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v46, v46, v63, s31
        v_add_u32 v3, 128, v3
        s_add_u32 s27, s27, 4
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s27, s25
        s_cbranch_scc1 .Lwalk_row
        v_mov_b32 v56, v46 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 row_half_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 row_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_permlanex16_b32 v56, v46, 0, 0
        v_permlanex16_b32 v57, v47, 0, 0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
.Lwalk_publish:
        s_lshl_b32 s35, s42, 11
        s_add_u32 s36, s35, 8192
        s_add_u32 s37, s35, 24576
        s_lshl_b32 s30, s40, 2
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s30
        s_add_u32 s37, s37, s30
        s_wait_alu 0xfffe
        v_mov_b32 v2, s36
        v_mov_b32 v3, s37
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_and_saveexec_b32 s32, vcc_lo
        global_store_dword v2, v46, s[8:9]
        global_store_dword v3, v47, s[8:9]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s32
        s_branch .Ldone
.Lresolve:
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_lshlrev_b32 v2, 2, v1
        v_add_u32 v2, 0, v2
        global_load_dword v56, v2, s[8:9] offset:0
        global_load_dword v57, v2, s[8:9] offset:128
        global_load_dword v58, v2, s[8:9] offset:256
        global_load_dword v59, v2, s[8:9] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v36, v56
        v_max_f32 v36, v36, v57
        v_max_f32 v36, v36, v58
        v_max_f32 v36, v36, v59
        global_load_dword v56, v2, s[8:9] offset:512
        global_load_dword v57, v2, s[8:9] offset:640
        global_load_dword v58, v2, s[8:9] offset:768
        global_load_dword v59, v2, s[8:9] offset:896
        s_wait_loadcnt 0x0
        v_max_f32 v36, v36, v56
        v_max_f32 v36, v36, v57
        v_max_f32 v36, v36, v58
        v_max_f32 v36, v36, v59
        global_load_dword v56, v2, s[8:9] offset:1024
        global_load_dword v57, v2, s[8:9] offset:1152
        global_load_dword v58, v2, s[8:9] offset:1280
        global_load_dword v59, v2, s[8:9] offset:1408
        s_wait_loadcnt 0x0
        v_max_f32 v36, v36, v56
        v_max_f32 v36, v36, v57
        v_max_f32 v36, v36, v58
        v_max_f32 v36, v36, v59
        global_load_dword v56, v2, s[8:9] offset:1536
        global_load_dword v57, v2, s[8:9] offset:1664
        global_load_dword v58, v2, s[8:9] offset:1792
        global_load_dword v59, v2, s[8:9] offset:1920
        s_wait_loadcnt 0x0
        v_max_f32 v36, v36, v56
        v_max_f32 v36, v36, v57
        v_max_f32 v36, v36, v58
        v_max_f32 v36, v36, v59
        v_mov_b32 v34, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_mov_b32 v34, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_mov_b32 v34, v36 row_half_mirror row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_mov_b32 v34, v36 row_mirror row_mask:0xf bank_mask:0xf
        v_max_f32 v36, v36, v34
        v_permlanex16_b32 v34, v36, 0, 0
        v_max_f32 v36, v36, v34
        v_lshlrev_b32 v2, 2, v1
        v_add_u32 v2, 2048, v2
        global_load_dword v56, v2, s[8:9] offset:0
        global_load_dword v57, v2, s[8:9] offset:128
        global_load_dword v58, v2, s[8:9] offset:256
        global_load_dword v59, v2, s[8:9] offset:384
        s_wait_loadcnt 0x0
        v_mov_b32 v37, v56
        v_or_b32 v37, v37, v57
        v_or_b32 v37, v37, v58
        v_or_b32 v37, v37, v59
        global_load_dword v56, v2, s[8:9] offset:512
        global_load_dword v57, v2, s[8:9] offset:640
        global_load_dword v58, v2, s[8:9] offset:768
        global_load_dword v59, v2, s[8:9] offset:896
        s_wait_loadcnt 0x0
        v_or_b32 v37, v37, v56
        v_or_b32 v37, v37, v57
        v_or_b32 v37, v37, v58
        v_or_b32 v37, v37, v59
        global_load_dword v56, v2, s[8:9] offset:1024
        global_load_dword v57, v2, s[8:9] offset:1152
        global_load_dword v58, v2, s[8:9] offset:1280
        global_load_dword v59, v2, s[8:9] offset:1408
        s_wait_loadcnt 0x0
        v_or_b32 v37, v37, v56
        v_or_b32 v37, v37, v57
        v_or_b32 v37, v37, v58
        v_or_b32 v37, v37, v59
        global_load_dword v56, v2, s[8:9] offset:1536
        global_load_dword v57, v2, s[8:9] offset:1664
        global_load_dword v58, v2, s[8:9] offset:1792
        global_load_dword v59, v2, s[8:9] offset:1920
        s_wait_loadcnt 0x0
        v_or_b32 v37, v37, v56
        v_or_b32 v37, v37, v57
        v_or_b32 v37, v37, v58
        v_or_b32 v37, v37, v59
        v_mov_b32 v34, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_or_b32 v37, v37, v34
        v_mov_b32 v34, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_or_b32 v37, v37, v34
        v_mov_b32 v34, v37 row_half_mirror row_mask:0xf bank_mask:0xf
        v_or_b32 v37, v37, v34
        v_mov_b32 v34, v37 row_mirror row_mask:0xf bank_mask:0xf
        v_or_b32 v37, v37, v34
        v_permlanex16_b32 v34, v37, 0, 0
        v_or_b32 v37, v37, v34
        v_lshlrev_b32 v2, 3, v1
        v_add_u32 v2, 4096, v2
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        global_load_dwordx2 v[56:57], v2, s[8:9] offset:0
        global_load_dwordx2 v[58:59], v2, s[8:9] offset:256
        global_load_dwordx2 v[60:61], v2, s[8:9] offset:512
        global_load_dwordx2 v[62:63], v2, s[8:9] offset:768
        s_wait_loadcnt 0x0
        v_add_f64 v[38:39], v[38:39], v[56:57]
        v_add_f64 v[38:39], v[38:39], v[58:59]
        v_add_f64 v[38:39], v[38:39], v[60:61]
        v_add_f64 v[38:39], v[38:39], v[62:63]
        global_load_dwordx2 v[56:57], v2, s[8:9] offset:1024
        global_load_dwordx2 v[58:59], v2, s[8:9] offset:1280
        global_load_dwordx2 v[60:61], v2, s[8:9] offset:1536
        global_load_dwordx2 v[62:63], v2, s[8:9] offset:1792
        s_wait_loadcnt 0x0
        v_add_f64 v[38:39], v[38:39], v[56:57]
        v_add_f64 v[38:39], v[38:39], v[58:59]
        v_add_f64 v[38:39], v[38:39], v[60:61]
        v_add_f64 v[38:39], v[38:39], v[62:63]
        global_load_dwordx2 v[56:57], v2, s[8:9] offset:2048
        global_load_dwordx2 v[58:59], v2, s[8:9] offset:2304
        global_load_dwordx2 v[60:61], v2, s[8:9] offset:2560
        global_load_dwordx2 v[62:63], v2, s[8:9] offset:2816
        s_wait_loadcnt 0x0
        v_add_f64 v[38:39], v[38:39], v[56:57]
        v_add_f64 v[38:39], v[38:39], v[58:59]
        v_add_f64 v[38:39], v[38:39], v[60:61]
        v_add_f64 v[38:39], v[38:39], v[62:63]
        global_load_dwordx2 v[56:57], v2, s[8:9] offset:3072
        global_load_dwordx2 v[58:59], v2, s[8:9] offset:3328
        global_load_dwordx2 v[60:61], v2, s[8:9] offset:3584
        global_load_dwordx2 v[62:63], v2, s[8:9] offset:3840
        s_wait_loadcnt 0x0
        v_add_f64 v[38:39], v[38:39], v[56:57]
        v_add_f64 v[38:39], v[38:39], v[58:59]
        v_add_f64 v[38:39], v[38:39], v[60:61]
        v_add_f64 v[38:39], v[38:39], v[62:63]
        v_mov_b32 v34, v38 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_mov_b32 v35, v39 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f64 v[38:39], v[38:39], v[34:35]
        v_mov_b32 v34, v38 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_mov_b32 v35, v39 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f64 v[38:39], v[38:39], v[34:35]
        v_mov_b32 v34, v38 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v35, v39 row_half_mirror row_mask:0xf bank_mask:0xf
        v_add_f64 v[38:39], v[38:39], v[34:35]
        v_mov_b32 v34, v38 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v35, v39 row_mirror row_mask:0xf bank_mask:0xf
        v_add_f64 v[38:39], v[38:39], v[34:35]
        v_permlanex16_b32 v34, v38, 0, 0
        v_permlanex16_b32 v35, v39, 0, 0
        v_add_f64 v[38:39], v[38:39], v[34:35]
        // the refusals, in the order the reference takes them
        v_mov_b32 v6, 3
        v_cmp_eq_u32 vcc_lo, 0, v37
        s_cbranch_vccz .Lresolve_status
        v_mov_b32 v6, 2
        s_cmp_eq_u32 s12, 0
        s_cbranch_scc1 .Lresolve_status
        v_mov_b32 v2, 0xff800000
        v_cmp_eq_f32 vcc_lo, v36, v2
        s_cbranch_vccnz .Lresolve_status
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_cmp_le_f64 vcc_lo, v[38:39], v[30:31]
        s_cbranch_vccnz .Lresolve_status
        v_cmp_neq_f64 vcc_lo, v[38:39], v[38:39]
        s_cbranch_vccnz .Lresolve_status
        s_mov_b32 s28, s43
        v_mov_b32 v42, 0x7f800000
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        s_mov_b32 s29, 0
        s_cmp_ge_u32 s29, s28
        s_cbranch_scc1 .Lresolvechain_end
.Lresolvechain_step:
        s_lshl_b32 s35, s29, 11
        s_add_u32 s36, s35, 8192
        s_add_u32 s37, s35, 24576
        v_lshlrev_b32 v2, 2, v1
        s_wait_alu 0xfffe
        v_add_u32 v3, s36, v2
        v_add_u32 v4, s37, v2
        v_mov_b32 v46, 0xff800000
        v_mov_b32 v47, 0
        global_load_dword v56, v3, s[8:9] offset:0
        global_load_dword v60, v4, s[8:9] offset:0
        global_load_dword v57, v3, s[8:9] offset:128
        global_load_dword v61, v4, s[8:9] offset:128
        global_load_dword v58, v3, s[8:9] offset:256
        global_load_dword v62, v4, s[8:9] offset:256
        global_load_dword v59, v3, s[8:9] offset:384
        global_load_dword v63, v4, s[8:9] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        global_load_dword v56, v3, s[8:9] offset:512
        global_load_dword v60, v4, s[8:9] offset:512
        global_load_dword v57, v3, s[8:9] offset:640
        global_load_dword v61, v4, s[8:9] offset:640
        global_load_dword v58, v3, s[8:9] offset:768
        global_load_dword v62, v4, s[8:9] offset:768
        global_load_dword v59, v3, s[8:9] offset:896
        global_load_dword v63, v4, s[8:9] offset:896
        s_wait_loadcnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        global_load_dword v56, v3, s[8:9] offset:1024
        global_load_dword v60, v4, s[8:9] offset:1024
        global_load_dword v57, v3, s[8:9] offset:1152
        global_load_dword v61, v4, s[8:9] offset:1152
        global_load_dword v58, v3, s[8:9] offset:1280
        global_load_dword v62, v4, s[8:9] offset:1280
        global_load_dword v59, v3, s[8:9] offset:1408
        global_load_dword v63, v4, s[8:9] offset:1408
        s_wait_loadcnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        global_load_dword v56, v3, s[8:9] offset:1536
        global_load_dword v60, v4, s[8:9] offset:1536
        global_load_dword v57, v3, s[8:9] offset:1664
        global_load_dword v61, v4, s[8:9] offset:1664
        global_load_dword v58, v3, s[8:9] offset:1792
        global_load_dword v62, v4, s[8:9] offset:1792
        global_load_dword v59, v3, s[8:9] offset:1920
        global_load_dword v63, v4, s[8:9] offset:1920
        s_wait_loadcnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        v_mov_b32 v56, v46 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 row_half_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 row_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_permlanex16_b32 v56, v46, 0, 0
        v_permlanex16_b32 v57, v47, 0, 0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        // a pass that found nothing is the row running out, which the host answers by
        // keeping every token that carries any probability
        v_cmp_eq_u32 vcc_lo, 0, v47
        s_cbranch_vccz .Lresolvechain_alive
        v_mov_b32 v49, 1
        s_branch .Lresolvechain_end
.Lresolvechain_alive:
        // one exponential, shared by every member of the group
        v_sub_f32 v5, v46, v36
        v_mul_f32 v5, 0x3fb8aa3b, v5
        v_exp_f32 v64, v5
        s_nop 1
        v_cvt_f64_f32 v[30:31], v64
        v_div_scale_f64 v[16:17], null, v[38:39], v[38:39], v[30:31]
        v_rcp_f64 v[18:19], v[16:17]
        s_nop 3
        v_fma_f64 v[20:21], -v[16:17], v[18:19], 1.0
        v_fma_f64 v[18:19], v[18:19], v[20:21], v[18:19]
        v_fma_f64 v[20:21], -v[16:17], v[18:19], 1.0
        v_fma_f64 v[18:19], v[18:19], v[20:21], v[18:19]
        v_div_scale_f64 v[22:23], vcc_lo, v[30:31], v[38:39], v[30:31]
        v_mul_f64 v[24:25], v[22:23], v[18:19]
        v_fma_f64 v[26:27], -v[16:17], v[24:25], v[22:23]
        v_fma_f64 v[24:25], v[26:27], v[18:19], v[24:25]
        v_fma_f64 v[26:27], -v[16:17], v[24:25], v[22:23]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[26:27], v[26:27], v[18:19], v[24:25]
        v_div_fixup_f64 v[32:33], v[26:27], v[38:39], v[30:31]
        // the mass admits members one at a time, because a running total that adds the same
        // number twice is not the running total that adds twice that number once
        v_mov_b32 v48, v47
        s_cmp_eq_u32 s17, 0
        s_cbranch_scc1 .Lresolvechain_whole
        v_mov_b32 v48, 0
.Lresolvechain_admit:
        v_add_f64 v[40:41], v[40:41], v[32:33]
        v_add_u32 v48, 1, v48
        v_cmp_ge_f64 vcc_lo, v[40:41], s[18:19]
        s_cbranch_vccnz .Lresolvechain_whole
        v_cmp_lt_u32 vcc_lo, v48, v47
        s_cbranch_vccnz .Lresolvechain_admit
.Lresolvechain_whole:
        // the nucleus renormalizes over exactly the members it admitted, one addition
        // each, which is what the host's own renormalization does
        v_cvt_f64_f32 v[60:61], v64
        v_mov_b32 v58, 0
.Lresolvechain_nucleus:
        v_cmp_lt_u32 vcc_lo, v58, v48
        s_cbranch_vccz .Lresolvechain_nucleus_end
        v_add_f64 v[50:51], v[50:51], v[60:61]
        v_add_u32 v58, 1, v58
        s_branch .Lresolvechain_nucleus
.Lresolvechain_nucleus_end:
        v_add_u32 v43, v43, v48
        v_mov_b32 v42, v46
        s_add_u32 s29, s29, 1
        s_wait_alu 0xfffe
        v_mov_b32 v44, s29
        // the mass reached: the nucleus is closed and no further pass may widen it
        s_cmp_eq_u32 s17, 0
        s_cbranch_scc1 .Lresolvechain_next
        v_cmp_ge_f64 vcc_lo, v[40:41], s[18:19]
        s_cbranch_vccz .Lresolvechain_next
        v_mov_b32 v45, 1
        s_branch .Lresolvechain_end
.Lresolvechain_next:
        s_cmp_lt_u32 s29, s28
        s_cbranch_scc1 .Lresolvechain_step
.Lresolvechain_end:
        // wider than the walk it was given: a refusal, and not a token
        v_cmp_eq_u32 vcc_lo, 0, v45
        s_cbranch_vccz .Lresolve_admitted
        v_mov_b32 v2, s43
        v_cmp_lt_u32 vcc_lo, v44, v2
        s_cbranch_vccnz .Lresolve_admitted
        v_mov_b32 v6, 1
        s_branch .Lresolve_status
.Lresolve_admitted:
        v_mov_b32 v6, 2
        v_cmp_eq_u32 vcc_lo, 0, v43
        s_cbranch_vccnz .Lresolve_status
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_cmp_le_f64 vcc_lo, v[50:51], v[30:31]
        s_cbranch_vccnz .Lresolve_status
        v_cmp_neq_f64 vcc_lo, v[50:51], v[50:51]
        s_cbranch_vccnz .Lresolve_status
        v_mov_b32 v6, 0
.Lresolve_status:
        // the candidate count the host compares against is the whole vocabulary when the
        // mass narrows nothing, which is the rule `OrderedSampling::for_request` installs
        v_mov_b32 v7, v43
        s_cmp_lg_u32 s17, 0
        s_cbranch_scc1 .Lresolve_write
        v_mov_b32 v7, s12
.Lresolve_write:
        s_cmp_lg_u32 ttmp9, 0
        s_cbranch_scc1 .Lresolve_drawn
        v_mov_b32 v2, 0
        v_cmp_eq_u32 vcc_lo, 0, v0
        s_and_saveexec_b32 s32, vcc_lo
        global_store_dword v2, v7, s[10:11] offset:4
        global_store_dword v2, v6, s[10:11] offset:8
        global_store_dword v2, v44, s[10:11] offset:12
        s_mov_b32 exec_lo, s32
.Lresolve_drawn:
        v_cmp_eq_u32 vcc_lo, 0, v6
        s_cbranch_vccz .Ldone
        // stepped = seed + GOLDEN_GAMMA * position, in integers, which have no last digit
        // for the host and the card to disagree about
        v_mov_b32 v68, 0x7f4a7c15
        v_mov_b32 v69, 0x9e3779b9
        v_mul_lo_u32 v10, v68, s22
        v_mul_hi_u32 v11, v68, s22
        v_mul_lo_u32 v2, v68, s23
        v_add_u32 v11, v11, v2
        v_mul_lo_u32 v2, v69, s22
        v_add_u32 v11, v11, v2
        v_add_u32 v12, s20, v10
        v_cmp_lt_u32 vcc_lo, v12, v10
        v_mov_b32 v2, 1
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v2, 0, v2, vcc_lo
        v_add_u32 v13, s21, v11
        v_add_u32 v13, v13, v2
        v_mov_b32 v10, v12
        v_mov_b32 v11, v13
        v_lshrrev_b32 v2, 30, v10
        v_lshl_or_b32 v2, v11, 2, v2
        v_lshrrev_b32 v7, 30, v11
        v_xor_b32 v10, v10, v2
        v_xor_b32 v11, v11, v7
        v_mov_b32 v3, 0x1ce4e5b9
        v_mov_b32 v4, 0xbf58476d
        v_mul_hi_u32 v5, v10, v3
        v_mul_lo_u32 v6, v10, v4
        v_add_u32 v5, v5, v6
        v_mul_lo_u32 v6, v11, v3
        v_add_u32 v5, v5, v6
        v_mul_lo_u32 v10, v10, v3
        v_mov_b32 v11, v5
        v_lshrrev_b32 v2, 27, v10
        v_lshl_or_b32 v2, v11, 5, v2
        v_lshrrev_b32 v7, 27, v11
        v_xor_b32 v10, v10, v2
        v_xor_b32 v11, v11, v7
        v_mov_b32 v3, 0x133111eb
        v_mov_b32 v4, 0x94d049bb
        v_mul_hi_u32 v5, v10, v3
        v_mul_lo_u32 v6, v10, v4
        v_add_u32 v5, v5, v6
        v_mul_lo_u32 v6, v11, v3
        v_add_u32 v5, v5, v6
        v_mul_lo_u32 v10, v10, v3
        v_mov_b32 v11, v5
        v_lshrrev_b32 v2, 31, v10
        v_lshl_or_b32 v2, v11, 1, v2
        v_lshrrev_b32 v7, 31, v11
        v_xor_b32 v10, v10, v2
        v_xor_b32 v11, v11, v7
        v_lshrrev_b32 v2, 30, v10
        v_lshl_or_b32 v2, v11, 2, v2
        v_lshrrev_b32 v7, 30, v11
        v_xor_b32 v10, v10, v2
        v_xor_b32 v11, v11, v7
        v_mov_b32 v3, 0x1ce4e5b9
        v_mov_b32 v4, 0xbf58476d
        v_mul_hi_u32 v5, v10, v3
        v_mul_lo_u32 v6, v10, v4
        v_add_u32 v5, v5, v6
        v_mul_lo_u32 v6, v11, v3
        v_add_u32 v5, v5, v6
        v_mul_lo_u32 v10, v10, v3
        v_mov_b32 v11, v5
        v_lshrrev_b32 v2, 27, v10
        v_lshl_or_b32 v2, v11, 5, v2
        v_lshrrev_b32 v7, 27, v11
        v_xor_b32 v10, v10, v2
        v_xor_b32 v11, v11, v7
        v_mov_b32 v3, 0x133111eb
        v_mov_b32 v4, 0x94d049bb
        v_mul_hi_u32 v5, v10, v3
        v_mul_lo_u32 v6, v10, v4
        v_add_u32 v5, v5, v6
        v_mul_lo_u32 v6, v11, v3
        v_add_u32 v5, v5, v6
        v_mul_lo_u32 v10, v10, v3
        v_mov_b32 v11, v5
        v_lshrrev_b32 v2, 31, v10
        v_lshl_or_b32 v2, v11, 1, v2
        v_lshrrev_b32 v7, 31, v11
        v_xor_b32 v10, v10, v2
        v_xor_b32 v11, v11, v7
        // fifty-three bits over two to the fifty-three, which is never one
        v_lshrrev_b32 v2, 11, v10
        v_lshl_or_b32 v2, v11, 21, v2
        v_lshrrev_b32 v3, 11, v11
        v_cvt_f64_u32 v[60:61], v3
        v_ldexp_f64 v[60:61], v[60:61], 32
        v_cvt_f64_u32 v[62:63], v2
        v_add_f64 v[52:53], v[60:61], v[62:63]
        v_ldexp_f64 v[52:53], v[52:53], -53
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v70, 0
.Ldraw_step:
        v_cmp_lt_u32 vcc_lo, v70, v44
        s_cbranch_vccz .Ldraw_end
        v_readfirstlane_b32 s29, v70
        s_lshl_b32 s35, s29, 11
        s_add_u32 s36, s35, 8192
        s_add_u32 s37, s35, 24576
        v_lshlrev_b32 v2, 2, v1
        s_wait_alu 0xfffe
        v_add_u32 v3, s36, v2
        v_add_u32 v4, s37, v2
        v_mov_b32 v46, 0xff800000
        v_mov_b32 v47, 0
        global_load_dword v56, v3, s[8:9] offset:0
        global_load_dword v60, v4, s[8:9] offset:0
        global_load_dword v57, v3, s[8:9] offset:128
        global_load_dword v61, v4, s[8:9] offset:128
        global_load_dword v58, v3, s[8:9] offset:256
        global_load_dword v62, v4, s[8:9] offset:256
        global_load_dword v59, v3, s[8:9] offset:384
        global_load_dword v63, v4, s[8:9] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        global_load_dword v56, v3, s[8:9] offset:512
        global_load_dword v60, v4, s[8:9] offset:512
        global_load_dword v57, v3, s[8:9] offset:640
        global_load_dword v61, v4, s[8:9] offset:640
        global_load_dword v58, v3, s[8:9] offset:768
        global_load_dword v62, v4, s[8:9] offset:768
        global_load_dword v59, v3, s[8:9] offset:896
        global_load_dword v63, v4, s[8:9] offset:896
        s_wait_loadcnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        global_load_dword v56, v3, s[8:9] offset:1024
        global_load_dword v60, v4, s[8:9] offset:1024
        global_load_dword v57, v3, s[8:9] offset:1152
        global_load_dword v61, v4, s[8:9] offset:1152
        global_load_dword v58, v3, s[8:9] offset:1280
        global_load_dword v62, v4, s[8:9] offset:1280
        global_load_dword v59, v3, s[8:9] offset:1408
        global_load_dword v63, v4, s[8:9] offset:1408
        s_wait_loadcnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        global_load_dword v56, v3, s[8:9] offset:1536
        global_load_dword v60, v4, s[8:9] offset:1536
        global_load_dword v57, v3, s[8:9] offset:1664
        global_load_dword v61, v4, s[8:9] offset:1664
        global_load_dword v58, v3, s[8:9] offset:1792
        global_load_dword v62, v4, s[8:9] offset:1792
        global_load_dword v59, v3, s[8:9] offset:1920
        global_load_dword v63, v4, s[8:9] offset:1920
        s_wait_loadcnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        v_mov_b32 v56, v46 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 row_half_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 row_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_permlanex16_b32 v56, v46, 0, 0
        v_permlanex16_b32 v57, v47, 0, 0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        // how many of it the mass admitted, decided the same way it was decided before
        v_sub_f32 v5, v46, v36
        v_mul_f32 v5, 0x3fb8aa3b, v5
        v_exp_f32 v64, v5
        s_nop 1
        v_cvt_f64_f32 v[30:31], v64
        v_div_scale_f64 v[16:17], null, v[38:39], v[38:39], v[30:31]
        v_rcp_f64 v[18:19], v[16:17]
        s_nop 3
        v_fma_f64 v[20:21], -v[16:17], v[18:19], 1.0
        v_fma_f64 v[18:19], v[18:19], v[20:21], v[18:19]
        v_fma_f64 v[20:21], -v[16:17], v[18:19], 1.0
        v_fma_f64 v[18:19], v[18:19], v[20:21], v[18:19]
        v_div_scale_f64 v[22:23], vcc_lo, v[30:31], v[38:39], v[30:31]
        v_mul_f64 v[24:25], v[22:23], v[18:19]
        v_fma_f64 v[26:27], -v[16:17], v[24:25], v[22:23]
        v_fma_f64 v[24:25], v[26:27], v[18:19], v[24:25]
        v_fma_f64 v[26:27], -v[16:17], v[24:25], v[22:23]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[26:27], v[26:27], v[18:19], v[24:25]
        v_div_fixup_f64 v[32:33], v[26:27], v[38:39], v[30:31]
        v_mov_b32 v48, v47
        s_cmp_eq_u32 s17, 0
        s_cbranch_scc1 .Ldraw_whole
        v_mov_b32 v48, 0
.Ldraw_admit:
        v_add_f64 v[40:41], v[40:41], v[32:33]
        v_add_u32 v48, 1, v48
        v_cmp_ge_f64 vcc_lo, v[40:41], s[18:19]
        s_cbranch_vccnz .Ldraw_whole
        v_cmp_lt_u32 vcc_lo, v48, v47
        s_cbranch_vccnz .Ldraw_admit
.Ldraw_whole:
        // one share a member, added one at a time, which is the host's own walk
        v_cvt_f64_f32 v[30:31], v64
        v_div_scale_f64 v[16:17], null, v[50:51], v[50:51], v[30:31]
        v_rcp_f64 v[18:19], v[16:17]
        s_nop 3
        v_fma_f64 v[20:21], -v[16:17], v[18:19], 1.0
        v_fma_f64 v[18:19], v[18:19], v[20:21], v[18:19]
        v_fma_f64 v[20:21], -v[16:17], v[18:19], 1.0
        v_fma_f64 v[18:19], v[18:19], v[20:21], v[18:19]
        v_div_scale_f64 v[22:23], vcc_lo, v[30:31], v[50:51], v[30:31]
        v_mul_f64 v[24:25], v[22:23], v[18:19]
        v_fma_f64 v[26:27], -v[16:17], v[24:25], v[22:23]
        v_fma_f64 v[24:25], v[26:27], v[18:19], v[24:25]
        v_fma_f64 v[26:27], -v[16:17], v[24:25], v[22:23]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[26:27], v[26:27], v[18:19], v[24:25]
        v_div_fixup_f64 v[32:33], v[26:27], v[50:51], v[30:31]
        v_mov_b32 v58, 0
.Ldraw_member:
        v_cmp_lt_u32 vcc_lo, v58, v48
        s_cbranch_vccz .Ldraw_group_end
        v_add_f64 v[54:55], v[54:55], v[32:33]
        v_add_u32 v58, 1, v58
        v_cmp_lt_f64 vcc_lo, v[52:53], v[54:55]
        s_cbranch_vccz .Ldraw_member
        v_mov_b32 v66, v70
        v_mov_b32 v67, v58
        s_branch .Ldraw_end
.Ldraw_group_end:
        // if the point is never reached the host answers with the last admitted member of
        // the last group, which is what these two lines leave standing
        v_mov_b32 v66, v70
        v_mov_b32 v67, v48
        v_add_u32 v70, 1, v70
        s_branch .Ldraw_step
.Ldraw_end:
        v_readfirstlane_b32 s29, v66
        s_lshl_b32 s35, s29, 11
        s_add_u32 s36, s35, 8192
        s_add_u32 s37, s35, 24576
        v_lshlrev_b32 v2, 2, v1
        s_wait_alu 0xfffe
        v_add_u32 v3, s36, v2
        v_add_u32 v4, s37, v2
        v_mov_b32 v46, 0xff800000
        v_mov_b32 v47, 0
        global_load_dword v56, v3, s[8:9] offset:0
        global_load_dword v60, v4, s[8:9] offset:0
        global_load_dword v57, v3, s[8:9] offset:128
        global_load_dword v61, v4, s[8:9] offset:128
        global_load_dword v58, v3, s[8:9] offset:256
        global_load_dword v62, v4, s[8:9] offset:256
        global_load_dword v59, v3, s[8:9] offset:384
        global_load_dword v63, v4, s[8:9] offset:384
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        global_load_dword v56, v3, s[8:9] offset:512
        global_load_dword v60, v4, s[8:9] offset:512
        global_load_dword v57, v3, s[8:9] offset:640
        global_load_dword v61, v4, s[8:9] offset:640
        global_load_dword v58, v3, s[8:9] offset:768
        global_load_dword v62, v4, s[8:9] offset:768
        global_load_dword v59, v3, s[8:9] offset:896
        global_load_dword v63, v4, s[8:9] offset:896
        s_wait_loadcnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        global_load_dword v56, v3, s[8:9] offset:1024
        global_load_dword v60, v4, s[8:9] offset:1024
        global_load_dword v57, v3, s[8:9] offset:1152
        global_load_dword v61, v4, s[8:9] offset:1152
        global_load_dword v58, v3, s[8:9] offset:1280
        global_load_dword v62, v4, s[8:9] offset:1280
        global_load_dword v59, v3, s[8:9] offset:1408
        global_load_dword v63, v4, s[8:9] offset:1408
        s_wait_loadcnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        global_load_dword v56, v3, s[8:9] offset:1536
        global_load_dword v60, v4, s[8:9] offset:1536
        global_load_dword v57, v3, s[8:9] offset:1664
        global_load_dword v61, v4, s[8:9] offset:1664
        global_load_dword v58, v3, s[8:9] offset:1792
        global_load_dword v62, v4, s[8:9] offset:1792
        global_load_dword v59, v3, s[8:9] offset:1920
        global_load_dword v63, v4, s[8:9] offset:1920
        s_wait_loadcnt 0x0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v60
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v60, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_cmp_lt_f32 vcc_lo, v46, v57
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v57
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v61
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v61, s30
        v_cndmask_b32_e64 v46, v46, v57, s30
        v_cmp_lt_f32 vcc_lo, v46, v58
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v58
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v62
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v62, s30
        v_cndmask_b32_e64 v46, v46, v58, s30
        v_cmp_lt_f32 vcc_lo, v46, v59
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v59
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v63
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v63, s30
        v_cndmask_b32_e64 v46, v46, v59, s30
        v_mov_b32 v56, v46 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 row_half_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_mov_b32 v56, v46 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v57, v47 row_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_permlanex16_b32 v56, v46, 0, 0
        v_permlanex16_b32 v57, v47, 0, 0
        v_cmp_lt_f32 vcc_lo, v46, v56
        s_mov_b32 s30, vcc_lo
        v_cmp_eq_f32 vcc_lo, v46, v56
        s_mov_b32 s31, vcc_lo
        v_add_u32 v2, v47, v57
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v47, v47, v2, s31
        v_cndmask_b32_e64 v47, v47, v57, s30
        v_cndmask_b32_e64 v46, v46, v56, s30
        v_readfirstlane_b32 s45, v67
        s_mov_b32 s46, 0
.Lslot_chunk:
        v_lshlrev_b32 v2, 2, v1
        s_lshl_b32 s47, s46, 7
        s_wait_alu 0xfffe
        v_add_u32 v2, s47, v2
        v_add_u32 v3, s36, v2
        v_add_u32 v4, s37, v2
        global_load_dword v56, v3, s[8:9]
        global_load_dword v57, v4, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_eq_f32 vcc_lo, v56, v46
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v58, 0, v57, vcc_lo
        v_mov_b32 v59, v58
        v_mov_b32 v34, v59 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_u32 v59, v59, v34
        v_mov_b32 v34, v59 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_u32 v59, v59, v34
        v_mov_b32 v34, v59 row_half_mirror row_mask:0xf bank_mask:0xf
        v_add_u32 v59, v59, v34
        v_mov_b32 v34, v59 row_mirror row_mask:0xf bank_mask:0xf
        v_add_u32 v59, v59, v34
        v_permlanex16_b32 v34, v59, 0, 0
        v_add_u32 v59, v59, v34
        v_readfirstlane_b32 s48, v59
        s_cmp_le_u32 s45, s48
        s_cbranch_scc1 .Lslot_found
        s_sub_u32 s45, s45, s48
        s_add_u32 s46, s46, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s46, 16
        s_cbranch_scc1 .Lslot_chunk
.Lslot_found:
        // and inside the chunk, one lane at a time
        s_mov_b32 s49, 0
.Lslot_lane:
        v_readlane_b32 s48, v58, s49
        s_cmp_le_u32 s45, s48
        s_cbranch_scc1 .Lslot_lane_found
        s_sub_u32 s45, s45, s48
        s_add_u32 s49, s49, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s49, 32
        s_cbranch_scc1 .Lslot_lane
.Lslot_lane_found:
        s_lshl_b32 s47, s46, 5
        s_wait_alu 0xfffe
        s_add_u32 s47, s47, s49
        // only the workgroup that owns the slot reads the row, and only one wave of it
        s_wait_alu 0xfffe
        s_lshr_b32 s50, s47, 3
        s_cmp_lg_u32 s50, ttmp9
        s_cbranch_scc1 .Ltoken_end
        s_and_b32 s51, s47, 7
        s_mul_i32 s52, s51, s41
        s_mul_i32 s53, ttmp9, s13
        s_add_u32 s52, s52, s53
        v_lshrrev_b32 v2, 5, v0
        v_cmp_eq_u32 vcc_lo, 0, v2
        s_and_saveexec_b32 s54, vcc_lo
        s_cbranch_execz .Ltoken_restore
        s_mov_b32 s55, 0
.Ltoken_chunk:
        s_lshl_b32 s56, s55, 5
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s52
        s_wait_alu 0xfffe
        v_add_u32 v3, s56, v1
        v_lshlrev_b32 v4, 2, v3
        global_load_dword v5, v4, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_eq_f32 vcc_lo, v5, v46
        s_bcnt1_i32_b32 s57, vcc_lo
        s_wait_alu 0xfffe
        s_cmp_le_u32 s45, s57
        s_cbranch_scc1 .Ltoken_here
        s_sub_u32 s45, s45, s57
        s_add_u32 s55, s55, 1
        s_cmp_lt_u32 s55, s25
        s_cbranch_scc1 .Ltoken_chunk
        s_branch .Ltoken_restore
.Ltoken_here:
        s_mov_b32 s58, vcc_lo
        v_mbcnt_lo_u32_b32 v6, s58, 0
        v_add_u32 v6, 1, v6
        v_mov_b32 v7, s45
        v_cmp_eq_u32 vcc_lo, v6, v7
        s_and_b32 vcc_lo, vcc_lo, s58
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s59, vcc_lo
        v_mov_b32 v2, 0
        global_store_dword v2, v3, s[10:11]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s59
.Ltoken_restore:
        s_mov_b32 exec_lo, s54
.Ltoken_end:
        s_branch .Ldone
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
