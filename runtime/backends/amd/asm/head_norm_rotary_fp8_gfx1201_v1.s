// =============================================================================
// File: head_norm_rotary_fp8_gfx1201_v1.s
// Description: Project-owned gfx1201 preparation of a gated attention head of 256 in one pass: the weighted root-mean-square norm, the neox rotary of the leading 64 elements and, for a key head, the FP8 E4M3 append of the head and its value row under one scale a position and key head, each step the separate norm's, rotary's and append's arithmetic in their order.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj head_norm_rotary_fp8_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] source, s[8:9] weights, s10 heads, s11 rotary first position,
        // s12 epsilon, s13 inverse width, s14 frequency base, s15 inverse rotated width,
        // s16 source stride, s17 cache first position, s[18:19] keys (zero: no append),
        // s[20:21] values, s[22:23] value source, s[24:25] the seat's block-table row
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_load_dwordx8 s[20:27], s[0:1], 0x40
        s_load_dwordx4 s[60:63], s[0:1], 0x60
        s_wait_kmcnt 0x0
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s30, ttmp9
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s96, 1, s62
        s_sub_u32 s96, s96, 1
        s_and_b32 s97, ttmp9, s96
        s_lshr_b32 s30, ttmp9, s62
        s_cmp_lt_u32 s97, s63
        s_cbranch_scc1 .Lrow
        s_endpgm
.Lrow:
        s_lshl_b32 s97, s97, 7
        s_add_u32 s60, s60, s97
        s_addc_u32 s61, s61, 0
        s_load_dwordx16 s[64:79], s[60:61], 0x0
        s_load_dwordx16 s[80:95], s[60:61], 0x40
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s4, s4, s64
        s_addc_u32 s5, s5, s65
        s_add_u32 s6, s6, s74
        s_addc_u32 s7, s7, s75
        s_add_u32 s22, s22, s66
        s_addc_u32 s23, s23, s67
        s_add_u32 s24, s24, s68
        s_addc_u32 s25, s25, s69
        s_add_u32 s17, s17, s70
        s_add_u32 s11, s11, s72
.Lunfolded:
        s_lshl_b32 s31, s30, 8
        s_mul_i32 s32, s30, s16
        s_cmp_eq_u32 s16, 0
        s_cselect_b32 s32, s31, s32
        // the thread's four columns of the head, as the norm numbers them
        v_lshrrev_b32 v7, 5, v0
        v_and_b32 v8, 31, v0
        v_lshlrev_b32 v1, 2, v0
        v_mov_b32 v2, 0
        v_add_u32 v4, s32, v1
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[16:19], v4, s[6:7]
        v_lshlrev_b32 v15, 2, v1
        global_load_dwordx4 v[20:23], v15, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v2, v16, v16
        v_fmac_f32 v2, v17, v17
        v_fmac_f32 v2, v18, v18
        v_fmac_f32 v2, v19, v19
        // across the wave, as the norm does
        v_add_f32 v2, v2, v2 row_shr:1 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:2 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:4 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:8 bound_ctrl:0
        v_readlane_b32 s33, v2, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v6, s33
        v_add_f32 v2, v2, v6
        v_readlane_b32 s33, v2, 31
        v_lshlrev_b32 v9, 2, v7
        s_wait_alu 0xf1ff
        v_mov_b32 v10, s33
        v_cmp_eq_u32 vcc_lo, 0, v8
        s_and_saveexec_b32 s34, vcc_lo
        ds_store_b32 v9, v10
        s_mov_b32 exec_lo, s34
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the two waves' sums, in order, from zero
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        ds_load_b32 v13, v11
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:4
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        v_mul_f32 v12, s13, v12
        v_add_f32 v12, s12, v12
        v_sqrt_f32 v12, v12
        v_rcp_f32 v14, v12
        v_mul_f32 v16, v14, v16
        v_mul_f32 v16, v20, v16
        v_mul_f32 v17, v14, v17
        v_mul_f32 v17, v21, v17
        v_mul_f32 v18, v14, v18
        v_mul_f32 v18, v22, v18
        v_mul_f32 v19, v14, v19
        v_mul_f32 v19, v23, v19
        // the row's token and key head, and the token's rotary position
        v_mov_b32 v26, s30
        v_cvt_f32_u32 v3, s10
        v_rcp_iflag_f32 v3, v3
        s_nop 1
        v_mul_f32 v3, 0x3f7ffffc, v3
        v_cvt_f32_u32 v25, v26
        v_mul_f32 v3, v25, v3
        v_trunc_f32 v3, v3
        v_cvt_u32_f32 v3, v3
        v_mul_lo_u32 v25, s10, v3
        v_sub_u32 v25, v26, v25
        v_cmp_ge_u32 vcc_lo, v25, s10
        v_mov_b32 v26, s10
        v_cndmask_b32 v26, 0, v26, vcc_lo
        v_sub_u32 v25, v25, v26
        v_mov_b32 v26, 1
        v_cndmask_b32 v26, 0, v26, vcc_lo
        v_add_u32 v3, v3, v26
        v_readfirstlane_b32 s36, v3
        v_readfirstlane_b32 s35, v25
        v_add_u32 v3, s11, v3
        v_cvt_f32_u32 v28, v3
        // the rotary: elements 0..63 are lanes 0..15 of the first wave, i beside i + 32 eight
        // lanes along; a low lane forms x_i cos - x_(i+32) sin, a high lane x_i sin + x_(i+32) cos
        v_cmp_gt_u32 vcc_lo, 16, v0
        s_and_saveexec_b32 s34, vcc_lo
        s_cbranch_execz .Lturned
        v_and_b32 v29, 7, v8
        v_lshlrev_b32 v29, 2, v29
        v_mov_b32 v31, s14
        v_log_f32 v31, v31
        s_nop 1
        // slot 0: pair index 4 (lane mod 8) + 0
        v_add_u32 v30, 0, v29
        v_cvt_f32_u32 v30, v30
        v_add_f32 v30, v30, v30
        v_mul_f32 v30, s15, v30
        v_mul_f32 v32, v30, v31
        v_xor_b32 v32, 0x80000000, v32
        v_exp_f32 v32, v32
        s_nop 1
        v_mul_f32 v33, v28, v32
        v_mul_f32 v33, 0x3e22f983, v33
        v_fract_f32 v34, v33
        v_sin_f32 v35, v34
        v_cos_f32 v36, v34
        s_nop 1
        v_mov_b32_dpp v37, v16 row_ror:8 row_mask:0xf bank_mask:0xf
        s_nop 1
        v_mul_f32 v38, v16, v36
        v_mul_f32 v39, v37, v35
        v_sub_f32 v40, v38, v39
        v_add_f32 v41, v39, v38
        v_cmp_gt_u32 vcc_lo, 8, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v16, v41, v40, vcc_lo
        // slot 1: pair index 4 (lane mod 8) + 1
        v_add_u32 v30, 1, v29
        v_cvt_f32_u32 v30, v30
        v_add_f32 v30, v30, v30
        v_mul_f32 v30, s15, v30
        v_mul_f32 v32, v30, v31
        v_xor_b32 v32, 0x80000000, v32
        v_exp_f32 v32, v32
        s_nop 1
        v_mul_f32 v33, v28, v32
        v_mul_f32 v33, 0x3e22f983, v33
        v_fract_f32 v34, v33
        v_sin_f32 v35, v34
        v_cos_f32 v36, v34
        s_nop 1
        v_mov_b32_dpp v37, v17 row_ror:8 row_mask:0xf bank_mask:0xf
        s_nop 1
        v_mul_f32 v38, v17, v36
        v_mul_f32 v39, v37, v35
        v_sub_f32 v40, v38, v39
        v_add_f32 v41, v39, v38
        v_cmp_gt_u32 vcc_lo, 8, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v41, v40, vcc_lo
        // slot 2: pair index 4 (lane mod 8) + 2
        v_add_u32 v30, 2, v29
        v_cvt_f32_u32 v30, v30
        v_add_f32 v30, v30, v30
        v_mul_f32 v30, s15, v30
        v_mul_f32 v32, v30, v31
        v_xor_b32 v32, 0x80000000, v32
        v_exp_f32 v32, v32
        s_nop 1
        v_mul_f32 v33, v28, v32
        v_mul_f32 v33, 0x3e22f983, v33
        v_fract_f32 v34, v33
        v_sin_f32 v35, v34
        v_cos_f32 v36, v34
        s_nop 1
        v_mov_b32_dpp v37, v18 row_ror:8 row_mask:0xf bank_mask:0xf
        s_nop 1
        v_mul_f32 v38, v18, v36
        v_mul_f32 v39, v37, v35
        v_sub_f32 v40, v38, v39
        v_add_f32 v41, v39, v38
        v_cmp_gt_u32 vcc_lo, 8, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v18, v41, v40, vcc_lo
        // slot 3: pair index 4 (lane mod 8) + 3
        v_add_u32 v30, 3, v29
        v_cvt_f32_u32 v30, v30
        v_add_f32 v30, v30, v30
        v_mul_f32 v30, s15, v30
        v_mul_f32 v32, v30, v31
        v_xor_b32 v32, 0x80000000, v32
        v_exp_f32 v32, v32
        s_nop 1
        v_mul_f32 v33, v28, v32
        v_mul_f32 v33, 0x3e22f983, v33
        v_fract_f32 v34, v33
        v_sin_f32 v35, v34
        v_cos_f32 v36, v34
        s_nop 1
        v_mov_b32_dpp v37, v19 row_ror:8 row_mask:0xf bank_mask:0xf
        s_nop 1
        v_mul_f32 v38, v19, v36
        v_mul_f32 v39, v37, v35
        v_sub_f32 v40, v38, v39
        v_add_f32 v41, v39, v38
        v_cmp_gt_u32 vcc_lo, 8, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v41, v40, vcc_lo
.Lturned:
        s_mov_b32 exec_lo, s34
        v_add_u32 v24, s31, v1
        v_lshlrev_b32 v24, 2, v24
        global_store_dwordx4 v24, v[16:19], s[4:5]
        s_cmp_eq_u64 s[18:19], 0
        s_cbranch_scc1 .Ldone
        // the append: the value row beside the key head, and the position's block
        global_load_dwordx4 v[44:47], v24, s[22:23]
        s_add_u32 s37, s17, s36
        s_lshr_b32 s38, s37, 4
        s_lshl_b32 s38, s38, 2
        s_load_dword s39, s[24:25], s38
        s_and_b32 s40, s37, 15
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_mul_i32 s39, s39, 8320
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        s_mov_b32 s41, 0x43e00000
        s_mov_b32 s42, 0xc3e00000
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the head's largest magnitude: the thread's four, the wave, then both waves
        v_mov_b32 v48, 0
        v_max_num_f32 v48, |v16|, v48
        v_max_num_f32 v48, |v17|, v48
        v_max_num_f32 v48, |v18|, v48
        v_max_num_f32 v48, |v19|, v48
        v_max_num_f32_dpp v48, v48, v48 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v48, v48, v48 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v48, v48, v48 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v48, v48, v48 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v49, v48, s28, s29
        v_max_num_f32 v48, v49, v48
        v_cmp_eq_u32 vcc_lo, 0, v8
        s_and_saveexec_b32 s34, vcc_lo
        ds_store_b32 v9, v48 offset:8
        s_mov_b32 exec_lo, s34
        // the head's largest magnitude: the thread's four, the wave, then both waves
        v_mov_b32 v50, 0
        v_max_num_f32 v50, |v44|, v50
        v_max_num_f32 v50, |v45|, v50
        v_max_num_f32 v50, |v46|, v50
        v_max_num_f32 v50, |v47|, v50
        v_max_num_f32_dpp v50, v50, v50 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v50, v50, v50 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v50, v50, v50 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v50, v50, v50 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v49, v50, s28, s29
        v_max_num_f32 v50, v49, v50
        v_cmp_eq_u32 vcc_lo, 0, v8
        s_and_saveexec_b32 s34, vcc_lo
        ds_store_b32 v9, v50 offset:16
        s_mov_b32 exec_lo, s34
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v49, v11 offset:8
        ds_load_b32 v51, v11 offset:12
        s_wait_dscnt 0x0
        v_max_num_f32 v49, v51, v49
        v_max_num_f32 v48, v49, v48
        ds_load_b32 v49, v11 offset:16
        ds_load_b32 v51, v11 offset:20
        s_wait_dscnt 0x0
        v_max_num_f32 v49, v51, v49
        v_max_num_f32 v50, v49, v50
        // its scale, kept from zero, and the reciprocal the codes are formed with
        v_max_num_f32 v48, 0x0da24260, v48
        v_mul_f32 v48, 0x3b124925, v48
        v_rcp_f32 v52, v48
        s_nop 1
        v_mul_f32 v16, v52, v16
        v_med3_num_f32 v16, v16, s42, s41
        v_mul_f32 v17, v52, v17
        v_med3_num_f32 v17, v17, s42, s41
        v_mul_f32 v18, v52, v18
        v_med3_num_f32 v18, v18, s42, s41
        v_mul_f32 v19, v52, v19
        v_med3_num_f32 v19, v19, s42, s41
        // its scale, kept from zero, and the reciprocal the codes are formed with
        v_max_num_f32 v50, 0x0da24260, v50
        v_mul_f32 v50, 0x3b124925, v50
        v_rcp_f32 v53, v50
        s_nop 1
        v_mul_f32 v44, v53, v44
        v_med3_num_f32 v44, v44, s42, s41
        v_mul_f32 v45, v53, v45
        v_med3_num_f32 v45, v45, s42, s41
        v_mul_f32 v46, v53, v46
        v_med3_num_f32 v46, v46, s42, s41
        v_mul_f32 v47, v53, v47
        v_med3_num_f32 v47, v47, s42, s41
        // the codes: keys v54, values v55, four columns a register
        v_cvt_pk_fp8_f32 v54, v16, v17
        v_cvt_pk_fp8_f32 v54, v18, v19 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v55, v44, v45
        v_cvt_pk_fp8_f32 v55, v46, v47 op_sel:[0,0,1]
        // keys, position-major: block + p * row + head * 256 + column
        s_mul_i32 s43, s40, 512
        s_wait_alu 0xfffe
        s_add_u32 s43, s39, s43
        s_mul_i32 s44, s35, 256
        s_wait_alu 0xfffe
        s_add_u32 s43, s43, s44
        s_wait_alu 0xfffe
        v_add_u32 v56, s43, v1
        global_store_dword v56, v54, s[18:19]
        // values, transposed: block + head * 4096 + column * 16 + p
        s_mul_i32 s43, s35, 4096
        s_wait_alu 0xfffe
        s_add_u32 s43, s39, s43
        s_wait_alu 0xfffe
        s_add_u32 s43, s43, s40
        v_lshlrev_b32 v57, 4, v1
        s_wait_alu 0xfffe
        v_add_u32 v57, s43, v57
        v_lshrrev_b32 v58, 8, v55
        global_store_b8 v57, v55, s[20:21] offset:0
        global_store_d16_hi_b8 v57, v55, s[20:21] offset:32
        global_store_b8 v57, v58, s[20:21] offset:16
        global_store_d16_hi_b8 v57, v58, s[20:21] offset:48
        // the two scales, from the first thread: block + 16 * row + head * 64 + p * 4
        s_mul_i32 s43, s35, 64
        s_wait_alu 0xfffe
        s_add_u32 s43, s43, 8192
        s_lshl_b32 s44, s40, 2
        s_wait_alu 0xfffe
        s_add_u32 s43, s43, s44
        s_wait_alu 0xfffe
        s_add_u32 s43, s39, s43
        s_wait_alu 0xfffe
        v_mov_b32 v59, s43
        v_cmp_eq_u32 vcc_lo, 0, v0
        s_and_saveexec_b32 s34, vcc_lo
        global_store_dword v59, v48, s[18:19]
        global_store_dword v59, v50, s[20:21]
        s_mov_b32 exec_lo, s34
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
