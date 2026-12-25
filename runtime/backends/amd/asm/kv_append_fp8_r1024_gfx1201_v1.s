// =============================================================================
// File: kv_append_fp8_r1024_gfx1201_v1.s
// Description: Prototype gfx1201 append of the FP8 E4M3 key and value cache over a cache row of 1024 elements (TF-P02-095 S14, lossy, default off): one wave a position's key head, the head's scale max|x|/448 in single precision, codes rounded to nearest even, keys position-major and values transposed inside their block of sixteen positions.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj kv_append_fp8_r1024_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] keys, s[6:7] values, s[8:9] key source, s[10:11] value source,
        // s12 first position, s13 the layer's first element, s[16:17] the block row
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_load_dword s13, s[0:1], 0x24
        s_load_dwordx2 s[16:17], s[0:1], 0x28
        s_load_dwordx4 s[60:63], s[0:1], 0x30
        s_wait_kmcnt 0x0
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s20, ttmp9
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s96, 1, s62
        s_sub_u32 s96, s96, 1
        s_and_b32 s97, ttmp9, s96
        s_lshr_b32 s20, ttmp9, s62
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
        s_add_u32 s8, s8, s64
        s_addc_u32 s9, s9, s65
        s_add_u32 s10, s10, s66
        s_addc_u32 s11, s11, s67
        s_add_u32 s16, s16, s68
        s_addc_u32 s17, s17, s69
        s_add_u32 s12, s12, s70
.Lunfolded:
        // this wave's key head s21 and position s14
        s_and_b32 s21, s20, 3
        s_lshr_b32 s14, s20, 2
        s_add_u32 s14, s12, s14
        // the source: 256 elements a wave, eight a lane
        v_lshlrev_b32 v1, 5, v0
        s_lshl_b32 s22, s20, 10
        v_add_u32 v1, s22, v1
        global_load_dwordx4 v[2:5], v1, s[8:9]
        global_load_dwordx4 v[6:9], v1, s[8:9] offset:16
        global_load_dwordx4 v[10:13], v1, s[10:11]
        global_load_dwordx4 v[14:17], v1, s[10:11] offset:16
        // the block the position lives in, and its place there
        s_lshr_b32 s15, s14, 4
        s_lshl_b32 s15, s15, 2
        s_load_dword s18, s[16:17], s15
        s_and_b32 s19, s14, 15
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_mul_i32 s18, s18, 16640
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        s_mov_b32 s23, 0x43e00000
        s_mov_b32 s24, 0xc3e00000
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the head's largest magnitude, over the wave
        v_mov_b32 v18, 0
        v_max_num_f32 v18, |v2|, v18
        v_max_num_f32 v18, |v3|, v18
        v_max_num_f32 v18, |v4|, v18
        v_max_num_f32 v18, |v5|, v18
        v_max_num_f32 v18, |v6|, v18
        v_max_num_f32 v18, |v7|, v18
        v_max_num_f32 v18, |v8|, v18
        v_max_num_f32 v18, |v9|, v18
        v_max_num_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v22, v18, s28, s29
        v_max_num_f32 v18, v22, v18
        // its scale, kept from zero, and the reciprocal the codes are formed with
        v_max_num_f32 v18, 0x0da24260, v18
        v_mul_f32 v18, 0x3b124925, v18
        v_rcp_f32 v20, v18
        s_nop 1
        v_mul_f32 v2, v20, v2
        s_wait_alu 0xfffe
        v_med3_num_f32 v2, v2, s24, s23
        v_mul_f32 v3, v20, v3
        v_med3_num_f32 v3, v3, s24, s23
        v_mul_f32 v4, v20, v4
        v_med3_num_f32 v4, v4, s24, s23
        v_mul_f32 v5, v20, v5
        v_med3_num_f32 v5, v5, s24, s23
        v_mul_f32 v6, v20, v6
        v_med3_num_f32 v6, v6, s24, s23
        v_mul_f32 v7, v20, v7
        v_med3_num_f32 v7, v7, s24, s23
        v_mul_f32 v8, v20, v8
        v_med3_num_f32 v8, v8, s24, s23
        v_mul_f32 v9, v20, v9
        v_med3_num_f32 v9, v9, s24, s23
        // the head's largest magnitude, over the wave
        v_mov_b32 v19, 0
        v_max_num_f32 v19, |v10|, v19
        v_max_num_f32 v19, |v11|, v19
        v_max_num_f32 v19, |v12|, v19
        v_max_num_f32 v19, |v13|, v19
        v_max_num_f32 v19, |v14|, v19
        v_max_num_f32 v19, |v15|, v19
        v_max_num_f32 v19, |v16|, v19
        v_max_num_f32 v19, |v17|, v19
        v_max_num_f32_dpp v19, v19, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v19, v19, v19 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v22, v19, s28, s29
        v_max_num_f32 v19, v22, v19
        // its scale, kept from zero, and the reciprocal the codes are formed with
        v_max_num_f32 v19, 0x0da24260, v19
        v_mul_f32 v19, 0x3b124925, v19
        v_rcp_f32 v21, v19
        s_nop 1
        v_mul_f32 v10, v21, v10
        v_med3_num_f32 v10, v10, s24, s23
        v_mul_f32 v11, v21, v11
        v_med3_num_f32 v11, v11, s24, s23
        v_mul_f32 v12, v21, v12
        v_med3_num_f32 v12, v12, s24, s23
        v_mul_f32 v13, v21, v13
        v_med3_num_f32 v13, v13, s24, s23
        v_mul_f32 v14, v21, v14
        v_med3_num_f32 v14, v14, s24, s23
        v_mul_f32 v15, v21, v15
        v_med3_num_f32 v15, v15, s24, s23
        v_mul_f32 v16, v21, v16
        v_med3_num_f32 v16, v16, s24, s23
        v_mul_f32 v17, v21, v17
        v_med3_num_f32 v17, v17, s24, s23
        // the codes: keys v[22:23], values v[24:25], two values a half of a register
        v_cvt_pk_fp8_f32 v22, v2, v3
        v_cvt_pk_fp8_f32 v22, v4, v5 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v23, v6, v7
        v_cvt_pk_fp8_f32 v23, v8, v9 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v24, v10, v11
        v_cvt_pk_fp8_f32 v24, v12, v13 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v25, v14, v15
        v_cvt_pk_fp8_f32 v25, v16, v17 op_sel:[0,0,1]
        // keys, position-major: block + p * row + head * 256 + lane * 8
        s_mul_i32 s25, s19, 1024
        s_wait_alu 0xfffe
        s_add_u32 s25, s18, s25
        s_mul_i32 s26, s21, 256
        s_wait_alu 0xfffe
        s_add_u32 s25, s25, s26
        v_lshlrev_b32 v26, 3, v0
        s_wait_alu 0xfffe
        v_add_u32 v26, s25, v26
        global_store_dwordx2 v26, v[22:23], s[4:5]
        // values, transposed: block + head * 4096 + (lane * 8 + i) * 16 + p
        s_mul_i32 s25, s21, 4096
        s_wait_alu 0xfffe
        s_add_u32 s25, s18, s25
        s_wait_alu 0xfffe
        s_add_u32 s25, s25, s19
        v_lshlrev_b32 v27, 7, v0
        s_wait_alu 0xfffe
        v_add_u32 v27, s25, v27
        v_lshrrev_b32 v28, 8, v24
        v_lshrrev_b32 v29, 8, v25
        global_store_b8 v27, v24, s[6:7] offset:0
        global_store_d16_hi_b8 v27, v24, s[6:7] offset:32
        global_store_b8 v27, v28, s[6:7] offset:16
        global_store_d16_hi_b8 v27, v28, s[6:7] offset:48
        global_store_b8 v27, v25, s[6:7] offset:64
        global_store_d16_hi_b8 v27, v25, s[6:7] offset:96
        global_store_b8 v27, v29, s[6:7] offset:80
        global_store_d16_hi_b8 v27, v29, s[6:7] offset:112
        // the two scales, from lane zero: block + 16 * row + head * 64 + p * 4
        s_mul_i32 s25, s21, 64
        s_wait_alu 0xfffe
        s_add_u32 s25, s25, 16384
        s_lshl_b32 s26, s19, 2
        s_wait_alu 0xfffe
        s_add_u32 s25, s25, s26
        s_wait_alu 0xfffe
        s_add_u32 s25, s18, s25
        s_wait_alu 0xfffe
        v_mov_b32 v30, s25
        v_cmp_eq_u32_e32 vcc_lo, 0, v0
        s_and_saveexec_b32 s27, vcc_lo
        global_store_dword v30, v18, s[4:5]
        global_store_dword v30, v19, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
