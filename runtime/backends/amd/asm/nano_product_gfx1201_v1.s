// =============================================================================
// File: nano_product_gfx1201_v1.s
// Description: Nano matrix vector product over unmodified F32, BF16, Q8_0, MXFP4, K and IQ blocks.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_product_gfx1201_v1.s
// =============================================================================

        .text
        // weights, input, output, block count, GGUF type, indexed lane table
        // type bit 31 stores (16 * tanh(max(sum, 0) / 16))^2 instead of the row sum
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_mov_b32 s12, ttmp9
        s_lshl_b32 s13, s12, 2
        v_mov_b32 v1, s13
        v_lshlrev_b32 v2, 2, v0
        v_mov_b32 v3, 0
        v_and_b32 v4, 15, v0
        v_lshrrev_b32 v5, 4, v0
        v_lshlrev_b32 v5, 2, v5
        s_mov_b32 s16, 0x76543210
        s_mov_b32 s17, 0xfedcba98
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Ldone
        s_lshr_b32 s24, s11, 31
        s_and_b32 s11, s11, 0x7fffffff
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc0 .Lnext0
        s_mul_i32 s14, s10, 128
        s_mul_i32 s14, s14, s12
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_mov_b32 v6, 0
        s_lshr_b32 s15, s10, 3
        s_and_b32 s10, s10, 7
        s_cmp_eq_u32 s15, 0
        s_cbranch_scc1 .Lrest0
        global_load_dword v24, v2, s[4:5]
        global_load_dword v16, v2, s[6:7]
        global_load_dword v25, v2, s[4:5] offset:128
        global_load_dword v17, v2, s[6:7] offset:128
        global_load_dword v26, v2, s[4:5] offset:256
        global_load_dword v18, v2, s[6:7] offset:256
        global_load_dword v27, v2, s[4:5] offset:384
        global_load_dword v19, v2, s[6:7] offset:384
        global_load_dword v28, v2, s[4:5] offset:512
        global_load_dword v20, v2, s[6:7] offset:512
        global_load_dword v29, v2, s[4:5] offset:640
        global_load_dword v21, v2, s[6:7] offset:640
        global_load_dword v30, v2, s[4:5] offset:768
        global_load_dword v22, v2, s[6:7] offset:768
        global_load_dword v31, v2, s[4:5] offset:896
        global_load_dword v23, v2, s[6:7] offset:896
.Lring0:
        s_sub_u32 s15, s15, 1
        s_cmp_eq_u32 s15, 0
        s_cbranch_scc1 .Ldrain0
        s_add_u32 s4, s4, 1024
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 1024
        s_addc_u32 s7, s7, 0
        s_wait_loadcnt 0xe
        v_fmac_f32 v3, v24, v16
        global_load_dword v24, v2, s[4:5]
        global_load_dword v16, v2, s[6:7]
        s_wait_loadcnt 0xe
        v_fmac_f32 v3, v25, v17
        global_load_dword v25, v2, s[4:5] offset:128
        global_load_dword v17, v2, s[6:7] offset:128
        s_wait_loadcnt 0xe
        v_fmac_f32 v3, v26, v18
        global_load_dword v26, v2, s[4:5] offset:256
        global_load_dword v18, v2, s[6:7] offset:256
        s_wait_loadcnt 0xe
        v_fmac_f32 v3, v27, v19
        global_load_dword v27, v2, s[4:5] offset:384
        global_load_dword v19, v2, s[6:7] offset:384
        s_wait_loadcnt 0xe
        v_fmac_f32 v3, v28, v20
        global_load_dword v28, v2, s[4:5] offset:512
        global_load_dword v20, v2, s[6:7] offset:512
        s_wait_loadcnt 0xe
        v_fmac_f32 v3, v29, v21
        global_load_dword v29, v2, s[4:5] offset:640
        global_load_dword v21, v2, s[6:7] offset:640
        s_wait_loadcnt 0xe
        v_fmac_f32 v3, v30, v22
        global_load_dword v30, v2, s[4:5] offset:768
        global_load_dword v22, v2, s[6:7] offset:768
        s_wait_loadcnt 0xe
        v_fmac_f32 v3, v31, v23
        global_load_dword v31, v2, s[4:5] offset:896
        global_load_dword v23, v2, s[6:7] offset:896
        s_branch .Lring0
.Ldrain0:
        s_wait_loadcnt 0xe
        v_fmac_f32 v3, v24, v16
        s_wait_loadcnt 0xc
        v_fmac_f32 v3, v25, v17
        s_wait_loadcnt 0xa
        v_fmac_f32 v3, v26, v18
        s_wait_loadcnt 0x8
        v_fmac_f32 v3, v27, v19
        s_wait_loadcnt 0x6
        v_fmac_f32 v3, v28, v20
        s_wait_loadcnt 0x4
        v_fmac_f32 v3, v29, v21
        s_wait_loadcnt 0x2
        v_fmac_f32 v3, v30, v22
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v3, v31, v23
        s_add_u32 s4, s4, 1024
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 1024
        s_addc_u32 s7, s7, 0
.Lrest0:
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        global_load_dword v24, v2, s[4:5]
        global_load_dword v16, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v3, v24, v16
        s_add_u32 s4, s4, 128
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 128
        s_addc_u32 s7, s7, 0
        s_sub_u32 s10, s10, 1
        s_branch .Lrest0
.Lnext0:
        s_cmp_eq_u32 s11, 8
        s_cbranch_scc0 .Lnext8
        s_mul_i32 s14, s10, 34
        s_mul_i32 s14, s14, s12
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_mov_b32 v6, 0
        s_lshr_b32 s15, s10, 3
        s_and_b32 s10, s10, 7
        s_cmp_eq_u32 s15, 0
        s_cbranch_scc1 .Lrest8
        global_load_ushort v32, v6, s[4:5]
        global_load_sbyte v24, v0, s[4:5] offset:2
        global_load_dword v16, v2, s[6:7]
        global_load_ushort v33, v6, s[4:5] offset:34
        global_load_sbyte v25, v0, s[4:5] offset:36
        global_load_dword v17, v2, s[6:7] offset:128
        global_load_ushort v34, v6, s[4:5] offset:68
        global_load_sbyte v26, v0, s[4:5] offset:70
        global_load_dword v18, v2, s[6:7] offset:256
        global_load_ushort v35, v6, s[4:5] offset:102
        global_load_sbyte v27, v0, s[4:5] offset:104
        global_load_dword v19, v2, s[6:7] offset:384
        global_load_ushort v36, v6, s[4:5] offset:136
        global_load_sbyte v28, v0, s[4:5] offset:138
        global_load_dword v20, v2, s[6:7] offset:512
        global_load_ushort v37, v6, s[4:5] offset:170
        global_load_sbyte v29, v0, s[4:5] offset:172
        global_load_dword v21, v2, s[6:7] offset:640
        global_load_ushort v38, v6, s[4:5] offset:204
        global_load_sbyte v30, v0, s[4:5] offset:206
        global_load_dword v22, v2, s[6:7] offset:768
        global_load_ushort v39, v6, s[4:5] offset:238
        global_load_sbyte v31, v0, s[4:5] offset:240
        global_load_dword v23, v2, s[6:7] offset:896
.Lring8:
        s_sub_u32 s15, s15, 1
        s_cmp_eq_u32 s15, 0
        s_cbranch_scc1 .Ldrain8
        s_add_u32 s4, s4, 272
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 1024
        s_addc_u32 s7, s7, 0
        s_wait_loadcnt 0x15
        v_cvt_f32_f16 v7, v32
        v_cvt_f32_i32 v8, v24
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v16
        global_load_ushort v32, v6, s[4:5]
        global_load_sbyte v24, v0, s[4:5] offset:2
        global_load_dword v16, v2, s[6:7]
        s_wait_loadcnt 0x15
        v_cvt_f32_f16 v7, v33
        v_cvt_f32_i32 v8, v25
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v17
        global_load_ushort v33, v6, s[4:5] offset:34
        global_load_sbyte v25, v0, s[4:5] offset:36
        global_load_dword v17, v2, s[6:7] offset:128
        s_wait_loadcnt 0x15
        v_cvt_f32_f16 v7, v34
        v_cvt_f32_i32 v8, v26
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v18
        global_load_ushort v34, v6, s[4:5] offset:68
        global_load_sbyte v26, v0, s[4:5] offset:70
        global_load_dword v18, v2, s[6:7] offset:256
        s_wait_loadcnt 0x15
        v_cvt_f32_f16 v7, v35
        v_cvt_f32_i32 v8, v27
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v19
        global_load_ushort v35, v6, s[4:5] offset:102
        global_load_sbyte v27, v0, s[4:5] offset:104
        global_load_dword v19, v2, s[6:7] offset:384
        s_wait_loadcnt 0x15
        v_cvt_f32_f16 v7, v36
        v_cvt_f32_i32 v8, v28
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v20
        global_load_ushort v36, v6, s[4:5] offset:136
        global_load_sbyte v28, v0, s[4:5] offset:138
        global_load_dword v20, v2, s[6:7] offset:512
        s_wait_loadcnt 0x15
        v_cvt_f32_f16 v7, v37
        v_cvt_f32_i32 v8, v29
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v21
        global_load_ushort v37, v6, s[4:5] offset:170
        global_load_sbyte v29, v0, s[4:5] offset:172
        global_load_dword v21, v2, s[6:7] offset:640
        s_wait_loadcnt 0x15
        v_cvt_f32_f16 v7, v38
        v_cvt_f32_i32 v8, v30
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v22
        global_load_ushort v38, v6, s[4:5] offset:204
        global_load_sbyte v30, v0, s[4:5] offset:206
        global_load_dword v22, v2, s[6:7] offset:768
        s_wait_loadcnt 0x15
        v_cvt_f32_f16 v7, v39
        v_cvt_f32_i32 v8, v31
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v23
        global_load_ushort v39, v6, s[4:5] offset:238
        global_load_sbyte v31, v0, s[4:5] offset:240
        global_load_dword v23, v2, s[6:7] offset:896
        s_branch .Lring8
.Ldrain8:
        s_wait_loadcnt 0x15
        v_cvt_f32_f16 v7, v32
        v_cvt_f32_i32 v8, v24
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v16
        s_wait_loadcnt 0x12
        v_cvt_f32_f16 v7, v33
        v_cvt_f32_i32 v8, v25
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v17
        s_wait_loadcnt 0xf
        v_cvt_f32_f16 v7, v34
        v_cvt_f32_i32 v8, v26
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v18
        s_wait_loadcnt 0xc
        v_cvt_f32_f16 v7, v35
        v_cvt_f32_i32 v8, v27
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v19
        s_wait_loadcnt 0x9
        v_cvt_f32_f16 v7, v36
        v_cvt_f32_i32 v8, v28
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v20
        s_wait_loadcnt 0x6
        v_cvt_f32_f16 v7, v37
        v_cvt_f32_i32 v8, v29
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v21
        s_wait_loadcnt 0x3
        v_cvt_f32_f16 v7, v38
        v_cvt_f32_i32 v8, v30
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v22
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_f16 v7, v39
        v_cvt_f32_i32 v8, v31
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v23
        s_add_u32 s4, s4, 272
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 1024
        s_addc_u32 s7, s7, 0
.Lrest8:
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        global_load_ushort v32, v6, s[4:5]
        global_load_sbyte v24, v0, s[4:5] offset:2
        global_load_dword v16, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_f16 v7, v32
        v_cvt_f32_i32 v8, v24
        v_mul_f32 v8, v7, v8
        v_fmac_f32 v3, v8, v16
        s_add_u32 s4, s4, 34
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 128
        s_addc_u32 s7, s7, 0
        s_sub_u32 s10, s10, 1
        s_branch .Lrest8
.Lnext8:
        s_cmp_eq_u32 s11, 30
        s_cbranch_scc0 .Lnext30
        s_mul_i32 s14, s10, 64
        s_mul_i32 s14, s14, s12
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_mov_b32 v6, 0
        v_lshlrev_b32 v13, 1, v0
        s_lshr_b32 s15, s10, 3
        s_and_b32 s10, s10, 7
        s_cmp_eq_u32 s15, 0
        s_cbranch_scc1 .Lrest30
        global_load_ushort v24, v13, s[4:5]
        global_load_dword v16, v2, s[6:7]
        global_load_ushort v25, v13, s[4:5] offset:64
        global_load_dword v17, v2, s[6:7] offset:128
        global_load_ushort v26, v13, s[4:5] offset:128
        global_load_dword v18, v2, s[6:7] offset:256
        global_load_ushort v27, v13, s[4:5] offset:192
        global_load_dword v19, v2, s[6:7] offset:384
        global_load_ushort v28, v13, s[4:5] offset:256
        global_load_dword v20, v2, s[6:7] offset:512
        global_load_ushort v29, v13, s[4:5] offset:320
        global_load_dword v21, v2, s[6:7] offset:640
        global_load_ushort v30, v13, s[4:5] offset:384
        global_load_dword v22, v2, s[6:7] offset:768
        global_load_ushort v31, v13, s[4:5] offset:448
        global_load_dword v23, v2, s[6:7] offset:896
.Lring30:
        s_sub_u32 s15, s15, 1
        s_cmp_eq_u32 s15, 0
        s_cbranch_scc1 .Ldrain30
        s_add_u32 s4, s4, 512
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 1024
        s_addc_u32 s7, s7, 0
        s_wait_loadcnt 0xe
        v_lshlrev_b32 v7, 16, v24
        v_fmac_f32 v3, v7, v16
        global_load_ushort v24, v13, s[4:5]
        global_load_dword v16, v2, s[6:7]
        s_wait_loadcnt 0xe
        v_lshlrev_b32 v7, 16, v25
        v_fmac_f32 v3, v7, v17
        global_load_ushort v25, v13, s[4:5] offset:64
        global_load_dword v17, v2, s[6:7] offset:128
        s_wait_loadcnt 0xe
        v_lshlrev_b32 v7, 16, v26
        v_fmac_f32 v3, v7, v18
        global_load_ushort v26, v13, s[4:5] offset:128
        global_load_dword v18, v2, s[6:7] offset:256
        s_wait_loadcnt 0xe
        v_lshlrev_b32 v7, 16, v27
        v_fmac_f32 v3, v7, v19
        global_load_ushort v27, v13, s[4:5] offset:192
        global_load_dword v19, v2, s[6:7] offset:384
        s_wait_loadcnt 0xe
        v_lshlrev_b32 v7, 16, v28
        v_fmac_f32 v3, v7, v20
        global_load_ushort v28, v13, s[4:5] offset:256
        global_load_dword v20, v2, s[6:7] offset:512
        s_wait_loadcnt 0xe
        v_lshlrev_b32 v7, 16, v29
        v_fmac_f32 v3, v7, v21
        global_load_ushort v29, v13, s[4:5] offset:320
        global_load_dword v21, v2, s[6:7] offset:640
        s_wait_loadcnt 0xe
        v_lshlrev_b32 v7, 16, v30
        v_fmac_f32 v3, v7, v22
        global_load_ushort v30, v13, s[4:5] offset:384
        global_load_dword v22, v2, s[6:7] offset:768
        s_wait_loadcnt 0xe
        v_lshlrev_b32 v7, 16, v31
        v_fmac_f32 v3, v7, v23
        global_load_ushort v31, v13, s[4:5] offset:448
        global_load_dword v23, v2, s[6:7] offset:896
        s_branch .Lring30
.Ldrain30:
        s_wait_loadcnt 0xe
        v_lshlrev_b32 v7, 16, v24
        v_fmac_f32 v3, v7, v16
        s_wait_loadcnt 0xc
        v_lshlrev_b32 v7, 16, v25
        v_fmac_f32 v3, v7, v17
        s_wait_loadcnt 0xa
        v_lshlrev_b32 v7, 16, v26
        v_fmac_f32 v3, v7, v18
        s_wait_loadcnt 0x8
        v_lshlrev_b32 v7, 16, v27
        v_fmac_f32 v3, v7, v19
        s_wait_loadcnt 0x6
        v_lshlrev_b32 v7, 16, v28
        v_fmac_f32 v3, v7, v20
        s_wait_loadcnt 0x4
        v_lshlrev_b32 v7, 16, v29
        v_fmac_f32 v3, v7, v21
        s_wait_loadcnt 0x2
        v_lshlrev_b32 v7, 16, v30
        v_fmac_f32 v3, v7, v22
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v7, 16, v31
        v_fmac_f32 v3, v7, v23
        s_add_u32 s4, s4, 512
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 1024
        s_addc_u32 s7, s7, 0
.Lrest30:
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        global_load_ushort v24, v13, s[4:5]
        global_load_dword v16, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v7, 16, v24
        v_fmac_f32 v3, v7, v16
        s_add_u32 s4, s4, 64
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 128
        s_addc_u32 s7, s7, 0
        s_sub_u32 s10, s10, 1
        s_branch .Lrest30
.Lnext30:
        s_cmp_eq_u32 s11, 39
        s_cbranch_scc0 .Lnext39
        s_mul_i32 s14, s10, 17
        s_mul_i32 s14, s14, s12
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_mov_b32 v6, 0
        v_sub_u32 v5, 8, v5
        v_mov_b32 v11, 0x00400000
        v_mov_b32 v12, 0x80000000
        s_mov_b32 s26, 0x07000700
        s_mov_b32 s27, 0x46444240
        s_mov_b32 s28, 0x3e3c3800
        s_mov_b32 s29, 0x80008000
        s_lshr_b32 s15, s10, 3
        s_and_b32 s10, s10, 7
        s_cmp_eq_u32 s15, 0
        s_cbranch_scc1 .Lrest39
        global_load_ubyte v32, v6, s[4:5]
        global_load_ubyte v24, v4, s[4:5] offset:1
        global_load_dword v16, v2, s[6:7]
        global_load_ubyte v33, v6, s[4:5] offset:17
        global_load_ubyte v25, v4, s[4:5] offset:18
        global_load_dword v17, v2, s[6:7] offset:128
        global_load_ubyte v34, v6, s[4:5] offset:34
        global_load_ubyte v26, v4, s[4:5] offset:35
        global_load_dword v18, v2, s[6:7] offset:256
        global_load_ubyte v35, v6, s[4:5] offset:51
        global_load_ubyte v27, v4, s[4:5] offset:52
        global_load_dword v19, v2, s[6:7] offset:384
        global_load_ubyte v36, v6, s[4:5] offset:68
        global_load_ubyte v28, v4, s[4:5] offset:69
        global_load_dword v20, v2, s[6:7] offset:512
        global_load_ubyte v37, v6, s[4:5] offset:85
        global_load_ubyte v29, v4, s[4:5] offset:86
        global_load_dword v21, v2, s[6:7] offset:640
        global_load_ubyte v38, v6, s[4:5] offset:102
        global_load_ubyte v30, v4, s[4:5] offset:103
        global_load_dword v22, v2, s[6:7] offset:768
        global_load_ubyte v39, v6, s[4:5] offset:119
        global_load_ubyte v31, v4, s[4:5] offset:120
        global_load_dword v23, v2, s[6:7] offset:896
.Lring39:
        s_sub_u32 s15, s15, 1
        s_cmp_eq_u32 s15, 0
        s_cbranch_scc1 .Ldrain39
        s_add_u32 s4, s4, 136
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 1024
        s_addc_u32 s7, s7, 0
        s_wait_loadcnt 0x12
        v_lshl_or_b32 v7, v25, 16, v24
        v_lshlrev_b32 v7, v5, v7
        v_and_or_b32 v8, v7, s26, 0x000c000c
        v_perm_b32 v8, s27, s28, v8
        v_lshlrev_b32 v7, 4, v7
        v_and_or_b32 v8, v7, s29, v8
        v_lshlrev_b32 v9, 23, v32
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v16
        v_lshlrev_b32 v9, 23, v33
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v17
        global_load_ubyte v32, v6, s[4:5]
        global_load_ubyte v24, v4, s[4:5] offset:1
        global_load_dword v16, v2, s[6:7]
        global_load_ubyte v33, v6, s[4:5] offset:17
        global_load_ubyte v25, v4, s[4:5] offset:18
        global_load_dword v17, v2, s[6:7] offset:128
        s_wait_loadcnt 0x12
        v_lshl_or_b32 v7, v27, 16, v26
        v_lshlrev_b32 v7, v5, v7
        v_and_or_b32 v8, v7, s26, 0x000c000c
        v_perm_b32 v8, s27, s28, v8
        v_lshlrev_b32 v7, 4, v7
        v_and_or_b32 v8, v7, s29, v8
        v_lshlrev_b32 v9, 23, v34
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v18
        v_lshlrev_b32 v9, 23, v35
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v19
        global_load_ubyte v34, v6, s[4:5] offset:34
        global_load_ubyte v26, v4, s[4:5] offset:35
        global_load_dword v18, v2, s[6:7] offset:256
        global_load_ubyte v35, v6, s[4:5] offset:51
        global_load_ubyte v27, v4, s[4:5] offset:52
        global_load_dword v19, v2, s[6:7] offset:384
        s_wait_loadcnt 0x12
        v_lshl_or_b32 v7, v29, 16, v28
        v_lshlrev_b32 v7, v5, v7
        v_and_or_b32 v8, v7, s26, 0x000c000c
        v_perm_b32 v8, s27, s28, v8
        v_lshlrev_b32 v7, 4, v7
        v_and_or_b32 v8, v7, s29, v8
        v_lshlrev_b32 v9, 23, v36
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v20
        v_lshlrev_b32 v9, 23, v37
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v21
        global_load_ubyte v36, v6, s[4:5] offset:68
        global_load_ubyte v28, v4, s[4:5] offset:69
        global_load_dword v20, v2, s[6:7] offset:512
        global_load_ubyte v37, v6, s[4:5] offset:85
        global_load_ubyte v29, v4, s[4:5] offset:86
        global_load_dword v21, v2, s[6:7] offset:640
        s_wait_loadcnt 0x12
        v_lshl_or_b32 v7, v31, 16, v30
        v_lshlrev_b32 v7, v5, v7
        v_and_or_b32 v8, v7, s26, 0x000c000c
        v_perm_b32 v8, s27, s28, v8
        v_lshlrev_b32 v7, 4, v7
        v_and_or_b32 v8, v7, s29, v8
        v_lshlrev_b32 v9, 23, v38
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v22
        v_lshlrev_b32 v9, 23, v39
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v23
        global_load_ubyte v38, v6, s[4:5] offset:102
        global_load_ubyte v30, v4, s[4:5] offset:103
        global_load_dword v22, v2, s[6:7] offset:768
        global_load_ubyte v39, v6, s[4:5] offset:119
        global_load_ubyte v31, v4, s[4:5] offset:120
        global_load_dword v23, v2, s[6:7] offset:896
        s_branch .Lring39
.Ldrain39:
        s_wait_loadcnt 0x12
        v_lshl_or_b32 v7, v25, 16, v24
        v_lshlrev_b32 v7, v5, v7
        v_and_or_b32 v8, v7, s26, 0x000c000c
        v_perm_b32 v8, s27, s28, v8
        v_lshlrev_b32 v7, 4, v7
        v_and_or_b32 v8, v7, s29, v8
        v_lshlrev_b32 v9, 23, v32
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v16
        v_lshlrev_b32 v9, 23, v33
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v17
        s_wait_loadcnt 0xc
        v_lshl_or_b32 v7, v27, 16, v26
        v_lshlrev_b32 v7, v5, v7
        v_and_or_b32 v8, v7, s26, 0x000c000c
        v_perm_b32 v8, s27, s28, v8
        v_lshlrev_b32 v7, 4, v7
        v_and_or_b32 v8, v7, s29, v8
        v_lshlrev_b32 v9, 23, v34
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v18
        v_lshlrev_b32 v9, 23, v35
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v19
        s_wait_loadcnt 0x6
        v_lshl_or_b32 v7, v29, 16, v28
        v_lshlrev_b32 v7, v5, v7
        v_and_or_b32 v8, v7, s26, 0x000c000c
        v_perm_b32 v8, s27, s28, v8
        v_lshlrev_b32 v7, 4, v7
        v_and_or_b32 v8, v7, s29, v8
        v_lshlrev_b32 v9, 23, v36
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v20
        v_lshlrev_b32 v9, 23, v37
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v21
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshl_or_b32 v7, v31, 16, v30
        v_lshlrev_b32 v7, v5, v7
        v_and_or_b32 v8, v7, s26, 0x000c000c
        v_perm_b32 v8, s27, s28, v8
        v_lshlrev_b32 v7, 4, v7
        v_and_or_b32 v8, v7, s29, v8
        v_lshlrev_b32 v9, 23, v38
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v22
        v_lshlrev_b32 v9, 23, v39
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v23
        s_add_u32 s4, s4, 136
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 1024
        s_addc_u32 s7, s7, 0
.Lrest39:
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Lreduce
        global_load_ubyte v32, v6, s[4:5]
        global_load_ubyte v24, v4, s[4:5] offset:1
        global_load_dword v16, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v7, v5, v24
        v_and_or_b32 v8, v7, s26, 0x000c000c
        v_perm_b32 v8, s27, s28, v8
        v_lshlrev_b32 v7, 4, v7
        v_and_or_b32 v8, v7, s29, v8
        v_lshlrev_b32 v9, 23, v32
        v_cmp_class_f32 vcc_lo, v9, 0x240
        v_cndmask_b32 v10, v6, v11, vcc_lo
        v_or_b32 v9, v9, v10
        v_fma_mix_f32 v9, v8, v9, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fmac_f32 v3, v9, v16
        s_add_u32 s4, s4, 17
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 128
        s_addc_u32 s7, s7, 0
        s_sub_u32 s10, s10, 1
        s_branch .Lrest39
.Lnext39:
        s_cmp_eq_u32 s11, 12
        s_cbranch_scc0 .Lnext12
        s_mul_i32 s14, s10, 144
        s_mul_i32 s14, s14, s12
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_mov_b32 v6, 0
        s_mov_b32 s26, 0x000f000f
        s_mov_b32 s27, 0x00f000f0
        s_mov_b32 s28, 0xe400e400
        s_mov_b32 s29, 0xd400d400
        s_mov_b32 s30, 0x00100010
        s_mov_b32 s31, 0x01000100
        global_load_ubyte v24, v0, s[4:5] offset:16
        global_load_ubyte v25, v0, s[4:5] offset:48
        global_load_ubyte v26, v0, s[4:5] offset:80
        global_load_ubyte v27, v0, s[4:5] offset:112
        global_load_dwordx4 v[30:33], v6, s[4:5]
        global_load_dword v16, v2, s[6:7]
        global_load_dword v17, v2, s[6:7] offset:128
        global_load_dword v18, v2, s[6:7] offset:256
        global_load_dword v19, v2, s[6:7] offset:384
        global_load_dword v20, v2, s[6:7] offset:512
        global_load_dword v21, v2, s[6:7] offset:640
        global_load_dword v22, v2, s[6:7] offset:768
        global_load_dword v23, v2, s[6:7] offset:896
.Lblock12:
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Llast12
        s_add_u32 s4, s4, 144
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 1024
        s_addc_u32 s7, s7, 0
        s_wait_loadcnt 0x8
        v_lshl_or_b32 v7, v25, 16, v24
        v_and_or_b32 v35, v7, s26, 0x64006400
        v_pk_add_f16 v35, v35, s28
        v_and_or_b32 v36, v7, s27, 0x54005400
        v_pk_add_f16 v36, v36, s29
        v_lshl_or_b32 v7, v27, 16, v26
        v_and_or_b32 v37, v7, s26, 0x64006400
        v_pk_add_f16 v37, v37, s28
        v_and_or_b32 v38, v7, s27, 0x54005400
        v_pk_add_f16 v38, v38, s29
        v_cvt_f32_f16 v43, v30
        v_lshrrev_b32 v44, 16, v30
        v_cvt_f32_f16 v44, v44
        v_xor_b32 v44, 0x80000000, v44
        v_lshrrev_b32 v7, 2, v31
        v_lshrrev_b32 v8, 2, v32
        v_and_b32 v7, 0x30303030, v7
        v_and_b32 v8, 0x30303030, v8
        v_lshrrev_b32 v9, 4, v33
        v_and_b32 v39, 0x3f3f3f3f, v31
        v_and_or_b32 v40, v33, 0x0f0f0f0f, v7
        v_and_b32 v41, 0x3f3f3f3f, v32
        v_and_or_b32 v42, v9, 0x0f0f0f0f, v8
        global_load_ubyte v24, v0, s[4:5] offset:16
        global_load_ubyte v25, v0, s[4:5] offset:48
        global_load_ubyte v26, v0, s[4:5] offset:80
        global_load_ubyte v27, v0, s[4:5] offset:112
        global_load_dwordx4 v[30:33], v6, s[4:5]
        v_cvt_f32_ubyte0 v11, v39
        v_cvt_f32_ubyte0 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v35, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xc
        v_fmac_f32 v3, v10, v16
        global_load_dword v16, v2, s[6:7]
        v_cvt_f32_ubyte1 v11, v39
        v_cvt_f32_ubyte1 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v36, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xc
        v_fmac_f32 v3, v10, v17
        global_load_dword v17, v2, s[6:7] offset:128
        v_cvt_f32_ubyte2 v11, v39
        v_cvt_f32_ubyte2 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v35, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xc
        v_fmac_f32 v3, v10, v18
        global_load_dword v18, v2, s[6:7] offset:256
        v_cvt_f32_ubyte3 v11, v39
        v_cvt_f32_ubyte3 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v36, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xc
        v_fmac_f32 v3, v10, v19
        global_load_dword v19, v2, s[6:7] offset:384
        v_cvt_f32_ubyte0 v11, v40
        v_cvt_f32_ubyte0 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v37, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xc
        v_fmac_f32 v3, v10, v20
        global_load_dword v20, v2, s[6:7] offset:512
        v_cvt_f32_ubyte1 v11, v40
        v_cvt_f32_ubyte1 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v38, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xc
        v_fmac_f32 v3, v10, v21
        global_load_dword v21, v2, s[6:7] offset:640
        v_cvt_f32_ubyte2 v11, v40
        v_cvt_f32_ubyte2 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v37, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xc
        v_fmac_f32 v3, v10, v22
        global_load_dword v22, v2, s[6:7] offset:768
        v_cvt_f32_ubyte3 v11, v40
        v_cvt_f32_ubyte3 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v38, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xc
        v_fmac_f32 v3, v10, v23
        global_load_dword v23, v2, s[6:7] offset:896
        s_branch .Lblock12
.Llast12:
        s_wait_loadcnt 0x8
        v_lshl_or_b32 v7, v25, 16, v24
        v_and_or_b32 v35, v7, s26, 0x64006400
        v_pk_add_f16 v35, v35, s28
        v_and_or_b32 v36, v7, s27, 0x54005400
        v_pk_add_f16 v36, v36, s29
        v_lshl_or_b32 v7, v27, 16, v26
        v_and_or_b32 v37, v7, s26, 0x64006400
        v_pk_add_f16 v37, v37, s28
        v_and_or_b32 v38, v7, s27, 0x54005400
        v_pk_add_f16 v38, v38, s29
        v_cvt_f32_f16 v43, v30
        v_lshrrev_b32 v44, 16, v30
        v_cvt_f32_f16 v44, v44
        v_xor_b32 v44, 0x80000000, v44
        v_lshrrev_b32 v7, 2, v31
        v_lshrrev_b32 v8, 2, v32
        v_and_b32 v7, 0x30303030, v7
        v_and_b32 v8, 0x30303030, v8
        v_lshrrev_b32 v9, 4, v33
        v_and_b32 v39, 0x3f3f3f3f, v31
        v_and_or_b32 v40, v33, 0x0f0f0f0f, v7
        v_and_b32 v41, 0x3f3f3f3f, v32
        v_and_or_b32 v42, v9, 0x0f0f0f0f, v8
        v_cvt_f32_ubyte0 v11, v39
        v_cvt_f32_ubyte0 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v35, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x7
        v_fmac_f32 v3, v10, v16
        v_cvt_f32_ubyte1 v11, v39
        v_cvt_f32_ubyte1 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v36, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x6
        v_fmac_f32 v3, v10, v17
        v_cvt_f32_ubyte2 v11, v39
        v_cvt_f32_ubyte2 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v35, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x5
        v_fmac_f32 v3, v10, v18
        v_cvt_f32_ubyte3 v11, v39
        v_cvt_f32_ubyte3 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v36, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x4
        v_fmac_f32 v3, v10, v19
        v_cvt_f32_ubyte0 v11, v40
        v_cvt_f32_ubyte0 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v37, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x3
        v_fmac_f32 v3, v10, v20
        v_cvt_f32_ubyte1 v11, v40
        v_cvt_f32_ubyte1 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v38, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x2
        v_fmac_f32 v3, v10, v21
        v_cvt_f32_ubyte2 v11, v40
        v_cvt_f32_ubyte2 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v37, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x1
        v_fmac_f32 v3, v10, v22
        v_cvt_f32_ubyte3 v11, v40
        v_cvt_f32_ubyte3 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v38, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v3, v10, v23
        s_branch .Lreduce
.Lnext12:
        s_cmp_eq_u32 s11, 13
        s_cbranch_scc0 .Lnext13
        s_mul_i32 s14, s10, 176
        s_mul_i32 s14, s14, s12
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_mov_b32 v6, 0
        s_mov_b32 s26, 0x000f000f
        s_mov_b32 s27, 0x00f000f0
        s_mov_b32 s28, 0xe400e400
        s_mov_b32 s29, 0xd400d400
        s_mov_b32 s30, 0x00100010
        s_mov_b32 s31, 0x01000100
        global_load_ubyte v24, v0, s[4:5] offset:48
        global_load_ubyte v25, v0, s[4:5] offset:80
        global_load_ubyte v26, v0, s[4:5] offset:112
        global_load_ubyte v27, v0, s[4:5] offset:144
        global_load_ubyte v28, v0, s[4:5] offset:16
        global_load_dwordx4 v[30:33], v6, s[4:5]
        global_load_dword v16, v2, s[6:7]
        global_load_dword v17, v2, s[6:7] offset:128
        global_load_dword v18, v2, s[6:7] offset:256
        global_load_dword v19, v2, s[6:7] offset:384
        global_load_dword v20, v2, s[6:7] offset:512
        global_load_dword v21, v2, s[6:7] offset:640
        global_load_dword v22, v2, s[6:7] offset:768
        global_load_dword v23, v2, s[6:7] offset:896
.Lblock13:
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Llast13
        s_add_u32 s4, s4, 176
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 1024
        s_addc_u32 s7, s7, 0
        s_wait_loadcnt 0x8
        v_mul_u32_u24 v8, 0x00004001, v28
        v_lshl_or_b32 v7, v25, 16, v24
        v_lshlrev_b32 v9, 4, v8
        v_and_or_b32 v9, v9, s30, 0x64006400
        v_and_or_b32 v35, v7, s26, v9
        v_pk_add_f16 v35, v35, s28
        v_lshlrev_b32 v9, 7, v8
        v_and_or_b32 v9, v9, s31, 0x54005400
        v_and_or_b32 v36, v7, s27, v9
        v_pk_add_f16 v36, v36, s29
        v_lshl_or_b32 v7, v27, 16, v26
        v_and_or_b32 v9, v8, s30, 0x64006400
        v_and_or_b32 v37, v7, s26, v9
        v_pk_add_f16 v37, v37, s28
        v_lshlrev_b32 v9, 3, v8
        v_and_or_b32 v9, v9, s31, 0x54005400
        v_and_or_b32 v38, v7, s27, v9
        v_pk_add_f16 v38, v38, s29
        v_cvt_f32_f16 v43, v30
        v_lshrrev_b32 v44, 16, v30
        v_cvt_f32_f16 v44, v44
        v_xor_b32 v44, 0x80000000, v44
        v_lshrrev_b32 v7, 2, v31
        v_lshrrev_b32 v8, 2, v32
        v_and_b32 v7, 0x30303030, v7
        v_and_b32 v8, 0x30303030, v8
        v_lshrrev_b32 v9, 4, v33
        v_and_b32 v39, 0x3f3f3f3f, v31
        v_and_or_b32 v40, v33, 0x0f0f0f0f, v7
        v_and_b32 v41, 0x3f3f3f3f, v32
        v_and_or_b32 v42, v9, 0x0f0f0f0f, v8
        global_load_ubyte v24, v0, s[4:5] offset:48
        global_load_ubyte v25, v0, s[4:5] offset:80
        global_load_ubyte v26, v0, s[4:5] offset:112
        global_load_ubyte v27, v0, s[4:5] offset:144
        global_load_ubyte v28, v0, s[4:5] offset:16
        global_load_dwordx4 v[30:33], v6, s[4:5]
        v_cvt_f32_ubyte0 v11, v39
        v_cvt_f32_ubyte0 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v35, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xd
        v_fmac_f32 v3, v10, v16
        global_load_dword v16, v2, s[6:7]
        v_cvt_f32_ubyte1 v11, v39
        v_cvt_f32_ubyte1 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v36, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xd
        v_fmac_f32 v3, v10, v17
        global_load_dword v17, v2, s[6:7] offset:128
        v_cvt_f32_ubyte2 v11, v39
        v_cvt_f32_ubyte2 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v35, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xd
        v_fmac_f32 v3, v10, v18
        global_load_dword v18, v2, s[6:7] offset:256
        v_cvt_f32_ubyte3 v11, v39
        v_cvt_f32_ubyte3 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v36, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xd
        v_fmac_f32 v3, v10, v19
        global_load_dword v19, v2, s[6:7] offset:384
        v_cvt_f32_ubyte0 v11, v40
        v_cvt_f32_ubyte0 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v37, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xd
        v_fmac_f32 v3, v10, v20
        global_load_dword v20, v2, s[6:7] offset:512
        v_cvt_f32_ubyte1 v11, v40
        v_cvt_f32_ubyte1 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v38, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xd
        v_fmac_f32 v3, v10, v21
        global_load_dword v21, v2, s[6:7] offset:640
        v_cvt_f32_ubyte2 v11, v40
        v_cvt_f32_ubyte2 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v37, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xd
        v_fmac_f32 v3, v10, v22
        global_load_dword v22, v2, s[6:7] offset:768
        v_cvt_f32_ubyte3 v11, v40
        v_cvt_f32_ubyte3 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v38, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xd
        v_fmac_f32 v3, v10, v23
        global_load_dword v23, v2, s[6:7] offset:896
        s_branch .Lblock13
.Llast13:
        s_wait_loadcnt 0x8
        v_mul_u32_u24 v8, 0x00004001, v28
        v_lshl_or_b32 v7, v25, 16, v24
        v_lshlrev_b32 v9, 4, v8
        v_and_or_b32 v9, v9, s30, 0x64006400
        v_and_or_b32 v35, v7, s26, v9
        v_pk_add_f16 v35, v35, s28
        v_lshlrev_b32 v9, 7, v8
        v_and_or_b32 v9, v9, s31, 0x54005400
        v_and_or_b32 v36, v7, s27, v9
        v_pk_add_f16 v36, v36, s29
        v_lshl_or_b32 v7, v27, 16, v26
        v_and_or_b32 v9, v8, s30, 0x64006400
        v_and_or_b32 v37, v7, s26, v9
        v_pk_add_f16 v37, v37, s28
        v_lshlrev_b32 v9, 3, v8
        v_and_or_b32 v9, v9, s31, 0x54005400
        v_and_or_b32 v38, v7, s27, v9
        v_pk_add_f16 v38, v38, s29
        v_cvt_f32_f16 v43, v30
        v_lshrrev_b32 v44, 16, v30
        v_cvt_f32_f16 v44, v44
        v_xor_b32 v44, 0x80000000, v44
        v_lshrrev_b32 v7, 2, v31
        v_lshrrev_b32 v8, 2, v32
        v_and_b32 v7, 0x30303030, v7
        v_and_b32 v8, 0x30303030, v8
        v_lshrrev_b32 v9, 4, v33
        v_and_b32 v39, 0x3f3f3f3f, v31
        v_and_or_b32 v40, v33, 0x0f0f0f0f, v7
        v_and_b32 v41, 0x3f3f3f3f, v32
        v_and_or_b32 v42, v9, 0x0f0f0f0f, v8
        v_cvt_f32_ubyte0 v11, v39
        v_cvt_f32_ubyte0 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v35, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x7
        v_fmac_f32 v3, v10, v16
        v_cvt_f32_ubyte1 v11, v39
        v_cvt_f32_ubyte1 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v36, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x6
        v_fmac_f32 v3, v10, v17
        v_cvt_f32_ubyte2 v11, v39
        v_cvt_f32_ubyte2 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v35, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x5
        v_fmac_f32 v3, v10, v18
        v_cvt_f32_ubyte3 v11, v39
        v_cvt_f32_ubyte3 v12, v41
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v36, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x4
        v_fmac_f32 v3, v10, v19
        v_cvt_f32_ubyte0 v11, v40
        v_cvt_f32_ubyte0 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v37, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x3
        v_fmac_f32 v3, v10, v20
        v_cvt_f32_ubyte1 v11, v40
        v_cvt_f32_ubyte1 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v38, v11, v12 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x2
        v_fmac_f32 v3, v10, v21
        v_cvt_f32_ubyte2 v11, v40
        v_cvt_f32_ubyte2 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v37, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x1
        v_fmac_f32 v3, v10, v22
        v_cvt_f32_ubyte3 v11, v40
        v_cvt_f32_ubyte3 v12, v42
        v_dual_mul_f32 v11, v43, v11 :: v_dual_mul_f32 v12, v44, v12
        v_fma_mix_f32 v10, v38, v11, v12 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v3, v10, v23
        s_branch .Lreduce
.Lnext13:
        s_cmp_eq_u32 s11, 14
        s_cbranch_scc0 .Lnext14
        s_mul_i32 s14, s10, 210
        s_mul_i32 s14, s14, s12
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        v_mov_b32 v6, 0
        s_mov_b32 s26, 0x000f000f
        s_mov_b32 s27, 0x00f000f0
        s_mov_b32 s28, 0xe420e420
        s_mov_b32 s29, 0xd600d600
        s_mov_b32 s30, 0x00300030
        s_mov_b32 s31, 0x03000300
        s_mov_b32 s32, 0xe480e480
        v_mov_b32 v44, 0x80000000
        v_lshrrev_b32 v7, 4, v0
        v_mul_u32_u24 v7, 0x00010001, v7
        v_add_u32 v45, 0x0c020c00, v7
        v_add_u32 v46, 0x0c060c04, v7
        global_load_ubyte v24, v0, s[4:5]
        global_load_ubyte v25, v0, s[4:5] offset:32
        global_load_ubyte v26, v0, s[4:5] offset:64
        global_load_ubyte v27, v0, s[4:5] offset:96
        global_load_ubyte v28, v0, s[4:5] offset:128
        global_load_ubyte v29, v0, s[4:5] offset:160
        global_load_dwordx4 v[30:33], v6, s[4:5] offset:192
        global_load_ushort v34, v6, s[4:5] offset:208
        global_load_dword v16, v2, s[6:7]
        global_load_dword v17, v2, s[6:7] offset:128
        global_load_dword v18, v2, s[6:7] offset:256
        global_load_dword v19, v2, s[6:7] offset:384
        global_load_dword v20, v2, s[6:7] offset:512
        global_load_dword v21, v2, s[6:7] offset:640
        global_load_dword v22, v2, s[6:7] offset:768
        global_load_dword v23, v2, s[6:7] offset:896
.Lblock14:
        s_sub_u32 s10, s10, 1
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Llast14
        s_add_u32 s4, s4, 210
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 1024
        s_addc_u32 s7, s7, 0
        s_wait_loadcnt 0x8
        v_lshl_or_b32 v7, v25, 16, v24
        v_mul_u32_u24 v8, 0x00040010, v28
        v_and_or_b32 v9, v8, s30, 0x64006400
        v_and_or_b32 v35, v7, s26, v9
        v_pk_add_f16 v35, v35, s28
        v_and_or_b32 v9, v8, s31, 0x54005400
        v_and_or_b32 v36, v7, s27, v9
        v_pk_add_f16 v36, v36, s29
        v_perm_b32 v39, v31, v30, v45
        v_xor_b32 v39, 0x64806480, v39
        v_pk_add_f16 v39, v39, s32
        v_perm_b32 v40, v31, v30, v46
        v_xor_b32 v40, 0x64806480, v40
        v_pk_add_f16 v40, v40, s32
        v_lshl_or_b32 v7, v27, 16, v26
        v_mul_u32_u24 v8, 0x00040010, v29
        v_and_or_b32 v9, v8, s30, 0x64006400
        v_and_or_b32 v37, v7, s26, v9
        v_pk_add_f16 v37, v37, s28
        v_and_or_b32 v9, v8, s31, 0x54005400
        v_and_or_b32 v38, v7, s27, v9
        v_pk_add_f16 v38, v38, s29
        v_perm_b32 v41, v33, v32, v45
        v_xor_b32 v41, 0x64806480, v41
        v_pk_add_f16 v41, v41, s32
        v_perm_b32 v42, v33, v32, v46
        v_xor_b32 v42, 0x64806480, v42
        v_pk_add_f16 v42, v42, s32
        v_cvt_f32_f16 v43, v34
        global_load_ubyte v24, v0, s[4:5]
        global_load_ubyte v25, v0, s[4:5] offset:32
        global_load_ubyte v26, v0, s[4:5] offset:64
        global_load_ubyte v27, v0, s[4:5] offset:96
        global_load_ubyte v28, v0, s[4:5] offset:128
        global_load_ubyte v29, v0, s[4:5] offset:160
        global_load_dwordx4 v[30:33], v6, s[4:5] offset:192
        global_load_ushort v34, v6, s[4:5] offset:208
        v_fma_mix_f32 v10, v39, v43, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v35, v10, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xf
        v_fmac_f32 v3, v10, v16
        global_load_dword v16, v2, s[6:7]
        v_fma_mix_f32 v10, v39, v43, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v35, v10, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xf
        v_fmac_f32 v3, v10, v17
        global_load_dword v17, v2, s[6:7] offset:128
        v_fma_mix_f32 v10, v40, v43, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v36, v10, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xf
        v_fmac_f32 v3, v10, v18
        global_load_dword v18, v2, s[6:7] offset:256
        v_fma_mix_f32 v10, v40, v43, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v36, v10, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xf
        v_fmac_f32 v3, v10, v19
        global_load_dword v19, v2, s[6:7] offset:384
        v_fma_mix_f32 v10, v41, v43, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v37, v10, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xf
        v_fmac_f32 v3, v10, v20
        global_load_dword v20, v2, s[6:7] offset:512
        v_fma_mix_f32 v10, v41, v43, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v37, v10, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xf
        v_fmac_f32 v3, v10, v21
        global_load_dword v21, v2, s[6:7] offset:640
        v_fma_mix_f32 v10, v42, v43, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v38, v10, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xf
        v_fmac_f32 v3, v10, v22
        global_load_dword v22, v2, s[6:7] offset:768
        v_fma_mix_f32 v10, v42, v43, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v38, v10, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0xf
        v_fmac_f32 v3, v10, v23
        global_load_dword v23, v2, s[6:7] offset:896
        s_branch .Lblock14
.Llast14:
        s_wait_loadcnt 0x8
        v_lshl_or_b32 v7, v25, 16, v24
        v_mul_u32_u24 v8, 0x00040010, v28
        v_and_or_b32 v9, v8, s30, 0x64006400
        v_and_or_b32 v35, v7, s26, v9
        v_pk_add_f16 v35, v35, s28
        v_and_or_b32 v9, v8, s31, 0x54005400
        v_and_or_b32 v36, v7, s27, v9
        v_pk_add_f16 v36, v36, s29
        v_perm_b32 v39, v31, v30, v45
        v_xor_b32 v39, 0x64806480, v39
        v_pk_add_f16 v39, v39, s32
        v_perm_b32 v40, v31, v30, v46
        v_xor_b32 v40, 0x64806480, v40
        v_pk_add_f16 v40, v40, s32
        v_lshl_or_b32 v7, v27, 16, v26
        v_mul_u32_u24 v8, 0x00040010, v29
        v_and_or_b32 v9, v8, s30, 0x64006400
        v_and_or_b32 v37, v7, s26, v9
        v_pk_add_f16 v37, v37, s28
        v_and_or_b32 v9, v8, s31, 0x54005400
        v_and_or_b32 v38, v7, s27, v9
        v_pk_add_f16 v38, v38, s29
        v_perm_b32 v41, v33, v32, v45
        v_xor_b32 v41, 0x64806480, v41
        v_pk_add_f16 v41, v41, s32
        v_perm_b32 v42, v33, v32, v46
        v_xor_b32 v42, 0x64806480, v42
        v_pk_add_f16 v42, v42, s32
        v_cvt_f32_f16 v43, v34
        v_fma_mix_f32 v10, v39, v43, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v35, v10, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x7
        v_fmac_f32 v3, v10, v16
        v_fma_mix_f32 v10, v39, v43, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v35, v10, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x6
        v_fmac_f32 v3, v10, v17
        v_fma_mix_f32 v10, v40, v43, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v36, v10, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x5
        v_fmac_f32 v3, v10, v18
        v_fma_mix_f32 v10, v40, v43, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v36, v10, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x4
        v_fmac_f32 v3, v10, v19
        v_fma_mix_f32 v10, v41, v43, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v37, v10, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x3
        v_fmac_f32 v3, v10, v20
        v_fma_mix_f32 v10, v41, v43, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v37, v10, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x2
        v_fmac_f32 v3, v10, v21
        v_fma_mix_f32 v10, v42, v43, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v38, v10, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x1
        v_fmac_f32 v3, v10, v22
        v_fma_mix_f32 v10, v42, v43, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v38, v10, v44 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v3, v10, v23
        s_branch .Lreduce
.Lnext14:
        s_cmp_eq_u32 s11, 16
        s_cbranch_scc0 .Lskip16
        s_mov_b32 s18, 66
        s_branch .Lindexed
.Lskip16:
        s_cmp_eq_u32 s11, 17
        s_cbranch_scc0 .Lskip17
        s_mov_b32 s18, 74
        s_branch .Lindexed
.Lskip17:
        s_cmp_eq_u32 s11, 18
        s_cbranch_scc0 .Lskip18
        s_mov_b32 s18, 98
        s_branch .Lindexed
.Lskip18:
        s_cmp_eq_u32 s11, 19
        s_cbranch_scc0 .Lskip19
        s_mov_b32 s18, 50
        s_branch .Lindexed
.Lskip19:
        s_cmp_eq_u32 s11, 21
        s_cbranch_scc0 .Lskip21
        s_mov_b32 s18, 110
        s_branch .Lindexed
.Lskip21:
        s_cmp_eq_u32 s11, 22
        s_cbranch_scc0 .Lskip22
        s_mov_b32 s18, 82
        s_branch .Lindexed
.Lskip22:
        s_cmp_eq_u32 s11, 23
        s_cbranch_scc0 .Lskip23
        s_mov_b32 s18, 136
        s_branch .Lindexed
.Lskip23:
        s_branch .Ldone
.Lindexed:
        s_load_dwordx2 s[20:21], s[0:1], 0x20
        s_sub_u32 s19, s18, 1
        s_mul_i32 s14, s10, s18
        s_mul_i32 s14, s14, s12
        v_mov_b32 v14, s14
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
.Lkblock:
        s_mov_b32 s15, 8
        v_lshlrev_b32 v15, 4, v0
        global_load_ushort v11, v14, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_f16_e32 v11, v11
.Lsub:
        global_load_dwordx4 v[4:7], v15, s[20:21]
        global_load_dword v13, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_bfe_u32 v16, v4, 3, 8
        v_add_u32 v17, 1, v16
        v_min_u32 v17, s19, v17
        v_add_u32 v16, v14, v16
        v_add_u32 v17, v14, v17
        global_load_ubyte v18, v16, s[4:5]
        global_load_ubyte v19, v17, s[4:5]
        v_bfe_u32 v20, v4, 0, 3
        v_bfe_u32 v21, v4, 11, 4
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v19, 8, v19
        v_or_b32 v18, v18, v19
        v_bfe_u32 v18, v18, v20, v21
        v_mov_b32 v8, v18
        v_mov_b32 v22, v21
        v_bfe_u32 v16, v4, 19, 8
        v_add_u32 v17, 1, v16
        v_min_u32 v17, s19, v17
        v_add_u32 v16, v14, v16
        v_add_u32 v17, v14, v17
        global_load_ubyte v18, v16, s[4:5]
        global_load_ubyte v19, v17, s[4:5]
        v_bfe_u32 v20, v4, 16, 3
        v_bfe_u32 v21, v4, 27, 4
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v19, 8, v19
        v_or_b32 v18, v18, v19
        v_bfe_u32 v18, v18, v20, v21
        v_lshlrev_b32 v18, v22, v18
        v_or_b32 v8, v8, v18
        v_bfe_u32 v16, v5, 3, 8
        v_add_u32 v17, 1, v16
        v_min_u32 v17, s19, v17
        v_add_u32 v16, v14, v16
        v_add_u32 v17, v14, v17
        global_load_ubyte v18, v16, s[4:5]
        global_load_ubyte v19, v17, s[4:5]
        v_bfe_u32 v20, v5, 0, 3
        v_bfe_u32 v21, v5, 11, 4
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v19, 8, v19
        v_or_b32 v18, v18, v19
        v_bfe_u32 v18, v18, v20, v21
        v_mov_b32 v9, v18
        v_mov_b32 v22, v21
        v_bfe_u32 v16, v5, 19, 8
        v_add_u32 v17, 1, v16
        v_min_u32 v17, s19, v17
        v_add_u32 v16, v14, v16
        v_add_u32 v17, v14, v17
        global_load_ubyte v18, v16, s[4:5]
        global_load_ubyte v19, v17, s[4:5]
        v_bfe_u32 v20, v5, 16, 3
        v_bfe_u32 v21, v5, 27, 4
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v19, 8, v19
        v_or_b32 v18, v18, v19
        v_bfe_u32 v18, v18, v20, v21
        v_lshlrev_b32 v18, v22, v18
        v_or_b32 v9, v9, v18
        v_bfe_u32 v16, v6, 3, 8
        v_add_u32 v17, 1, v16
        v_min_u32 v17, s19, v17
        v_add_u32 v16, v14, v16
        v_add_u32 v17, v14, v17
        global_load_ubyte v18, v16, s[4:5]
        global_load_ubyte v19, v17, s[4:5]
        v_bfe_u32 v20, v6, 0, 3
        v_bfe_u32 v21, v6, 11, 4
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v19, 8, v19
        v_or_b32 v18, v18, v19
        v_bfe_u32 v18, v18, v20, v21
        v_mov_b32 v10, v18
        v_mov_b32 v22, v21
        v_bfe_u32 v16, v6, 19, 8
        v_add_u32 v17, 1, v16
        v_min_u32 v17, s19, v17
        v_add_u32 v16, v14, v16
        v_add_u32 v17, v14, v17
        global_load_ubyte v18, v16, s[4:5]
        global_load_ubyte v19, v17, s[4:5]
        v_bfe_u32 v20, v6, 16, 3
        v_bfe_u32 v21, v6, 27, 4
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v19, 8, v19
        v_or_b32 v18, v18, v19
        v_bfe_u32 v18, v18, v20, v21
        v_lshlrev_b32 v18, v22, v18
        v_or_b32 v10, v10, v18
        s_cmp_lg_u32 s11, 23
        s_cbranch_scc1 .Lgrid
        v_add_u32 v8, 4224, v8
        global_load_sbyte v8, v8, s[20:21]
        v_add_u32 v9, -32, v9
        s_wait_loadcnt 0x0
        v_cvt_f32_i32 v9, v9
        v_cvt_f32_i32 v8, v8
        v_mul_f32 v9, v11, v9
        v_mul_f32 v8, v9, v8
        s_branch .Lacc
.Lgrid:
        s_cmp_eq_u32 s11, 18
        s_cselect_b32 s22, 2, 3
        s_cmp_eq_u32 s11, 21
        s_cselect_b32 s22, 2, s22
        v_lshlrev_b32 v8, s22, v8
        v_and_b32 v16, 255, v7
        v_add_u32 v8, v16, v8
        v_add_u32 v8, 4224, v8
        global_load_ubyte v8, v8, s[20:21]
        v_add_u32 v9, v9, v9
        v_add_u32 v9, 1, v9
        v_cvt_f32_i32 v9, v9
        v_mul_f32 v9, v11, v9
        s_cmp_gt_u32 s11, 18
        s_cbranch_scc1 .Lliteral
        v_add_u32 v10, 4096, v10
        global_load_ubyte v10, v10, s[20:21]
        v_lshrrev_b32 v7, 8, v7
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_bfe_u32 v10, v10, v7, 1
.Lliteral:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 31, v10
        s_cmp_lg_u32 s11, 19
        s_cbranch_scc1 .Lsign
        v_bfe_i32 v8, v8, 0, 8
        v_cvt_f32_i32 v8, v8
        v_or_b32 v10, 0x3e000000, v10
        v_add_f32 v8, v8, v10
        s_branch .Lapply
.Lsign:
        s_cmp_eq_u32 s11, 18
        s_mov_b32 s23, 0x3e000000
        s_cselect_b32 s23, 0x3e800000, s23
        s_cmp_eq_u32 s11, 21
        s_cselect_b32 s23, 0x3f800000, s23
        v_or_b32 v10, s23, v10
        v_cvt_f32_i32 v8, v8
        v_mul_f32 v8, v8, v10
.Lapply:
        v_mul_f32 v8, v9, v8
.Lacc:
        v_fma_f32 v3, v8, v13, v3
        v_add_u32 v2, 128, v2
        v_add_u32 v15, 512, v15
        s_sub_u32 s15, s15, 1
        s_cmp_lg_u32 s15, 0
        s_cbranch_scc1 .Lsub
        v_add_u32 v14, s18, v14
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lkblock
.Lreduce:
        v_permlanex16_b32 v9, v3, s16, s17
        v_add_f32 v3, v3, v9
        v_add_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v3, v3, v3 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v3, v3, v3 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, 1
        s_cmp_eq_u32 s24, 0
        s_cbranch_scc1 .Lstore
        v_mov_b32 v4, 0
        v_maximum_f32 v3, v3, v4
        v_mul_f32 v5, 0x3d800000, v3
        v_mul_f32 v8, 0xc038aa3b, v5
        v_exp_f32 v8, v8
        v_mul_f32 v6, v5, v5
        v_mov_b32 v7, 0x3cb327a4
        v_fma_f32 v7, v7, v6, 0xbd5d0dd1
        v_sub_f32 v9, 1.0, v8
        v_add_f32 v10, 1.0, v8
        v_rcp_f32 v10, v10
        v_fma_f32 v7, v7, v6, 0x3e088889
        v_fma_f32 v7, v7, v6, 0xbeaaaaab
        v_fma_f32 v7, v7, v6, 1.0
        v_mul_f32 v7, v7, v5
        v_mul_f32 v11, v9, v10
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v5
        v_cndmask_b32 v3, v11, v7, vcc_lo
        v_mul_f32 v3, 0x41800000, v3
        v_mul_f32 v3, v3, v3
.Lstore:
        global_store_dword v1, v3, s[8:9]
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
