// =============================================================================
// File: bf16_gemm_f16_t16_gfx1201_v1.s
// Description: gfx1201 BF16 matrix product on half-precision WMMA. Each BF16 value is widened to single precision by a shift, multiplied by 2^16 and narrowed to half precision; the accumulators are multiplied by 2^-16 before they are stored.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj bf16_gemm_f16_t16_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s25, s[0:1], 0x78
        // the mirror and the tokens it takes (TF-P02-095 S22; zero for none)
        s_load_dwordx2 s[34:35], s[0:1], 0x70
        s_load_dword s33, s[0:1], 0x6c
        s_load_dwordx2 s[38:39], s[0:1], 0x80
        // the widening's scale, 2^k's bits (zero for 2^16)
        s_load_dword s22, s[0:1], 0xb8
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        // the contraction's slices: the low bits of the identifier name the slice
        s_lshl_b32 s40, 1, s38
        s_add_i32 s40, s40, -1
        s_and_b32 s41, ttmp9, s40
        s_lshr_b32 s14, ttmp9, s38
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 128
        s_lshl_b32 s19, s15, 4
        // A shift of zero is row-major and anything else is a group stride with an offset
        // inside it, exactly as for the other resident products.
        s_mul_i32 s18, s10, 512
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 512, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        // 2^k (2^16 where the word is zero) and 2^-k
        s_cmp_eq_u32 s22, 0
        s_cselect_b32 s22, 0x47800000, s22
        s_sub_u32 s23, 0x7f000000, s22
        v_and_b32 v90, 7, v2
        v_mul_u32_u24 v88, 16, v90
        v_add_u32 v88, s17, v88
        v_lshrrev_b32 v89, 3, v2
        v_mul_u32_u24 v89, 16, v89
        v_add_u32 v89, s19, v89
        // this lane's half of every group: two hundred and fifty-six bytes a half
        v_lshlrev_b32 v91, 8, v4
        v_add_u32 v90, v88, v3
        v_lshrrev_b32 v94, s25, v90
        v_mul_lo_u32 v84, s18, v94
        v_and_b32 v94, s27, v90
        v_mul_u32_u24 v94, 512, v94
        v_add_u32 v84, v94, v84
        v_add_u32 v85, v91, v84
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v92, 4, v1
        v_lshrrev_b32 v93, 4, v89
        v_add_u32 v90, 0, v93
        v_mul_lo_u32 v86, s20, v90
        v_add_u32 v86, v92, v86
        v_add_u32 v87, 0x1000, v86
        v_mov_b32 v76, 0
        v_mov_b32 v77, 0
        v_mov_b32 v78, 0
        v_mov_b32 v79, 0
        v_mov_b32 v80, 0
        v_mov_b32 v81, 0
        v_mov_b32 v82, 0
        v_mov_b32 v83, 0
        s_lshr_b32 s42, s10, s38
        s_mul_i32 s43, s41, s42
        s_mul_i32 s40, s43, s26
        s_add_u32 s6, s6, s40
        s_addc_u32 s7, s7, 0
        s_mul_i32 s40, s43, 8192
        s_add_u32 s8, s8, s40
        s_addc_u32 s9, s9, 0
        s_mul_i32 s40, s41, s39
        s_add_u32 s4, s4, s40
        s_addc_u32 s5, s5, 0
        s_mov_b32 s10, s42
        s_mov_b32 s21, 0
.Lsuperblock:
        // two half blocks of eight groups
        global_load_dwordx4 v[8:11], v85, s[6:7] offset:0
        global_load_dwordx4 v[12:15], v85, s[6:7] offset:16
        global_load_dwordx4 v[16:19], v85, s[6:7] offset:32
        global_load_dwordx4 v[20:23], v85, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v85, s[6:7] offset:64
        global_load_dwordx4 v[28:31], v85, s[6:7] offset:80
        global_load_dwordx4 v[32:35], v85, s[6:7] offset:96
        global_load_dwordx4 v[36:39], v85, s[6:7] offset:112
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v86, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v86, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v86, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v86, s[8:9] offset:1536
        global_load_dwordx4 v[60:63], v86, s[8:9] offset:2048
        global_load_dwordx4 v[64:67], v86, s[8:9] offset:2560
        global_load_dwordx4 v[68:71], v86, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v86, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v8
        v_and_b32 v95, 0xffff0000, v8
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v9
        v_and_b32 v95, 0xffff0000, v9
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v10
        v_and_b32 v95, 0xffff0000, v10
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v11
        v_and_b32 v95, 0xffff0000, v11
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[44:47], v[76:83]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v12
        v_and_b32 v95, 0xffff0000, v12
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v13
        v_and_b32 v95, 0xffff0000, v13
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v14
        v_and_b32 v95, 0xffff0000, v14
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v15
        v_and_b32 v95, 0xffff0000, v15
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[48:51], v[76:83]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v16
        v_and_b32 v95, 0xffff0000, v16
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v17
        v_and_b32 v95, 0xffff0000, v17
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v18
        v_and_b32 v95, 0xffff0000, v18
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v19
        v_and_b32 v95, 0xffff0000, v19
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[52:55], v[76:83]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v20
        v_and_b32 v95, 0xffff0000, v20
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v21
        v_and_b32 v95, 0xffff0000, v21
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v22
        v_and_b32 v95, 0xffff0000, v22
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v23
        v_and_b32 v95, 0xffff0000, v23
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[56:59], v[76:83]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v24
        v_and_b32 v95, 0xffff0000, v24
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v25
        v_and_b32 v95, 0xffff0000, v25
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v26
        v_and_b32 v95, 0xffff0000, v26
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v27
        v_and_b32 v95, 0xffff0000, v27
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[60:63], v[76:83]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v28
        v_and_b32 v95, 0xffff0000, v28
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v29
        v_and_b32 v95, 0xffff0000, v29
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v30
        v_and_b32 v95, 0xffff0000, v30
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v31
        v_and_b32 v95, 0xffff0000, v31
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[64:67], v[76:83]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v32
        v_and_b32 v95, 0xffff0000, v32
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v33
        v_and_b32 v95, 0xffff0000, v33
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v34
        v_and_b32 v95, 0xffff0000, v34
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v35
        v_and_b32 v95, 0xffff0000, v35
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[68:71], v[76:83]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v36
        v_and_b32 v95, 0xffff0000, v36
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v37
        v_and_b32 v95, 0xffff0000, v37
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v38
        v_and_b32 v95, 0xffff0000, v38
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v39
        v_and_b32 v95, 0xffff0000, v39
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[72:75], v[76:83]
        global_load_dwordx4 v[8:11], v85, s[6:7] offset:128
        global_load_dwordx4 v[12:15], v85, s[6:7] offset:144
        global_load_dwordx4 v[16:19], v85, s[6:7] offset:160
        global_load_dwordx4 v[20:23], v85, s[6:7] offset:176
        global_load_dwordx4 v[24:27], v85, s[6:7] offset:192
        global_load_dwordx4 v[28:31], v85, s[6:7] offset:208
        global_load_dwordx4 v[32:35], v85, s[6:7] offset:224
        global_load_dwordx4 v[36:39], v85, s[6:7] offset:240
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v87, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v87, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v87, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v87, s[8:9] offset:1536
        global_load_dwordx4 v[60:63], v87, s[8:9] offset:2048
        global_load_dwordx4 v[64:67], v87, s[8:9] offset:2560
        global_load_dwordx4 v[68:71], v87, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v87, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v8
        v_and_b32 v95, 0xffff0000, v8
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v9
        v_and_b32 v95, 0xffff0000, v9
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v10
        v_and_b32 v95, 0xffff0000, v10
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v11
        v_and_b32 v95, 0xffff0000, v11
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[44:47], v[76:83]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v12
        v_and_b32 v95, 0xffff0000, v12
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v13
        v_and_b32 v95, 0xffff0000, v13
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v14
        v_and_b32 v95, 0xffff0000, v14
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v15
        v_and_b32 v95, 0xffff0000, v15
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[48:51], v[76:83]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v16
        v_and_b32 v95, 0xffff0000, v16
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v17
        v_and_b32 v95, 0xffff0000, v17
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v18
        v_and_b32 v95, 0xffff0000, v18
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v19
        v_and_b32 v95, 0xffff0000, v19
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[52:55], v[76:83]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v20
        v_and_b32 v95, 0xffff0000, v20
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v21
        v_and_b32 v95, 0xffff0000, v21
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v22
        v_and_b32 v95, 0xffff0000, v22
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v23
        v_and_b32 v95, 0xffff0000, v23
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[56:59], v[76:83]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v24
        v_and_b32 v95, 0xffff0000, v24
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v25
        v_and_b32 v95, 0xffff0000, v25
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v26
        v_and_b32 v95, 0xffff0000, v26
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v27
        v_and_b32 v95, 0xffff0000, v27
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[60:63], v[76:83]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v28
        v_and_b32 v95, 0xffff0000, v28
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v29
        v_and_b32 v95, 0xffff0000, v29
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v30
        v_and_b32 v95, 0xffff0000, v30
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v31
        v_and_b32 v95, 0xffff0000, v31
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[64:67], v[76:83]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v32
        v_and_b32 v95, 0xffff0000, v32
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v33
        v_and_b32 v95, 0xffff0000, v33
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v34
        v_and_b32 v95, 0xffff0000, v34
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v35
        v_and_b32 v95, 0xffff0000, v35
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[68:71], v[76:83]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v94, 16, v36
        v_and_b32 v95, 0xffff0000, v36
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v40, v94, v95
        v_lshlrev_b32 v94, 16, v37
        v_and_b32 v95, 0xffff0000, v37
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v41, v94, v95
        v_lshlrev_b32 v94, 16, v38
        v_and_b32 v95, 0xffff0000, v38
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v42, v94, v95
        v_lshlrev_b32 v94, 16, v39
        v_and_b32 v95, 0xffff0000, v39
        v_mul_f32 v94, s22, v94
        v_mul_f32 v95, s22, v95
        v_cvt_pk_rtz_f16_f32 v43, v94, v95
        v_wmma_f32_16x16x16_f16 v[76:83], v[40:43], v[72:75], v[76:83]
        v_add_u32 v84, s26, v84
        v_add_u32 v85, s26, v85
        v_add_u32 v86, 8192, v86
        v_add_u32 v87, 8192, v87
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the 2^k the weights carried, taken back
        v_mul_f32 v76, s23, v76
        v_mul_f32 v77, s23, v77
        v_mul_f32 v78, s23, v78
        v_mul_f32 v79, s23, v79
        v_mul_f32 v80, s23, v80
        v_mul_f32 v81, s23, v81
        v_mul_f32 v82, s23, v82
        v_mul_f32 v83, s23, v83
        // the result, token major
        v_lshlrev_b32 v92, 3, v4
        v_add_u32 v90, v89, v3
        v_mul_lo_u32 v90, s11, v90
        v_add_u32 v91, v88, v92
        v_add_u32 v90, v91, v90
        v_lshlrev_b32 v90, 2, v90
        global_store_dwordx4 v90, v[76:79], s[4:5]
        global_store_dwordx4 v90, v[80:83], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror0
        v_add_u32 v91, v89, v3
        v_cmp_gt_u32 vcc_lo, s33, v91
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v90, v[76:79], s[34:35]
        global_store_dwordx4 v90, v[80:83], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
