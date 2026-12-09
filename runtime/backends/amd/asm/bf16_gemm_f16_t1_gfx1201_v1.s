// =============================================================================
// File: bf16_gemm_f16_t1_gfx1201_v1.s
// Description: gfx1201 BF16 matrix product on half-precision WMMA. Each BF16 value is widened to single precision by a shift, multiplied by 2^16 and narrowed to half precision; the accumulators are multiplied by 2^-16 before they are stored.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj bf16_gemm_f16_t1_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s25, s[0:1], 0x78
        // the mirror and the tokens it takes (TF-P02-095 S22; zero for none)
        s_load_dwordx2 s[34:35], s[0:1], 0x70
        s_load_dword s33, s[0:1], 0x6c
        s_load_dwordx2 s[38:39], s[0:1], 0x80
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
        // one token tile: every workgroup a row group; s13 is the flat rows less one
        // (FLAT_ROWS_ARGUMENT), zero for the single token
        s_mov_b32 s15, 0
        s_mov_b32 s16, s14
        s_mul_i32 s17, s16, 32
        s_lshl_b32 s19, s15, 4
        // A shift of zero is row-major and anything else is a group stride with an offset
        // inside it, exactly as for the other resident products.
        s_mul_i32 s18, s10, 512
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 512, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        // 2^16 and 2^-16
        s_mov_b32 s22, 0x47800000
        s_mov_b32 s23, 0x37800000
        v_and_b32 v66, 1, v2
        v_mul_u32_u24 v64, 16, v66
        v_add_u32 v64, s17, v64
        v_lshrrev_b32 v65, 1, v2
        v_mul_u32_u24 v65, 16, v65
        v_add_u32 v65, s19, v65
        // this lane's half of every group: two hundred and fifty-six bytes a half
        v_lshlrev_b32 v67, 8, v4
        v_add_u32 v66, v64, v3
        v_lshrrev_b32 v70, s25, v66
        v_mul_lo_u32 v60, s18, v70
        v_and_b32 v70, s27, v66
        v_mul_u32_u24 v70, 512, v70
        v_add_u32 v60, v70, v60
        v_add_u32 v61, v67, v60
        // Each row held once: the lane term is which half of the contraction step this
        // lane carries, its column's row the lane's, the last row standing for the
        // columns past the rows (their sums are never written).
        s_mul_i32 s24, s10, 512
        v_min_u32 v69, s13, v3
        v_mul_lo_u32 v62, s24, v69
        v_lshlrev_b32 v68, 4, v4
        v_add_u32 v62, v62, v68
        v_add_u32 v63, 256, v62
        v_mov_b32 v52, 0
        v_mov_b32 v53, 0
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        v_mov_b32 v56, 0
        v_mov_b32 v57, 0
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        s_lshr_b32 s42, s10, s38
        s_mul_i32 s43, s41, s42
        s_mul_i32 s40, s43, s26
        s_add_u32 s6, s6, s40
        s_addc_u32 s7, s7, 0
        s_mul_i32 s40, s43, 512
        s_add_u32 s8, s8, s40
        s_addc_u32 s9, s9, 0
        s_mul_i32 s40, s41, s39
        s_add_u32 s4, s4, s40
        s_addc_u32 s5, s5, 0
        s_mov_b32 s10, s42
        s_mov_b32 s21, 0
.Lsuperblock:
        // two half blocks of eight groups
        global_load_dwordx4 v[8:11], v61, s[6:7] offset:0
        global_load_dwordx4 v[12:15], v61, s[6:7] offset:16
        global_load_dwordx4 v[16:19], v61, s[6:7] offset:32
        global_load_dwordx4 v[20:23], v61, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v61, s[6:7] offset:64
        global_load_dwordx4 v[28:31], v61, s[6:7] offset:80
        global_load_dwordx4 v[32:35], v61, s[6:7] offset:96
        global_load_dwordx4 v[36:39], v61, s[6:7] offset:112
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v62, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v62, s[8:9] offset:32
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v8
        v_and_b32 v71, 0xffff0000, v8
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v9
        v_and_b32 v71, 0xffff0000, v9
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v10
        v_and_b32 v71, 0xffff0000, v10
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v11
        v_and_b32 v71, 0xffff0000, v11
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[44:47], v[52:59]
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v12
        v_and_b32 v71, 0xffff0000, v12
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v13
        v_and_b32 v71, 0xffff0000, v13
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v14
        v_and_b32 v71, 0xffff0000, v14
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v15
        v_and_b32 v71, 0xffff0000, v15
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[48:51], v[52:59]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v62, s[8:9] offset:64
        global_load_dwordx4 v[48:51], v62, s[8:9] offset:96
        s_wait_loadcnt 0x0
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v16
        v_and_b32 v71, 0xffff0000, v16
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v17
        v_and_b32 v71, 0xffff0000, v17
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v18
        v_and_b32 v71, 0xffff0000, v18
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v19
        v_and_b32 v71, 0xffff0000, v19
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[44:47], v[52:59]
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v20
        v_and_b32 v71, 0xffff0000, v20
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v21
        v_and_b32 v71, 0xffff0000, v21
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v22
        v_and_b32 v71, 0xffff0000, v22
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v23
        v_and_b32 v71, 0xffff0000, v23
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[48:51], v[52:59]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v62, s[8:9] offset:128
        global_load_dwordx4 v[48:51], v62, s[8:9] offset:160
        s_wait_loadcnt 0x0
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v24
        v_and_b32 v71, 0xffff0000, v24
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v25
        v_and_b32 v71, 0xffff0000, v25
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v26
        v_and_b32 v71, 0xffff0000, v26
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v27
        v_and_b32 v71, 0xffff0000, v27
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[44:47], v[52:59]
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v28
        v_and_b32 v71, 0xffff0000, v28
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v29
        v_and_b32 v71, 0xffff0000, v29
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v30
        v_and_b32 v71, 0xffff0000, v30
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v31
        v_and_b32 v71, 0xffff0000, v31
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[48:51], v[52:59]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v62, s[8:9] offset:192
        global_load_dwordx4 v[48:51], v62, s[8:9] offset:224
        s_wait_loadcnt 0x0
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v32
        v_and_b32 v71, 0xffff0000, v32
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v33
        v_and_b32 v71, 0xffff0000, v33
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v34
        v_and_b32 v71, 0xffff0000, v34
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v35
        v_and_b32 v71, 0xffff0000, v35
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[44:47], v[52:59]
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v36
        v_and_b32 v71, 0xffff0000, v36
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v37
        v_and_b32 v71, 0xffff0000, v37
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v38
        v_and_b32 v71, 0xffff0000, v38
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v39
        v_and_b32 v71, 0xffff0000, v39
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[48:51], v[52:59]
        global_load_dwordx4 v[8:11], v61, s[6:7] offset:128
        global_load_dwordx4 v[12:15], v61, s[6:7] offset:144
        global_load_dwordx4 v[16:19], v61, s[6:7] offset:160
        global_load_dwordx4 v[20:23], v61, s[6:7] offset:176
        global_load_dwordx4 v[24:27], v61, s[6:7] offset:192
        global_load_dwordx4 v[28:31], v61, s[6:7] offset:208
        global_load_dwordx4 v[32:35], v61, s[6:7] offset:224
        global_load_dwordx4 v[36:39], v61, s[6:7] offset:240
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v63, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v63, s[8:9] offset:32
        s_wait_loadcnt 0x0
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v8
        v_and_b32 v71, 0xffff0000, v8
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v9
        v_and_b32 v71, 0xffff0000, v9
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v10
        v_and_b32 v71, 0xffff0000, v10
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v11
        v_and_b32 v71, 0xffff0000, v11
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[44:47], v[52:59]
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v12
        v_and_b32 v71, 0xffff0000, v12
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v13
        v_and_b32 v71, 0xffff0000, v13
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v14
        v_and_b32 v71, 0xffff0000, v14
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v15
        v_and_b32 v71, 0xffff0000, v15
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[48:51], v[52:59]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v63, s[8:9] offset:64
        global_load_dwordx4 v[48:51], v63, s[8:9] offset:96
        s_wait_loadcnt 0x0
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v16
        v_and_b32 v71, 0xffff0000, v16
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v17
        v_and_b32 v71, 0xffff0000, v17
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v18
        v_and_b32 v71, 0xffff0000, v18
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v19
        v_and_b32 v71, 0xffff0000, v19
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[44:47], v[52:59]
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v20
        v_and_b32 v71, 0xffff0000, v20
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v21
        v_and_b32 v71, 0xffff0000, v21
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v22
        v_and_b32 v71, 0xffff0000, v22
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v23
        v_and_b32 v71, 0xffff0000, v23
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[48:51], v[52:59]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v63, s[8:9] offset:128
        global_load_dwordx4 v[48:51], v63, s[8:9] offset:160
        s_wait_loadcnt 0x0
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v24
        v_and_b32 v71, 0xffff0000, v24
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v25
        v_and_b32 v71, 0xffff0000, v25
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v26
        v_and_b32 v71, 0xffff0000, v26
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v27
        v_and_b32 v71, 0xffff0000, v27
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[44:47], v[52:59]
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v28
        v_and_b32 v71, 0xffff0000, v28
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v29
        v_and_b32 v71, 0xffff0000, v29
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v30
        v_and_b32 v71, 0xffff0000, v30
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v31
        v_and_b32 v71, 0xffff0000, v31
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[48:51], v[52:59]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v63, s[8:9] offset:192
        global_load_dwordx4 v[48:51], v63, s[8:9] offset:224
        s_wait_loadcnt 0x0
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v32
        v_and_b32 v71, 0xffff0000, v32
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v33
        v_and_b32 v71, 0xffff0000, v33
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v34
        v_and_b32 v71, 0xffff0000, v34
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v35
        v_and_b32 v71, 0xffff0000, v35
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[44:47], v[52:59]
        // each dword two BF16 values: widened, times 2^16, narrowed to a half pair
        v_lshlrev_b32 v70, 16, v36
        v_and_b32 v71, 0xffff0000, v36
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v40, v70, v71
        v_lshlrev_b32 v70, 16, v37
        v_and_b32 v71, 0xffff0000, v37
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v41, v70, v71
        v_lshlrev_b32 v70, 16, v38
        v_and_b32 v71, 0xffff0000, v38
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v42, v70, v71
        v_lshlrev_b32 v70, 16, v39
        v_and_b32 v71, 0xffff0000, v39
        v_mul_f32 v70, s22, v70
        v_mul_f32 v71, s22, v71
        v_cvt_pk_rtz_f16_f32 v43, v70, v71
        v_wmma_f32_16x16x16_f16 v[52:59], v[40:43], v[48:51], v[52:59]
        v_add_u32 v60, s26, v60
        v_add_u32 v61, s26, v61
        v_add_u32 v62, 512, v62
        v_add_u32 v63, 512, v63
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the 2^16 the weights carried, taken back
        v_mul_f32 v52, s23, v52
        v_mul_f32 v53, s23, v53
        v_mul_f32 v54, s23, v54
        v_mul_f32 v55, s23, v55
        v_mul_f32 v56, s23, v56
        v_mul_f32 v57, s23, v57
        v_mul_f32 v58, s23, v58
        v_mul_f32 v59, s23, v59
        // the result, token major
        // Only the columns of the rows are written: the columns past them answered the
        // last row again, and the buffer downstream holds the rows, not sixteen columns.
        v_cmp_ge_u32 vcc_lo, s13, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v68, 3, v4
        v_add_u32 v66, v65, v3
        v_mul_lo_u32 v66, s11, v66
        v_add_u32 v67, v64, v68
        v_add_u32 v66, v67, v66
        v_lshlrev_b32 v66, 2, v66
        global_store_dwordx4 v66, v[52:55], s[4:5]
        global_store_dwordx4 v66, v[56:59], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror0
        v_add_u32 v67, v65, v3
        v_cmp_gt_u32 vcc_lo, s33, v67
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v66, v[52:55], s[34:35]
        global_store_dwordx4 v66, v[56:59], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
