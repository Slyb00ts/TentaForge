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
        // 2^k (2^16 where the word is zero) and 2^-k
        s_cmp_eq_u32 s22, 0
        s_cselect_b32 s22, 0x47800000, s22
        s_sub_u32 s23, 0x7f000000, s22
        v_and_b32 v122, 1, v2
        v_mul_u32_u24 v120, 16, v122
        v_add_u32 v120, s17, v120
        v_lshrrev_b32 v121, 1, v2
        v_mul_u32_u24 v121, 16, v121
        v_add_u32 v121, s19, v121
        // this lane's half of every group: two hundred and fifty-six bytes a half
        v_lshlrev_b32 v123, 8, v4
        v_add_u32 v122, v120, v3
        v_lshrrev_b32 v126, s25, v122
        v_mul_lo_u32 v116, s18, v126
        v_and_b32 v126, s27, v122
        v_mul_u32_u24 v126, 512, v126
        v_add_u32 v116, v126, v116
        v_add_u32 v117, v123, v116
        // Each row held once: the lane term is which half of the contraction step this
        // lane carries, its column's row the lane's, the last row standing for the
        // columns past the rows (their sums are never written).
        s_mul_i32 s24, s10, 512
        v_min_u32 v125, s13, v3
        s_wait_alu 0xfffe
        v_mul_lo_u32 v118, s24, v125
        v_lshlrev_b32 v124, 4, v4
        v_add_u32 v118, v118, v124
        v_add_u32 v119, 256, v118
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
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
        global_load_dwordx4 v[40:43], v117, s[6:7] offset:128
        global_load_dwordx4 v[8:11], v117, s[6:7] offset:0
        global_load_dwordx4 v[44:47], v117, s[6:7] offset:144
        global_load_dwordx4 v[12:15], v117, s[6:7] offset:16
        global_load_dwordx4 v[48:51], v117, s[6:7] offset:160
        global_load_dwordx4 v[16:19], v117, s[6:7] offset:32
        global_load_dwordx4 v[52:55], v117, s[6:7] offset:176
        global_load_dwordx4 v[20:23], v117, s[6:7] offset:48
        global_load_dwordx4 v[56:59], v117, s[6:7] offset:192
        global_load_dwordx4 v[24:27], v117, s[6:7] offset:64
        global_load_dwordx4 v[60:63], v117, s[6:7] offset:208
        global_load_dwordx4 v[28:31], v117, s[6:7] offset:80
        global_load_dwordx4 v[64:67], v117, s[6:7] offset:224
        global_load_dwordx4 v[32:35], v117, s[6:7] offset:96
        global_load_dwordx4 v[68:71], v117, s[6:7] offset:240
        global_load_dwordx4 v[36:39], v117, s[6:7] offset:112
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[76:79], v118, s[8:9] offset:0
        global_load_dwordx4 v[80:83], v118, s[8:9] offset:32
        global_load_dwordx4 v[84:87], v118, s[8:9] offset:64
        global_load_dwordx4 v[88:91], v118, s[8:9] offset:96
        global_load_dwordx4 v[92:95], v118, s[8:9] offset:128
        global_load_dwordx4 v[96:99], v118, s[8:9] offset:160
        global_load_dwordx4 v[100:103], v118, s[8:9] offset:192
        global_load_dwordx4 v[104:107], v118, s[8:9] offset:224
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v8
        v_and_b32 v127, 0xffff0000, v8
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v9
        v_and_b32 v127, 0xffff0000, v9
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v10
        v_and_b32 v127, 0xffff0000, v10
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v11
        v_and_b32 v127, 0xffff0000, v11
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[76:79], v[108:115]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v12
        v_and_b32 v127, 0xffff0000, v12
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v13
        v_and_b32 v127, 0xffff0000, v13
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v14
        v_and_b32 v127, 0xffff0000, v14
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v15
        v_and_b32 v127, 0xffff0000, v15
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[80:83], v[108:115]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v16
        v_and_b32 v127, 0xffff0000, v16
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v17
        v_and_b32 v127, 0xffff0000, v17
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v18
        v_and_b32 v127, 0xffff0000, v18
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v19
        v_and_b32 v127, 0xffff0000, v19
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[84:87], v[108:115]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v20
        v_and_b32 v127, 0xffff0000, v20
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v21
        v_and_b32 v127, 0xffff0000, v21
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v22
        v_and_b32 v127, 0xffff0000, v22
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v23
        v_and_b32 v127, 0xffff0000, v23
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[88:91], v[108:115]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v24
        v_and_b32 v127, 0xffff0000, v24
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v25
        v_and_b32 v127, 0xffff0000, v25
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v26
        v_and_b32 v127, 0xffff0000, v26
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v27
        v_and_b32 v127, 0xffff0000, v27
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[92:95], v[108:115]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v28
        v_and_b32 v127, 0xffff0000, v28
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v29
        v_and_b32 v127, 0xffff0000, v29
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v30
        v_and_b32 v127, 0xffff0000, v30
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v31
        v_and_b32 v127, 0xffff0000, v31
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[96:99], v[108:115]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v32
        v_and_b32 v127, 0xffff0000, v32
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v33
        v_and_b32 v127, 0xffff0000, v33
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v34
        v_and_b32 v127, 0xffff0000, v34
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v35
        v_and_b32 v127, 0xffff0000, v35
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[100:103], v[108:115]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v36
        v_and_b32 v127, 0xffff0000, v36
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v37
        v_and_b32 v127, 0xffff0000, v37
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v38
        v_and_b32 v127, 0xffff0000, v38
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v39
        v_and_b32 v127, 0xffff0000, v39
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[104:107], v[108:115]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[76:79], v119, s[8:9] offset:0
        global_load_dwordx4 v[80:83], v119, s[8:9] offset:32
        global_load_dwordx4 v[84:87], v119, s[8:9] offset:64
        global_load_dwordx4 v[88:91], v119, s[8:9] offset:96
        global_load_dwordx4 v[92:95], v119, s[8:9] offset:128
        global_load_dwordx4 v[96:99], v119, s[8:9] offset:160
        global_load_dwordx4 v[100:103], v119, s[8:9] offset:192
        global_load_dwordx4 v[104:107], v119, s[8:9] offset:224
        s_wait_loadcnt 0x0
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v40
        v_and_b32 v127, 0xffff0000, v40
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v41
        v_and_b32 v127, 0xffff0000, v41
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v42
        v_and_b32 v127, 0xffff0000, v42
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v43
        v_and_b32 v127, 0xffff0000, v43
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[76:79], v[108:115]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v44
        v_and_b32 v127, 0xffff0000, v44
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v45
        v_and_b32 v127, 0xffff0000, v45
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v46
        v_and_b32 v127, 0xffff0000, v46
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v47
        v_and_b32 v127, 0xffff0000, v47
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[80:83], v[108:115]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v48
        v_and_b32 v127, 0xffff0000, v48
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v49
        v_and_b32 v127, 0xffff0000, v49
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v50
        v_and_b32 v127, 0xffff0000, v50
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v51
        v_and_b32 v127, 0xffff0000, v51
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[84:87], v[108:115]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v52
        v_and_b32 v127, 0xffff0000, v52
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v53
        v_and_b32 v127, 0xffff0000, v53
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v54
        v_and_b32 v127, 0xffff0000, v54
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v55
        v_and_b32 v127, 0xffff0000, v55
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[88:91], v[108:115]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v56
        v_and_b32 v127, 0xffff0000, v56
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v57
        v_and_b32 v127, 0xffff0000, v57
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v58
        v_and_b32 v127, 0xffff0000, v58
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v59
        v_and_b32 v127, 0xffff0000, v59
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[92:95], v[108:115]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v60
        v_and_b32 v127, 0xffff0000, v60
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v61
        v_and_b32 v127, 0xffff0000, v61
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v62
        v_and_b32 v127, 0xffff0000, v62
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v63
        v_and_b32 v127, 0xffff0000, v63
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[96:99], v[108:115]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v64
        v_and_b32 v127, 0xffff0000, v64
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v65
        v_and_b32 v127, 0xffff0000, v65
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v66
        v_and_b32 v127, 0xffff0000, v66
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v67
        v_and_b32 v127, 0xffff0000, v67
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[100:103], v[108:115]
        // each dword two BF16 values: widened, times 2^k, narrowed to a half pair
        v_lshlrev_b32 v126, 16, v68
        v_and_b32 v127, 0xffff0000, v68
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v72, v126, v127
        v_lshlrev_b32 v126, 16, v69
        v_and_b32 v127, 0xffff0000, v69
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v73, v126, v127
        v_lshlrev_b32 v126, 16, v70
        v_and_b32 v127, 0xffff0000, v70
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v74, v126, v127
        v_lshlrev_b32 v126, 16, v71
        v_and_b32 v127, 0xffff0000, v71
        v_mul_f32 v126, s22, v126
        v_mul_f32 v127, s22, v127
        v_cvt_pk_rtz_f16_f32 v75, v126, v127
        v_wmma_f32_16x16x16_f16 v[108:115], v[72:75], v[104:107], v[108:115]
        v_add_u32 v116, s26, v116
        v_add_u32 v117, s26, v117
        v_add_u32 v118, 512, v118
        v_add_u32 v119, 512, v119
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the 2^k the weights carried, taken back
        v_mul_f32 v108, s23, v108
        v_mul_f32 v109, s23, v109
        v_mul_f32 v110, s23, v110
        v_mul_f32 v111, s23, v111
        v_mul_f32 v112, s23, v112
        v_mul_f32 v113, s23, v113
        v_mul_f32 v114, s23, v114
        v_mul_f32 v115, s23, v115
        // the result, token major
        // Only the columns of the rows are written: the columns past them answered the
        // last row again, and the buffer downstream holds the rows, not sixteen columns.
        v_cmp_ge_u32 vcc_lo, s13, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v124, 3, v4
        v_add_u32 v122, v121, v3
        v_mul_lo_u32 v122, s11, v122
        v_add_u32 v123, v120, v124
        v_add_u32 v122, v123, v122
        v_lshlrev_b32 v122, 2, v122
        global_store_dwordx4 v122, v[108:111], s[4:5]
        global_store_dwordx4 v122, v[112:115], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror0
        v_add_u32 v123, v121, v3
        v_cmp_gt_u32 vcc_lo, s33, v123
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v122, v[108:111], s[34:35]
        global_store_dwordx4 v122, v[112:115], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror0:
        // the stream read's fold: s[48:49] counters, s[50:51] out, s[52:53] its half form, s[54:55] c,
        // s56 the fold, s57 the waves a key waits for, s58 the width, s59 the groups a key stands for
        s_load_dwordx8 s[48:55], s[0:1], 0x88
        s_load_dwordx4 s[56:59], s[0:1], 0xa8
        // the product's output, its first slice's plane
        s_load_dwordx2 s[60:61], s[0:1], 0x0
        s_wait_kmcnt 0x0
        s_cmp_eq_u64 s[48:49], 0
        s_cbranch_scc1 .Lfolded
        s_mov_b32 s62, s16
.Lfold_key:
        s_cmp_ge_u32 s62, s59
        s_cbranch_scc0 .Lfold_keyed
        s_sub_u32 s62, s62, s59
        s_branch .Lfold_key
.Lfold_keyed:
        s_mul_i32 s63, s62, 32
        s_cmp_ge_u32 s63, s58
        s_cbranch_scc1 .Lfolded
        // this wave's rows are in the level-two cache before it announces itself
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, 1
        s_lshl_b32 s64, s62, 2
        v_mov_b32 v5, s64
        v_mov_b32 v6, 1
        global_atomic_add_u32 v7, v5, v6, s[48:49] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s64, v7
        s_add_u32 s64, s64, 1
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s64, s57
        s_cbranch_scc1 .Lfolded
        // the last: the counter back to zero for the next product, every other wave is past it
        v_mov_b32 v6, 0
        global_store_dword v5, v6, s[48:49] scope:SCOPE_DEV
        s_mov_b32 exec_lo, -1
        v_and_b32 v8, 31, v0
        v_add_u32 v8, s63, v8
        v_cmp_gt_u32 vcc_lo, s58, v8
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v9, 2, v8
        // StreamOps keeps single-precision denormals; this product flushes them
        s_denorm_mode 0xf
        s_cmp_eq_u32 s56, 2
        s_cbranch_scc1 .Lfold_mix
        s_cmp_eq_u32 s56, 3
        s_cbranch_scc1 .Lfold_silu_mul
        s_cmp_eq_u32 s56, 4
        s_cbranch_scc1 .Lfold_gate
        // SiLU: the slices' planes (s38 their count as a shift, s39 the bytes between two), all issued, then
        // added in ascending order
        s_lshl_b32 s65, 1, s38
        v_mov_b32 v6, v9
        global_load_dword v10, v6, s[60:61] scope:SCOPE_DEV
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s65, 1
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v11, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 2
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v12, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 3
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v13, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 4
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v14, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 5
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v15, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 6
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v16, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 7
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v17, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 8
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v18, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 9
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v19, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 10
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v20, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 11
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v21, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 12
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v22, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 13
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v23, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 14
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v24, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 15
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v25, v6, s[60:61] scope:SCOPE_DEV
.Lfold_loaded:
        s_wait_loadcnt 0x0
        s_cmp_gt_u32 s65, 1
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v11
        s_cmp_gt_u32 s65, 2
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v12
        s_cmp_gt_u32 s65, 3
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v13
        s_cmp_gt_u32 s65, 4
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v14
        s_cmp_gt_u32 s65, 5
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v15
        s_cmp_gt_u32 s65, 6
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v16
        s_cmp_gt_u32 s65, 7
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v17
        s_cmp_gt_u32 s65, 8
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v18
        s_cmp_gt_u32 s65, 9
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v19
        s_cmp_gt_u32 s65, 10
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v20
        s_cmp_gt_u32 s65, 11
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v21
        s_cmp_gt_u32 s65, 12
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v22
        s_cmp_gt_u32 s65, 13
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v23
        s_cmp_gt_u32 s65, 14
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v24
        s_cmp_gt_u32 s65, 15
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v25
.Lfold_summed:
        v_mul_f32 v5, 0xbfb8aa3b, v10
        v_exp_f32 v5, v5
        s_nop 1
        v_add_f32 v5, 1.0, v5
        v_rcp_f32 v6, v5
        s_nop 1
        v_mul_f32 v4, v10, v6
        global_store_dword v9, v4, s[50:51]
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lfold_silu_half
        v_cvt_f16_f32 v24, v4
        v_and_b32 v25, 1, v8
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v8, 1, 1
        v_and_b32 v27, -4, v8
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[52:53]
.Lfold_silu_half:
        s_branch .Lfolded
.Lfold_mix:
        // the mean: each branch's sigmoid gate times its normed branch, from the first, then a quarter
        s_mul_i32 s66, s58, 0
        v_add_u32 v6, s66, v8
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v3, v6, s[60:61] scope:SCOPE_DEV
        global_load_dword v4, v6, s[54:55] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v7, v5, v4
        s_mul_i32 s66, s58, 1
        s_wait_alu 0xfffe
        v_add_u32 v6, s66, v8
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v3, v6, s[60:61] scope:SCOPE_DEV
        global_load_dword v4, v6, s[54:55] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v5, v5, v4
        v_add_f32 v7, v7, v5
        s_mul_i32 s66, s58, 2
        s_wait_alu 0xfffe
        v_add_u32 v6, s66, v8
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v3, v6, s[60:61] scope:SCOPE_DEV
        global_load_dword v4, v6, s[54:55] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v5, v5, v4
        v_add_f32 v7, v7, v5
        s_mul_i32 s66, s58, 3
        s_wait_alu 0xfffe
        v_add_u32 v6, s66, v8
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v3, v6, s[60:61] scope:SCOPE_DEV
        global_load_dword v4, v6, s[54:55] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v5, v5, v4
        v_add_f32 v7, v7, v5
        v_mul_f32 v7, 0x3e800000, v7
        global_store_dword v9, v7, s[50:51]
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lfold_mix_half
        v_cvt_f16_f32 v24, v7
        v_and_b32 v25, 1, v8
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v8, 1, 1
        v_and_b32 v27, -4, v8
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[52:53]
.Lfold_mix_half:
        s_branch .Lfolded
.Lfold_silu_mul:
        // the gate's slices from s[50:51] and the up's from s[54:55] (s38 their count as a shift, s39 the bytes
        // between two), all issued, each added in ascending order; then silu(gate) * up as its half
        s_lshl_b32 s65, 1, s38
        v_mov_b32 v6, v9
        global_load_dword v10, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v28, v6, s[54:55] scope:SCOPE_DEV
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s65, 1
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v11, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v29, v6, s[54:55] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 2
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v12, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v30, v6, s[54:55] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 3
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v13, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v31, v6, s[54:55] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 4
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v14, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v32, v6, s[54:55] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 5
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v15, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v33, v6, s[54:55] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 6
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v16, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v34, v6, s[54:55] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 7
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v17, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v35, v6, s[54:55] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 8
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v18, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v36, v6, s[54:55] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 9
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v19, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v37, v6, s[54:55] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 10
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v20, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v38, v6, s[54:55] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 11
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v21, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v39, v6, s[54:55] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 12
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v22, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v40, v6, s[54:55] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 13
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v23, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v41, v6, s[54:55] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 14
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v24, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v42, v6, s[54:55] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 15
        s_cbranch_scc0 .Lfold_silu_mul_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v25, v6, s[50:51] scope:SCOPE_DEV
        global_load_dword v43, v6, s[54:55] scope:SCOPE_DEV
.Lfold_silu_mul_loaded:
        s_wait_loadcnt 0x0
        s_cmp_gt_u32 s65, 1
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v11
        v_add_f32 v28, v28, v29
        s_cmp_gt_u32 s65, 2
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v12
        v_add_f32 v28, v28, v30
        s_cmp_gt_u32 s65, 3
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v13
        v_add_f32 v28, v28, v31
        s_cmp_gt_u32 s65, 4
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v14
        v_add_f32 v28, v28, v32
        s_cmp_gt_u32 s65, 5
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v15
        v_add_f32 v28, v28, v33
        s_cmp_gt_u32 s65, 6
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v16
        v_add_f32 v28, v28, v34
        s_cmp_gt_u32 s65, 7
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v17
        v_add_f32 v28, v28, v35
        s_cmp_gt_u32 s65, 8
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v18
        v_add_f32 v28, v28, v36
        s_cmp_gt_u32 s65, 9
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v19
        v_add_f32 v28, v28, v37
        s_cmp_gt_u32 s65, 10
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v20
        v_add_f32 v28, v28, v38
        s_cmp_gt_u32 s65, 11
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v21
        v_add_f32 v28, v28, v39
        s_cmp_gt_u32 s65, 12
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v22
        v_add_f32 v28, v28, v40
        s_cmp_gt_u32 s65, 13
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v23
        v_add_f32 v28, v28, v41
        s_cmp_gt_u32 s65, 14
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v24
        v_add_f32 v28, v28, v42
        s_cmp_gt_u32 s65, 15
        s_cbranch_scc0 .Lfold_silu_mul_summed
        v_add_f32 v10, v10, v25
        v_add_f32 v28, v28, v43
.Lfold_silu_mul_summed:
        v_mul_f32 v5, 0xbfb8aa3b, v10
        v_exp_f32 v5, v5
        s_nop 1
        v_add_f32 v5, 1.0, v5
        v_rcp_f32 v6, v5
        s_nop 1
        v_mul_f32 v4, v10, v6
        v_mul_f32 v4, v4, v28
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lfold_silu_mul_half
        v_cvt_f16_f32 v24, v4
        v_and_b32 v25, 1, v8
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v8, 1, 1
        v_and_b32 v27, -4, v8
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[52:53]
.Lfold_silu_mul_half:
        s_branch .Lfolded
.Lfold_gate:
        // the shared gate's logit from its sixteen partials at s[54:55]: eight[k] = a[k] + a[k + 8],
        // four[k] = eight[k] + eight[k + 4], two = (four[0] + four[2], four[1] + four[3]), two[0] + two[1]
        v_mov_b32 v6, 0
        global_load_dwordx4 v[28:31], v6, s[54:55] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v6, s[54:55] offset:16 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v6, s[54:55] offset:32 scope:SCOPE_DEV
        global_load_dwordx4 v[40:43], v6, s[54:55] offset:48 scope:SCOPE_DEV
        global_load_dword v4, v9, s[60:61] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_add_f32 v10, v28, v36
        v_add_f32 v11, v29, v37
        v_add_f32 v12, v30, v38
        v_add_f32 v13, v31, v39
        v_add_f32 v14, v32, v40
        v_add_f32 v15, v33, v41
        v_add_f32 v16, v34, v42
        v_add_f32 v17, v35, v43
        v_add_f32 v18, v10, v14
        v_add_f32 v19, v11, v15
        v_add_f32 v20, v12, v16
        v_add_f32 v21, v13, v17
        v_add_f32 v22, v18, v20
        v_add_f32 v23, v19, v21
        v_add_f32 v3, v22, v23
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v4, v4, v5
        global_store_dword v9, v4, s[50:51]
.Lfolded:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
