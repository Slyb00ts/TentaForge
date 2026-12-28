// =============================================================================
// File: nano_sample_mass_gfx1201_v1.s
// Description: The sums and counts of 256 lanes on a Nano vocabulary rank, and the weight of the proposed point.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sample_mass_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx16 s[4:19], s[0:1], 0
        s_mov_b32 s28, ttmp9
        s_lshr_b32 s30, s28, 3
        s_and_b32 s29, s28, 7
        s_wait_kmcnt 0
        s_mov_b32 s23, 0x3f31725d
        s_mov_b32 s24, 0x3e75edb4
        s_mov_b32 s25, 0x3d648e33
        s_mov_b32 s26, 0x3c13bcbc
        s_mov_b32 s27, 0x3af4ba64
        s_lshl_b32 s54, s30, 5
        s_load_dwordx8 s[72:79], s[8:9], s54
        s_wait_kmcnt 0x0
        s_mov_b32 s20, s72
        s_mov_b32 s8, s78
        s_cmp_eq_u32 s8, 0
        s_cbranch_scc1 .Lend
        s_mul_i32 s31, s30, s10
        s_add_u32 s4, s4, s31
        s_addc_u32 s5, s5, 0
        s_mul_i32 s31, s30, s6
        s_mul_i32 s31, s31, 2112
        s_lshl_b32 s32, s29, 5
        v_and_b32_e32 v1, 31, v0
        v_add_nc_u32_e32 v1, s32, v1
        v_lshlrev_b32_e32 v9, 2, v1
        v_lshrrev_b32_e32 v16, 5, v0
        v_lshlrev_b32_e32 v16, 10, v16
        v_add_nc_u32_e32 v9, v16, v9
        v_mov_b32_e32 v2, 0
        v_mov_b32_e32 v3, 0
        v_mov_b32_e32 v4, 0
        s_sub_u32 s34, s11, 14
        s_lshl_b32 s34, 1, s34
.Lcycle:
        global_load_dword v32, v9, s[4:5] offset:0
        global_load_dword v33, v9, s[4:5] offset:4096
        global_load_dword v34, v9, s[4:5] offset:8192
        global_load_dword v35, v9, s[4:5] offset:12288
        global_load_dword v36, v9, s[4:5] offset:16384
        global_load_dword v37, v9, s[4:5] offset:20480
        global_load_dword v38, v9, s[4:5] offset:24576
        global_load_dword v39, v9, s[4:5] offset:28672
        global_load_dword v40, v9, s[4:5] offset:32768
        global_load_dword v41, v9, s[4:5] offset:36864
        global_load_dword v42, v9, s[4:5] offset:40960
        global_load_dword v43, v9, s[4:5] offset:45056
        global_load_dword v44, v9, s[4:5] offset:49152
        global_load_dword v45, v9, s[4:5] offset:53248
        global_load_dword v46, v9, s[4:5] offset:57344
        global_load_dword v47, v9, s[4:5] offset:61440
        v_add_nc_u32_e32 v9, 65536, v9
        s_wait_loadcnt 15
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
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 14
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
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 13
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
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 12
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
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 11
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
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 10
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
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 9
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
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 8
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
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 7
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
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 6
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
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 5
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
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 4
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
        v_add_co_u32 v2, vcc_lo, v2, v15
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 3
        v_sub_f32_e64 v10, v44, s20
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
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 2
        v_sub_f32_e64 v10, v45, s20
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
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 1
        v_sub_f32_e64 v10, v46, s20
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
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_wait_loadcnt 0
        v_sub_f32_e64 v10, v47, s20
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
        v_cmp_lt_u32_e64 s56, 0, v15
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, 1, s56
        v_add_nc_u32_e32 v4, v17, v4
        s_sub_u32 s34, s34, 1
        s_cmp_lg_u32 s34, 0
        s_cbranch_scc1 .Lcycle
        v_lshlrev_b32_e32 v4, 10, v4
        v_or_b32_e32 v3, v3, v4
        v_lshlrev_b32_e32 v16, 3, v0
        ds_store_b64 v16, v[2:3]
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32_e64 s56, 32, v0
        s_and_b32 exec_lo, exec_lo, s56
        s_cbranch_execz .Lend
        ds_load_b64 v[18:19], v16 offset:256
        s_wait_dscnt 0x0
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_load_b64 v[18:19], v16 offset:512
        s_wait_dscnt 0x0
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        ds_load_b64 v[18:19], v16 offset:768
        s_wait_dscnt 0x0
        v_add_co_u32 v2, vcc_lo, v2, v18
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo
        v_lshlrev_b32_e32 v18, 3, v1
        v_add_nc_u32_e32 v18, s31, v18
        global_store_dwordx2 v18, v[2:3], s[12:13]
        s_cmp_eq_u32 s6, 1
        s_cbranch_scc1 .Lsums
        global_store_dwordx2 v18, v[2:3], s[14:15]
        s_cmp_eq_u32 s6, 2
        s_cbranch_scc1 .Lsums
        global_store_dwordx2 v18, v[2:3], s[16:17]
        s_cmp_eq_u32 s6, 3
        s_cbranch_scc1 .Lsums
        global_store_dwordx2 v18, v[2:3], s[18:19]
.Lsums:
        s_cmp_lg_u32 s29, 0
        s_cbranch_scc1 .Lend
        s_lshr_b32 s34, s73, s11
        s_cmp_lg_u32 s34, s7
        s_cbranch_scc1 .Lend
        s_mov_b32 exec_lo, 1
        s_lshl_b32 s34, s7, s11
        s_sub_u32 s34, s73, s34
        s_lshl_b32 s34, s34, 2
        v_mov_b32_e32 v16, s34
        global_load_dword v19, v16, s[4:5]
        s_wait_loadcnt 0
        v_sub_f32_e64 v10, v19, s20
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
        s_add_u32 s34, s31, 2048
        s_wait_alu 0xfffe
        v_mov_b32_e32 v18, s34
        global_store_dword v18, v15, s[12:13]
        s_cmp_eq_u32 s6, 1
        s_cbranch_scc1 .Lend
        global_store_dword v18, v15, s[14:15]
        s_cmp_eq_u32 s6, 2
        s_cbranch_scc1 .Lend
        global_store_dword v18, v15, s[16:17]
        s_cmp_eq_u32 s6, 3
        s_cbranch_scc1 .Lend
        global_store_dword v18, v15, s[18:19]
.Lend:
        s_wait_storecnt 0
        s_endpgm
