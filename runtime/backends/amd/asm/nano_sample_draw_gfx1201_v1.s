// =============================================================================
// File: nano_sample_draw_gfx1201_v1.s
// Description: An ordinary draw or a point judgment in global lane order on equal Nano vocabulary shards.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sample_draw_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx16 s[4:19], s[0:1], 0
        s_mov_b32 s30, ttmp9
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
        s_lshl_b32 s54, s30, 4
        s_add_u32 s12, s12, s54
        s_addc_u32 s13, s13, 0
        v_mov_b32_e32 v8, 0
        s_mov_b32 s52, -1
        s_mov_b32 s53, -1
        s_mov_b32 s44, 0
        s_cmp_eq_u32 s20, 0xff800000
        s_cbranch_scc1 .Lanswer
        s_mul_i32 s54, s30, s6
        s_mul_i32 s54, s54, 2112
        s_add_u32 s10, s10, s54
        s_addc_u32 s11, s11, 0
        v_lshlrev_b32_e32 v1, 3, v0
        v_cmp_eq_u32_e64 s56, 0, v0
        s_and_saveexec_b32 s57, s56
        ds_store_b32 v8, v8 offset:2076
        v_mov_b32_e32 v17, -1
        ds_store_b32 v8, v17 offset:2048
        s_wait_dscnt 0
        s_mov_b32 exec_lo, s57
        s_barrier_signal -1
        s_barrier_wait -1
        s_mov_b32 s34, 0
        s_lshr_b32 s35, s73, s15
        s_mov_b32 s45, 0
        v_mov_b32_e32 v2, 0
        v_mov_b32_e32 v3, 0
        v_mov_b32_e32 v4, 0
.Lrank:
        global_load_dwordx2 v[20:21], v1, s[10:11]
        s_cmp_lg_u32 s35, s34
        s_cbranch_scc1 .Lother
        global_load_dword v27, v8, s[10:11] offset:2048
.Lother:
        s_wait_loadcnt 0
        v_lshrrev_b32_e32 v18, 10, v21
        v_add_nc_u32_e32 v4, v4, v18
        v_and_b32_e32 v21, 1023, v21
        s_cmp_lg_u32 s35, s34
        s_cbranch_scc1 .Lcounted
        v_readfirstlane_b32 s45, v27
        s_and_b32 s55, s73, 255
        s_wait_alu 0xfffe
        v_cmp_eq_u32_e64 s56, s55, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v17, 0, v27, s56
        v_sub_co_u32 v20, vcc_lo, v20, v17
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v21, vcc_lo, v21, v8, vcc_lo
.Lcounted:
        s_cmp_lg_u32 s34, s7
        s_cbranch_scc1 .Lnext
        v_mov_b32_e32 v30, v2
        v_mov_b32_e32 v31, v3
        v_mov_b32_e32 v24, v20
        v_mov_b32_e32 v25, v21
.Lnext:
        v_add_co_u32 v2, vcc_lo, v2, v20
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v21, vcc_lo
        s_add_u32 s10, s10, 2112
        s_addc_u32 s11, s11, 0
        s_add_u32 s34, s34, 1
        s_cmp_lt_u32 s34, s6
        s_cbranch_scc1 .Lrank
        ds_add_u32 v8, v4 offset:2076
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
        v_readfirstlane_b32 s44, v17
        s_mov_b32 s46, 0
        s_mov_b32 s53, 2
        s_cmp_eq_u32 s73, -1
        s_cbranch_scc1 .Ldraw
        s_mov_b64 s[32:33], s[36:37]
        s_add_u32 s36, s36, s45
        s_addc_u32 s37, s37, 0
        s_mov_b64 s[40:41], s[76:77]
        s_mov_b32 s64, 0x7f4a7c15
        s_mov_b32 s65, 0x9e3779b9
        s_mul_hi_u32 s66, s40, s64
        s_mul_i32 s67, s40, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s41, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s40, s40, s64
        s_mov_b32 s41, s66
        s_add_u32 s40, s40, s74
        s_addc_u32 s41, s41, s75
        s_add_u32 s41, s41, 2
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
        s_xor_b32 s41, s41, 2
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
        s_add_u32 s38, s38, s60
        s_addc_u32 s39, s39, 0
        s_add_u32 s38, s38, s63
        s_addc_u32 s39, s39, 0
        s_mov_b32 s52, s73
        s_mov_b32 s53, 0
        s_cmp_lg_u32 s39, 0
        s_cbranch_scc1 .Lrefused
        s_cmp_lt_u32 s38, s45
        s_cbranch_scc1 .Lanswer
.Lrefused:
        s_mov_b64 s[36:37], s[32:33]
        s_mov_b32 s46, 3
        s_mov_b32 s53, 1
.Ldraw:
        s_mov_b64 s[40:41], s[76:77]
        s_mov_b32 s64, 0x7f4a7c15
        s_mov_b32 s65, 0x9e3779b9
        s_mul_hi_u32 s66, s40, s64
        s_mul_i32 s67, s40, s65
        s_add_u32 s66, s66, s67
        s_mul_i32 s67, s41, s64
        s_add_u32 s66, s66, s67
        s_mul_i32 s40, s40, s64
        s_mov_b32 s41, s66
        s_add_u32 s40, s40, s74
        s_addc_u32 s41, s41, s75
        s_add_u32 s41, s41, s46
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
        s_xor_b32 s41, s41, s46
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
        s_add_u32 s38, s38, s60
        s_addc_u32 s39, s39, 0
        s_add_u32 s38, s38, s63
        s_addc_u32 s39, s39, 0
        v_sub_co_u32 v22, vcc_lo, v2, v20
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v23, vcc_lo, v3, v21, vcc_lo
        v_add_co_u32 v22, vcc_lo, v22, v30
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v23, vcc_lo, v23, v31, vcc_lo
        v_add_co_u32 v24, vcc_lo, v22, v24
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v25, vcc_lo, v23, v25, vcc_lo
        v_cmp_le_u64_e64 s56, v[22:23], s[38:39]
        v_cmp_lt_u64_e64 s57, s[38:39], v[24:25]
        s_and_b32 s56, s56, s57
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v22, vcc_lo, s38, v22
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v23, vcc_lo, s39, v23, vcc_lo
        ds_store_b32 v8, v0 offset:2048
        ds_store_b64 v8, v[22:23] offset:2056
        s_wait_dscnt 0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v16, v8 offset:2048
        ds_load_b64 v[18:19], v8 offset:2056
        s_wait_dscnt 0
        v_readfirstlane_b32 s49, v16
        v_readfirstlane_b32 s50, v18
        v_readfirstlane_b32 s51, v19
        s_cmp_eq_u32 s49, -1
        s_cbranch_scc1 .Lend
        s_mul_i32 s54, s30, s14
        s_wait_alu 0xfffe
        s_add_u32 s4, s4, s54
        s_addc_u32 s5, s5, 0
        s_sub_u32 s54, s15, 8
        s_wait_alu 0xfffe
        v_lshlrev_b32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, s49, v9
        v_lshlrev_b32_e32 v16, 2, v9
        s_lshl_b32 s48, s7, s15
        s_wait_alu 0xfffe
        v_add_nc_u32_e32 v9, s48, v9
        v_mov_b32_e32 v2, 0
        v_mov_b32_e32 v3, 0
        v_mov_b32_e32 v44, 0
        v_mov_b32_e32 v45, 0
        v_mov_b32_e32 v46, 0
        v_mov_b32_e32 v47, 0
        global_load_dword v40, v16, s[4:5] offset:0
        s_cmp_eq_u32 s6, 4
        s_cbranch_scc1 .Lloaded
        global_load_dword v41, v16, s[4:5] offset:1024
        s_cmp_eq_u32 s6, 2
        s_cbranch_scc1 .Lloaded
        global_load_dword v42, v16, s[4:5] offset:2048
        global_load_dword v43, v16, s[4:5] offset:3072
.Lloaded:
        s_wait_loadcnt 0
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
        v_cndmask_b32_e64 v15, 0, v15, s58
        v_add_nc_u32_e32 v26, 0, v9
        v_cmp_eq_u32_e64 s56, s73, v26
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v44, v15, 0, s56
        v_add_co_u32 v2, vcc_lo, v2, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        s_cmp_eq_u32 s6, 4
        s_cbranch_scc1 .Ladded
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
        v_add_nc_u32_e32 v26, 256, v9
        v_cmp_eq_u32_e64 s56, s73, v26
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v45, v15, 0, s56
        v_add_co_u32 v2, vcc_lo, v2, v45
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
        s_cmp_eq_u32 s6, 2
        s_cbranch_scc1 .Ladded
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
        v_add_nc_u32_e32 v26, 512, v9
        v_cmp_eq_u32_e64 s56, s73, v26
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v46, v15, 0, s56
        v_add_co_u32 v2, vcc_lo, v2, v46
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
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
        v_add_nc_u32_e32 v26, 768, v9
        v_cmp_eq_u32_e64 s56, s73, v26
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v47, v15, 0, s56
        v_add_co_u32 v2, vcc_lo, v2, v47
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
.Ladded:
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
        v_sub_co_u32 v22, vcc_lo, v2, v20
        s_wait_alu 0xfffd
        v_sub_co_ci_u32_e32 v23, vcc_lo, v3, v21, vcc_lo
        v_cmp_le_u64_e64 s56, v[22:23], s[50:51]
        v_cmp_lt_u64_e64 s57, s[50:51], v[2:3]
        s_and_b32 s56, s56, s57
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s57, s56
        v_mov_b32_e32 v24, v9
        v_add_co_u32 v22, vcc_lo, v22, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v23, vcc_lo, 0, v23, vcc_lo
        v_add_nc_u32_e32 v26, 256, v9
        v_cmp_le_u64_e64 s58, v[22:23], s[50:51]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v24, v26, s58
        v_add_co_u32 v22, vcc_lo, v22, v45
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v23, vcc_lo, 0, v23, vcc_lo
        v_add_nc_u32_e32 v26, 512, v9
        v_cmp_le_u64_e64 s58, v[22:23], s[50:51]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v24, v26, s58
        v_add_co_u32 v22, vcc_lo, v22, v46
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e32 v23, vcc_lo, 0, v23, vcc_lo
        v_add_nc_u32_e32 v26, 768, v9
        v_cmp_le_u64_e64 s58, v[22:23], s[50:51]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v24, v26, s58
        ds_store_b32 v8, v24 offset:2052
        s_wait_dscnt 0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s57
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v17, v8 offset:2052
        s_wait_dscnt 0
        v_readfirstlane_b32 s52, v17
        s_branch .Lstore
.Lanswer:
        s_cmp_lg_u32 s7, 0
        s_cbranch_scc1 .Lend
.Lstore:
        v_cmp_eq_u32_e64 s56, 0, v0
        s_and_b32 exec_lo, exec_lo, s56
        v_mov_b32_e32 v2, s52
        v_mov_b32_e32 v3, s53
        v_mov_b32_e32 v4, s44
        v_mov_b32_e32 v5, 0
        s_cmp_lg_u32 s73, -1
        s_cbranch_scc1 .Lrecord
        s_cmp_eq_u32 s52, -1
        s_cselect_b32 s53, 0, 1
        v_mov_b32_e32 v3, s44
        s_wait_alu 0xfffe
        v_mov_b32_e32 v4, s53
.Lrecord:
        global_store_dwordx4 v8, v[2:5], s[12:13]
        s_wait_storecnt 0
.Lend:
        s_endpgm
