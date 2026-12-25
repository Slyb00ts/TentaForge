// =============================================================================
// File: rms_rows_gfx1201_v1.s
// Description: Project-owned gfx1201 root-mean-square normalization of eight rows of 128 or four of 256 per workgroup, one or two waves a row, against a weight vector and an optional gate through its logistic. The one-row program's arithmetic per row, in the same order, without the six or seven idle waves a narrow row leaves it.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj rms_rows_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] output, s[6:7] input, s[8:9] weight, s10 width (128 or 256), s12 epsilon,
        // s13 inverse width, s24 source stride, s25 source base, s[34:35] the optional gate
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dwordx4 s[24:27], s[0:1], 0x28
        s_load_dwordx2 s[34:35], s[0:1], 0x40
        s_wait_kmcnt 0x0
        // a row is s61 waves (one or two), a workgroup 8 / s61 rows: this wave's row and part
        v_lshrrev_b32 v7, 5, v0
        v_readfirstlane_b32 s60, v7
        s_lshr_b32 s61, s10, 7
        s_lshr_b32 s62, s61, 1
        s_lshr_b32 s63, 8, s62
        s_lshr_b32 s64, s60, s62
        s_sub_u32 s65, s61, 1
        s_and_b32 s65, s60, s65
        s_mul_i32 s14, s63, ttmp9
        s_add_u32 s14, s14, s64
        s_mul_i32 s15, s14, s10
        s_mul_i32 s28, s14, s24
        s_add_u32 s28, s25, s28
        s_cmp_eq_u32 s24, 0
        s_cselect_b32 s28, s15, s28
        // the thread's four columns of its row, as the one-row program numbers them
        v_and_b32 v8, 31, v0
        s_lshl_b32 s66, s65, 5
        v_add_u32 v1, s66, v8
        v_lshlrev_b32 v1, 2, v1
        v_mov_b32 v2, 0
        v_add_u32 v4, s28, v1
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[16:19], v4, s[6:7]
        s_wait_loadcnt 0x0
        v_fmac_f32 v2, v16, v16
        v_fmac_f32 v2, v17, v17
        v_fmac_f32 v2, v18, v18
        v_fmac_f32 v2, v19, v19
        // across the wave, as the one-row program does
        v_add_f32 v2, v2, v2 row_shr:1 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:2 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:4 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:8 bound_ctrl:0
        v_readlane_b32 s18, v2, 15
        v_mov_b32 v6, s18
        v_add_f32 v2, v2, v6
        v_readlane_b32 s18, v2, 31
        v_lshlrev_b32 v9, 2, v7
        s_wait_alu 0xf1ff
        v_mov_b32 v10, s18
        v_cmp_eq_u32 vcc_lo, 0, v8
        s_and_saveexec_b32 s17, vcc_lo
        ds_store_b32 v9, v10
        s_mov_b32 exec_lo, s17
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the row's own waves' sums, in order, from zero
        s_lshl_b32 s67, s64, s62
        s_wait_alu 0xfffe
        s_lshl_b32 s67, s67, 2
        s_wait_alu 0xfffe
        v_mov_b32 v11, s67
        v_mov_b32 v12, 0
        ds_load_b32 v13, v11
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        s_cmp_eq_u32 s62, 0
        s_cbranch_scc1 .Lsummed
        ds_load_b32 v13, v11 offset:4
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
.Lsummed:
        v_mul_f32 v12, s13, v12
        v_add_f32 v12, s12, v12
        v_sqrt_f32 v12, v12
        v_rcp_f32 v14, v12
        s_cmp_eq_u64 s[34:35], 0
        s_cselect_b32 s33, 0, 1
        v_add_u32 v24, s15, v1
        v_lshlrev_b32 v24, 2, v24
        global_load_dwordx4 v[16:19], v4, s[6:7]
        v_mov_b32 v20, 1.0
        v_mov_b32 v21, 1.0
        v_mov_b32 v22, 1.0
        v_mov_b32 v23, 1.0
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lunitweight
        v_lshlrev_b32 v15, 2, v1
        global_load_dwordx4 v[20:23], v15, s[8:9]
.Lunitweight:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v16, v14, v16
        v_mul_f32 v16, v20, v16
        v_mul_f32 v17, v14, v17
        v_mul_f32 v17, v21, v17
        v_mul_f32 v18, v14, v18
        v_mul_f32 v18, v22, v18
        v_mul_f32 v19, v14, v19
        v_mul_f32 v19, v23, v19
        s_cmp_eq_u32 s33, 0
        s_cbranch_scc1 .Lnogate
        global_load_dwordx4 v[32:35], v4, s[34:35]
        s_wait_loadcnt 0x0
        v_mul_f32 v36, 0xbfb8aa3b, v32
        v_mul_f32 v37, 0xbfb8aa3b, v33
        v_mul_f32 v38, 0xbfb8aa3b, v34
        v_mul_f32 v39, 0xbfb8aa3b, v35
        v_exp_f32 v36, v36
        v_exp_f32 v37, v37
        v_exp_f32 v38, v38
        v_exp_f32 v39, v39
        v_add_f32 v36, 1.0, v36
        v_add_f32 v37, 1.0, v37
        v_add_f32 v38, 1.0, v38
        v_add_f32 v39, 1.0, v39
        v_rcp_f32 v36, v36
        v_rcp_f32 v37, v37
        v_rcp_f32 v38, v38
        v_rcp_f32 v39, v39
        v_mul_f32 v36, v32, v36
        v_mul_f32 v37, v33, v37
        v_mul_f32 v38, v34, v38
        v_mul_f32 v39, v35, v39
        v_mul_f32 v16, v36, v16
        v_mul_f32 v17, v37, v17
        v_mul_f32 v18, v38, v18
        v_mul_f32 v19, v39, v19
.Lnogate:
        global_store_dwordx4 v24, v[16:19], s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
