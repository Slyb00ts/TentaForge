// =============================================================================
// File: fp8_channel_activation_gfx1201_v1.s
// Description: Project-owned gfx1201 per-token E4M3 activation quantizer of the FP8 W8A8 product (fp8-e4m3-channel, TF-P02-139), one workgroup a token: the token's largest magnitude over its whole row (or the largest of a tensor group's gathered maxima), its scale max(max|x| / 448, 1 / (448 * 512)) and each value x / s correctly rounded, clamped to +-448 and rounded to E4M3 nearest even, written into the eight-bit tile the products read.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj fp8_channel_activation_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] activations, s6 blocks, s7 blocks a token, s8 tile layout, s9 steps a token
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        // s[20:21] the E4M3 tile, s[22:23] the token scales
        s_load_dwordx4 s[20:23], s[0:1], 0x18
        s_wait_kmcnt 0x0
        // the token t: s10 = t * blocks a token (row), s11 = t / 16 * S, s12 = 16 (t mod 16)
        s_mov_b32 s13, ttmp9
        s_mul_i32 s10, s13, s7
        s_lshr_b32 s11, s13, 4
        s_mul_i32 s11, s11, s9
        s_and_b32 s12, s13, 15
        s_lshl_b32 s12, s12, 4
        s_mov_b32 s14, exec_lo
        // s[24:25] a tensor group's gathered maxima (zero: this row's own), s26 ranks, s27 stride
        s_load_dwordx4 s[24:27], s[0:1], 0x28
        s_wait_kmcnt 0x0
        s_cmp_eq_u64 s[24:25], 0
        s_cbranch_scc0 .Lgathered
        // pass one: the largest magnitude of this thread's blocks, v60
        v_mov_b32 v60, 0
        v_mov_b32 v1, v0
.Lblock0:
        v_cmp_gt_u32 vcc_lo, s7, v1
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Lblocks_done0
        // the block's place in the tile layout, A = tile * 512 + 16 (t mod 16): v9
        // tile = ((t / 16 * S + b / 8) * 8 + b mod 8) * 2
        v_lshrrev_b32 v9, 3, v1
        v_add_u32 v9, s11, v9
        v_lshlrev_b32 v9, 3, v9
        v_and_b32 v10, 7, v1
        v_add_u32 v9, v9, v10
        v_lshlrev_b32 v9, 10, v9
        v_add_u32 v9, s12, v9
        // the four 16-byte chunks of the block's halves: v2, v3, v4, v5
        s_cmp_eq_u32 s8, 0
        s_cbranch_scc0 .Ltile0
        v_add_u32 v2, s10, v1
        v_lshlrev_b32 v2, 6, v2
        v_add_u32 v3, 16, v2
        v_add_u32 v4, 32, v2
        v_add_u32 v5, 48, v2
        s_branch .Laddressed0
.Ltile0:
        v_mov_b32 v2, v9
        v_add_u32 v3, 0x100, v2
        v_add_u32 v4, 0x200, v2
        v_add_u32 v5, 0x300, v2
.Laddressed0:
        global_load_dwordx4 v[12:15], v2, s[4:5]
        global_load_dwordx4 v[16:19], v3, s[4:5]
        global_load_dwordx4 v[20:23], v4, s[4:5]
        global_load_dwordx4 v[24:27], v5, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_f16 v28, v12
        v_lshrrev_b32 v29, 16, v12
        v_cvt_f32_f16 v29, v29
        v_cvt_f32_f16 v30, v13
        v_lshrrev_b32 v31, 16, v13
        v_cvt_f32_f16 v31, v31
        v_cvt_f32_f16 v32, v14
        v_lshrrev_b32 v33, 16, v14
        v_cvt_f32_f16 v33, v33
        v_cvt_f32_f16 v34, v15
        v_lshrrev_b32 v35, 16, v15
        v_cvt_f32_f16 v35, v35
        v_cvt_f32_f16 v36, v16
        v_lshrrev_b32 v37, 16, v16
        v_cvt_f32_f16 v37, v37
        v_cvt_f32_f16 v38, v17
        v_lshrrev_b32 v39, 16, v17
        v_cvt_f32_f16 v39, v39
        v_cvt_f32_f16 v40, v18
        v_lshrrev_b32 v41, 16, v18
        v_cvt_f32_f16 v41, v41
        v_cvt_f32_f16 v42, v19
        v_lshrrev_b32 v43, 16, v19
        v_cvt_f32_f16 v43, v43
        v_cvt_f32_f16 v44, v20
        v_lshrrev_b32 v45, 16, v20
        v_cvt_f32_f16 v45, v45
        v_cvt_f32_f16 v46, v21
        v_lshrrev_b32 v47, 16, v21
        v_cvt_f32_f16 v47, v47
        v_cvt_f32_f16 v48, v22
        v_lshrrev_b32 v49, 16, v22
        v_cvt_f32_f16 v49, v49
        v_cvt_f32_f16 v50, v23
        v_lshrrev_b32 v51, 16, v23
        v_cvt_f32_f16 v51, v51
        v_cvt_f32_f16 v52, v24
        v_lshrrev_b32 v53, 16, v24
        v_cvt_f32_f16 v53, v53
        v_cvt_f32_f16 v54, v25
        v_lshrrev_b32 v55, 16, v25
        v_cvt_f32_f16 v55, v55
        v_cvt_f32_f16 v56, v26
        v_lshrrev_b32 v57, 16, v26
        v_cvt_f32_f16 v57, v57
        v_cvt_f32_f16 v58, v27
        v_lshrrev_b32 v59, 16, v27
        v_cvt_f32_f16 v59, v59
        v_maximum_f32 v60, |v28|, v60
        v_maximum_f32 v60, |v29|, v60
        v_maximum_f32 v60, |v30|, v60
        v_maximum_f32 v60, |v31|, v60
        v_maximum_f32 v60, |v32|, v60
        v_maximum_f32 v60, |v33|, v60
        v_maximum_f32 v60, |v34|, v60
        v_maximum_f32 v60, |v35|, v60
        v_maximum_f32 v60, |v36|, v60
        v_maximum_f32 v60, |v37|, v60
        v_maximum_f32 v60, |v38|, v60
        v_maximum_f32 v60, |v39|, v60
        v_maximum_f32 v60, |v40|, v60
        v_maximum_f32 v60, |v41|, v60
        v_maximum_f32 v60, |v42|, v60
        v_maximum_f32 v60, |v43|, v60
        v_maximum_f32 v60, |v44|, v60
        v_maximum_f32 v60, |v45|, v60
        v_maximum_f32 v60, |v46|, v60
        v_maximum_f32 v60, |v47|, v60
        v_maximum_f32 v60, |v48|, v60
        v_maximum_f32 v60, |v49|, v60
        v_maximum_f32 v60, |v50|, v60
        v_maximum_f32 v60, |v51|, v60
        v_maximum_f32 v60, |v52|, v60
        v_maximum_f32 v60, |v53|, v60
        v_maximum_f32 v60, |v54|, v60
        v_maximum_f32 v60, |v55|, v60
        v_maximum_f32 v60, |v56|, v60
        v_maximum_f32 v60, |v57|, v60
        v_maximum_f32 v60, |v58|, v60
        v_maximum_f32 v60, |v59|, v60
        v_add_u32 v1, 0x100, v1
        s_branch .Lblock0
.Lblocks_done0:
        s_mov_b32 exec_lo, s14
        // the token's maximum: every thread's through the group segment, a fixed tree
        v_lshlrev_b32 v6, 2, v0
        ds_store_b32 v6, v60
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_lshrrev_b32 v7, 5, v0
        v_readfirstlane_b32 s13, v7
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc0 .Lreduced
        // wave zero: lane l the maximum of threads l, l + 32, ..., l + 224, then of the 32 lanes
        v_and_b32 v8, 31, v0
        v_lshlrev_b32 v8, 2, v8
        v_mov_b32 v61, 0
        ds_load_b32 v63, v8 offset:0
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:128
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:256
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:384
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:512
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:640
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:768
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:896
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_store_b32 v8, v61 offset:1024
        s_wait_dscnt 0x0
        v_mov_b32 v8, 0
        v_mov_b32 v61, 0
        ds_load_b32 v63, v8 offset:1024
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1028
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1032
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1036
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1040
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1044
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1048
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1052
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1056
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1060
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1064
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1068
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1072
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1076
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1080
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1084
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1088
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1092
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1096
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1100
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1104
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1108
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1112
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1116
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1120
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1124
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1128
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1132
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1136
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1140
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1144
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_load_b32 v63, v8 offset:1148
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v63, v61
        ds_store_b32 v8, v61 offset:1152
        s_wait_dscnt 0x0
.Lreduced:
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v8, 0
        ds_load_b32 v61, v8 offset:1152
        s_wait_dscnt 0x0
        s_branch .Lscale
        // **The gathered maxima**: the largest of the ranks' maxima of this token, from +0
.Lgathered:
        v_mov_b32 v61, 0
        s_lshl_b32 s18, ttmp9, 2
        s_mov_b32 s19, 0
.Lranks:
        v_mov_b32 v6, s18
        global_load_dword v63, v6, s[24:25]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_maximum_f32 v61, v63, v61
        s_add_u32 s18, s18, s27
        s_add_u32 s19, s19, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s26
        s_cbranch_scc1 .Lranks
.Lscale:
        // the scale: max(a / 448, floor), the quotient correctly rounded; a NaN stays NaN
        v_mov_b32 v62, 0x43e00000
        v_div_scale_f32 v64, null, v62, v62, v61
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v61, v62, v61
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v61, v64, v62, v61
        v_maximum_f32 v61, 0x36924925, v61
        // the token's scale, by thread zero
        v_cmp_eq_u32_e32 vcc_lo, 0, v0
        s_and_saveexec_b32 s17, vcc_lo
        s_lshl_b32 s18, ttmp9, 2
        s_wait_alu 0xfffe
        v_mov_b32 v6, s18
        global_store_dword v6, v61, s[22:23]
        s_mov_b32 exec_lo, s17
        s_mov_b32 s18, 0x43e00000
        s_mov_b32 s19, 0xc3e00000
        // pass two: each value x / s, clamped to +-448, as its E4M3 code
        v_mov_b32 v1, v0
.Lblock1:
        v_cmp_gt_u32 vcc_lo, s7, v1
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Lblocks_done1
        // the block's place in the tile layout, A = tile * 512 + 16 (t mod 16): v9
        // tile = ((t / 16 * S + b / 8) * 8 + b mod 8) * 2
        v_lshrrev_b32 v9, 3, v1
        v_add_u32 v9, s11, v9
        v_lshlrev_b32 v9, 3, v9
        v_and_b32 v10, 7, v1
        v_add_u32 v9, v9, v10
        v_lshlrev_b32 v9, 10, v9
        v_add_u32 v9, s12, v9
        // the four 16-byte chunks of the block's halves: v2, v3, v4, v5
        s_cmp_eq_u32 s8, 0
        s_cbranch_scc0 .Ltile1
        v_add_u32 v2, s10, v1
        v_lshlrev_b32 v2, 6, v2
        v_add_u32 v3, 16, v2
        v_add_u32 v4, 32, v2
        v_add_u32 v5, 48, v2
        s_branch .Laddressed1
.Ltile1:
        v_mov_b32 v2, v9
        v_add_u32 v3, 0x100, v2
        v_add_u32 v4, 0x200, v2
        v_add_u32 v5, 0x300, v2
.Laddressed1:
        global_load_dwordx4 v[12:15], v2, s[4:5]
        global_load_dwordx4 v[16:19], v3, s[4:5]
        global_load_dwordx4 v[20:23], v4, s[4:5]
        global_load_dwordx4 v[24:27], v5, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_f16 v28, v12
        v_lshrrev_b32 v29, 16, v12
        v_cvt_f32_f16 v29, v29
        v_cvt_f32_f16 v30, v13
        v_lshrrev_b32 v31, 16, v13
        v_cvt_f32_f16 v31, v31
        v_cvt_f32_f16 v32, v14
        v_lshrrev_b32 v33, 16, v14
        v_cvt_f32_f16 v33, v33
        v_cvt_f32_f16 v34, v15
        v_lshrrev_b32 v35, 16, v15
        v_cvt_f32_f16 v35, v35
        v_cvt_f32_f16 v36, v16
        v_lshrrev_b32 v37, 16, v16
        v_cvt_f32_f16 v37, v37
        v_cvt_f32_f16 v38, v17
        v_lshrrev_b32 v39, 16, v17
        v_cvt_f32_f16 v39, v39
        v_cvt_f32_f16 v40, v18
        v_lshrrev_b32 v41, 16, v18
        v_cvt_f32_f16 v41, v41
        v_cvt_f32_f16 v42, v19
        v_lshrrev_b32 v43, 16, v19
        v_cvt_f32_f16 v43, v43
        v_cvt_f32_f16 v44, v20
        v_lshrrev_b32 v45, 16, v20
        v_cvt_f32_f16 v45, v45
        v_cvt_f32_f16 v46, v21
        v_lshrrev_b32 v47, 16, v21
        v_cvt_f32_f16 v47, v47
        v_cvt_f32_f16 v48, v22
        v_lshrrev_b32 v49, 16, v22
        v_cvt_f32_f16 v49, v49
        v_cvt_f32_f16 v50, v23
        v_lshrrev_b32 v51, 16, v23
        v_cvt_f32_f16 v51, v51
        v_cvt_f32_f16 v52, v24
        v_lshrrev_b32 v53, 16, v24
        v_cvt_f32_f16 v53, v53
        v_cvt_f32_f16 v54, v25
        v_lshrrev_b32 v55, 16, v25
        v_cvt_f32_f16 v55, v55
        v_cvt_f32_f16 v56, v26
        v_lshrrev_b32 v57, 16, v26
        v_cvt_f32_f16 v57, v57
        v_cvt_f32_f16 v58, v27
        v_lshrrev_b32 v59, 16, v27
        v_cvt_f32_f16 v59, v59
        // the codes' place: A / 2
        v_lshrrev_b32 v6, 1, v9
        v_div_scale_f32 v64, null, v61, v61, v28
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v28, v61, v28
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v28, v64, v61, v28
        s_wait_alu 0xfffe
        v_maximum_f32 v28, s19, v28
        v_minimum_f32 v28, s18, v28
        v_div_scale_f32 v64, null, v61, v61, v29
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v29, v61, v29
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v29, v64, v61, v29
        v_maximum_f32 v29, s19, v29
        v_minimum_f32 v29, s18, v29
        v_div_scale_f32 v64, null, v61, v61, v30
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v30, v61, v30
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v30, v64, v61, v30
        v_maximum_f32 v30, s19, v30
        v_minimum_f32 v30, s18, v30
        v_div_scale_f32 v64, null, v61, v61, v31
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v31, v61, v31
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v31, v64, v61, v31
        v_maximum_f32 v31, s19, v31
        v_minimum_f32 v31, s18, v31
        v_div_scale_f32 v64, null, v61, v61, v32
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v32, v61, v32
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v32, v64, v61, v32
        v_maximum_f32 v32, s19, v32
        v_minimum_f32 v32, s18, v32
        v_div_scale_f32 v64, null, v61, v61, v33
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v33, v61, v33
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v33, v64, v61, v33
        v_maximum_f32 v33, s19, v33
        v_minimum_f32 v33, s18, v33
        v_div_scale_f32 v64, null, v61, v61, v34
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v34, v61, v34
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v34, v64, v61, v34
        v_maximum_f32 v34, s19, v34
        v_minimum_f32 v34, s18, v34
        v_div_scale_f32 v64, null, v61, v61, v35
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v35, v61, v35
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v35, v64, v61, v35
        v_maximum_f32 v35, s19, v35
        v_minimum_f32 v35, s18, v35
        v_div_scale_f32 v64, null, v61, v61, v36
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v36, v61, v36
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v36, v64, v61, v36
        v_maximum_f32 v36, s19, v36
        v_minimum_f32 v36, s18, v36
        v_div_scale_f32 v64, null, v61, v61, v37
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v37, v61, v37
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v37, v64, v61, v37
        v_maximum_f32 v37, s19, v37
        v_minimum_f32 v37, s18, v37
        v_div_scale_f32 v64, null, v61, v61, v38
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v38, v61, v38
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v38, v64, v61, v38
        v_maximum_f32 v38, s19, v38
        v_minimum_f32 v38, s18, v38
        v_div_scale_f32 v64, null, v61, v61, v39
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v39, v61, v39
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v39, v64, v61, v39
        v_maximum_f32 v39, s19, v39
        v_minimum_f32 v39, s18, v39
        v_div_scale_f32 v64, null, v61, v61, v40
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v40, v61, v40
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v40, v64, v61, v40
        v_maximum_f32 v40, s19, v40
        v_minimum_f32 v40, s18, v40
        v_div_scale_f32 v64, null, v61, v61, v41
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v41, v61, v41
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v41, v64, v61, v41
        v_maximum_f32 v41, s19, v41
        v_minimum_f32 v41, s18, v41
        v_div_scale_f32 v64, null, v61, v61, v42
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v42, v61, v42
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v42, v64, v61, v42
        v_maximum_f32 v42, s19, v42
        v_minimum_f32 v42, s18, v42
        v_div_scale_f32 v64, null, v61, v61, v43
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v43, v61, v43
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v43, v64, v61, v43
        v_maximum_f32 v43, s19, v43
        v_minimum_f32 v43, s18, v43
        v_div_scale_f32 v64, null, v61, v61, v44
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v44, v61, v44
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v44, v64, v61, v44
        v_maximum_f32 v44, s19, v44
        v_minimum_f32 v44, s18, v44
        v_div_scale_f32 v64, null, v61, v61, v45
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v45, v61, v45
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v45, v64, v61, v45
        v_maximum_f32 v45, s19, v45
        v_minimum_f32 v45, s18, v45
        v_div_scale_f32 v64, null, v61, v61, v46
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v46, v61, v46
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v46, v64, v61, v46
        v_maximum_f32 v46, s19, v46
        v_minimum_f32 v46, s18, v46
        v_div_scale_f32 v64, null, v61, v61, v47
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v47, v61, v47
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v47, v64, v61, v47
        v_maximum_f32 v47, s19, v47
        v_minimum_f32 v47, s18, v47
        v_div_scale_f32 v64, null, v61, v61, v48
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v48, v61, v48
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v48, v64, v61, v48
        v_maximum_f32 v48, s19, v48
        v_minimum_f32 v48, s18, v48
        v_div_scale_f32 v64, null, v61, v61, v49
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v49, v61, v49
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v49, v64, v61, v49
        v_maximum_f32 v49, s19, v49
        v_minimum_f32 v49, s18, v49
        v_div_scale_f32 v64, null, v61, v61, v50
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v50, v61, v50
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v50, v64, v61, v50
        v_maximum_f32 v50, s19, v50
        v_minimum_f32 v50, s18, v50
        v_div_scale_f32 v64, null, v61, v61, v51
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v51, v61, v51
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v51, v64, v61, v51
        v_maximum_f32 v51, s19, v51
        v_minimum_f32 v51, s18, v51
        v_div_scale_f32 v64, null, v61, v61, v52
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v52, v61, v52
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v52, v64, v61, v52
        v_maximum_f32 v52, s19, v52
        v_minimum_f32 v52, s18, v52
        v_div_scale_f32 v64, null, v61, v61, v53
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v53, v61, v53
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v53, v64, v61, v53
        v_maximum_f32 v53, s19, v53
        v_minimum_f32 v53, s18, v53
        v_div_scale_f32 v64, null, v61, v61, v54
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v54, v61, v54
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v54, v64, v61, v54
        v_maximum_f32 v54, s19, v54
        v_minimum_f32 v54, s18, v54
        v_div_scale_f32 v64, null, v61, v61, v55
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v55, v61, v55
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v55, v64, v61, v55
        v_maximum_f32 v55, s19, v55
        v_minimum_f32 v55, s18, v55
        v_div_scale_f32 v64, null, v61, v61, v56
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v56, v61, v56
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v56, v64, v61, v56
        v_maximum_f32 v56, s19, v56
        v_minimum_f32 v56, s18, v56
        v_div_scale_f32 v64, null, v61, v61, v57
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v57, v61, v57
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v57, v64, v61, v57
        v_maximum_f32 v57, s19, v57
        v_minimum_f32 v57, s18, v57
        v_div_scale_f32 v64, null, v61, v61, v58
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v58, v61, v58
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v58, v64, v61, v58
        v_maximum_f32 v58, s19, v58
        v_minimum_f32 v58, s18, v58
        v_div_scale_f32 v64, null, v61, v61, v59
        v_rcp_f32 v65, v64
        v_xor_b32 v64, 0x80000000, v64
        v_fma_f32 v66, v64, v65, 1.0
        v_fmac_f32 v65, v66, v65
        v_div_scale_f32 v66, vcc_lo, v59, v61, v59
        v_mul_f32 v67, v66, v65
        v_fma_f32 v68, v64, v67, v66
        v_fmac_f32 v67, v68, v65
        v_fmac_f32 v66, v64, v67
        s_wait_alu 0xfffd
        v_div_fmas_f32 v64, v66, v65, v67
        v_div_fixup_f32 v59, v64, v61, v59
        v_maximum_f32 v59, s19, v59
        v_minimum_f32 v59, s18, v59
        // the codes in contraction order: a chunk's eight halves stand 0 2 1 3 4 6 5 7 in
        // both layouts (gemm's HALF_LANE_ORDER), so element k of chunk c is v(28 + 8c + order[k])
        v_cvt_pk_fp8_f32 v70, v28, v30
        v_cvt_pk_fp8_f32 v70, v29, v31 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v71, v32, v34
        v_cvt_pk_fp8_f32 v71, v33, v35 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v72, v36, v38
        v_cvt_pk_fp8_f32 v72, v37, v39 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v73, v40, v42
        v_cvt_pk_fp8_f32 v73, v41, v43 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v74, v44, v46
        v_cvt_pk_fp8_f32 v74, v45, v47 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v75, v48, v50
        v_cvt_pk_fp8_f32 v75, v49, v51 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v76, v52, v54
        v_cvt_pk_fp8_f32 v76, v53, v55 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v77, v56, v58
        v_cvt_pk_fp8_f32 v77, v57, v59 op_sel:[0,0,1]
        global_store_dwordx2 v6, v[70:71], s[20:21] offset:0
        global_store_dwordx2 v6, v[72:73], s[20:21] offset:128
        global_store_dwordx2 v6, v[74:75], s[20:21] offset:256
        global_store_dwordx2 v6, v[76:77], s[20:21] offset:384
        v_add_u32 v1, 0x100, v1
        s_branch .Lblock1
.Lblocks_done1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
