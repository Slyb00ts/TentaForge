// =============================================================================
// File: fp8_channel_maximum_gfx1201_v1.s
// Description: Project-owned gfx1201 first half of a tensor group's FP8 activation quantization (fp8-e4m3-channel, TF-P02-139), one workgroup a token: the token's largest magnitude over this card's share of its row, a NaN-propagating fixed tree, written into this card's buffer and the peer's.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj fp8_channel_maximum_gfx1201_v1.s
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
        // the share's maximum, by thread zero, into this card's buffer and the peer's
        v_cmp_eq_u32_e32 vcc_lo, 0, v0
        s_and_saveexec_b32 s17, vcc_lo
        s_lshl_b32 s18, ttmp9, 2
        v_mov_b32 v6, s18
        global_store_dword v6, v61, s[20:21]
        s_cmp_eq_u64 s[22:23], 0
        s_cbranch_scc1 .Lnopeer
        global_store_dword v6, v61, s[22:23]
.Lnopeer:
        s_mov_b32 exec_lo, s17
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
