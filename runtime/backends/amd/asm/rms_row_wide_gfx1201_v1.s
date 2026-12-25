// =============================================================================
// File: rms_row_wide_gfx1201_v1.s
// Description: Project-owned gfx1201 root-mean-square normalization of one row per workgroup, with four whole passes over the row in flight at once. This is the shape a continuation runs: one workgroup, one row, nothing else resident to cover a memory latency.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj rms_row_wide_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dwordx4 s[24:27], s[0:1], 0x28
        s_load_dwordx2 s[22:23], s[0:1], 0x38
        s_load_dwordx2 s[34:35], s[0:1], 0x40
        s_load_dwordx2 s[36:37], s[0:1], 0x48
        s_wait_kmcnt 0x0
        s_mov_b32 s14, ttmp9
        s_mul_i32 s15, s14, s10
        s_mul_i32 s28, s14, s24
        s_add_u32 s28, s25, s28
        s_cmp_eq_u32 s24, 0
        s_cselect_b32 s28, s15, s28
        // Rows that belong to a group whose stride differs from the row stride — the heads
        // of one token inside a chunk, whose blocks are contiguous but whose tokens are a
        // channel span apart — need both, and are normalized where they lie.
        s_cmp_eq_u32 s26, 0
        s_cbranch_scc1 .Lplain
        v_mov_b32 v30, s14
        v_cvt_f32_u32 v32, s26
        v_rcp_iflag_f32 v32, v32
        s_nop 1
        v_mul_f32 v32, 0x3f7ffffc, v32
        v_cvt_f32_u32 v34, v30
        v_mul_f32 v32, v34, v32
        v_trunc_f32 v32, v32
        v_cvt_u32_f32 v32, v32
        v_mul_lo_u32 v34, s26, v32
        v_sub_u32 v34, v30, v34
        v_cmp_ge_u32 vcc_lo, v34, s26
        v_mov_b32 v30, s26
        v_cndmask_b32 v30, 0, v30, vcc_lo
        v_sub_u32 v34, v34, v30
        v_mov_b32 v30, 1
        v_cndmask_b32 v30, 0, v30, vcc_lo
        v_add_u32 v32, v32, v30
        v_readfirstlane_b32 s29, v32
        v_readfirstlane_b32 s30, v34
        s_mul_i32 s28, s29, s27
        s_mul_i32 s31, s30, s10
        s_add_u32 s28, s31, s28
        s_add_u32 s28, s25, s28
        s_mov_b32 s15, s28
.Lplain:
        // A tile's rows are plain rows, `s37` of them to a token: the token and the head
        // this row is come apart here, and the part of the tile address that is theirs
        // alone is formed once.
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lnotile
        v_mov_b32 v30, s14
        v_cvt_f32_u32 v32, s37
        v_rcp_iflag_f32 v32, v32
        s_nop 1
        v_mul_f32 v32, 0x3f7ffffc, v32
        v_cvt_f32_u32 v34, v30
        v_mul_f32 v32, v34, v32
        v_trunc_f32 v32, v32
        v_cvt_u32_f32 v32, v32
        v_mul_lo_u32 v34, s37, v32
        v_sub_u32 v34, v30, v34
        v_cmp_ge_u32 vcc_lo, v34, s37
        v_mov_b32 v30, s37
        s_wait_alu 0xfffd
        v_cndmask_b32 v30, 0, v30, vcc_lo
        v_sub_u32 v34, v34, v30
        v_mov_b32 v30, 1
        v_cndmask_b32 v30, 0, v30, vcc_lo
        v_add_u32 v32, v32, v30
        v_readfirstlane_b32 s38, v32
        v_readfirstlane_b32 s39, v34
        s_lshr_b32 s40, s38, 4
        s_mul_i32 s40, s40, s36
        s_lshl_b32 s40, s40, 5
        s_and_b32 s41, s38, 15
        s_lshl_b32 s41, s41, 4
        s_add_u32 s40, s40, s41
        s_mul_i32 s41, s39, s10
        s_lshl_b32 s41, s41, 5
        s_add_u32 s40, s40, s41
.Lnotile:
        v_lshlrev_b32 v1, 2, v0
        v_mov_b32 v2, 0
        s_mov_b32 s16, 0
        // Four elements to a thread. Every width this model normalizes is a multiple of
        // four, and one element to a thread spent both passes waiting on a four-byte load
        // that nothing could overlap.
        // Holding the whole row in registers across both passes was measured and reverted:
        // it left the continuation where it was and cost a prompt `1044 -> 1020 t/s`, which
        // is what ninety-six registers do to a pass a prompt runs two hundred and fifty-six
        // workgroups of.
        // Four whole passes over the row are issued before any of them is waited on;
        // what the row has left over after those goes through the masked body below.
.Lsumwide:
        s_wait_alu 0xfffe
        s_add_u32 s19, s16, 4096
        s_cmp_gt_u32 s19, s10
        s_cbranch_scc1 .Lsum
        v_add_u32 v48, s16, v1
        v_add_u32 v48, 0, v48
        v_add_u32 v48, s28, v48
        v_lshlrev_b32 v48, 2, v48
        global_load_dwordx4 v[56:59], v48, s[6:7]
        v_add_u32 v49, s16, v1
        v_add_u32 v49, 1024, v49
        v_add_u32 v49, s28, v49
        v_lshlrev_b32 v49, 2, v49
        global_load_dwordx4 v[60:63], v49, s[6:7]
        v_add_u32 v50, s16, v1
        v_add_u32 v50, 2048, v50
        v_add_u32 v50, s28, v50
        v_lshlrev_b32 v50, 2, v50
        global_load_dwordx4 v[64:67], v50, s[6:7]
        v_add_u32 v51, s16, v1
        v_add_u32 v51, 3072, v51
        v_add_u32 v51, s28, v51
        v_lshlrev_b32 v51, 2, v51
        global_load_dwordx4 v[68:71], v51, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v2, v56, v56
        v_fmac_f32 v2, v57, v57
        v_fmac_f32 v2, v58, v58
        v_fmac_f32 v2, v59, v59
        v_fmac_f32 v2, v60, v60
        v_fmac_f32 v2, v61, v61
        v_fmac_f32 v2, v62, v62
        v_fmac_f32 v2, v63, v63
        v_fmac_f32 v2, v64, v64
        v_fmac_f32 v2, v65, v65
        v_fmac_f32 v2, v66, v66
        v_fmac_f32 v2, v67, v67
        v_fmac_f32 v2, v68, v68
        v_fmac_f32 v2, v69, v69
        v_fmac_f32 v2, v70, v70
        v_fmac_f32 v2, v71, v71
        s_add_u32 s16, s16, 4096
        s_branch .Lsumwide
.Lsum:
        v_add_u32 v3, s16, v1
        v_cmp_lt_u32 vcc_lo, v3, s10
        s_and_saveexec_b32 s17, vcc_lo
        v_add_u32 v4, s28, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[16:19], v4, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v2, v16, v16
        v_fmac_f32 v2, v17, v17
        v_fmac_f32 v2, v18, v18
        v_fmac_f32 v2, v19, v19
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s17
        s_add_u32 s16, s16, 1024
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s16, s10
        s_cbranch_scc1 .Lsum
        // across the wave, then across the workgroup
        v_add_f32 v2, v2, v2 row_shr:1 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:2 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:4 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:8 bound_ctrl:0
        v_readlane_b32 s18, v2, 15
        v_mov_b32 v6, s18
        v_add_f32 v2, v2, v6
        v_readlane_b32 s18, v2, 31
        v_lshrrev_b32 v7, 5, v0
        v_and_b32 v8, 31, v0
        v_lshlrev_b32 v9, 2, v7
        s_wait_alu 0xf1ff
        v_mov_b32 v10, s18
        v_cmp_eq_u32 vcc_lo, 0, v8
        s_and_saveexec_b32 s17, vcc_lo
        ds_store_b32 v9, v10
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s17
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        ds_load_b32 v13, v11 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:4
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:8
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:12
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:16
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:20
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:24
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:28
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        v_mul_f32 v12, s13, v12
        v_add_f32 v12, s12, v12
        v_sqrt_f32 v12, v12
        v_rcp_f32 v14, v12
        // pass two: scale, and for the weighted shape apply the weight
        s_mov_b32 s16, 0
        s_cmp_eq_u64 s[22:23], 0
        s_cselect_b32 s21, 0, 1
        s_cmp_eq_u64 s[34:35], 0
        s_cselect_b32 s33, 0, 1
        // The same four passes in flight on the way back out. A gated normalization
        // keeps to the body below, which is the only one that reads a gate.
.Lscalewide:
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lscale
        s_cmp_eq_u32 s33, 0
        s_cbranch_scc0 .Lscale
        s_wait_alu 0xfffe
        s_add_u32 s19, s16, 4096
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s19, s10
        s_cbranch_scc1 .Lscale
        v_add_u32 v88, s16, v1
        v_add_u32 v88, 0, v88
        v_add_u32 v48, s28, v88
        v_lshlrev_b32 v48, 2, v48
        global_load_dwordx4 v[56:59], v48, s[6:7]
        v_lshlrev_b32 v52, 2, v88
        global_load_dwordx4 v[72:75], v52, s[8:9]
        v_add_u32 v89, s16, v1
        v_add_u32 v89, 1024, v89
        v_add_u32 v49, s28, v89
        v_lshlrev_b32 v49, 2, v49
        global_load_dwordx4 v[60:63], v49, s[6:7]
        v_lshlrev_b32 v53, 2, v89
        global_load_dwordx4 v[76:79], v53, s[8:9]
        v_add_u32 v90, s16, v1
        v_add_u32 v90, 2048, v90
        v_add_u32 v50, s28, v90
        v_lshlrev_b32 v50, 2, v50
        global_load_dwordx4 v[64:67], v50, s[6:7]
        v_lshlrev_b32 v54, 2, v90
        global_load_dwordx4 v[80:83], v54, s[8:9]
        v_add_u32 v91, s16, v1
        v_add_u32 v91, 3072, v91
        v_add_u32 v51, s28, v91
        v_lshlrev_b32 v51, 2, v51
        global_load_dwordx4 v[68:71], v51, s[6:7]
        v_lshlrev_b32 v55, 2, v91
        global_load_dwordx4 v[84:87], v55, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v56, v14, v56
        v_mul_f32 v56, v72, v56
        v_mul_f32 v57, v14, v57
        v_mul_f32 v57, v73, v57
        v_mul_f32 v58, v14, v58
        v_mul_f32 v58, v74, v58
        v_mul_f32 v59, v14, v59
        v_mul_f32 v59, v75, v59
        v_add_u32 v48, s15, v88
        v_lshlrev_b32 v48, 2, v48
        global_store_dwordx4 v48, v[56:59], s[4:5]
        s_cmp_eq_u32 s21, 0
        s_cbranch_scc1 .Lnohalfwide0
        v_cvt_f16_f32 v25, v56
        v_cvt_f16_f32 v26, v58
        v_cvt_f16_f32 v27, v57
        v_cvt_f16_f32 v28, v59
        v_pack_b32_f16 v29, v25, v26
        v_pack_b32_f16 v30, v27, v28
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lflathalfwide0
        v_lshrrev_b32 v31, 3, v88
        v_lshlrev_b32 v31, 8, v31
        v_and_b32 v25, 7, v88
        v_lshlrev_b32 v25, 1, v25
        v_add_u32 v31, v31, v25
        v_add_u32 v31, s40, v31
        global_store_dwordx2 v31, v[29:30], s[22:23]
        s_branch .Lhalfstoredwide0
.Lflathalfwide0:
        v_add_u32 v31, s15, v88
        v_lshlrev_b32 v31, 1, v31
        global_store_dwordx2 v31, v[29:30], s[22:23]
.Lhalfstoredwide0:
.Lnohalfwide0:
        v_mul_f32 v60, v14, v60
        v_mul_f32 v60, v76, v60
        v_mul_f32 v61, v14, v61
        v_mul_f32 v61, v77, v61
        v_mul_f32 v62, v14, v62
        v_mul_f32 v62, v78, v62
        v_mul_f32 v63, v14, v63
        v_mul_f32 v63, v79, v63
        v_add_u32 v49, s15, v89
        v_lshlrev_b32 v49, 2, v49
        global_store_dwordx4 v49, v[60:63], s[4:5]
        s_cmp_eq_u32 s21, 0
        s_cbranch_scc1 .Lnohalfwide1
        v_cvt_f16_f32 v25, v60
        v_cvt_f16_f32 v26, v62
        v_cvt_f16_f32 v27, v61
        v_cvt_f16_f32 v28, v63
        v_pack_b32_f16 v29, v25, v26
        v_pack_b32_f16 v30, v27, v28
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lflathalfwide1
        v_lshrrev_b32 v31, 3, v89
        v_lshlrev_b32 v31, 8, v31
        v_and_b32 v25, 7, v89
        v_lshlrev_b32 v25, 1, v25
        v_add_u32 v31, v31, v25
        v_add_u32 v31, s40, v31
        global_store_dwordx2 v31, v[29:30], s[22:23]
        s_branch .Lhalfstoredwide1
.Lflathalfwide1:
        v_add_u32 v31, s15, v89
        v_lshlrev_b32 v31, 1, v31
        global_store_dwordx2 v31, v[29:30], s[22:23]
.Lhalfstoredwide1:
.Lnohalfwide1:
        v_mul_f32 v64, v14, v64
        v_mul_f32 v64, v80, v64
        v_mul_f32 v65, v14, v65
        v_mul_f32 v65, v81, v65
        v_mul_f32 v66, v14, v66
        v_mul_f32 v66, v82, v66
        v_mul_f32 v67, v14, v67
        v_mul_f32 v67, v83, v67
        v_add_u32 v50, s15, v90
        v_lshlrev_b32 v50, 2, v50
        global_store_dwordx4 v50, v[64:67], s[4:5]
        s_cmp_eq_u32 s21, 0
        s_cbranch_scc1 .Lnohalfwide2
        v_cvt_f16_f32 v25, v64
        v_cvt_f16_f32 v26, v66
        v_cvt_f16_f32 v27, v65
        v_cvt_f16_f32 v28, v67
        v_pack_b32_f16 v29, v25, v26
        v_pack_b32_f16 v30, v27, v28
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lflathalfwide2
        v_lshrrev_b32 v31, 3, v90
        v_lshlrev_b32 v31, 8, v31
        v_and_b32 v25, 7, v90
        v_lshlrev_b32 v25, 1, v25
        v_add_u32 v31, v31, v25
        v_add_u32 v31, s40, v31
        global_store_dwordx2 v31, v[29:30], s[22:23]
        s_branch .Lhalfstoredwide2
.Lflathalfwide2:
        v_add_u32 v31, s15, v90
        v_lshlrev_b32 v31, 1, v31
        global_store_dwordx2 v31, v[29:30], s[22:23]
.Lhalfstoredwide2:
.Lnohalfwide2:
        v_mul_f32 v68, v14, v68
        v_mul_f32 v68, v84, v68
        v_mul_f32 v69, v14, v69
        v_mul_f32 v69, v85, v69
        v_mul_f32 v70, v14, v70
        v_mul_f32 v70, v86, v70
        v_mul_f32 v71, v14, v71
        v_mul_f32 v71, v87, v71
        v_add_u32 v51, s15, v91
        v_lshlrev_b32 v51, 2, v51
        global_store_dwordx4 v51, v[68:71], s[4:5]
        s_cmp_eq_u32 s21, 0
        s_cbranch_scc1 .Lnohalfwide3
        v_cvt_f16_f32 v25, v68
        v_cvt_f16_f32 v26, v70
        v_cvt_f16_f32 v27, v69
        v_cvt_f16_f32 v28, v71
        v_pack_b32_f16 v29, v25, v26
        v_pack_b32_f16 v30, v27, v28
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lflathalfwide3
        v_lshrrev_b32 v31, 3, v91
        v_lshlrev_b32 v31, 8, v31
        v_and_b32 v25, 7, v91
        v_lshlrev_b32 v25, 1, v25
        v_add_u32 v31, v31, v25
        v_add_u32 v31, s40, v31
        global_store_dwordx2 v31, v[29:30], s[22:23]
        s_branch .Lhalfstoredwide3
.Lflathalfwide3:
        v_add_u32 v31, s15, v91
        v_lshlrev_b32 v31, 1, v31
        global_store_dwordx2 v31, v[29:30], s[22:23]
.Lhalfstoredwide3:
.Lnohalfwide3:
        s_add_u32 s16, s16, 4096
        s_branch .Lscalewide
.Lscale:
        s_wait_alu 0xfffe
        v_add_u32 v3, s16, v1
        v_cmp_lt_u32 vcc_lo, v3, s10
        s_and_saveexec_b32 s17, vcc_lo
        v_add_u32 v4, s28, v3
        v_lshlrev_b32 v4, 2, v4
        v_add_u32 v24, s15, v3
        v_lshlrev_b32 v24, 2, v24
        global_load_dwordx4 v[16:19], v4, s[6:7]
        v_mov_b32 v20, 1.0
        v_mov_b32 v21, 1.0
        v_mov_b32 v22, 1.0
        v_mov_b32 v23, 1.0
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lunitweight
        v_lshlrev_b32 v15, 2, v3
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
        // A gated normalization is this pass with one more multiplier: the gate through its
        // own logistic, times what the norm produced. A second dispatch over the same row
        // would cost a launch and a round trip for four instructions of work.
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
        s_cmp_eq_u32 s21, 0
        s_cbranch_scc1 .Lnohalf
        v_cvt_f16_f32 v25, v16
        v_cvt_f16_f32 v26, v18
        v_cvt_f16_f32 v27, v17
        v_cvt_f16_f32 v28, v19
        v_pack_b32_f16 v29, v25, v26
        v_pack_b32_f16 v30, v27, v28
        // the half form lands where the row it belongs to lands, not at the offset inside
        // it: a per-head normalization writes its own head's slice of the token
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lflathalf
        v_lshrrev_b32 v31, 3, v3
        v_lshlrev_b32 v31, 8, v31
        v_and_b32 v25, 7, v3
        v_lshlrev_b32 v25, 1, v25
        v_add_u32 v31, v31, v25
        v_add_u32 v31, s40, v31
        global_store_dwordx2 v31, v[29:30], s[22:23]
        s_branch .Lhalfstored
.Lflathalf:
        v_add_u32 v31, s15, v3
        v_lshlrev_b32 v31, 1, v31
        global_store_dwordx2 v31, v[29:30], s[22:23]
.Lhalfstored:
.Lnohalf:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s17
        s_add_u32 s16, s16, 1024
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s16, s10
        s_cbranch_scc1 .Lscale
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
