// =============================================================================
// File: rms_row_gfx1201_v1.s
// Description: Project-owned gfx1201 root-mean-square normalization of one row per workgroup, over a width the host passes, against a weight vector. One kernel serves the hidden state, an attention head and a recurrence head.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj rms_row_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dwordx4 s[24:27], s[0:1], 0x28
        s_load_dwordx2 s[22:23], s[0:1], 0x38
        s_load_dwordx2 s[34:35], s[0:1], 0x40
        s_load_dwordx2 s[36:37], s[0:1], 0x48
        // the pending sum of a tensor-parallel exchange: s[44:45] and s[46:47] are the two
        // partials, s48 the rows that carry one; a zero address means no fold
        s_load_dwordx4 s[44:47], s[0:1], 0x50
        s_load_dword s48, s[0:1], 0x60
        // s52: the partials are a compressed exchange, its scales at this offset (S19)
        s_load_dword s52, s[0:1], 0x64
        // s50: the half form is MXFP4-quantized as it is written (TF-P02-095 S17)
        s_load_dword s50, s[0:1], 0x68
        // s[56:57] and s[58:59]: the codes form's E4M3 tile and token scales (S2-2b)
        s_load_dwordx4 s[56:59], s[0:1], 0x70
        s_wait_kmcnt 0x0
        s_mov_b32 s14, ttmp9
        s_cmp_eq_u64 s[44:45], 0
        s_cselect_b32 s49, 0, 1
        s_cmp_ge_u32 s14, s48
        s_cselect_b32 s49, 0, s49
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
.Lsum:
        v_add_u32 v3, s16, v1
        v_cmp_lt_u32 vcc_lo, v3, s10
        s_and_saveexec_b32 s17, vcc_lo
        v_add_u32 v4, s28, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[16:19], v4, s[6:7]
        // A row that carries the sum of an exchange's two partials takes it here: the
        // residual plus the sum of the two, in the order the elementwise pass added them,
        // written back so that the next block adds onto it, and then normalized.
        s_cmp_eq_u32 s49, 0
        s_cbranch_scc1 .Lnofold
        s_bitcmp1_b32 s52, 31
        s_cbranch_scc1 .Lfoldforms
        s_cmp_eq_u32 s52, 0
        s_cbranch_scc0 .Lfoldcompressed
        global_load_dwordx4 v[20:23], v4, s[44:45]
        global_load_dwordx4 v[32:35], v4, s[46:47]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lfoldsum
        // the BF16 exchange (EXCHANGE_FORMS): each partial's four values in the form its bits
        // name, f32, f32 rounded to BF16, or four stored BF16 values at half the offset
.Lfoldforms:
        // both partials' loads in flight before one wait: s53 the first's form, s54 the
        // second's; stored values are read at half the element's offset (v36)
        v_lshrrev_b32 v36, 1, v4
        s_bfe_u32 s53, s52, 0x20000
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s53, 2
        s_cbranch_scc1 .Lfoldstored_a
        global_load_dwordx4 v[20:23], v4, s[44:45]
        s_branch .Lfoldissued_a
.Lfoldstored_a:
        global_load_dwordx2 v[38:39], v36, s[44:45]
.Lfoldissued_a:
        s_bfe_u32 s54, s52, 0x20002
        s_cmp_eq_u32 s54, 2
        s_cbranch_scc1 .Lfoldstored_b
        global_load_dwordx4 v[32:35], v4, s[46:47]
        s_branch .Lfoldissued_b
.Lfoldstored_b:
        global_load_dwordx2 v[42:43], v36, s[46:47]
.Lfoldissued_b:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_eq_u32 s53, 2
        s_cbranch_scc1 .Lfoldwiden_a
        s_cmp_eq_u32 s53, 1
        s_cbranch_scc0 .Lfoldread_a
        v_bfe_u32 v40, v20, 16, 1
        v_add3_u32 v40, v20, v40, 0x7fff
        v_cmp_u_f32 vcc_lo, v20, v20
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v40, v40, 0x7fc00000, vcc_lo
        v_and_b32 v20, 0xffff0000, v40
        v_bfe_u32 v40, v21, 16, 1
        v_add3_u32 v40, v21, v40, 0x7fff
        v_cmp_u_f32 vcc_lo, v21, v21
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v40, v40, 0x7fc00000, vcc_lo
        v_and_b32 v21, 0xffff0000, v40
        v_bfe_u32 v40, v22, 16, 1
        v_add3_u32 v40, v22, v40, 0x7fff
        v_cmp_u_f32 vcc_lo, v22, v22
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v40, v40, 0x7fc00000, vcc_lo
        v_and_b32 v22, 0xffff0000, v40
        v_bfe_u32 v40, v23, 16, 1
        v_add3_u32 v40, v23, v40, 0x7fff
        v_cmp_u_f32 vcc_lo, v23, v23
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v40, v40, 0x7fc00000, vcc_lo
        v_and_b32 v23, 0xffff0000, v40
        s_branch .Lfoldread_a
.Lfoldwiden_a:
        v_lshlrev_b32 v20, 16, v38
        v_and_b32 v21, 0xffff0000, v38
        v_lshlrev_b32 v22, 16, v39
        v_and_b32 v23, 0xffff0000, v39
.Lfoldread_a:
        s_cmp_eq_u32 s54, 2
        s_cbranch_scc1 .Lfoldwiden_b
        s_cmp_eq_u32 s54, 1
        s_cbranch_scc0 .Lfoldread_b
        v_bfe_u32 v40, v32, 16, 1
        v_add3_u32 v40, v32, v40, 0x7fff
        v_cmp_u_f32 vcc_lo, v32, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v40, v40, 0x7fc00000, vcc_lo
        v_and_b32 v32, 0xffff0000, v40
        v_bfe_u32 v40, v33, 16, 1
        v_add3_u32 v40, v33, v40, 0x7fff
        v_cmp_u_f32 vcc_lo, v33, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v40, v40, 0x7fc00000, vcc_lo
        v_and_b32 v33, 0xffff0000, v40
        v_bfe_u32 v40, v34, 16, 1
        v_add3_u32 v40, v34, v40, 0x7fff
        v_cmp_u_f32 vcc_lo, v34, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v40, v40, 0x7fc00000, vcc_lo
        v_and_b32 v34, 0xffff0000, v40
        v_bfe_u32 v40, v35, 16, 1
        v_add3_u32 v40, v35, v40, 0x7fff
        v_cmp_u_f32 vcc_lo, v35, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v40, v40, 0x7fc00000, vcc_lo
        v_and_b32 v35, 0xffff0000, v40
        s_branch .Lfoldread_b
.Lfoldwiden_b:
        v_lshlrev_b32 v32, 16, v42
        v_and_b32 v33, 0xffff0000, v42
        v_lshlrev_b32 v34, 16, v43
        v_and_b32 v35, 0xffff0000, v43
.Lfoldread_b:
        s_branch .Lfoldsum
        // a compressed exchange: four E4M3 codes at the element's index in each partial
        // and the scale of their sixteen at s52 + index / 16 * 4
.Lfoldcompressed:
        v_lshrrev_b32 v36, 2, v4
        global_load_dword v40, v36, s[44:45]
        global_load_dword v41, v36, s[46:47]
        v_lshrrev_b32 v37, 6, v4
        v_lshlrev_b32 v37, 2, v37
        v_add_u32 v37, s52, v37
        global_load_dword v38, v37, s[44:45]
        global_load_dword v39, v37, s[46:47]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_pk_f32_fp8_e64 v[20:21], v40
        v_cvt_pk_f32_fp8_e64 v[22:23], v40 op_sel:[1,0]
        v_mul_f32 v20, v38, v20
        v_mul_f32 v21, v38, v21
        v_mul_f32 v22, v38, v22
        v_mul_f32 v23, v38, v23
        v_cvt_pk_f32_fp8_e64 v[32:33], v41
        v_cvt_pk_f32_fp8_e64 v[34:35], v41 op_sel:[1,0]
        v_mul_f32 v32, v39, v32
        v_mul_f32 v33, v39, v33
        v_mul_f32 v34, v39, v34
        v_mul_f32 v35, v39, v35
.Lfoldsum:
        v_add_f32 v20, v20, v32
        v_add_f32 v21, v21, v33
        v_add_f32 v22, v22, v34
        v_add_f32 v23, v23, v35
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        global_store_dwordx4 v4, v[16:19], s[6:7]
.Lnofold:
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
        // the second pass reads the row back, and what this wave wrote has to be what it
        // reads: the stores are waited for and the vector cache is dropped
        s_cmp_eq_u32 s49, 0
        s_cbranch_scc1 .Lnoinvalidate
        s_wait_storecnt 0x0
        global_inv scope:SCOPE_SE
.Lnoinvalidate:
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
        v_mov_b32 v60, 0
        s_cmp_eq_u64 s[22:23], 0
        s_cselect_b32 s21, 0, 1
        s_cmp_eq_u64 s[34:35], 0
        s_cselect_b32 s33, 0, 1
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
        // the per-token E4M3 form writes nothing here: it meets the row's maximum of the
        // halves this pass would write, and writes them in a third pass ([`fp8_half_form`])
        s_cmp_lt_u32 s50, 2
        s_cbranch_scc1 .Lnotfp8
        v_cvt_f16_f32 v25, v16
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v60, |v25|, v60
        v_cvt_f16_f32 v25, v17
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v60, |v25|, v60
        v_cvt_f16_f32 v25, v18
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v60, |v25|, v60
        v_cvt_f16_f32 v25, v19
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v60, |v25|, v60
        // the codes forms write a half form too, for the planes kept on the checkpoint's
        // MXFP4 quantization: the plain halves (mode 3), or their MXFP4 form (mode 4)
        s_cmp_eq_u32 s50, 3
        s_cbranch_scc1 .Lplainhalf
        s_cmp_eq_u32 s50, 4
        s_cbranch_scc1 .Lmxhalf
        s_branch .Lnohalf
.Lnotfp8:
        s_cmp_eq_u32 s50, 0
        s_cbranch_scc1 .Lplainhalf
.Lmxhalf:
        v_cvt_f16_f32 v25, v16
        v_cvt_f32_f16 v40, v25
        v_cvt_f16_f32 v25, v17
        v_cvt_f32_f16 v41, v25
        v_cvt_f16_f32 v25, v18
        v_cvt_f32_f16 v42, v25
        v_cvt_f16_f32 v25, v19
        v_cvt_f32_f16 v43, v25
        v_mov_b32 v44, 0
        v_maximum_f32 v44, |v40|, v44
        v_maximum_f32 v44, |v41|, v44
        v_maximum_f32 v44, |v42|, v44
        v_maximum_f32 v44, |v43|, v44
        v_maximum_f32 v44, v44, v44 row_xmask:1
        v_maximum_f32 v44, v44, v44 row_xmask:2
        v_maximum_f32 v44, v44, v44 row_xmask:4
        v_add_u32 v44, 0x200000, v44
        v_bfe_u32 v44, v44, 23, 8
        v_subrev_nc_u32 v44, 129, v44
        v_max_i32 v44, 0xffffff81, v44
        v_add_u32 v45, 127, v44
        v_lshlrev_b32 v45, 23, v45
        v_sub_nc_u32 v46, 127, v44
        v_lshlrev_b32 v46, 23, v46
        s_mov_b32 s51, 0x80000000
        v_mul_f32 v27, v46, |v40|
        v_add_f32 v28, v27, v27
        v_rndne_f32 v28, v28
        v_mul_f32 v28, 0.5, v28
        v_rndne_f32 v29, v27
        v_mul_f32 v30, 0.5, v27
        v_rndne_f32 v30, v30
        v_add_f32 v30, v30, v30
        v_minimum_f32 v30, 0x40c00000, v30
        v_cmp_gt_f32 vcc_lo, 4.0, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v30, v30, v29, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v30, v30, v28, vcc_lo
        v_mul_f32 v30, v45, v30
        s_wait_alu 0xfffe
        v_and_b32 v47, s51, v40
        v_cmp_neq_f32 vcc_lo, 0, v30
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v40, v30, v47
        v_mul_f32 v27, v46, |v41|
        v_add_f32 v28, v27, v27
        v_rndne_f32 v28, v28
        v_mul_f32 v28, 0.5, v28
        v_rndne_f32 v29, v27
        v_mul_f32 v30, 0.5, v27
        v_rndne_f32 v30, v30
        v_add_f32 v30, v30, v30
        v_minimum_f32 v30, 0x40c00000, v30
        v_cmp_gt_f32 vcc_lo, 4.0, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v30, v30, v29, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v30, v30, v28, vcc_lo
        v_mul_f32 v30, v45, v30
        v_and_b32 v47, s51, v41
        v_cmp_neq_f32 vcc_lo, 0, v30
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v41, v30, v47
        v_mul_f32 v27, v46, |v42|
        v_add_f32 v28, v27, v27
        v_rndne_f32 v28, v28
        v_mul_f32 v28, 0.5, v28
        v_rndne_f32 v29, v27
        v_mul_f32 v30, 0.5, v27
        v_rndne_f32 v30, v30
        v_add_f32 v30, v30, v30
        v_minimum_f32 v30, 0x40c00000, v30
        v_cmp_gt_f32 vcc_lo, 4.0, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v30, v30, v29, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v30, v30, v28, vcc_lo
        v_mul_f32 v30, v45, v30
        v_and_b32 v47, s51, v42
        v_cmp_neq_f32 vcc_lo, 0, v30
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v42, v30, v47
        v_mul_f32 v27, v46, |v43|
        v_add_f32 v28, v27, v27
        v_rndne_f32 v28, v28
        v_mul_f32 v28, 0.5, v28
        v_rndne_f32 v29, v27
        v_mul_f32 v30, 0.5, v27
        v_rndne_f32 v30, v30
        v_add_f32 v30, v30, v30
        v_minimum_f32 v30, 0x40c00000, v30
        v_cmp_gt_f32 vcc_lo, 4.0, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v30, v30, v29, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v30, v30, v28, vcc_lo
        v_mul_f32 v30, v45, v30
        v_and_b32 v47, s51, v43
        v_cmp_neq_f32 vcc_lo, 0, v30
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v43, v30, v47
        v_cvt_pk_rtz_f16_f32 v29, v40, v42
        v_cvt_pk_rtz_f16_f32 v30, v41, v43
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lflathalfmx
        v_lshrrev_b32 v31, 3, v3
        v_lshlrev_b32 v31, 8, v31
        v_and_b32 v25, 7, v3
        v_lshlrev_b32 v25, 1, v25
        v_add_u32 v31, v31, v25
        v_add_u32 v31, s40, v31
        global_store_dwordx2 v31, v[29:30], s[22:23]
        s_branch .Lhalfstoredmx
.Lflathalfmx:
        v_add_u32 v31, s15, v3
        v_lshlrev_b32 v31, 1, v31
        global_store_dwordx2 v31, v[29:30], s[22:23]
.Lhalfstoredmx:
        s_branch .Lnohalf
.Lplainhalf:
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
        s_cmp_eq_u32 s21, 0
        s_cbranch_scc1 .Lfp8done
        s_cmp_lt_u32 s50, 2
        s_cbranch_scc1 .Lfp8done
        // the row's maximum: a wave's sixteen-lane rows, its two halves, then its eight waves
        v_maximum_f32 v60, v60, v60 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v60, v60, v60 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v60, v60, v60 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v60, v60, v60 row_xmask:8 row_mask:0xf bank_mask:0xf
        s_mov_b32 s53, 0x76543210
        s_mov_b32 s54, 0xfedcba98
        s_wait_alu 0xfffe
        v_permlanex16_b32 v63, v60, s53, s54
        v_maximum_f32 v60, v63, v60
        v_lshrrev_b32 v7, 5, v0
        v_and_b32 v8, 31, v0
        v_lshlrev_b32 v9, 2, v7
        v_cmp_eq_u32 vcc_lo, 0, v8
        s_and_saveexec_b32 s17, vcc_lo
        ds_store_b32 v9, v60 offset:32
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s17
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v11, 0
        v_mov_b32 v61, 0
        ds_load_b32 v13, v11 offset:32
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v13, v61
        ds_load_b32 v13, v11 offset:36
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v13, v61
        ds_load_b32 v13, v11 offset:40
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v13, v61
        ds_load_b32 v13, v11 offset:44
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v13, v61
        ds_load_b32 v13, v11 offset:48
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v13, v61
        ds_load_b32 v13, v11 offset:52
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v13, v61
        ds_load_b32 v13, v11 offset:56
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v13, v61
        ds_load_b32 v13, v11 offset:60
        s_wait_dscnt 0x0
        v_maximum_f32 v61, v13, v61
        // the scale, kept from zero, and its reciprocal: write_fp8's three instructions
        v_maximum_f32 v61, 0x0da24260, v61
        v_mul_f32 v61, 0x3b124925, v61
        v_rcp_f32 v62, v61
        s_mov_b32 s53, 0x43e00000
        s_mov_b32 s54, 0xc3e00000
        // the codes forms: thread zero writes the scale; s55 the token's place in the tile,
        // (t / 16) * width * 16 + (t mod 16) * 8, t the workgroup
        s_cmp_lt_u32 s50, 3
        s_cbranch_scc1 .Lfp8noscale
        v_cmp_eq_u32 vcc_lo, 0, v0
        s_and_saveexec_b32 s17, vcc_lo
        s_lshl_b32 s18, ttmp9, 2
        s_wait_alu 0xfffe
        v_mov_b32 v26, s18
        global_store_dword v26, v61, s[58:59]
        s_mov_b32 exec_lo, s17
        s_lshr_b32 s55, ttmp9, 4
        s_wait_alu 0xfffe
        s_mul_i32 s55, s55, s10
        s_wait_alu 0xfffe
        s_lshl_b32 s55, s55, 4
        s_and_b32 s18, ttmp9, 15
        s_wait_alu 0xfffe
        s_lshl_b32 s18, s18, 3
        s_wait_alu 0xfffe
        s_add_u32 s55, s55, s18
.Lfp8noscale:
        // the row this workgroup wrote is read back: its stores waited for, the cache dropped
        s_wait_storecnt 0x0
        global_inv scope:SCOPE_SE
        s_mov_b32 s16, 0
.Lfp8pass:
        s_wait_alu 0xfffe
        v_add_u32 v3, s16, v1
        v_cmp_lt_u32 vcc_lo, v3, s10
        s_and_saveexec_b32 s17, vcc_lo
        v_add_u32 v24, s15, v3
        v_lshlrev_b32 v24, 2, v24
        global_load_dwordx4 v[16:19], v24, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f16_f32 v25, v16
        v_cvt_f32_f16 v16, v25
        v_mul_f32 v16, v62, v16
        v_maximum_f32 v16, s54, v16
        v_minimum_f32 v16, s53, v16
        v_cvt_f16_f32 v25, v17
        v_cvt_f32_f16 v17, v25
        v_mul_f32 v17, v62, v17
        v_maximum_f32 v17, s54, v17
        v_minimum_f32 v17, s53, v17
        v_cvt_f16_f32 v25, v18
        v_cvt_f32_f16 v18, v25
        v_mul_f32 v18, v62, v18
        v_maximum_f32 v18, s54, v18
        v_minimum_f32 v18, s53, v18
        v_cvt_f16_f32 v25, v19
        v_cvt_f32_f16 v19, v25
        v_mul_f32 v19, v62, v19
        v_maximum_f32 v19, s54, v19
        v_minimum_f32 v19, s53, v19
        v_cvt_pk_fp8_f32 v66, v16, v17
        v_cvt_pk_fp8_f32 v66, v18, v19 op_sel:[0,0,1]
        // the codes forms: the four codes at (c / 8) * 128 + c mod 8 past the token's place
        s_cmp_lt_u32 s50, 3
        s_cbranch_scc1 .Lfp8halves
        v_lshrrev_b32 v26, 3, v3
        v_lshlrev_b32 v26, 7, v26
        v_and_b32 v27, 7, v3
        v_add3_u32 v26, v26, v27, s55
        global_store_dword v26, v66, s[56:57]
        s_branch .Lfp8next
.Lfp8halves:
        v_cvt_pk_f32_fp8 v[64:65], v66 op_sel:[0,0]
        v_mul_f32 v16, v61, v64
        v_mul_f32 v17, v61, v65
        v_cvt_pk_f32_fp8 v[64:65], v66 op_sel:[1,0]
        v_mul_f32 v18, v61, v64
        v_mul_f32 v19, v61, v65
        // narrowed and packed in the plain form's slots
        v_cvt_f16_f32 v25, v16
        v_cvt_f16_f32 v26, v18
        v_cvt_f16_f32 v27, v17
        v_cvt_f16_f32 v28, v19
        v_pack_b32_f16 v29, v25, v26
        v_pack_b32_f16 v30, v27, v28
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lflathalffp8
        v_lshrrev_b32 v31, 3, v3
        v_lshlrev_b32 v31, 8, v31
        v_and_b32 v25, 7, v3
        v_lshlrev_b32 v25, 1, v25
        v_add_u32 v31, v31, v25
        v_add_u32 v31, s40, v31
        global_store_dwordx2 v31, v[29:30], s[22:23]
        s_branch .Lhalfstoredfp8
.Lflathalffp8:
        v_add_u32 v31, s15, v3
        v_lshlrev_b32 v31, 1, v31
        global_store_dwordx2 v31, v[29:30], s[22:23]
.Lhalfstoredfp8:
.Lfp8next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s17
        s_add_u32 s16, s16, 1024
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s16, s10
        s_cbranch_scc1 .Lfp8pass
.Lfp8done:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
