// =============================================================================
// File: silu_half_flat_mx_gfx1201_v1.s
// Description: gfx1201 gated activation of one token with the dynamic MXFP4 activation quantize-dequantize folded in: silu_half_flat's per-element instructions, then Quark's even E8M0 scale and round-half-to-even E2M1 elements over a block of thirty-two held by four lanes, each result exact in half precision, written in the order the single-token matrix products read.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj silu_half_flat_mx_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_wait_kmcnt 0x0
        s_mov_b32 s21, 0x80000000
        v_lshl_add_u32 v1, ttmp9, 8, v0
        v_lshlrev_b32 v2, 3, v1
        // The width need not divide the workgroup, so the tail is masked rather than
        // rounded up into whatever follows the buffer.
        v_cmp_gt_u32 vcc_lo, s12, v2
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Ldone
        v_lshlrev_b32 v3, 2, v2
        v_lshlrev_b32 v4, 1, v2
        global_load_dwordx4 v[10:13], v3, s[6:7]
        global_load_dwordx4 v[14:17], v3, s[6:7] offset:16
        global_load_dwordx4 v[30:33], v3, s[8:9]
        global_load_dwordx4 v[34:37], v3, s[8:9] offset:16
        s_wait_loadcnt 0x0
        // the gate through its own logistic, times the up projection (silu_half_flat's)
        v_mul_f32 v18, v10, s10
        v_mul_f32 v19, v11, s10
        v_mul_f32 v20, v12, s10
        v_mul_f32 v21, v13, s10
        v_mul_f32 v22, v14, s10
        v_mul_f32 v23, v15, s10
        v_mul_f32 v24, v16, s10
        v_mul_f32 v25, v17, s10
        v_exp_f32 v18, v18
        v_exp_f32 v19, v19
        v_exp_f32 v20, v20
        v_exp_f32 v21, v21
        v_exp_f32 v22, v22
        v_exp_f32 v23, v23
        v_exp_f32 v24, v24
        v_exp_f32 v25, v25
        v_add_f32 v18, s11, v18
        v_add_f32 v19, s11, v19
        v_add_f32 v20, s11, v20
        v_add_f32 v21, s11, v21
        v_add_f32 v22, s11, v22
        v_add_f32 v23, s11, v23
        v_add_f32 v24, s11, v24
        v_add_f32 v25, s11, v25
        v_rcp_f32 v18, v18
        v_rcp_f32 v19, v19
        v_rcp_f32 v20, v20
        v_rcp_f32 v21, v21
        v_rcp_f32 v22, v22
        v_rcp_f32 v23, v23
        v_rcp_f32 v24, v24
        v_rcp_f32 v25, v25
        v_mul_f32 v10, v10, v30
        v_mul_f32 v11, v11, v31
        v_mul_f32 v12, v12, v32
        v_mul_f32 v13, v13, v33
        v_mul_f32 v14, v14, v34
        v_mul_f32 v15, v15, v35
        v_mul_f32 v16, v16, v36
        v_mul_f32 v17, v17, v37
        v_mul_f32 v10, v10, v18
        v_mul_f32 v11, v11, v19
        v_mul_f32 v12, v12, v20
        v_mul_f32 v13, v13, v21
        v_mul_f32 v14, v14, v22
        v_mul_f32 v15, v15, v23
        v_mul_f32 v16, v16, v24
        v_mul_f32 v17, v17, v25
        // the narrowing the store made, and the half widened back, exactly
        v_cvt_f16_f32 v26, v10
        v_cvt_f32_f16 v10, v26
        v_cvt_f16_f32 v26, v11
        v_cvt_f32_f16 v11, v26
        v_cvt_f16_f32 v26, v12
        v_cvt_f32_f16 v12, v26
        v_cvt_f16_f32 v26, v13
        v_cvt_f32_f16 v13, v26
        v_cvt_f16_f32 v26, v14
        v_cvt_f32_f16 v14, v26
        v_cvt_f16_f32 v26, v15
        v_cvt_f32_f16 v15, v26
        v_cvt_f16_f32 v26, v16
        v_cvt_f32_f16 v16, v26
        v_cvt_f16_f32 v26, v17
        v_cvt_f32_f16 v17, v26
        // amax over the block: this lane's eight, then the quad's four lanes
        v_mov_b32 v60, 0
        v_maximum_f32 v60, |v10|, v60
        v_maximum_f32 v60, |v11|, v60
        v_maximum_f32 v60, |v12|, v60
        v_maximum_f32 v60, |v13|, v60
        v_maximum_f32 v60, |v14|, v60
        v_maximum_f32 v60, |v15|, v60
        v_maximum_f32 v60, |v16|, v60
        v_maximum_f32 v60, |v17|, v60
        v_maximum_f32 v60, v60, v60 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v60, v60, v60 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_u32 v60, 0x200000, v60
        v_bfe_u32 v60, v60, 23, 8
        v_subrev_nc_u32 v60, 129, v60
        v_max_i32 v60, 0xffffff81, v60
        v_add_u32 v61, 127, v60
        v_lshlrev_b32 v61, 23, v61
        v_sub_nc_u32 v62, 127, v60
        v_lshlrev_b32 v62, 23, v62
        v_mul_f32 v63, v62, |v10|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v10
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v10, v66, v67
        v_mul_f32 v63, v62, |v11|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v11
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v11, v66, v67
        v_mul_f32 v63, v62, |v12|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v12
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v12, v66, v67
        v_mul_f32 v63, v62, |v13|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v13
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v13, v66, v67
        v_mul_f32 v63, v62, |v14|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v14
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v14, v66, v67
        v_mul_f32 v63, v62, |v15|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v15
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v15, v66, v67
        v_mul_f32 v63, v62, |v16|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v16
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v16, v66, v67
        v_mul_f32 v63, v62, |v17|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v17
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v17, v66, v67
        // packed where silu_half_flat packs them: 0 2, 1 3, 4 6, 5 7
        v_cvt_pk_rtz_f16_f32 v26, v10, v12
        v_cvt_pk_rtz_f16_f32 v27, v11, v13
        v_cvt_pk_rtz_f16_f32 v28, v14, v16
        v_cvt_pk_rtz_f16_f32 v29, v15, v17
        global_store_dwordx4 v4, v[26:29], s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
