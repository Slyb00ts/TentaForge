// =============================================================================
// File: silu_half_mx_gfx1201_v1.s
// Description: Project-owned gfx1201 gated activation into the lane-major half-precision tile with the dynamic MXFP4 activation quantize-dequantize folded in: SiluHalf's per-element instructions, one wave a 32-element block of sixteen tokens, Quark's even E8M0 scale and round-half-to-even E2M1 elements, each result exact in half precision.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj silu_half_mx_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] tile, s[6:7] gate, s[8:9] up, s10 -log2(e), s11 one, s12 columns,
        // s13 steps a slice, s14 group bytes, s17 slice shift
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_load_dword s13, s[0:1], 0x24
        s_load_dword s14, s[0:1], 0x28
        s_load_dword s17, s[0:1], 0x30
        s_wait_kmcnt 0x0
        // s23 the token group, s24 the slice, s25 the slice's first column
        s_lshl_b32 s26, 1, s17
        s_sub_u32 s26, s26, 1
        s_and_b32 s24, ttmp9, s26
        s_lshr_b32 s23, ttmp9, s17
        s_mul_i32 s25, s24, s13
        s_lshl_b32 s25, s25, 7
        // s27 the wave, s28 the blocks of the slice; v3 the token, v4 the half of the block
        v_lshrrev_b32 v2, 5, v0
        v_readfirstlane_b32 s27, v2
        s_lshl_b32 s28, s13, 2
        v_and_b32 v1, 31, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        // the token's row in floats, v5, and its lane's slot in the tile, v6
        s_lshl_b32 s29, s23, 4
        v_add_u32 v5, s29, v3
        v_mul_lo_u32 v5, s12, v5
        v_lshlrev_b32 v6, 4, v3
        s_mul_i32 s29, s23, s14
        s_wait_alu 0xfffe
        v_add_u32 v6, s29, v6
        s_mov_b32 s21, 0x80000000
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        s_mov_b32 s30, s27
.Lblock:
        s_cmp_lt_u32 s30, s28
        s_cbranch_scc0 .Ldone
        // the block's first column, s22, and this lane's sixteen: v8 in bytes of the rows
        s_lshl_b32 s22, s30, 5
        s_wait_alu 0xfffe
        s_add_u32 s22, s22, s25
        v_lshlrev_b32 v7, 4, v4
        s_wait_alu 0xfffe
        v_add_u32 v7, s22, v7
        v_add_u32 v8, v5, v7
        v_lshlrev_b32 v8, 2, v8
        // and its tile: (column / 16) * 512 past the group, the lane's slot within it
        v_lshrrev_b32 v9, 4, v7
        v_lshlrev_b32 v9, 9, v9
        v_add_u32 v9, v6, v9
        global_load_dwordx4 v[10:13], v8, s[6:7] offset:0
        global_load_dwordx4 v[14:17], v8, s[6:7] offset:16
        global_load_dwordx4 v[18:21], v8, s[6:7] offset:32
        global_load_dwordx4 v[22:25], v8, s[6:7] offset:48
        global_load_dwordx4 v[36:39], v8, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v8, s[8:9] offset:16
        global_load_dwordx4 v[44:47], v8, s[8:9] offset:32
        global_load_dwordx4 v[48:51], v8, s[8:9] offset:48
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // SiluHalf's activation, value by value in its own order: the gate's logistic
        // as exp, add one, reciprocal, then gate times up times it
        v_mul_f32 v26, v10, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v10, v10, v36
        v_mul_f32 v10, v10, v26
        v_mul_f32 v26, v11, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v11, v11, v37
        v_mul_f32 v11, v11, v26
        v_mul_f32 v26, v12, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v12, v12, v38
        v_mul_f32 v12, v12, v26
        v_mul_f32 v26, v13, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v13, v13, v39
        v_mul_f32 v13, v13, v26
        v_mul_f32 v26, v14, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v14, v14, v40
        v_mul_f32 v14, v14, v26
        v_mul_f32 v26, v15, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v15, v15, v41
        v_mul_f32 v15, v15, v26
        v_mul_f32 v26, v16, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v16, v16, v42
        v_mul_f32 v16, v16, v26
        v_mul_f32 v26, v17, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v17, v17, v43
        v_mul_f32 v17, v17, v26
        v_mul_f32 v26, v18, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v18, v18, v44
        v_mul_f32 v18, v18, v26
        v_mul_f32 v26, v19, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v19, v19, v45
        v_mul_f32 v19, v19, v26
        v_mul_f32 v26, v20, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v20, v20, v46
        v_mul_f32 v20, v20, v26
        v_mul_f32 v26, v21, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v21, v21, v47
        v_mul_f32 v21, v21, v26
        v_mul_f32 v26, v22, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v22, v22, v48
        v_mul_f32 v22, v22, v26
        v_mul_f32 v26, v23, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v23, v23, v49
        v_mul_f32 v23, v23, v26
        v_mul_f32 v26, v24, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v24, v24, v50
        v_mul_f32 v24, v24, v26
        v_mul_f32 v26, v25, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v25, v25, v51
        v_mul_f32 v25, v25, v26
        // the conversion's narrowing, and the half widened back, exactly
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
        v_cvt_f16_f32 v26, v18
        v_cvt_f32_f16 v18, v26
        v_cvt_f16_f32 v26, v19
        v_cvt_f32_f16 v19, v26
        v_cvt_f16_f32 v26, v20
        v_cvt_f32_f16 v20, v26
        v_cvt_f16_f32 v26, v21
        v_cvt_f32_f16 v21, v26
        v_cvt_f16_f32 v26, v22
        v_cvt_f32_f16 v22, v26
        v_cvt_f16_f32 v26, v23
        v_cvt_f32_f16 v23, v26
        v_cvt_f16_f32 v26, v24
        v_cvt_f32_f16 v24, v26
        v_cvt_f16_f32 v26, v25
        v_cvt_f32_f16 v25, v26
        // amax over the block: this lane's sixteen, then the other half's lane
        v_mov_b32 v60, 0
        v_maximum_f32 v60, |v10|, v60
        v_maximum_f32 v60, |v11|, v60
        v_maximum_f32 v60, |v12|, v60
        v_maximum_f32 v60, |v13|, v60
        v_maximum_f32 v60, |v14|, v60
        v_maximum_f32 v60, |v15|, v60
        v_maximum_f32 v60, |v16|, v60
        v_maximum_f32 v60, |v17|, v60
        v_maximum_f32 v60, |v18|, v60
        v_maximum_f32 v60, |v19|, v60
        v_maximum_f32 v60, |v20|, v60
        v_maximum_f32 v60, |v21|, v60
        v_maximum_f32 v60, |v22|, v60
        v_maximum_f32 v60, |v23|, v60
        v_maximum_f32 v60, |v24|, v60
        v_maximum_f32 v60, |v25|, v60
        v_permlanex16_b32 v27, v60, s40, s41
        v_maximum_f32 v60, v60, v27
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
        s_wait_alu 0xfffd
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
        v_mul_f32 v63, v62, |v18|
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
        v_and_b32 v67, s21, v18
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v18, v66, v67
        v_mul_f32 v63, v62, |v19|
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
        v_and_b32 v67, s21, v19
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v19, v66, v67
        v_mul_f32 v63, v62, |v20|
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
        v_and_b32 v67, s21, v20
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v20, v66, v67
        v_mul_f32 v63, v62, |v21|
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
        v_and_b32 v67, s21, v21
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v21, v66, v67
        v_mul_f32 v63, v62, |v22|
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
        v_and_b32 v67, s21, v22
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v22, v66, v67
        v_mul_f32 v63, v62, |v23|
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
        v_and_b32 v67, s21, v23
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v23, v66, v67
        v_mul_f32 v63, v62, |v24|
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
        v_and_b32 v67, s21, v24
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v24, v66, v67
        v_mul_f32 v63, v62, |v25|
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
        v_and_b32 v67, s21, v25
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v25, v66, v67
        // narrowed and packed in the lane order the products read: 0 2, 1 3, 4 6, 5 7
        v_cvt_pk_rtz_f16_f32 v28, v10, v12
        v_cvt_pk_rtz_f16_f32 v29, v11, v13
        v_cvt_pk_rtz_f16_f32 v30, v14, v16
        v_cvt_pk_rtz_f16_f32 v31, v15, v17
        v_cvt_pk_rtz_f16_f32 v32, v18, v20
        v_cvt_pk_rtz_f16_f32 v33, v19, v21
        v_cvt_pk_rtz_f16_f32 v34, v22, v24
        v_cvt_pk_rtz_f16_f32 v35, v23, v25
        global_store_dwordx4 v9, v[28:31], s[4:5]
        global_store_dwordx4 v9, v[32:35], s[4:5] offset:256
        s_add_u32 s30, s30, 8
        s_branch .Lblock
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
