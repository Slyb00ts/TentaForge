// =============================================================================
// File: mx_quantize_half_gfx1201_v1.s
// Description: Project-owned gfx1201 dynamic MXFP4 quantize-dequantize of half-precision activations in place, one thread a 32-element block: Quark's even E8M0 scale and round-half-to-even E2M1 elements saturated at six, each result exact in half precision.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mx_quantize_half_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] activations, s6 blocks, s7 blocks a token, s8 tile layout, s9 steps a token
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        s_wait_kmcnt 0x0
        s_mov_b32 s10, ttmp9
        s_mul_i32 s10, s10, 256
        v_add_u32 v1, s10, v0
        v_cmp_gt_u32 vcc_lo, s6, v1
        s_and_saveexec_b32 s11, vcc_lo
        s_cbranch_execz .Ldone
        // the four 16-byte chunks of this block: v2, v3, v4, v5
        s_cmp_eq_u32 s8, 0
        s_cbranch_scc0 .Ltile
        v_lshlrev_b32 v2, 6, v1
        v_add_u32 v3, 16, v2
        v_add_u32 v4, 32, v2
        v_add_u32 v5, 48, v2
        s_branch .Laddressed
.Ltile:
        // token t = v6 and block b = v7 of the pass's block v1
        v_mov_b32 v8, v1
        v_cvt_f32_u32 v6, s7
        v_rcp_iflag_f32 v6, v6
        s_nop 1
        v_mul_f32 v6, 0x3f7ffffc, v6
        v_cvt_f32_u32 v7, v8
        v_mul_f32 v6, v7, v6
        v_trunc_f32 v6, v6
        v_cvt_u32_f32 v6, v6
        v_mul_lo_u32 v7, s7, v6
        v_sub_u32 v7, v8, v7
        v_cmp_ge_u32 vcc_lo, v7, s7
        v_mov_b32 v8, s7
        v_cndmask_b32 v8, 0, v8, vcc_lo
        v_sub_u32 v7, v7, v8
        v_mov_b32 v8, 1
        v_cndmask_b32 v8, 0, v8, vcc_lo
        v_add_u32 v6, v6, v8
        // tile = ((t / 16 * S + b / 8) * 8 + b mod 8) * 2
        v_lshrrev_b32 v9, 4, v6
        v_mul_lo_u32 v9, s9, v9
        v_lshrrev_b32 v10, 3, v7
        v_add_u32 v9, v9, v10
        v_lshlrev_b32 v9, 3, v9
        v_and_b32 v10, 7, v7
        v_add_u32 v9, v9, v10
        v_lshlrev_b32 v9, 10, v9
        // A = tile * 512 (the factor two folded into the shift) + 16 (t mod 16)
        v_and_b32 v10, 15, v6
        v_lshlrev_b32 v10, 4, v10
        v_add_u32 v2, v9, v10
        v_add_u32 v3, 0x100, v2
        v_add_u32 v4, 0x200, v2
        v_add_u32 v5, 0x300, v2
.Laddressed:
        global_load_dwordx4 v[12:15], v2, s[4:5]
        global_load_dwordx4 v[16:19], v3, s[4:5]
        global_load_dwordx4 v[20:23], v4, s[4:5]
        global_load_dwordx4 v[24:27], v5, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the 32 values in single precision: v[28:59], value 2k low and 2k + 1 high of v(12 + k)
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
        // amax, rounded to one mantissa bit, ties away from zero; its exponent E
        v_mov_b32 v60, 0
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
        v_add_u32 v60, 0x200000, v60
        v_bfe_u32 v60, v60, 23, 8
        // s = max(E - 129, -127): v61 = 2^s and v62 = 2^-s, both as single-precision bits
        v_subrev_nc_u32 v60, 129, v60
        v_max_i32 v60, 0xffffff81, v60
        v_add_u32 v61, 127, v60
        v_lshlrev_b32 v61, 23, v61
        v_sub_nc_u32 v62, 127, v60
        v_lshlrev_b32 v62, 23, v62
        s_mov_b32 s12, 0x80000000
        // value 0: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v28|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v28
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v28, v66, v67
        // value 1: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v29|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v29
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v29, v66, v67
        // value 2: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v30|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v30
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v30, v66, v67
        // value 3: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v31|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v31
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v31, v66, v67
        // value 4: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v32|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v32
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v32, v66, v67
        // value 5: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v33|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v33
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v33, v66, v67
        // value 6: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v34|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v34
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v34, v66, v67
        // value 7: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v35|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v35
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v35, v66, v67
        // value 8: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v36|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v36
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v36, v66, v67
        // value 9: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v37|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v37
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v37, v66, v67
        // value 10: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v38|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v38
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v38, v66, v67
        // value 11: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v39|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v39
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v39, v66, v67
        // value 12: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v40|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v40
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v40, v66, v67
        // value 13: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v41|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v41
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v41, v66, v67
        // value 14: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v42|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v42
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v42, v66, v67
        // value 15: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v43|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v43
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v43, v66, v67
        // value 16: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v44|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v44
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v44, v66, v67
        // value 17: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v45|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v45
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v45, v66, v67
        // value 18: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v46|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v46
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v46, v66, v67
        // value 19: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v47|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v47
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v47, v66, v67
        // value 20: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v48|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v48
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v48, v66, v67
        // value 21: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v49|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v49
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v49, v66, v67
        // value 22: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v50|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v50
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v50, v66, v67
        // value 23: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v51|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v51
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v51, v66, v67
        // value 24: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v52|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v52
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v52, v66, v67
        // value 25: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v53|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v53
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v53, v66, v67
        // value 26: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v54|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v54
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v54, v66, v67
        // value 27: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v55|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v55
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v55, v66, v67
        // value 28: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v56|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v56
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v56, v66, v67
        // value 29: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v57|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v57
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v57, v66, v67
        // value 30: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v58|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v58
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v58, v66, v67
        // value 31: |y| v63, the three roundings v64 v65 v66
        v_mul_f32 v63, v62, |v59|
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
        // times 2^s; the sign of x unless the code is zero
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s12, v59
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v59, v66, v67
        // narrowed to half precision, exact, and packed back in place
        v_cvt_pk_rtz_f16_f32 v12, v28, v29
        v_cvt_pk_rtz_f16_f32 v13, v30, v31
        v_cvt_pk_rtz_f16_f32 v14, v32, v33
        v_cvt_pk_rtz_f16_f32 v15, v34, v35
        v_cvt_pk_rtz_f16_f32 v16, v36, v37
        v_cvt_pk_rtz_f16_f32 v17, v38, v39
        v_cvt_pk_rtz_f16_f32 v18, v40, v41
        v_cvt_pk_rtz_f16_f32 v19, v42, v43
        v_cvt_pk_rtz_f16_f32 v20, v44, v45
        v_cvt_pk_rtz_f16_f32 v21, v46, v47
        v_cvt_pk_rtz_f16_f32 v22, v48, v49
        v_cvt_pk_rtz_f16_f32 v23, v50, v51
        v_cvt_pk_rtz_f16_f32 v24, v52, v53
        v_cvt_pk_rtz_f16_f32 v25, v54, v55
        v_cvt_pk_rtz_f16_f32 v26, v56, v57
        v_cvt_pk_rtz_f16_f32 v27, v58, v59
        global_store_dwordx4 v2, v[12:15], s[4:5]
        global_store_dwordx4 v3, v[16:19], s[4:5]
        global_store_dwordx4 v4, v[20:23], s[4:5]
        global_store_dwordx4 v5, v[24:27], s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
