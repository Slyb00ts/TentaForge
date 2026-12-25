// =============================================================================
// File: mx_activation_fp8_gfx1201_v1.s
// Description: Prototype gfx1201 quantization of the MXFP4 products' half-precision activation tile to E4M3 under one single-precision scale a token, max|x|/448 (TF-P02-095 S14, lossy, default off): each workgroup one part of a group of sixteen tokens' tiles, each token's maximum folded from its parts'; the eight values of a lane are written in contraction order.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mx_activation_fp8_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        s_load_dword s10, s[0:1], 0x18
        s_load_dword s23, s[0:1], 0x1c
        s_load_dwordx2 s[26:27], s[0:1], 0x20
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_readfirstlane_b32 s13, v2
        // the workgroup is group * parts + part; a part is (steps * 16) / parts tiles
        s_mov_b32 s14, ttmp9
        v_mov_b32 v7, s14
        v_cvt_f32_u32 v5, s23
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v7
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s23, v5
        v_sub_u32 v6, v7, v6
        v_cmp_ge_u32 vcc_lo, v6, s23
        v_mov_b32 v7, s23
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_sub_u32 v6, v6, v7
        v_mov_b32 v7, 1
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_add_u32 v5, v5, v7
        v_readfirstlane_b32 s24, v5
        v_readfirstlane_b32 s25, v6
        s_lshl_b32 s11, s10, 4
        s_mul_i32 s12, s24, s11
        v_mov_b32 v7, s11
        v_cvt_f32_u32 v5, s23
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v7
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s23, v5
        v_sub_u32 v6, v7, v6
        v_cmp_ge_u32 vcc_lo, v6, s23
        v_mov_b32 v7, s23
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_sub_u32 v6, v6, v7
        v_mov_b32 v7, 1
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_add_u32 v5, v5, v7
        v_readfirstlane_b32 s11, v5
        s_mul_i32 s15, s25, s11
        s_wait_alu 0xfffe
        s_add_u32 s12, s12, s15
        v_lshlrev_b32 v3, 4, v1
        v_lshlrev_b32 v4, 3, v1
        // the lane's token's maximum over the group's parts
        v_and_b32 v7, 15, v1
        v_lshlrev_b32 v7, 2, v7
        s_mul_i32 s17, s24, s23
        s_lshl_b32 s17, s17, 6
        v_add_u32 v7, s17, v7
        v_mov_b32 v5, 0
        s_mov_b32 s14, 0
.Lparts:
        global_load_dword v8, v7, s[26:27]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_maximum_f32 v5, v8, v5
        v_add_u32 v7, 64, v7
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s14, s23
        s_cbranch_scc1 .Lparts
        // the scale, kept from zero, and its reciprocal
        v_maximum_f32 v5, 0x0da24260, v5
        v_mul_f32 v14, 0x3b124925, v5
        v_rcp_f32 v15, v14
        // part zero's wave zero writes the group's sixteen scales
        s_or_b32 s16, s13, s25
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s16, 0
        s_cbranch_scc0 .Lscaled
        v_cmp_gt_u32_e32 vcc_lo, 16, v1
        s_and_saveexec_b32 s16, vcc_lo
        s_lshl_b32 s17, s24, 6
        v_lshlrev_b32 v6, 2, v1
        s_wait_alu 0xfffe
        v_add_u32 v6, s17, v6
        global_store_dword v6, v14, s[8:9]
        s_mov_b32 exec_lo, s16
.Lscaled:
        s_mov_b32 s18, 0x43e00000
        s_mov_b32 s19, 0xc3e00000
        s_mov_b32 s14, s13
.Lcodes:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s14, s11
        s_cbranch_scc1 .Ldone
        s_add_u32 s15, s12, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s20, s15, 9
        s_wait_alu 0xfffe
        v_add_u32 v6, s20, v3
        global_load_dwordx4 v[8:11], v6, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // a lane's halves stand 0 2 1 3 4 6 5 7; the codes are written 0 1 2 3 4 5 6 7
        v_cvt_f32_f16 v16, v8
        v_lshrrev_b32 v17, 16, v8
        v_cvt_f32_f16 v17, v17
        v_cvt_f32_f16 v18, v9
        v_lshrrev_b32 v19, 16, v9
        v_cvt_f32_f16 v19, v19
        v_cvt_f32_f16 v20, v10
        v_lshrrev_b32 v21, 16, v10
        v_cvt_f32_f16 v21, v21
        v_cvt_f32_f16 v22, v11
        v_lshrrev_b32 v23, 16, v11
        v_cvt_f32_f16 v23, v23
        v_mul_f32 v16, v15, v16
        v_maximum_f32 v16, s19, v16
        v_minimum_f32 v16, s18, v16
        v_mul_f32 v17, v15, v17
        v_maximum_f32 v17, s19, v17
        v_minimum_f32 v17, s18, v17
        v_mul_f32 v18, v15, v18
        v_maximum_f32 v18, s19, v18
        v_minimum_f32 v18, s18, v18
        v_mul_f32 v19, v15, v19
        v_maximum_f32 v19, s19, v19
        v_minimum_f32 v19, s18, v19
        v_mul_f32 v20, v15, v20
        v_maximum_f32 v20, s19, v20
        v_minimum_f32 v20, s18, v20
        v_mul_f32 v21, v15, v21
        v_maximum_f32 v21, s19, v21
        v_minimum_f32 v21, s18, v21
        v_mul_f32 v22, v15, v22
        v_maximum_f32 v22, s19, v22
        v_minimum_f32 v22, s18, v22
        v_mul_f32 v23, v15, v23
        v_maximum_f32 v23, s19, v23
        v_minimum_f32 v23, s18, v23
        v_cvt_pk_fp8_f32 v24, v16, v18
        v_cvt_pk_fp8_f32 v24, v17, v19 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v25, v20, v22
        v_cvt_pk_fp8_f32 v25, v21, v23 op_sel:[0,0,1]
        s_lshl_b32 s20, s15, 8
        s_wait_alu 0xfffe
        v_add_u32 v6, s20, v4
        global_store_dwordx2 v6, v[24:25], s[6:7]
        s_add_u32 s14, s14, 8
        s_branch .Lcodes
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
