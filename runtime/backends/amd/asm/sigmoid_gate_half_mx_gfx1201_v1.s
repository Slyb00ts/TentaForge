// =============================================================================
// File: sigmoid_gate_half_mx_gfx1201_v1.s
// Description: Project-owned gfx1201 attention output gate, a * sigmoid(b) as the elementwise pass forms it, with the dynamic MXFP4 activation quantize-dequantize of its half form folded in (Quark's even E8M0 scale and round-half-to-even E2M1 elements over a block of thirty-two held by one wave), the half form stored into this card's and the other card's gather buffer: one token's flat row, or a batched step's tile.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj sigmoid_gate_half_mx_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[16:19], s[0:1], 0x28
        s_load_dwordx2 s[24:25], s[0:1], 0x48
        s_load_dwordx2 s[26:27], s[0:1], 0x50
        s_load_dwordx2 s[32:33], s[0:1], 0x58
        s_load_dword s38, s[0:1], 0x60
        s_wait_kmcnt 0x0
        s_mov_b32 s21, ttmp9
        v_cmp_lt_u32 vcc_lo, v0, s16
        s_and_saveexec_b32 s14, vcc_lo
        s_cbranch_execz .Ldone
        s_mul_i32 s15, s21, s16
        v_add_u32 v1, s15, v0
        v_cmp_lt_u32 vcc_lo, v1, s10
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Ldone
        s_mul_i32 s22, s21, s17
        v_add_u32 v2, s22, v0
        v_lshlrev_b32 v2, 2, v2
        s_mul_i32 s22, s21, s18
        s_wait_alu 0xfffe
        v_add_u32 v3, s22, v0
        v_lshlrev_b32 v3, 2, v3
        s_mul_i32 s22, s21, s19
        s_wait_alu 0xfffe
        v_add_u32 v4, s22, v0
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v6, v3, s[6:7]
        global_load_dword v7, v4, s[8:9]
        s_wait_loadcnt 0x0
        // sigmoid of the second source, then a product (the elementwise pass's operation 0)
        v_mul_f32 v8, 0x3fb8aa3b, v7
        v_xor_b32 v8, 0x80000000, v8
        v_exp_f32 v8, v8
        s_nop 1
        v_add_f32 v8, 1.0, v8
        v_rcp_f32 v8, v8
        s_nop 1
        v_mul_f32 v6, v6, v8
        global_store_dword v2, v6, s[4:5]
        // the half form's narrowing, and the half widened back, exactly
        v_cvt_f16_f32 v11, v6
        v_cvt_f32_f16 v16, v11
        // amax over the block: this lane's value, then the wave's thirty-two
        v_mov_b32 v60, 0
        v_maximum_f32 v60, |v16|, v60
        v_maximum_f32 v60, v60, v60 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v60, v60, v60 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v60, v60, v60 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v60, v60, v60 row_xmask:8 row_mask:0xf bank_mask:0xf
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        v_permlanex16_b32 v61, v60, s28, s29
        v_maximum_f32 v60, v60, v61
        // mx_quantize's scale and its three roundings, on this lane's value
        v_add_u32 v60, 0x200000, v60
        v_bfe_u32 v60, v60, 23, 8
        v_subrev_nc_u32 v60, 129, v60
        v_max_i32 v60, 0xffffff81, v60
        v_add_u32 v61, 127, v60
        v_lshlrev_b32 v61, 23, v61
        v_sub_nc_u32 v62, 127, v60
        v_lshlrev_b32 v62, 23, v62
        s_mov_b32 s23, 0x80000000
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
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        s_wait_alu 0xfffe
        v_and_b32 v67, s23, v16
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v16, v66, v67
        // narrowed as mx_quantize narrows it; the low half is this value
        v_cvt_pk_rtz_f16_f32 v11, v16, v16
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lflat
        // the tile's slot: the token s34 and the column v20 of this card's heads
        v_mov_b32 v22, s21
        v_cvt_f32_u32 v20, s33
        v_rcp_iflag_f32 v20, v20
        s_nop 1
        v_mul_f32 v20, 0x3f7ffffc, v20
        v_cvt_f32_u32 v21, v22
        v_mul_f32 v20, v21, v20
        v_trunc_f32 v20, v20
        v_cvt_u32_f32 v20, v20
        v_mul_lo_u32 v21, s33, v20
        v_sub_u32 v21, v22, v21
        v_cmp_ge_u32 vcc_lo, v21, s33
        v_mov_b32 v22, s33
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, 0, v22, vcc_lo
        v_sub_u32 v21, v21, v22
        v_mov_b32 v22, 1
        v_cndmask_b32 v22, 0, v22, vcc_lo
        v_add_u32 v20, v20, v22
        v_readfirstlane_b32 s34, v20
        v_readfirstlane_b32 s35, v21
        s_mul_i32 s35, s35, s16
        v_add_u32 v20, s35, v0
        // the token's group and its lane: (t / 16) group + 16 (t mod 16)
        s_lshr_b32 s36, s34, 4
        s_mul_i32 s36, s36, s32
        s_and_b32 s37, s34, 15
        s_lshl_b32 s37, s37, 4
        s_add_u32 s36, s36, s37
        // the column's sixteen (512 bytes each), its half of them (256) and its slot of eight
        v_lshrrev_b32 v21, 4, v20
        v_lshlrev_b32 v21, 9, v21
        v_bfe_u32 v22, v20, 3, 1
        v_lshlrev_b32 v22, 8, v22
        v_add_u32 v21, v21, v22
        v_add_u32 v21, s36, v21
        v_and_b32 v12, 7, v20
        v_and_b32 v13, 1, v12
        v_lshlrev_b32 v13, 1, v13
        v_bfe_u32 v14, v12, 1, 1
        v_and_b32 v15, 4, v12
        v_or3_b32 v15, v15, v13, v14
        v_lshlrev_b32 v15, 1, v15
        v_add_u32 v15, v21, v15
        s_branch .Laddressed
.Lflat:
        // flat rows (s38 nonzero): token t = workgroup / heads stores at its own row, the
        // columns past this card's heads (s38) stepped over once a token before it
        s_cmp_eq_u32 s38, 0
        s_cbranch_scc1 .Lflatone
        v_mov_b32 v22, s21
        v_cvt_f32_u32 v20, s33
        v_rcp_iflag_f32 v20, v20
        s_nop 1
        v_mul_f32 v20, 0x3f7ffffc, v20
        v_cvt_f32_u32 v21, v22
        v_mul_f32 v20, v21, v20
        v_trunc_f32 v20, v20
        v_cvt_u32_f32 v20, v20
        v_mul_lo_u32 v21, s33, v20
        v_sub_u32 v21, v22, v21
        v_cmp_ge_u32 vcc_lo, v21, s33
        v_mov_b32 v22, s33
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, 0, v22, vcc_lo
        v_sub_u32 v21, v21, v22
        v_mov_b32 v22, 1
        v_cndmask_b32 v22, 0, v22, vcc_lo
        v_add_u32 v20, v20, v22
        v_readfirstlane_b32 s34, v20
        s_mul_i32 s34, s34, s38
        v_add_u32 v1, s34, v1
.Lflatone:
        // the flat half form's slot, as the elementwise pass finds it
        v_and_b32 v12, 7, v1
        v_and_b32 v13, 1, v12
        v_lshlrev_b32 v13, 1, v13
        v_bfe_u32 v14, v12, 1, 1
        v_and_b32 v15, -4, v1
        v_or3_b32 v15, v15, v13, v14
        v_lshlrev_b32 v15, 1, v15
.Laddressed:
        global_store_short v15, v11, s[24:25]
        global_store_short v15, v11, s[26:27]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_mov_b32 exec_lo, s14
        s_endpgm
