// =============================================================================
// File: graph_copy_strided_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph strided copy: Transpose, Reshape, Identity and Slice as element copies through per-axis (possibly negative) strides from a base offset, rank up to eight, lanes over the destination's innermost axis, with fusion F3's optional Sigmoid epilogue (the S6 packet's exact sequence), Pad-19's constant fill through a window column, and a scatter mode that writes one Concat operand into its part of the result, single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_copy_strided_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] src0, s[8:9] src1, s[10:11] geometry
        // s12 count, s13 flags, s14 rank, s15 operand 0's base offset
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s16, ttmp9, 8
        v_add_u32 v1, s16, v0
        v_cmp_gt_u32 vcc_lo, s12, v1
        s_and_saveexec_b32 s17, vcc_lo
        s_cbranch_execz .Ldone
        // v2 what is left of the index, v3 and v4 the operands' element offsets
        // (32-bit wrapping sums: a negative stride is its two's complement)
        v_mov_b32 v2, v1
        v_mov_b32 v3, s15
        v_mov_b32 v4, 0
        s_cmp_eq_u32 s14, 0
        s_cbranch_scc1 .Lgathered
        // every axis record at once: the eight a block can hold, into s[40:103] (a slot reserves the eight)
        s_load_dwordx16 s[40:55], s[10:11], 0x0
        s_load_dwordx16 s[56:71], s[10:11], 0x40
        s_load_dwordx16 s[72:87], s[10:11], 0x80
        s_load_dwordx16 s[88:103], s[10:11], 0xc0
        s_wait_kmcnt 0x0
        // s18 = the innermost record's first SGPR, relative to s40; s19 counts the axes left
        s_sub_u32 s18, s14, 1
        s_lshl_b32 s18, s18, 3
        s_mov_b32 s19, s14
.Laxis:
        // s24 extent, s25 multiplier, s26 shift, s27 mode, s28 operand 0, s29 operand 1, s30 operand 2
        s_mov_b32 m0, s18
        s_movrels_b64 s[24:25], s[40:41]
        s_movrels_b64 s[26:27], s[42:43]
        s_movrels_b64 s[28:29], s[44:45]
        s_movrels_b64 s[30:31], s[46:47]
        v_lshlrev_b32 v5, 1, v2
        s_wait_alu 0xfffe
        v_mul_hi_u32 v5, v5, s25
        v_lshrrev_b32 v5, s26, v5
        v_mul_lo_u32 v6, v5, s24
        v_sub_u32 v6, v2, v6
        v_mov_b32 v2, v5
        // operand 0: a table entry when mode bit 0 is set, else c * stride
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc1 .Ltable0
        v_mul_lo_u32 v7, v6, s28
        v_add_u32 v3, v3, v7
        s_branch .Lnext0
.Ltable0:
        v_add_u32 v7, s28, v6
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v7, v7, s[10:11]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_u32 v3, v3, v7
.Lnext0:
        // operand 1: a table entry when mode bit 1 is set, else c * stride
        s_bitcmp1_b32 s27, 1
        s_cbranch_scc1 .Ltable1
        v_mul_lo_u32 v7, v6, s29
        v_add_u32 v4, v4, v7
        s_branch .Lnext1
.Ltable1:
        v_add_u32 v7, s29, v6
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v7, v7, s[10:11]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_u32 v4, v4, v7
.Lnext1:
        s_sub_u32 s18, s18, 8
        s_sub_u32 s19, s19, 1
        s_cmp_lg_u32 s19, 0
        s_cbranch_scc1 .Laxis
.Lgathered:
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v8, v3, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // fusion F3: the port's Sigmoid, when the flags ask for it
        s_bitcmp1_b32 s13, 0
        s_cbranch_scc0 .Lstore
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v10, 0x80000000, v8
        v_mov_b32 v11, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v10
        v_cndmask_b32 v10, v10, v11, vcc_lo
        v_mov_b32 v11, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, v10, v11, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v11, 0xfffff000, v10
        v_sub_f32 v12, v10, v11
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v13, 0x3fb8a000, v11
        v_mul_f32 v14, 0x39a3b296, v12
        v_fmac_f32 v14, 0x3fb8a000, v12
        v_fmac_f32 v14, 0x39a3b296, v11
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v15, v13
        v_sub_f32 v13, v13, v15
        v_add_f32 v13, v13, v14
        v_exp_f32 v16, v13
        s_nop 1
        v_cvt_i32_f32 v15, v15
        v_ldexp_f32 v16, v16, v15
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v17, 1.0, v16
        v_rcp_f32 v18, v17
        s_nop 1
        v_fma_f32 v10, -v17, v18, 1.0
        v_fma_f32 v8, v10, v18, v18
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v10, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v16
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v10, vcc_lo
.Lstore:
        // Pad-19 constant: the fill where operand 1 counts an axis outside the window
        s_bitcmp1_b32 s13, 7
        s_cbranch_scc0 .Lunpadded
        v_mov_b32 v10, s8
        v_cmp_ne_u32 vcc_lo, 0, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v10, vcc_lo
.Lunpadded:
        // a scatter writes at operand 1's offset, not at the thread's index
        s_bitcmp1_b32 s13, 2
        s_cbranch_scc0 .Lindexed
        v_mov_b32 v1, v4
.Lindexed:
        v_lshlrev_b32 v1, 2, v1
        global_store_dword v1, v8, s[4:5]
.Ldone:
        s_endpgm
