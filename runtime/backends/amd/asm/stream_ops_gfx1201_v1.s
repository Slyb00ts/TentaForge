// =============================================================================
// File: stream_ops_gfx1201_v1.s
// Description: Project-owned gfx1201 elementwise family of the Flash-Next stream engine (TF-P02-138 F3b): SiLU, the gated-residual read's branch mean, its write and the exchange's write with BF16 partials, the sigmoid gate, the broadcast into four branches, the partial rotate-half rotary, the half-precision cache append, and the addition; one thread an element, a row's bits its own.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj stream_ops_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] a, s[8:9] b, s[10:11] c, s12 operation, s13 width, s14 rows,
        // s15 chunks, s16 their magic, s17 a stride, s18 b stride, s19 out stride,
        // s20 c stride, s21 p0, s22 p1, s23 p2
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_load_dwordx4 s[20:23], s[0:1], 0x40
        // s[44:45] the half form of a single row's output (SiLU and the mix) or zero
        s_load_dwordx2 s[44:45], s[0:1], 0x50
        // s46 the slices SiLU's `a` and the write's `b` are summed over (zero or one: none), s47 the
        // elements between two slices
        s_load_dwordx2 s[46:47], s[0:1], 0x58
        // s50: the half form is the products' tile (several rows) rather than one row's flat half
        s_load_dword s50, s[0:1], 0x60
        // s[60:61] the norm's gains the mix over the stream reads, or zero
        s_load_dwordx2 s[60:61], s[0:1], 0x68
        s_wait_kmcnt 0x0
        s_mov_b32 s26, ttmp9
        s_mul_hi_u32 s27, s26, s16
        s_mul_i32 s28, s27, s15
        s_sub_u32 s28, s26, s28
        s_cmp_ge_u32 s28, s15
        s_cbranch_scc0 .Lo_split
        s_add_u32 s27, s27, 1
        s_sub_u32 s28, s28, s15
.Lo_split:
        s_lshl_b32 s29, s28, 8
        v_add_u32 v1, s29, v0
        v_cmp_gt_u32 vcc_lo, s13, v1
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lo_end
        s_mul_i32 s31, s27, s17
        s_mul_i32 s33, s27, s18
        s_mul_i32 s34, s27, s19
        s_mul_i32 s35, s27, s20
        s_cmp_eq_u32 s12, 0
        s_cbranch_scc1 .Lo_silu
        s_cmp_eq_u32 s12, 1
        s_cbranch_scc1 .Lo_mix
        s_cmp_eq_u32 s12, 13
        s_cbranch_scc1 .Lo_mix_stream
        s_cmp_eq_u32 s12, 2
        s_cbranch_scc1 .Lo_write
        s_cmp_eq_u32 s12, 3
        s_cbranch_scc1 .Lo_write
        s_cmp_eq_u32 s12, 9
        s_cbranch_scc1 .Lo_write
        s_cmp_eq_u32 s12, 4
        s_cbranch_scc1 .Lo_gate
        s_cmp_eq_u32 s12, 5
        s_cbranch_scc1 .Lo_broadcast
        s_cmp_eq_u32 s12, 6
        s_cbranch_scc1 .Lo_rotary
        s_cmp_eq_u32 s12, 7
        s_cbranch_scc1 .Lo_append
        s_cmp_eq_u32 s12, 8
        s_cbranch_scc1 .Lo_add
        s_cmp_eq_u32 s12, 10
        s_cbranch_scc1 .Lo_copy
        s_cmp_eq_u32 s12, 11
        s_cbranch_scc1 .Lo_gate
        s_cmp_eq_u32 s12, 12
        s_cbranch_scc1 .Lo_silu_mul
        s_branch .Lo_end
.Lo_silu:
        v_add_u32 v2, s31, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        // the slices of a cut contraction, added in ascending order
        s_lshl_b32 s49, s47, 2
        s_mov_b32 s48, 1
.Lo_silu_slices:
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s48, s46
        s_cbranch_scc0 .Lo_silu_summed
        v_add_u32 v2, s49, v2
        global_load_dword v10, v2, s[6:7]
        s_wait_loadcnt 0x0
        v_add_f32 v3, v3, v10
        s_add_u32 s48, s48, 1
        s_branch .Lo_silu_slices
.Lo_silu_summed:
        v_mul_f32 v5, 0xbfb8aa3b, v3
        v_exp_f32 v5, v5
        s_nop 1
        v_add_f32 v5, 1.0, v5
        v_rcp_f32 v6, v5
        s_nop 1
        v_mul_f32 v4, v3, v6
        v_add_u32 v2, s34, v1
        v_lshlrev_b32 v9, 2, v2
        global_store_dword v9, v4, s[4:5]
        s_cmp_eq_u64 s[44:45], 0
        s_cbranch_scc1 .Lo_silu_half
        s_cmp_eq_u32 s50, 0
        s_cbranch_scc1 .Lo_silu_half_flat
        s_lshr_b32 s52, s27, 4
        s_mul_i32 s52, s52, s13
        s_lshl_b32 s52, s52, 5
        s_and_b32 s53, s27, 15
        s_lshl_b32 s53, s53, 4
        s_add_u32 s52, s52, s53
        v_cvt_f16_f32 v24, v4
        v_lshrrev_b32 v25, 7, v1
        v_lshlrev_b32 v25, 12, v25
        v_bfe_u32 v26, v1, 4, 3
        v_lshl_add_u32 v25, v26, 9, v25
        v_bfe_u32 v26, v1, 3, 1
        v_lshl_add_u32 v25, v26, 8, v25
        v_and_b32 v26, 1, v1
        v_lshlrev_b32 v26, 1, v26
        v_bfe_u32 v27, v1, 1, 1
        v_and_b32 v28, 4, v1
        v_or_b32 v26, v26, v27
        v_or_b32 v26, v26, v28
        v_lshl_add_u32 v25, v26, 1, v25
        v_add_u32 v25, s52, v25
        global_store_short v25, v24, s[44:45]
        s_branch .Lo_silu_half
.Lo_silu_half_flat:
        s_cmp_eq_u64 s[44:45], 0
        s_cbranch_scc1 .Lo_silu_half_flat_done
        v_cvt_f16_f32 v24, v4
        v_and_b32 v25, 1, v2
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v2, 1, 1
        v_and_b32 v27, -4, v2
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[44:45]
.Lo_silu_half_flat_done:
.Lo_silu_half:
        s_branch .Lo_end
.Lo_mix:
        s_mul_i32 s36, s13, 0
        v_add_u32 v2, s31, v1
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v3, v2, s[6:7]
        v_add_u32 v2, s35, v1
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v4, v2, s[10:11]
        s_wait_loadcnt 0x0
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v7, v5, v4
        s_mul_i32 s36, s13, 1
        v_add_u32 v2, s31, v1
        s_wait_alu 0xfffe
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v3, v2, s[6:7]
        v_add_u32 v2, s35, v1
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v4, v2, s[10:11]
        s_wait_loadcnt 0x0
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v5, v5, v4
        v_add_f32 v7, v7, v5
        s_mul_i32 s36, s13, 2
        v_add_u32 v2, s31, v1
        s_wait_alu 0xfffe
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v3, v2, s[6:7]
        v_add_u32 v2, s35, v1
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v4, v2, s[10:11]
        s_wait_loadcnt 0x0
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v5, v5, v4
        v_add_f32 v7, v7, v5
        s_mul_i32 s36, s13, 3
        v_add_u32 v2, s31, v1
        s_wait_alu 0xfffe
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v3, v2, s[6:7]
        v_add_u32 v2, s35, v1
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v4, v2, s[10:11]
        s_wait_loadcnt 0x0
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v5, v5, v4
        v_add_f32 v7, v7, v5
        v_mul_f32 v7, 0x3e800000, v7
        v_add_u32 v2, s34, v1
        v_lshlrev_b32 v9, 2, v2
        global_store_dword v9, v7, s[4:5]
        s_cmp_eq_u64 s[44:45], 0
        s_cbranch_scc1 .Lo_mix_half
        s_cmp_eq_u32 s50, 0
        s_cbranch_scc1 .Lo_mix_half_flat
        s_lshr_b32 s52, s27, 4
        s_mul_i32 s52, s52, s13
        s_lshl_b32 s52, s52, 5
        s_and_b32 s53, s27, 15
        s_lshl_b32 s53, s53, 4
        s_add_u32 s52, s52, s53
        v_cvt_f16_f32 v24, v7
        v_lshrrev_b32 v25, 7, v1
        v_lshlrev_b32 v25, 12, v25
        v_bfe_u32 v26, v1, 4, 3
        v_lshl_add_u32 v25, v26, 9, v25
        v_bfe_u32 v26, v1, 3, 1
        v_lshl_add_u32 v25, v26, 8, v25
        v_and_b32 v26, 1, v1
        v_lshlrev_b32 v26, 1, v26
        v_bfe_u32 v27, v1, 1, 1
        v_and_b32 v28, 4, v1
        v_or_b32 v26, v26, v27
        v_or_b32 v26, v26, v28
        v_lshl_add_u32 v25, v26, 1, v25
        v_add_u32 v25, s52, v25
        global_store_short v25, v24, s[44:45]
        s_branch .Lo_mix_half
.Lo_mix_half_flat:
        s_cmp_eq_u64 s[44:45], 0
        s_cbranch_scc1 .Lo_mix_half_flat_done
        v_cvt_f16_f32 v24, v7
        v_and_b32 v25, 1, v2
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v2, 1, 1
        v_and_b32 v27, -4, v2
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[44:45]
.Lo_mix_half_flat_done:
.Lo_mix_half:
        s_branch .Lo_end
.Lo_mix_stream:
        s_lshl_b32 s40, s33, 2
        s_load_dwordx4 s[56:59], s[8:9], s40
        s_mul_i32 s36, s13, 0
        v_add_u32 v2, s31, v1
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v10, v2, s[6:7]
        v_add_u32 v2, s35, v1
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v14, v2, s[10:11]
        s_mul_i32 s37, s21, 0
        s_wait_alu 0xfffe
        v_add_u32 v2, s37, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v18, v2, s[60:61]
        s_mul_i32 s36, s13, 1
        v_add_u32 v2, s31, v1
        s_wait_alu 0xfffe
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v11, v2, s[6:7]
        v_add_u32 v2, s35, v1
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v15, v2, s[10:11]
        s_mul_i32 s37, s21, 1
        s_wait_alu 0xfffe
        v_add_u32 v2, s37, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v19, v2, s[60:61]
        s_mul_i32 s36, s13, 2
        v_add_u32 v2, s31, v1
        s_wait_alu 0xfffe
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v12, v2, s[6:7]
        v_add_u32 v2, s35, v1
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v16, v2, s[10:11]
        s_mul_i32 s37, s21, 2
        s_wait_alu 0xfffe
        v_add_u32 v2, s37, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v20, v2, s[60:61]
        s_mul_i32 s36, s13, 3
        v_add_u32 v2, s31, v1
        s_wait_alu 0xfffe
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v13, v2, s[6:7]
        v_add_u32 v2, s35, v1
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v17, v2, s[10:11]
        s_mul_i32 s37, s21, 3
        s_wait_alu 0xfffe
        v_add_u32 v2, s37, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v21, v2, s[60:61]
        s_wait_kmcnt 0x0
        s_wait_loadcnt 0x0
        v_mov_b32 v8, s56
        v_mul_f32 v4, v14, v8
        v_mul_f32 v4, v4, v18
        v_mul_f32 v6, 0xbfb8aa3b, v10
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v7, v5, v4
        v_mov_b32 v8, s57
        v_mul_f32 v4, v15, v8
        v_mul_f32 v4, v4, v19
        v_mul_f32 v6, 0xbfb8aa3b, v11
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v5, v5, v4
        v_add_f32 v7, v7, v5
        v_mov_b32 v8, s58
        v_mul_f32 v4, v16, v8
        v_mul_f32 v4, v4, v20
        v_mul_f32 v6, 0xbfb8aa3b, v12
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v5, v5, v4
        v_add_f32 v7, v7, v5
        v_mov_b32 v8, s59
        v_mul_f32 v4, v17, v8
        v_mul_f32 v4, v4, v21
        v_mul_f32 v6, 0xbfb8aa3b, v13
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v5, v5, v4
        v_add_f32 v7, v7, v5
        v_mul_f32 v7, 0x3e800000, v7
        v_add_u32 v2, s34, v1
        v_lshlrev_b32 v9, 2, v2
        global_store_dword v9, v7, s[4:5]
        s_cmp_eq_u64 s[44:45], 0
        s_cbranch_scc1 .Lo_mix_stream_half
        s_cmp_eq_u32 s50, 0
        s_cbranch_scc1 .Lo_mix_stream_half_flat
        s_lshr_b32 s52, s27, 4
        s_mul_i32 s52, s52, s13
        s_lshl_b32 s52, s52, 5
        s_and_b32 s53, s27, 15
        s_lshl_b32 s53, s53, 4
        s_add_u32 s52, s52, s53
        v_cvt_f16_f32 v24, v7
        v_lshrrev_b32 v25, 7, v1
        v_lshlrev_b32 v25, 12, v25
        v_bfe_u32 v26, v1, 4, 3
        v_lshl_add_u32 v25, v26, 9, v25
        v_bfe_u32 v26, v1, 3, 1
        v_lshl_add_u32 v25, v26, 8, v25
        v_and_b32 v26, 1, v1
        v_lshlrev_b32 v26, 1, v26
        v_bfe_u32 v27, v1, 1, 1
        v_and_b32 v28, 4, v1
        v_or_b32 v26, v26, v27
        v_or_b32 v26, v26, v28
        v_lshl_add_u32 v25, v26, 1, v25
        v_add_u32 v25, s52, v25
        global_store_short v25, v24, s[44:45]
        s_branch .Lo_mix_stream_half
.Lo_mix_stream_half_flat:
        s_cmp_eq_u64 s[44:45], 0
        s_cbranch_scc1 .Lo_mix_stream_half_flat_done
        v_cvt_f16_f32 v24, v7
        v_and_b32 v25, 1, v2
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v2, 1, 1
        v_and_b32 v27, -4, v2
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[44:45]
.Lo_mix_stream_half_flat_done:
.Lo_mix_stream_half:
        s_branch .Lo_end
.Lo_write:
        v_add_u32 v2, s31, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v8, v2, s[6:7]
        s_cmp_eq_u32 s12, 9
        s_cbranch_scc1 .Lo_sum
        s_cmp_eq_u32 s12, 3
        s_cbranch_scc0 .Lo_plain
        v_add_u32 v2, s35, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v9, v2, s[10:11]
        s_wait_loadcnt 0x0
        v_bfe_u32 v10, v8, 16, 1
        v_add3_u32 v10, v8, 0x7fff, v10
        v_and_b32 v10, 0xffff0000, v10
        v_cmp_u_f32 vcc_lo, v8, v8
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, vcc_lo
        v_bfe_u32 v11, v9, 16, 1
        v_add3_u32 v11, v9, 0x7fff, v11
        v_and_b32 v11, 0xffff0000, v11
        v_cmp_u_f32 vcc_lo, v9, v9
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v11, v11, 0x7fc00000, vcc_lo
        v_add_f32 v8, v10, v11
        s_branch .Lo_plain
.Lo_sum:
        v_add_u32 v2, s35, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v9, v2, s[10:11]
        s_wait_loadcnt 0x0
        v_add_f32 v8, v8, v9
.Lo_plain:
        s_wait_loadcnt 0x0
        // the row's four write pre-activations, as scalars
        s_add_u32 s40, s33, s21
        s_lshl_b32 s40, s40, 2
        s_load_dwordx4 s[36:39], s[8:9], s40
        s_wait_kmcnt 0x0
        v_mov_b32 v20, s36
        v_mov_b32 v21, s37
        v_mov_b32 v22, s38
        v_mov_b32 v23, s39
        // the slices of a cut contraction, added in ascending order
        s_lshl_b32 s49, s47, 2
        s_mov_b32 s48, 1
.Lo_write_slices:
        s_cmp_lt_u32 s48, s46
        s_cbranch_scc0 .Lo_write_summed
        s_add_u32 s40, s40, s49
        s_load_dwordx4 s[36:39], s[8:9], s40
        s_wait_kmcnt 0x0
        v_add_f32 v20, s36, v20
        v_add_f32 v21, s37, v21
        v_add_f32 v22, s38, v22
        v_add_f32 v23, s39, v23
        s_add_u32 s48, s48, 1
        s_branch .Lo_write_slices
.Lo_write_summed:
        v_mov_b32 v3, v20
        v_mul_f32 v5, 0xbfb8aa3b, v3
        v_exp_f32 v5, v5
        s_nop 1
        v_add_f32 v5, 1.0, v5
        v_rcp_f32 v4, v5
        s_nop 1
        v_add_f32 v4, v4, v4
        s_mul_i32 s41, s13, 0
        v_add_u32 v2, s34, v1
        v_add_u32 v2, s41, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v6, v2, s[4:5]
        s_wait_loadcnt 0x0
        v_mul_f32 v7, v4, v8
        v_add_f32 v6, v6, v7
        global_store_dword v2, v6, s[4:5]
        v_mov_b32 v3, v21
        v_mul_f32 v5, 0xbfb8aa3b, v3
        v_exp_f32 v5, v5
        s_nop 1
        v_add_f32 v5, 1.0, v5
        v_rcp_f32 v4, v5
        s_nop 1
        v_add_f32 v4, v4, v4
        s_mul_i32 s41, s13, 1
        v_add_u32 v2, s34, v1
        s_wait_alu 0xfffe
        v_add_u32 v2, s41, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v6, v2, s[4:5]
        s_wait_loadcnt 0x0
        v_mul_f32 v7, v4, v8
        v_add_f32 v6, v6, v7
        global_store_dword v2, v6, s[4:5]
        v_mov_b32 v3, v22
        v_mul_f32 v5, 0xbfb8aa3b, v3
        v_exp_f32 v5, v5
        s_nop 1
        v_add_f32 v5, 1.0, v5
        v_rcp_f32 v4, v5
        s_nop 1
        v_add_f32 v4, v4, v4
        s_mul_i32 s41, s13, 2
        v_add_u32 v2, s34, v1
        s_wait_alu 0xfffe
        v_add_u32 v2, s41, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v6, v2, s[4:5]
        s_wait_loadcnt 0x0
        v_mul_f32 v7, v4, v8
        v_add_f32 v6, v6, v7
        global_store_dword v2, v6, s[4:5]
        v_mov_b32 v3, v23
        v_mul_f32 v5, 0xbfb8aa3b, v3
        v_exp_f32 v5, v5
        s_nop 1
        v_add_f32 v5, 1.0, v5
        v_rcp_f32 v4, v5
        s_nop 1
        v_add_f32 v4, v4, v4
        s_mul_i32 s41, s13, 3
        v_add_u32 v2, s34, v1
        s_wait_alu 0xfffe
        v_add_u32 v2, s41, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v6, v2, s[4:5]
        s_wait_loadcnt 0x0
        v_mul_f32 v7, v4, v8
        v_add_f32 v6, v6, v7
        global_store_dword v2, v6, s[4:5]
        s_branch .Lo_end
.Lo_gate:
        v_mov_b32 v14, v1
        v_cvt_f32_u32 v12, s21
        v_rcp_iflag_f32 v12, v12
        s_nop 1
        v_mul_f32 v12, 0x3f7ffffc, v12
        v_cvt_f32_u32 v13, v14
        v_mul_f32 v12, v13, v12
        v_trunc_f32 v12, v12
        v_cvt_u32_f32 v12, v12
        v_mul_lo_u32 v13, s21, v12
        v_sub_u32 v13, v14, v13
        v_cmp_ge_u32 vcc_lo, v13, s21
        v_mov_b32 v14, s21
        v_cndmask_b32 v14, 0, v14, vcc_lo
        v_sub_u32 v13, v13, v14
        v_mov_b32 v14, 1
        v_cndmask_b32 v14, 0, v14, vcc_lo
        v_add_u32 v12, v12, v14
        v_mul_lo_u32 v15, s22, v12
        v_add_u32 v15, v15, v13
        v_add_u32 v15, s23, v15
        v_add_u32 v15, s33, v15
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v3, v15, s[8:9]
        v_add_u32 v2, s31, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v4, v2, s[6:7]
        s_wait_loadcnt 0x0
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v4, v4, v5
        // the gated addition: `c + gated`, the addition's own order
        s_cmp_eq_u32 s12, 11
        s_cbranch_scc0 .Lo_gate_store
        v_add_u32 v2, s35, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v16, v2, s[10:11]
        s_wait_loadcnt 0x0
        v_add_f32 v4, v16, v4
.Lo_gate_store:
        v_add_u32 v2, s34, v1
        v_lshlrev_b32 v2, 2, v2
        global_store_dword v2, v4, s[4:5]
        s_branch .Lo_end
.Lo_broadcast:
        v_add_u32 v2, s31, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_mul_i32 s36, s13, 0
        v_add_u32 v2, s34, v1
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_store_dword v2, v3, s[4:5]
        s_mul_i32 s36, s13, 1
        v_add_u32 v2, s34, v1
        s_wait_alu 0xfffe
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_store_dword v2, v3, s[4:5]
        s_mul_i32 s36, s13, 2
        v_add_u32 v2, s34, v1
        s_wait_alu 0xfffe
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_store_dword v2, v3, s[4:5]
        s_mul_i32 s36, s13, 3
        v_add_u32 v2, s34, v1
        s_wait_alu 0xfffe
        v_add_u32 v2, s36, v2
        v_lshlrev_b32 v2, 2, v2
        global_store_dword v2, v3, s[4:5]
        s_branch .Lo_end
.Lo_rotary:
        // element j is pair i = j mod 32 of head h = j / 32
        s_lshl_b32 s36, s27, 2
        s_load_dword s37, s[8:9], s36
        s_wait_kmcnt 0x0
        v_lshrrev_b32 v2, 5, v1
        v_and_b32 v3, 31, v1
        v_mul_lo_u32 v2, s21, v2
        v_add_u32 v2, s31, v2
        v_add_u32 v2, v3, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v4, v2, s[6:7]
        global_load_dword v5, v2, s[6:7] offset:128
        s_lshl_b32 s38, s37, 6
        v_add_u32 v6, s38, v3
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v7, v6, s[10:11]
        global_load_dword v8, v6, s[10:11] offset:128
        s_wait_loadcnt 0x0
        v_mul_f32 v9, v4, v7
        v_mul_f32 v10, v5, v8
        v_sub_f32 v9, v9, v10
        v_mul_f32 v11, v5, v7
        v_mul_f32 v12, v4, v8
        v_add_f32 v11, v11, v12
        global_store_dword v2, v9, s[6:7]
        global_store_dword v2, v11, s[6:7] offset:128
        s_branch .Lo_end
.Lo_append:
        s_lshl_b32 s36, s27, 2
        s_load_dword s37, s[8:9], s36
        s_wait_kmcnt 0x0
        v_add_u32 v2, s31, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v3, v2, s[6:7]
        s_mul_i32 s38, s37, s21
        v_add_u32 v4, s38, v1
        v_lshlrev_b32 v4, 1, v4
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v3, v3
        global_store_short v4, v3, s[4:5]
        s_branch .Lo_end
.Lo_silu_mul:
        v_add_u32 v2, s31, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v3, v2, s[6:7]
        v_add_u32 v6, s35, v1
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v11, v6, s[10:11]
        s_wait_loadcnt 0x0
        // the slices of both cut contractions, each added in ascending order
        s_lshl_b32 s49, s47, 2
        s_mov_b32 s48, 1
.Lo_silu_mul_slices:
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s48, s46
        s_cbranch_scc0 .Lo_silu_mul_summed
        v_add_u32 v2, s49, v2
        v_add_u32 v6, s49, v6
        global_load_dword v10, v2, s[6:7]
        global_load_dword v12, v6, s[10:11]
        s_wait_loadcnt 0x0
        v_add_f32 v3, v3, v10
        v_add_f32 v11, v11, v12
        s_add_u32 s48, s48, 1
        s_branch .Lo_silu_mul_slices
.Lo_silu_mul_summed:
        v_mul_f32 v5, 0xbfb8aa3b, v3
        v_exp_f32 v5, v5
        s_nop 1
        v_add_f32 v5, 1.0, v5
        v_rcp_f32 v6, v5
        s_nop 1
        v_mul_f32 v4, v3, v6
        v_mul_f32 v4, v4, v11
        v_add_u32 v2, s34, v1
        s_cmp_eq_u64 s[44:45], 0
        s_cbranch_scc0 .Lo_silu_mul_half_form
        // no half form named: the f32 rows, which the pass's own conversion turns into the tile its products read
        v_lshlrev_b32 v9, 2, v2
        global_store_dword v9, v4, s[4:5]
        s_branch .Lo_end
.Lo_silu_mul_half_form:
        s_cmp_eq_u64 s[44:45], 0
        s_cbranch_scc1 .Lo_silu_mul_half
        s_cmp_eq_u32 s50, 0
        s_cbranch_scc1 .Lo_silu_mul_half_flat
        s_lshr_b32 s52, s27, 4
        s_mul_i32 s52, s52, s13
        s_lshl_b32 s52, s52, 5
        s_and_b32 s53, s27, 15
        s_lshl_b32 s53, s53, 4
        s_add_u32 s52, s52, s53
        v_cvt_f16_f32 v24, v4
        v_lshrrev_b32 v25, 7, v1
        v_lshlrev_b32 v25, 12, v25
        v_bfe_u32 v26, v1, 4, 3
        v_lshl_add_u32 v25, v26, 9, v25
        v_bfe_u32 v26, v1, 3, 1
        v_lshl_add_u32 v25, v26, 8, v25
        v_and_b32 v26, 1, v1
        v_lshlrev_b32 v26, 1, v26
        v_bfe_u32 v27, v1, 1, 1
        v_and_b32 v28, 4, v1
        v_or_b32 v26, v26, v27
        v_or_b32 v26, v26, v28
        v_lshl_add_u32 v25, v26, 1, v25
        v_add_u32 v25, s52, v25
        global_store_short v25, v24, s[44:45]
        s_branch .Lo_silu_mul_half
.Lo_silu_mul_half_flat:
        s_cmp_eq_u64 s[44:45], 0
        s_cbranch_scc1 .Lo_silu_mul_half_flat_done
        v_cvt_f16_f32 v24, v4
        v_and_b32 v25, 1, v2
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v2, 1, 1
        v_and_b32 v27, -4, v2
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[44:45]
.Lo_silu_mul_half_flat_done:
.Lo_silu_mul_half:
        s_branch .Lo_end
.Lo_add:
        v_add_u32 v2, s31, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v3, v2, s[6:7]
        v_add_u32 v2, s35, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v4, v2, s[10:11]
        s_wait_loadcnt 0x0
        v_add_f32 v3, v3, v4
        v_add_u32 v2, s34, v1
        v_lshlrev_b32 v2, 2, v2
        global_store_dword v2, v3, s[4:5]
        s_branch .Lo_end
.Lo_copy:
        v_add_u32 v2, s31, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        v_add_u32 v2, s34, v1
        v_lshlrev_b32 v2, 2, v2
        global_store_dword v2, v3, s[4:5]
.Lo_end:
        s_endpgm
