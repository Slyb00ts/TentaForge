// =============================================================================
// File: graph_unary_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph unary pass: Relu-6 as a NaN-keeping select, Sigmoid-6 as the S6 packet's exact hi/lo exp2 sequence with one Newton step, HardSigmoid-6 as a rounded product, a rounded sum and two selects, Sqrt-6 correctly rounded, Pow-7 (exponent 2) as one rounded product, Reciprocal-13 correctly rounded, Clip-13 as two selects, Cast-19 between f32 and the bool byte, the float ConstantOfShape-9 fill and a byte's value in a table of 256 f32, one element a thread, single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_unary_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] src, s8 count, s9 operation (0 Relu, 1 Sigmoid, 2 HardSigmoid, 3 Sqrt, 4 x*x, 5 1/x, 6 Clip, 7-10 Cast, 11 fill, 12 byte table)
        // s10 alpha, s11 beta (HardSigmoid; Clip's lower and upper bound; s[10:11] the byte table)
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx4 s[8:11], s[0:1], 0x10
        s_wait_kmcnt 0x0
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s12, ttmp9, 8
        v_add_u32 v1, s12, v0
        v_cmp_gt_u32 vcc_lo, s8, v1
        s_and_saveexec_b32 s13, vcc_lo
        s_cbranch_execz .Ldone
        // the casts that touch the bool byte address one byte an element
        s_cmp_eq_u32 s9, 8
        s_cbranch_scc1 .Lto_bool
        s_cmp_eq_u32 s9, 9
        s_cbranch_scc1 .Lfrom_bool
        s_cmp_eq_u32 s9, 10
        s_cbranch_scc1 .Lbool
        s_cmp_eq_u32 s9, 12
        s_cbranch_scc1 .Lbyte_table
        s_cmp_eq_u32 s9, 11
        s_cbranch_scc1 .Lfill
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_cmp_eq_u32 s9, 1
        s_cbranch_scc1 .Lsigmoid
        s_cmp_eq_u32 s9, 2
        s_cbranch_scc1 .Lhardsigmoid
        s_cmp_eq_u32 s9, 3
        s_cbranch_scc1 .Lsqrt
        s_cmp_eq_u32 s9, 4
        s_cbranch_scc1 .Lsquare
        s_cmp_eq_u32 s9, 5
        s_cbranch_scc1 .Lreciprocal
        s_cmp_eq_u32 s9, 6
        s_cbranch_scc1 .Lclip
        s_cmp_eq_u32 s9, 7
        s_cbranch_scc1 .Lstore
        v_cmp_nge_f32 vcc_lo, 0, v3
        v_cndmask_b32 v3, 0, v3, vcc_lo
        s_branch .Lstore
.Lsqrt:
        // sqrt: an argument below 2^-96 is scaled by 2^32 first
        v_cmp_gt_f32 vcc_lo, 0x0f800000, v3
        s_mov_b32 s14, vcc_lo
        v_mul_f32 v4, 0x4f800000, v3
        v_cndmask_b32 v3, v3, v4, vcc_lo
        // s = v_sqrt_f32(x), within one ulp; its neighbours and their residuals
        v_sqrt_f32 v4, v3
        s_nop 1
        v_add_nc_u32 v5, -1, v4
        v_fma_f32 v7, -v5, v4, v3
        v_add_nc_u32 v6, 1, v4
        v_fma_f32 v8, -v6, v4, v3
        // s = residual(s-) <= 0 ? s- : s; then s = residual(s+) > 0 ? s+ : s
        v_cmp_ge_f32 vcc_lo, 0, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v6, vcc_lo
        // the scale undone where it was applied
        v_mul_f32 v5, 0x37800000, v4
        s_mov_b32 vcc_lo, s14
        s_wait_alu 0xfffe
        v_cndmask_b32 v4, v4, v5, vcc_lo
        // a zero or +inf argument answers itself
        v_mov_b32 v5, 0x260
        v_cmp_class_f32 vcc_lo, v3, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v4, v3, vcc_lo
        s_branch .Lstore
.Lsquare:
        // Pow-7 with the exponent 2: x * x, rounded once
        v_mul_f32 v3, v3, v3
        s_branch .Lstore
.Lhardsigmoid:
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v3, s10, v3
        v_add_f32 v3, s11, v3
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v3
        v_cndmask_b32 v3, 1.0, v3, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 0, v3, vcc_lo
        s_branch .Lstore
.Lreciprocal:
        // Reciprocal-13: 1 / x, the correctly rounded quotient with denormals kept
        v_mov_b32 v4, 1.0
        v_div_scale_f32 v5, null, v3, v3, v4
        v_rcp_f32 v6, v5
        v_xor_b32 v5, 0x80000000, v5
        v_fma_f32 v7, v5, v6, 1.0
        v_fmac_f32 v6, v7, v6
        v_div_scale_f32 v7, vcc_lo, v4, v3, v4
        v_mul_f32 v8, v7, v6
        v_fma_f32 v9, v5, v8, v7
        v_fmac_f32 v8, v9, v6
        v_fmac_f32 v7, v5, v8
        v_div_fmas_f32 v5, v7, v6, v8
        v_div_fixup_f32 v3, v5, v3, v4
        s_branch .Lstore
.Lclip:
        // Clip-13: x < lo ? lo : x, then x > hi ? hi : x (a NaN fails both compares)
        v_mov_b32 v4, s10
        v_cmp_gt_f32 vcc_lo, s10, v3
        v_cndmask_b32 v3, v3, v4, vcc_lo
        v_mov_b32 v4, s11
        v_cmp_lt_f32 vcc_lo, s11, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v4, vcc_lo
        s_branch .Lstore
.Lfill:
        // ConstantOfShape-9 (float): every element alpha, bit for bit; the source is not read
        v_lshlrev_b32 v2, 2, v1
        v_mov_b32 v3, s10
        s_branch .Lstore
.Lsigmoid:
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v4, 0x80000000, v3
        v_mov_b32 v5, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v4
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_mov_b32 v5, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v5, 0xfffff000, v4
        v_sub_f32 v6, v4, v5
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v7, 0x3fb8a000, v5
        v_mul_f32 v8, 0x39a3b296, v6
        v_fmac_f32 v8, 0x3fb8a000, v6
        v_fmac_f32 v8, 0x39a3b296, v5
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v9, v7
        v_sub_f32 v7, v7, v9
        v_add_f32 v7, v7, v8
        v_exp_f32 v10, v7
        s_nop 1
        v_cvt_i32_f32 v9, v9
        v_ldexp_f32 v10, v10, v9
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v11, 1.0, v10
        v_rcp_f32 v12, v11
        s_nop 1
        v_fma_f32 v4, -v11, v12, 1.0
        v_fma_f32 v3, v4, v12, v12
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v4, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v4, vcc_lo
.Lstore:
        global_store_dword v2, v3, s[4:5]
        s_branch .Ldone
.Lto_bool:
        // Cast f32 to bool: x != 0 (unordered counts as not equal, so a NaN is true)
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_neq_f32 vcc_lo, 0, v3
        v_cndmask_b32_e64 v3, 0, 1, vcc_lo
        global_store_byte v1, v3, s[4:5]
        s_branch .Ldone
.Lfrom_bool:
        // Cast a byte to f32: the byte's value, exact (a bool's 0 or 1 is +0.0 or 1.0)
        global_load_ubyte v3, v1, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_u32 v3, v3
        v_lshlrev_b32 v2, 2, v1
        global_store_dword v2, v3, s[4:5]
        s_branch .Ldone
.Lbyte_table:
        // a byte to its table's value: table[byte], the bits the host computed
        global_load_ubyte v3, v1, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v3, v3, s[10:11]
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v2, 2, v1
        global_store_dword v2, v3, s[4:5]
        s_branch .Ldone
.Lbool:
        // Cast bool to bool: the byte normalised to 0 or 1
        global_load_ubyte v3, v1, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_ne_u32 vcc_lo, 0, v3
        v_cndmask_b32_e64 v3, 0, 1, vcc_lo
        global_store_byte v1, v3, s[4:5]
.Ldone:
        s_endpgm
