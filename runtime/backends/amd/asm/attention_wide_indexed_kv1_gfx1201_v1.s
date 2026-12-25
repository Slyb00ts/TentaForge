// =============================================================================
// File: attention_wide_indexed_kv1_gfx1201_v1.s
// Description: Project-owned gfx1201 attention over a head of two hundred and fifty-six elements with grouped keys over the qwen4exp sparse attention's cache on a tensor group's card (ADR-0049 amendment of 2026-12-11): the indexed reader's scan over a cache row of one key head, a pool block's key rows its sixteen positions' and then its two block keys' rows, and a position read only where the row's mask selects its block of four; a null mask reads every position.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_wide_indexed_kv1_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x30
        s_load_dwordx4 s[36:39], s[0:1], 0x40
        s_load_dwordx4 s[40:43], s[0:1], 0x50
        // this seat's row of the block table, which every read below is placed by
        s_load_dwordx2 s[54:55], s[0:1], 0x70
        // the step's first mask row and a row's words (a null mask reads every position)
        s_load_dwordx2 s[28:29], s[0:1], 0x80
        s_load_dword s27, s[0:1], 0x88
        s_load_dwordx4 s[60:63], s[0:1], 0x60
        s_wait_kmcnt 0x0
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s26, ttmp9
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s96, 1, s62
        s_sub_u32 s96, s96, 1
        s_and_b32 s97, ttmp9, s96
        s_lshr_b32 s26, ttmp9, s62
        s_cmp_lt_u32 s97, s63
        s_cbranch_scc1 .Lrow
        s_endpgm
.Lrow:
        s_lshl_b32 s97, s97, 7
        s_add_u32 s60, s60, s97
        s_addc_u32 s61, s61, 0
        s_load_dwordx16 s[64:79], s[60:61], 0x0
        s_load_dwordx16 s[80:95], s[60:61], 0x40
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s4, s4, s64
        s_addc_u32 s5, s5, s65
        s_add_u32 s6, s6, s66
        s_addc_u32 s7, s7, s67
        s_add_u32 s36, s36, s72
        s_addc_u32 s37, s37, s73
        s_add_u32 s38, s38, s74
        s_addc_u32 s39, s39, s75
        s_add_u32 s40, s40, s76
        s_addc_u32 s41, s41, s77
        s_add_u32 s54, s54, s84
        s_addc_u32 s55, s55, s85
        s_add_u32 s28, s28, s86
        s_addc_u32 s29, s29, s87
        s_add_u32 s12, s12, s78
        s_add_u32 s43, s43, s80
        s_add_u32 s42, s42, s82
.Lunfolded:
        s_add_u32 s26, s17, s26
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_readfirstlane_b32 s19, v2
        // this lane's eight elements of the head
        v_lshlrev_b32 v3, 3, v1
        // The token this row belongs to and the head within it — or, when a head is cut into
        // slices, the slice and the head. The identifier is the same division either way; what
        // changes is that the row a slice answers is its head rather than the whole identifier.
        v_mov_b32 v16, s26
        v_cvt_f32_u32 v7, s13
        v_rcp_iflag_f32 v7, v7
        s_nop 1
        v_mul_f32 v7, 0x3f7ffffc, v7
        v_cvt_f32_u32 v17, v16
        v_mul_f32 v7, v17, v7
        v_trunc_f32 v7, v7
        v_cvt_u32_f32 v7, v7
        v_mul_lo_u32 v17, s13, v7
        v_sub_u32 v17, v16, v17
        v_cmp_ge_u32 vcc_lo, v17, s13
        v_mov_b32 v16, s13
        v_cndmask_b32 v16, 0, v16, vcc_lo
        v_sub_u32 v17, v17, v16
        v_mov_b32 v16, 1
        v_cndmask_b32 v16, 0, v16, vcc_lo
        v_add_u32 v7, v7, v16
        v_readfirstlane_b32 s23, v7
        v_readfirstlane_b32 s24, v17
        // **A folded step's rows each keep the slice count their own reach chose.** The grid is
        // as wide as the widest row's, and a slice past this row's own count would arrive at the
        // counter its head folds through and be counted; so it leaves before it is anything.
        // An unfolded dispatch is a chunk, whose quotient is a token and is not cut.
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lsliceknown
        s_cmp_lt_u32 s23, s42
        s_cbranch_scc1 .Lsliceknown
        s_endpgm
.Lsliceknown:
        s_cmp_gt_u32 s42, 1
        s_cselect_b32 s46, s24, s26
        s_mul_i32 s20, s46, 256
        v_add_u32 v4, s20, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[8:11], v4, s[6:7]
        global_load_dwordx4 v[12:15], v4, s[6:7] offset:16
        // **The scale is folded into the query, and it carries `log2 e` with it.** The score
        // is then already in the units the hardware's exponential takes, so the loop pays
        // neither the scaling multiply nor the conversion.
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v8, s16, v8
        v_mul_f32 v9, s16, v9
        v_mul_f32 v10, s16, v10
        v_mul_f32 v11, s16, v11
        v_mul_f32 v12, s16, v12
        v_mul_f32 v13, s16, v13
        v_mul_f32 v14, s16, v14
        v_mul_f32 v15, s16, v15
        // A causal chunk gives each token its own reach, and the token is the quotient this
        // row already produced, so one dispatch covers the whole chunk. What the host passes
        // is then the position the chunk starts at rather than a count.
        s_cmp_lg_u32 s18, 0
        s_cselect_b32 s25, s23, 0
        s_add_u32 s12, s12, s25
        s_cmp_lg_u32 s18, 0
        s_cselect_b32 s25, 1, 0
        s_wait_alu 0xfffe
        s_add_u32 s12, s12, s25
        // a causal chunk's token reads its own mask row: words · token past the first
        s_cmp_eq_u64 s[28:29], 0
        s_cbranch_scc1 .Lmaskrow
        s_cmp_lg_u32 s18, 0
        s_cselect_b32 s34, s23, 0
        s_mul_i32 s34, s34, s27
        s_lshl_b32 s34, s34, 2
        s_add_u32 s28, s28, s34
        s_addc_u32 s29, s29, 0
.Lmaskrow:
        // where this slice of the cache begins and ends; one slice is the whole of it
        s_mul_i32 s47, s23, s43
        s_add_u32 s48, s47, s43
        s_wait_alu 0xfffe
        s_min_u32 s48, s48, s12
        s_cmp_gt_u32 s42, 1
        s_cselect_b32 s49, s47, 0
        s_cmp_gt_u32 s42, 1
        s_cselect_b32 s12, s48, s12
        // **The walk starts where the slice starts, and so does its address.** Taking the
        // first position from the wave alone and the bound from the slice would have every
        // slice read the same head of the cache while its counter said otherwise.
        s_add_u32 s46, s49, s19
        // the key head this query head shares
        v_mov_b32 v16, s24
        v_cvt_f32_u32 v19, s14
        v_rcp_iflag_f32 v19, v19
        s_nop 1
        v_mul_f32 v19, 0x3f7ffffc, v19
        v_cvt_f32_u32 v17, v16
        v_mul_f32 v19, v17, v19
        v_trunc_f32 v19, v19
        v_cvt_u32_f32 v19, v19
        v_mul_lo_u32 v17, s14, v19
        v_sub_u32 v17, v16, v17
        v_cmp_ge_u32 vcc_lo, v17, s14
        v_mov_b32 v16, s14
        s_wait_alu 0xfffd
        v_cndmask_b32 v16, 0, v16, vcc_lo
        v_sub_u32 v17, v17, v16
        v_mov_b32 v16, 1
        v_cndmask_b32 v16, 0, v16, vcc_lo
        v_add_u32 v19, v19, v16
        v_readfirstlane_b32 s25, v19
        s_mul_i32 s26, s25, 256
        s_wait_alu 0xfffe
        v_add_u32 v20, s26, v3
        // running maximum, running total and the accumulator
        v_mov_b32 v24, 0xff800000
        v_mov_b32 v25, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 s30, s46
        s_cmp_ge_u32 s30, s12
        s_cbranch_scc1 .Lmerge
.Lwide:
        s_wait_alu 0xfffe
        s_add_u32 s33, s30, 41
        s_cmp_gt_u32 s33, s12
        s_cbranch_scc1 .Lposition
        s_add_u32 s50, s30, 0
        // whether the row's mask selects this position's block of four (s56's bit: it does not)
        s_bitset0_b32 s56, 0
        s_cmp_eq_u64 s[28:29], 0
        s_cbranch_scc1 .Lselectedturn0
        s_lshr_b32 s44, s50, 7
        s_lshl_b32 s44, s44, 2
        s_load_dword s44, s[28:29], s44
        s_lshr_b32 s45, s50, 2
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_bitcmp1_b32 s44, s45
        s_cbranch_scc1 .Lselectedturn0
        s_bitset1_b32 s56, 0
        s_branch .Lissuedturn0
.Lselectedturn0:
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s2, s[54:55], s51
        s_and_b32 s3, s50, 15
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s2, s2, 4
        s_add_u32 s2, s2, s3
        s_mov_b32 s52, s2
        // the key's row past the block keys' rows of the blocks before it: p + rows · (p / 16)
        s_lshr_b32 s98, s2, 4
        s_mul_i32 s98, s98, 2
        s_add_u32 s22, s2, s98
        s_wait_alu 0xfffe
        v_mov_b32 v21, s52
        v_mov_b32 v23, s22
        v_mul_lo_u32 v22, s15, v23
        v_add_u32 v22, v20, v22
        v_lshlrev_b32 v22, 1, v22
        v_mul_lo_u32 v18, s15, v21
        v_add_u32 v18, v20, v18
        v_lshlrev_b32 v18, 1, v18
        global_load_dwordx4 v[40:43], v22, s[8:9]
        global_load_dwordx4 v[44:47], v18, s[10:11]
.Lissuedturn0:
        s_add_u32 s50, s30, 8
        // whether the row's mask selects this position's block of four (s56's bit: it does not)
        s_bitset0_b32 s56, 1
        s_cmp_eq_u64 s[28:29], 0
        s_cbranch_scc1 .Lselectedturn1
        s_lshr_b32 s44, s50, 7
        s_lshl_b32 s44, s44, 2
        s_load_dword s44, s[28:29], s44
        s_lshr_b32 s45, s50, 2
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_bitcmp1_b32 s44, s45
        s_cbranch_scc1 .Lselectedturn1
        s_bitset1_b32 s56, 1
        s_branch .Lissuedturn1
.Lselectedturn1:
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s2, s[54:55], s51
        s_and_b32 s3, s50, 15
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s2, s2, 4
        s_add_u32 s2, s2, s3
        s_mov_b32 s52, s2
        // the key's row past the block keys' rows of the blocks before it: p + rows · (p / 16)
        s_lshr_b32 s98, s2, 4
        s_mul_i32 s98, s98, 2
        s_add_u32 s22, s2, s98
        s_wait_alu 0xfffe
        v_mov_b32 v21, s52
        v_mov_b32 v23, s22
        v_mul_lo_u32 v22, s15, v23
        v_add_u32 v22, v20, v22
        v_lshlrev_b32 v22, 1, v22
        v_mul_lo_u32 v18, s15, v21
        v_add_u32 v18, v20, v18
        v_lshlrev_b32 v18, 1, v18
        global_load_dwordx4 v[48:51], v22, s[8:9]
        global_load_dwordx4 v[52:55], v18, s[10:11]
.Lissuedturn1:
        s_add_u32 s50, s30, 16
        // whether the row's mask selects this position's block of four (s56's bit: it does not)
        s_bitset0_b32 s56, 2
        s_cmp_eq_u64 s[28:29], 0
        s_cbranch_scc1 .Lselectedturn2
        s_lshr_b32 s44, s50, 7
        s_lshl_b32 s44, s44, 2
        s_load_dword s44, s[28:29], s44
        s_lshr_b32 s45, s50, 2
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_bitcmp1_b32 s44, s45
        s_cbranch_scc1 .Lselectedturn2
        s_bitset1_b32 s56, 2
        s_branch .Lissuedturn2
.Lselectedturn2:
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s2, s[54:55], s51
        s_and_b32 s3, s50, 15
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s2, s2, 4
        s_add_u32 s2, s2, s3
        s_mov_b32 s52, s2
        // the key's row past the block keys' rows of the blocks before it: p + rows · (p / 16)
        s_lshr_b32 s98, s2, 4
        s_mul_i32 s98, s98, 2
        s_add_u32 s22, s2, s98
        s_wait_alu 0xfffe
        v_mov_b32 v21, s52
        v_mov_b32 v23, s22
        v_mul_lo_u32 v22, s15, v23
        v_add_u32 v22, v20, v22
        v_lshlrev_b32 v22, 1, v22
        v_mul_lo_u32 v18, s15, v21
        v_add_u32 v18, v20, v18
        v_lshlrev_b32 v18, 1, v18
        global_load_dwordx4 v[56:59], v22, s[8:9]
        global_load_dwordx4 v[60:63], v18, s[10:11]
.Lissuedturn2:
        s_add_u32 s50, s30, 24
        // whether the row's mask selects this position's block of four (s56's bit: it does not)
        s_bitset0_b32 s56, 3
        s_cmp_eq_u64 s[28:29], 0
        s_cbranch_scc1 .Lselectedturn3
        s_lshr_b32 s44, s50, 7
        s_lshl_b32 s44, s44, 2
        s_load_dword s44, s[28:29], s44
        s_lshr_b32 s45, s50, 2
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_bitcmp1_b32 s44, s45
        s_cbranch_scc1 .Lselectedturn3
        s_bitset1_b32 s56, 3
        s_branch .Lissuedturn3
.Lselectedturn3:
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s2, s[54:55], s51
        s_and_b32 s3, s50, 15
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s2, s2, 4
        s_add_u32 s2, s2, s3
        s_mov_b32 s52, s2
        // the key's row past the block keys' rows of the blocks before it: p + rows · (p / 16)
        s_lshr_b32 s98, s2, 4
        s_mul_i32 s98, s98, 2
        s_add_u32 s22, s2, s98
        s_wait_alu 0xfffe
        v_mov_b32 v21, s52
        v_mov_b32 v23, s22
        v_mul_lo_u32 v22, s15, v23
        v_add_u32 v22, v20, v22
        v_lshlrev_b32 v22, 1, v22
        v_mul_lo_u32 v18, s15, v21
        v_add_u32 v18, v20, v18
        v_lshlrev_b32 v18, 1, v18
        global_load_dwordx4 v[64:67], v22, s[8:9]
        global_load_dwordx4 v[68:71], v18, s[10:11]
.Lissuedturn3:
        s_add_u32 s50, s30, 32
        // whether the row's mask selects this position's block of four (s56's bit: it does not)
        s_bitset0_b32 s56, 4
        s_cmp_eq_u64 s[28:29], 0
        s_cbranch_scc1 .Lselectedturn4
        s_lshr_b32 s44, s50, 7
        s_lshl_b32 s44, s44, 2
        s_load_dword s44, s[28:29], s44
        s_lshr_b32 s45, s50, 2
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_bitcmp1_b32 s44, s45
        s_cbranch_scc1 .Lselectedturn4
        s_bitset1_b32 s56, 4
        s_branch .Lissuedturn4
.Lselectedturn4:
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s2, s[54:55], s51
        s_and_b32 s3, s50, 15
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s2, s2, 4
        s_add_u32 s2, s2, s3
        s_mov_b32 s52, s2
        // the key's row past the block keys' rows of the blocks before it: p + rows · (p / 16)
        s_lshr_b32 s98, s2, 4
        s_mul_i32 s98, s98, 2
        s_add_u32 s22, s2, s98
        s_wait_alu 0xfffe
        v_mov_b32 v21, s52
        v_mov_b32 v23, s22
        v_mul_lo_u32 v22, s15, v23
        v_add_u32 v22, v20, v22
        v_lshlrev_b32 v22, 1, v22
        v_mul_lo_u32 v18, s15, v21
        v_add_u32 v18, v20, v18
        v_lshlrev_b32 v18, 1, v18
        global_load_dwordx4 v[72:75], v22, s[8:9]
        global_load_dwordx4 v[76:79], v18, s[10:11]
.Lissuedturn4:
        s_add_u32 s50, s30, 40
        // whether the row's mask selects this position's block of four (s56's bit: it does not)
        s_bitset0_b32 s56, 5
        s_cmp_eq_u64 s[28:29], 0
        s_cbranch_scc1 .Lselectedturn5
        s_lshr_b32 s44, s50, 7
        s_lshl_b32 s44, s44, 2
        s_load_dword s44, s[28:29], s44
        s_lshr_b32 s45, s50, 2
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_bitcmp1_b32 s44, s45
        s_cbranch_scc1 .Lselectedturn5
        s_bitset1_b32 s56, 5
        s_branch .Lissuedturn5
.Lselectedturn5:
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s2, s[54:55], s51
        s_and_b32 s3, s50, 15
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s2, s2, 4
        s_add_u32 s2, s2, s3
        s_mov_b32 s52, s2
        // the key's row past the block keys' rows of the blocks before it: p + rows · (p / 16)
        s_lshr_b32 s98, s2, 4
        s_mul_i32 s98, s98, 2
        s_add_u32 s22, s2, s98
        s_wait_alu 0xfffe
        v_mov_b32 v21, s52
        v_mov_b32 v23, s22
        v_mul_lo_u32 v22, s15, v23
        v_add_u32 v22, v20, v22
        v_lshlrev_b32 v22, 1, v22
        v_mul_lo_u32 v18, s15, v21
        v_add_u32 v18, v20, v18
        v_lshlrev_b32 v18, 1, v18
        global_load_dwordx4 v[80:83], v22, s[8:9]
        global_load_dwordx4 v[84:87], v18, s[10:11]
.Lissuedturn5:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_bitcmp1_b32 s56, 0
        s_cbranch_scc1 .Lskippedturn0
        v_fma_mix_f32 v26, v8, v40, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v9, v40, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v10, v41, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v11, v41, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v12, v42, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v13, v42, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v14, v43, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v15, v43, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v26, v26, v26 row_shr:1 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:2 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:4 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:8 bound_ctrl:0
        // the other half's last lane, then the sum of the two
        v_permlanex16_b32 v27, v26, -1, -1
        v_add_f32 v26, v26, v27
        v_readlane_b32 s31, v26, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v26, s31
        v_add_f32 v28, 0x41000000, v24
        v_cmp_gt_f32 vcc_lo, v26, v28
        s_cbranch_vccz .Lheldturn0
        v_sub_f32 v29, v24, v26
        v_exp_f32 v29, v29
        v_mov_b32 v24, v26
        s_nop 1
        v_mul_f32 v25, v25, v29
        v_mul_f32 v32, v32, v29
        v_mul_f32 v33, v33, v29
        v_mul_f32 v34, v34, v29
        v_mul_f32 v35, v35, v29
        v_mul_f32 v36, v36, v29
        v_mul_f32 v37, v37, v29
        v_mul_f32 v38, v38, v29
        v_mul_f32 v39, v39, v29
.Lheldturn0:
        v_sub_f32 v30, v26, v24
        v_exp_f32 v30, v30
        s_nop 1
        v_add_f32 v25, v25, v30
        v_fma_mix_f32 v32, v30, v44, v32 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v33, v30, v44, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v34, v30, v45, v34 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v35, v30, v45, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v36, v30, v46, v36 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v37, v30, v46, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v38, v30, v47, v38 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v39, v30, v47, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskippedturn0:
        s_bitcmp1_b32 s56, 1
        s_cbranch_scc1 .Lskippedturn1
        v_fma_mix_f32 v26, v8, v48, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v9, v48, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v10, v49, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v11, v49, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v12, v50, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v13, v50, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v14, v51, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v15, v51, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v26, v26, v26 row_shr:1 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:2 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:4 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:8 bound_ctrl:0
        // the other half's last lane, then the sum of the two
        v_permlanex16_b32 v27, v26, -1, -1
        v_add_f32 v26, v26, v27
        v_readlane_b32 s31, v26, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v26, s31
        v_add_f32 v28, 0x41000000, v24
        v_cmp_gt_f32 vcc_lo, v26, v28
        s_cbranch_vccz .Lheldturn1
        v_sub_f32 v29, v24, v26
        v_exp_f32 v29, v29
        v_mov_b32 v24, v26
        s_nop 1
        v_mul_f32 v25, v25, v29
        v_mul_f32 v32, v32, v29
        v_mul_f32 v33, v33, v29
        v_mul_f32 v34, v34, v29
        v_mul_f32 v35, v35, v29
        v_mul_f32 v36, v36, v29
        v_mul_f32 v37, v37, v29
        v_mul_f32 v38, v38, v29
        v_mul_f32 v39, v39, v29
.Lheldturn1:
        v_sub_f32 v30, v26, v24
        v_exp_f32 v30, v30
        s_nop 1
        v_add_f32 v25, v25, v30
        v_fma_mix_f32 v32, v30, v52, v32 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v33, v30, v52, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v34, v30, v53, v34 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v35, v30, v53, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v36, v30, v54, v36 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v37, v30, v54, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v38, v30, v55, v38 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v39, v30, v55, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskippedturn1:
        s_bitcmp1_b32 s56, 2
        s_cbranch_scc1 .Lskippedturn2
        v_fma_mix_f32 v26, v8, v56, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v9, v56, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v10, v57, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v11, v57, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v12, v58, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v13, v58, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v14, v59, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v15, v59, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v26, v26, v26 row_shr:1 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:2 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:4 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:8 bound_ctrl:0
        // the other half's last lane, then the sum of the two
        v_permlanex16_b32 v27, v26, -1, -1
        v_add_f32 v26, v26, v27
        v_readlane_b32 s31, v26, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v26, s31
        v_add_f32 v28, 0x41000000, v24
        v_cmp_gt_f32 vcc_lo, v26, v28
        s_cbranch_vccz .Lheldturn2
        v_sub_f32 v29, v24, v26
        v_exp_f32 v29, v29
        v_mov_b32 v24, v26
        s_nop 1
        v_mul_f32 v25, v25, v29
        v_mul_f32 v32, v32, v29
        v_mul_f32 v33, v33, v29
        v_mul_f32 v34, v34, v29
        v_mul_f32 v35, v35, v29
        v_mul_f32 v36, v36, v29
        v_mul_f32 v37, v37, v29
        v_mul_f32 v38, v38, v29
        v_mul_f32 v39, v39, v29
.Lheldturn2:
        v_sub_f32 v30, v26, v24
        v_exp_f32 v30, v30
        s_nop 1
        v_add_f32 v25, v25, v30
        v_fma_mix_f32 v32, v30, v60, v32 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v33, v30, v60, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v34, v30, v61, v34 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v35, v30, v61, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v36, v30, v62, v36 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v37, v30, v62, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v38, v30, v63, v38 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v39, v30, v63, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskippedturn2:
        s_bitcmp1_b32 s56, 3
        s_cbranch_scc1 .Lskippedturn3
        v_fma_mix_f32 v26, v8, v64, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v9, v64, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v10, v65, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v11, v65, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v12, v66, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v13, v66, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v14, v67, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v15, v67, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v26, v26, v26 row_shr:1 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:2 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:4 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:8 bound_ctrl:0
        // the other half's last lane, then the sum of the two
        v_permlanex16_b32 v27, v26, -1, -1
        v_add_f32 v26, v26, v27
        v_readlane_b32 s31, v26, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v26, s31
        v_add_f32 v28, 0x41000000, v24
        v_cmp_gt_f32 vcc_lo, v26, v28
        s_cbranch_vccz .Lheldturn3
        v_sub_f32 v29, v24, v26
        v_exp_f32 v29, v29
        v_mov_b32 v24, v26
        s_nop 1
        v_mul_f32 v25, v25, v29
        v_mul_f32 v32, v32, v29
        v_mul_f32 v33, v33, v29
        v_mul_f32 v34, v34, v29
        v_mul_f32 v35, v35, v29
        v_mul_f32 v36, v36, v29
        v_mul_f32 v37, v37, v29
        v_mul_f32 v38, v38, v29
        v_mul_f32 v39, v39, v29
.Lheldturn3:
        v_sub_f32 v30, v26, v24
        v_exp_f32 v30, v30
        s_nop 1
        v_add_f32 v25, v25, v30
        v_fma_mix_f32 v32, v30, v68, v32 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v33, v30, v68, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v34, v30, v69, v34 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v35, v30, v69, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v36, v30, v70, v36 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v37, v30, v70, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v38, v30, v71, v38 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v39, v30, v71, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskippedturn3:
        s_bitcmp1_b32 s56, 4
        s_cbranch_scc1 .Lskippedturn4
        v_fma_mix_f32 v26, v8, v72, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v9, v72, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v10, v73, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v11, v73, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v12, v74, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v13, v74, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v14, v75, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v15, v75, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v26, v26, v26 row_shr:1 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:2 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:4 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:8 bound_ctrl:0
        // the other half's last lane, then the sum of the two
        v_permlanex16_b32 v27, v26, -1, -1
        v_add_f32 v26, v26, v27
        v_readlane_b32 s31, v26, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v26, s31
        v_add_f32 v28, 0x41000000, v24
        v_cmp_gt_f32 vcc_lo, v26, v28
        s_cbranch_vccz .Lheldturn4
        v_sub_f32 v29, v24, v26
        v_exp_f32 v29, v29
        v_mov_b32 v24, v26
        s_nop 1
        v_mul_f32 v25, v25, v29
        v_mul_f32 v32, v32, v29
        v_mul_f32 v33, v33, v29
        v_mul_f32 v34, v34, v29
        v_mul_f32 v35, v35, v29
        v_mul_f32 v36, v36, v29
        v_mul_f32 v37, v37, v29
        v_mul_f32 v38, v38, v29
        v_mul_f32 v39, v39, v29
.Lheldturn4:
        v_sub_f32 v30, v26, v24
        v_exp_f32 v30, v30
        s_nop 1
        v_add_f32 v25, v25, v30
        v_fma_mix_f32 v32, v30, v76, v32 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v33, v30, v76, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v34, v30, v77, v34 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v35, v30, v77, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v36, v30, v78, v36 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v37, v30, v78, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v38, v30, v79, v38 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v39, v30, v79, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskippedturn4:
        s_bitcmp1_b32 s56, 5
        s_cbranch_scc1 .Lskippedturn5
        v_fma_mix_f32 v26, v8, v80, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v9, v80, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v10, v81, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v11, v81, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v12, v82, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v13, v82, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v14, v83, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v15, v83, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v26, v26, v26 row_shr:1 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:2 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:4 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:8 bound_ctrl:0
        // the other half's last lane, then the sum of the two
        v_permlanex16_b32 v27, v26, -1, -1
        v_add_f32 v26, v26, v27
        v_readlane_b32 s31, v26, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v26, s31
        v_add_f32 v28, 0x41000000, v24
        v_cmp_gt_f32 vcc_lo, v26, v28
        s_cbranch_vccz .Lheldturn5
        v_sub_f32 v29, v24, v26
        v_exp_f32 v29, v29
        v_mov_b32 v24, v26
        s_nop 1
        v_mul_f32 v25, v25, v29
        v_mul_f32 v32, v32, v29
        v_mul_f32 v33, v33, v29
        v_mul_f32 v34, v34, v29
        v_mul_f32 v35, v35, v29
        v_mul_f32 v36, v36, v29
        v_mul_f32 v37, v37, v29
        v_mul_f32 v38, v38, v29
        v_mul_f32 v39, v39, v29
.Lheldturn5:
        v_sub_f32 v30, v26, v24
        v_exp_f32 v30, v30
        s_nop 1
        v_add_f32 v25, v25, v30
        v_fma_mix_f32 v32, v30, v84, v32 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v33, v30, v84, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v34, v30, v85, v34 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v35, v30, v85, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v36, v30, v86, v36 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v37, v30, v86, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v38, v30, v87, v38 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v39, v30, v87, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskippedturn5:
        s_add_u32 s30, s30, 48
        s_branch .Lwide
        // what the cache has left over when it is not a whole turn
.Lposition:
        s_cmp_ge_u32 s30, s12
        s_cbranch_scc1 .Lmerge
        s_add_u32 s50, s30, 0
        // whether the row's mask selects this position's block of four (s56's bit: it does not)
        s_bitset0_b32 s56, 0
        s_cmp_eq_u64 s[28:29], 0
        s_cbranch_scc1 .Lselectedtail
        s_lshr_b32 s44, s50, 7
        s_lshl_b32 s44, s44, 2
        s_load_dword s44, s[28:29], s44
        s_lshr_b32 s45, s50, 2
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_bitcmp1_b32 s44, s45
        s_cbranch_scc1 .Lselectedtail
        s_bitset1_b32 s56, 0
        s_branch .Lissuedtail
.Lselectedtail:
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s2, s[54:55], s51
        s_and_b32 s3, s50, 15
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s2, s2, 4
        s_add_u32 s2, s2, s3
        s_mov_b32 s52, s2
        // the key's row past the block keys' rows of the blocks before it: p + rows · (p / 16)
        s_lshr_b32 s98, s2, 4
        s_mul_i32 s98, s98, 2
        s_add_u32 s22, s2, s98
        s_wait_alu 0xfffe
        v_mov_b32 v21, s52
        v_mov_b32 v23, s22
        v_mul_lo_u32 v22, s15, v23
        v_add_u32 v22, v20, v22
        v_lshlrev_b32 v22, 1, v22
        v_mul_lo_u32 v18, s15, v21
        v_add_u32 v18, v20, v18
        v_lshlrev_b32 v18, 1, v18
        global_load_dwordx4 v[40:43], v22, s[8:9]
        global_load_dwordx4 v[44:47], v18, s[10:11]
.Lissuedtail:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_bitcmp1_b32 s56, 0
        s_cbranch_scc1 .Lskippedtail
        v_fma_mix_f32 v26, v8, v40, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v9, v40, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v10, v41, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v11, v41, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v12, v42, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v13, v42, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v14, v43, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v26, v15, v43, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v26, v26, v26 row_shr:1 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:2 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:4 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:8 bound_ctrl:0
        // the other half's last lane, then the sum of the two
        v_permlanex16_b32 v27, v26, -1, -1
        v_add_f32 v26, v26, v27
        v_readlane_b32 s31, v26, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v26, s31
        v_add_f32 v28, 0x41000000, v24
        v_cmp_gt_f32 vcc_lo, v26, v28
        s_cbranch_vccz .Lheldtail
        v_sub_f32 v29, v24, v26
        v_exp_f32 v29, v29
        v_mov_b32 v24, v26
        s_nop 1
        v_mul_f32 v25, v25, v29
        v_mul_f32 v32, v32, v29
        v_mul_f32 v33, v33, v29
        v_mul_f32 v34, v34, v29
        v_mul_f32 v35, v35, v29
        v_mul_f32 v36, v36, v29
        v_mul_f32 v37, v37, v29
        v_mul_f32 v38, v38, v29
        v_mul_f32 v39, v39, v29
.Lheldtail:
        v_sub_f32 v30, v26, v24
        v_exp_f32 v30, v30
        s_nop 1
        v_add_f32 v25, v25, v30
        v_fma_mix_f32 v32, v30, v44, v32 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v33, v30, v44, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v34, v30, v45, v34 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v35, v30, v45, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v36, v30, v46, v36 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v37, v30, v46, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v38, v30, v47, v38 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v39, v30, v47, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskippedtail:
        s_add_u32 s30, s30, 8
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s30, s12
        s_cbranch_scc1 .Lposition
.Lmerge:
        // each wave publishes its accumulator, its maximum and its total
        v_lshlrev_b32 v57, 5, v1
        v_lshlrev_b32 v58, 10, v2
        v_add_u32 v58, v57, v58
        ds_store_b128 v58, v[32:35]
        ds_store_b128 v58, v[36:39] offset:16
        v_lshlrev_b32 v59, 2, v2
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_and_saveexec_b32 s32, vcc_lo
        ds_store_b32 v59, v24 offset:8192
        ds_store_b32 v59, v25 offset:8224
        s_mov_b32 exec_lo, s32
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_lshlrev_b32 v57, 5, v1
        // the eight partial softmaxes combined against one maximum
        v_mov_b32 v60, 0
        v_mov_b32 v61, 0xff800000
        ds_load_b32 v62, v60 offset:8192
        s_wait_dscnt 0x0
        v_max_f32 v61, v61, v62
        ds_load_b32 v62, v60 offset:8196
        s_wait_dscnt 0x0
        v_max_f32 v61, v61, v62
        ds_load_b32 v62, v60 offset:8200
        s_wait_dscnt 0x0
        v_max_f32 v61, v61, v62
        ds_load_b32 v62, v60 offset:8204
        s_wait_dscnt 0x0
        v_max_f32 v61, v61, v62
        ds_load_b32 v62, v60 offset:8208
        s_wait_dscnt 0x0
        v_max_f32 v61, v61, v62
        ds_load_b32 v62, v60 offset:8212
        s_wait_dscnt 0x0
        v_max_f32 v61, v61, v62
        ds_load_b32 v62, v60 offset:8216
        s_wait_dscnt 0x0
        v_max_f32 v61, v61, v62
        ds_load_b32 v62, v60 offset:8220
        s_wait_dscnt 0x0
        v_max_f32 v61, v61, v62
        // **A slice of the cache can be empty**, and then every wave of it holds the maximum
        // this fold starts from; subtracting that from itself is a NaN rather than a very small
        // number, and one NaN poisons the head. Clamping leaves every real maximum untouched.
        v_max_f32 v61, v61, 0xff7fffff
        v_mov_b32 v63, 0
        v_mov_b32 v64, 0
        v_mov_b32 v65, 0
        v_mov_b32 v66, 0
        v_mov_b32 v67, 0
        v_mov_b32 v68, 0
        v_mov_b32 v69, 0
        v_mov_b32 v70, 0
        v_mov_b32 v71, 0
        ds_load_b32 v62, v60 offset:8192
        ds_load_b32 v72, v60 offset:8224
        s_wait_dscnt 0x0
        v_sub_f32 v62, v62, v61
        v_exp_f32 v62, v62
        s_nop 1
        v_fmac_f32 v63, v62, v72
        v_lshlrev_b32 v73, 10, v60
        v_add_u32 v73, v57, v73
        ds_load_b128 v[74:77], v73 offset:0
        ds_load_b128 v[78:81], v73 offset:16
        s_wait_dscnt 0x0
        v_fmac_f32 v64, v62, v74
        v_fmac_f32 v65, v62, v75
        v_fmac_f32 v66, v62, v76
        v_fmac_f32 v67, v62, v77
        v_fmac_f32 v68, v62, v78
        v_fmac_f32 v69, v62, v79
        v_fmac_f32 v70, v62, v80
        v_fmac_f32 v71, v62, v81
        ds_load_b32 v62, v60 offset:8196
        ds_load_b32 v72, v60 offset:8228
        s_wait_dscnt 0x0
        v_sub_f32 v62, v62, v61
        v_exp_f32 v62, v62
        s_nop 1
        v_fmac_f32 v63, v62, v72
        v_lshlrev_b32 v73, 10, v60
        v_add_u32 v73, v57, v73
        ds_load_b128 v[74:77], v73 offset:1024
        ds_load_b128 v[78:81], v73 offset:1040
        s_wait_dscnt 0x0
        v_fmac_f32 v64, v62, v74
        v_fmac_f32 v65, v62, v75
        v_fmac_f32 v66, v62, v76
        v_fmac_f32 v67, v62, v77
        v_fmac_f32 v68, v62, v78
        v_fmac_f32 v69, v62, v79
        v_fmac_f32 v70, v62, v80
        v_fmac_f32 v71, v62, v81
        ds_load_b32 v62, v60 offset:8200
        ds_load_b32 v72, v60 offset:8232
        s_wait_dscnt 0x0
        v_sub_f32 v62, v62, v61
        v_exp_f32 v62, v62
        s_nop 1
        v_fmac_f32 v63, v62, v72
        v_lshlrev_b32 v73, 10, v60
        v_add_u32 v73, v57, v73
        ds_load_b128 v[74:77], v73 offset:2048
        ds_load_b128 v[78:81], v73 offset:2064
        s_wait_dscnt 0x0
        v_fmac_f32 v64, v62, v74
        v_fmac_f32 v65, v62, v75
        v_fmac_f32 v66, v62, v76
        v_fmac_f32 v67, v62, v77
        v_fmac_f32 v68, v62, v78
        v_fmac_f32 v69, v62, v79
        v_fmac_f32 v70, v62, v80
        v_fmac_f32 v71, v62, v81
        ds_load_b32 v62, v60 offset:8204
        ds_load_b32 v72, v60 offset:8236
        s_wait_dscnt 0x0
        v_sub_f32 v62, v62, v61
        v_exp_f32 v62, v62
        s_nop 1
        v_fmac_f32 v63, v62, v72
        v_lshlrev_b32 v73, 10, v60
        v_add_u32 v73, v57, v73
        ds_load_b128 v[74:77], v73 offset:3072
        ds_load_b128 v[78:81], v73 offset:3088
        s_wait_dscnt 0x0
        v_fmac_f32 v64, v62, v74
        v_fmac_f32 v65, v62, v75
        v_fmac_f32 v66, v62, v76
        v_fmac_f32 v67, v62, v77
        v_fmac_f32 v68, v62, v78
        v_fmac_f32 v69, v62, v79
        v_fmac_f32 v70, v62, v80
        v_fmac_f32 v71, v62, v81
        ds_load_b32 v62, v60 offset:8208
        ds_load_b32 v72, v60 offset:8240
        s_wait_dscnt 0x0
        v_sub_f32 v62, v62, v61
        v_exp_f32 v62, v62
        s_nop 1
        v_fmac_f32 v63, v62, v72
        v_lshlrev_b32 v73, 10, v60
        v_add_u32 v73, v57, v73
        ds_load_b128 v[74:77], v73 offset:4096
        ds_load_b128 v[78:81], v73 offset:4112
        s_wait_dscnt 0x0
        v_fmac_f32 v64, v62, v74
        v_fmac_f32 v65, v62, v75
        v_fmac_f32 v66, v62, v76
        v_fmac_f32 v67, v62, v77
        v_fmac_f32 v68, v62, v78
        v_fmac_f32 v69, v62, v79
        v_fmac_f32 v70, v62, v80
        v_fmac_f32 v71, v62, v81
        ds_load_b32 v62, v60 offset:8212
        ds_load_b32 v72, v60 offset:8244
        s_wait_dscnt 0x0
        v_sub_f32 v62, v62, v61
        v_exp_f32 v62, v62
        s_nop 1
        v_fmac_f32 v63, v62, v72
        v_lshlrev_b32 v73, 10, v60
        v_add_u32 v73, v57, v73
        ds_load_b128 v[74:77], v73 offset:5120
        ds_load_b128 v[78:81], v73 offset:5136
        s_wait_dscnt 0x0
        v_fmac_f32 v64, v62, v74
        v_fmac_f32 v65, v62, v75
        v_fmac_f32 v66, v62, v76
        v_fmac_f32 v67, v62, v77
        v_fmac_f32 v68, v62, v78
        v_fmac_f32 v69, v62, v79
        v_fmac_f32 v70, v62, v80
        v_fmac_f32 v71, v62, v81
        ds_load_b32 v62, v60 offset:8216
        ds_load_b32 v72, v60 offset:8248
        s_wait_dscnt 0x0
        v_sub_f32 v62, v62, v61
        v_exp_f32 v62, v62
        s_nop 1
        v_fmac_f32 v63, v62, v72
        v_lshlrev_b32 v73, 10, v60
        v_add_u32 v73, v57, v73
        ds_load_b128 v[74:77], v73 offset:6144
        ds_load_b128 v[78:81], v73 offset:6160
        s_wait_dscnt 0x0
        v_fmac_f32 v64, v62, v74
        v_fmac_f32 v65, v62, v75
        v_fmac_f32 v66, v62, v76
        v_fmac_f32 v67, v62, v77
        v_fmac_f32 v68, v62, v78
        v_fmac_f32 v69, v62, v79
        v_fmac_f32 v70, v62, v80
        v_fmac_f32 v71, v62, v81
        ds_load_b32 v62, v60 offset:8220
        ds_load_b32 v72, v60 offset:8252
        s_wait_dscnt 0x0
        v_sub_f32 v62, v62, v61
        v_exp_f32 v62, v62
        s_nop 1
        v_fmac_f32 v63, v62, v72
        v_lshlrev_b32 v73, 10, v60
        v_add_u32 v73, v57, v73
        ds_load_b128 v[74:77], v73 offset:7168
        ds_load_b128 v[78:81], v73 offset:7184
        s_wait_dscnt 0x0
        v_fmac_f32 v64, v62, v74
        v_fmac_f32 v65, v62, v75
        v_fmac_f32 v66, v62, v76
        v_fmac_f32 v67, v62, v77
        v_fmac_f32 v68, v62, v78
        v_fmac_f32 v69, v62, v79
        v_fmac_f32 v70, v62, v80
        v_fmac_f32 v71, v62, v81
        s_cmp_le_u32 s42, 1
        s_cbranch_scc1 .Lwhole
        v_cmp_eq_u32 vcc_lo, 0, v2
        s_mov_b32 s35, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Lslicedone
        // this slice's place among the slices of its head
        s_mul_i32 s50, s23, s13
        s_add_u32 s50, s50, s24
        s_lshl_b32 s51, s50, 3
        v_mov_b32 v56, s51
        v_mov_b32 v54, v61
        v_mov_b32 v55, v63
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_mov_b32 s52, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_dwordx2 v56, v[54:55], s[38:39] scope:SCOPE_DEV
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s52
        // and the row it accumulated, eight elements a lane
        s_lshl_b32 s51, s50, 10
        s_wait_alu 0xfffe
        v_mov_b32 v57, s51
        v_lshlrev_b32 v58, 5, v1
        v_add_u32 v57, v58, v57
        global_store_dwordx4 v57, v[64:67], s[36:37] scope:SCOPE_DEV
        global_store_dwordx4 v57, v[68:71], s[36:37] offset:16 scope:SCOPE_DEV
        s_wait_storecnt 0x0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // announce the slice
        v_mov_b32 v52, s24
        v_lshlrev_b32 v52, 2, v52
        v_mov_b32 v53, 1
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_mov_b32 s52, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_atomic_add_u32 v51, v52, v53, s[40:41] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s52
        v_readfirstlane_b32 s53, v51
        s_add_u32 s53, s53, 1
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s53, s42
        s_cbranch_scc1 .Lslicedone
        // the last slice folds every slice of this head
        s_lshl_b32 s54, s24, 3
        s_lshl_b32 s55, s13, 3
        v_mov_b32 v56, s54
        v_mov_b32 v61, 0xff800000
        s_mov_b32 s57, 0
.Lslicemax:
        global_load_dwordx2 v[54:55], v56, s[38:39] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_max_f32 v61, v61, v54
        v_add_u32 v56, s55, v56
        s_add_u32 s57, s57, 1
        s_cmp_lt_u32 s57, s42
        s_cbranch_scc1 .Lslicemax
        // **A slice of the cache can be empty**, and then it holds the maximum this fold starts
        // from; subtracting that from itself is a NaN rather than a very small number.
        v_max_f32 v61, v61, 0xff7fffff
        v_mov_b32 v63, 0
        v_mov_b32 v64, 0
        v_mov_b32 v65, 0
        v_mov_b32 v66, 0
        v_mov_b32 v67, 0
        v_mov_b32 v68, 0
        v_mov_b32 v69, 0
        v_mov_b32 v70, 0
        v_mov_b32 v71, 0
        v_mov_b32 v56, s54
        s_lshl_b32 s58, s24, 10
        s_lshl_b32 s59, s13, 10
        v_mov_b32 v57, s58
        v_lshlrev_b32 v58, 5, v1
        v_add_u32 v57, v58, v57
        s_mov_b32 s57, 0
.Lslicefold:
        global_load_dwordx2 v[54:55], v56, s[38:39] scope:SCOPE_DEV
        global_load_dwordx4 v[74:77], v57, s[36:37] scope:SCOPE_DEV
        global_load_dwordx4 v[78:81], v57, s[36:37] offset:16 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_sub_f32 v62, v54, v61
        v_exp_f32 v62, v62
        s_nop 1
        v_fmac_f32 v63, v62, v55
        v_fmac_f32 v64, v62, v74
        v_fmac_f32 v65, v62, v75
        v_fmac_f32 v66, v62, v76
        v_fmac_f32 v67, v62, v77
        v_fmac_f32 v68, v62, v78
        v_fmac_f32 v69, v62, v79
        v_fmac_f32 v70, v62, v80
        v_fmac_f32 v71, v62, v81
        v_add_u32 v56, s55, v56
        v_add_u32 v57, s59, v57
        s_add_u32 s57, s57, 1
        s_cmp_lt_u32 s57, s42
        s_cbranch_scc1 .Lslicefold
        // the counter goes back to zero for the next step: every other slice of this head has
        // already passed it, so there is nobody left to race with
        v_mov_b32 v53, 0
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_mov_b32 s52, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_dword v52, v53, s[40:41] scope:SCOPE_DEV
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s52
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s35
        s_branch .Lwhole
.Lslicedone:
        s_mov_b32 exec_lo, s35
        s_endpgm
.Lwhole:
        v_rcp_f32 v63, v63
        s_nop 1
        v_mul_f32 v64, v63, v64
        v_mul_f32 v65, v63, v65
        v_mul_f32 v66, v63, v66
        v_mul_f32 v67, v63, v67
        v_mul_f32 v68, v63, v68
        v_mul_f32 v69, v63, v69
        v_mul_f32 v70, v63, v70
        v_mul_f32 v71, v63, v71
        v_cmp_eq_u32 vcc_lo, 0, v2
        s_and_saveexec_b32 s32, vcc_lo
        v_lshlrev_b32 v82, 3, v1
        v_add_u32 v82, s20, v82
        v_lshlrev_b32 v82, 2, v82
        // Carrying the gate and the conversion here was written and measured wrong and is
        // not kept: the answer moved between runs, which is a race this pass does not
        // explain, and the two dispatches it would have saved are worth about a tenth of a
        // token a second.
        global_store_dwordx4 v82, v[64:67], s[4:5]
        global_store_dwordx4 v82, v[68:71], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s32
        s_endpgm
