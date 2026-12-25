// =============================================================================
// File: muse_glimmer_head_norm_gfx1201_v1.s
// Description: Project-owned gfx1201 head norm of Muse Glimmer 1.5 30B (ADR-0016 amendment of 2026-12-19): one wave a head of 128 values and eight a workgroup, lane i holding values 4i .. 4i + 3, its squares in ascending order, the wave's by the ds_swizzle xor butterfly, r = 1 / sqrt(sum / W + eps) by the IEEE division over v_sqrt_f32, (x * r) * w or x * r, or the head as it is (the value head), rotated over adjacent pairs where asked, written into the output and the paged pool as halves; denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj muse_glimmer_head_norm_gfx1201_v1.s
// =============================================================================

        .text
        // s61 the wave's segment of the chain: 8 * workgroup + wave, then of its block
        v_lshrrev_b32 v3, 5, v0
        v_readfirstlane_b32 s61, v3
        s_lshl_b32 s60, ttmp9, 3
        s_add_u32 s61, s61, s60
        v_and_b32 v1, 31, v0
.Lm_block:
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_wait_kmcnt 0x0
        s_cmp_lt_u32 s61, s12
        s_cbranch_scc1 .Lm_block_found
        s_bitcmp1_b32 s15, 4
        s_cbranch_scc0 .Lm_end
        s_sub_u32 s61, s61, s12
        s_add_u32 s0, s0, 128
        s_addc_u32 s1, s1, 0
        s_branch .Lm_block
.Lm_block_found:
        // s[4:5] out, s[6:7] x, s[8:9] weight, s12 segments, s13 W, s14 eps, s15 flags, s16 W as f32
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s16, s[0:1], 0x30
        // s[40:41] the angle table, s38 log2 of the segments a row, s[42:43] the row table
        s_load_dwordx2 s[40:41], s[0:1], 0x50
        s_load_dword s38, s[0:1], 0x58
        s_load_dwordx2 s[42:43], s[0:1], 0x60
        // s[44:45] the pool, s46 its row's bytes, s47 the place's element offset; s58 the input's segments a row
        s_load_dwordx4 s[44:47], s[0:1], 0x68
        s_load_dword s58, s[0:1], 0x78
        s_wait_kmcnt 0x0
        // v4 the lane's byte offset in a head, 16i; v2 its byte offset in the output, segment t's row then 16i
        v_lshlrev_b32 v4, 4, v1
        s_mul_i32 s17, s61, s13
        s_lshl_b32 s17, s17, 2
        v_add_nc_u32 v2, s17, v4
        // v7 the lane's input byte offset: the segment's own, or segment (t >> s38) * s58 + (t & (2^s38 - 1))
        v_mov_b32 v7, v2
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lm_input_placed
        s_lshr_b32 s59, s61, s38
        s_mul_i32 s59, s59, s58
        s_lshl_b32 s60, 1, s38
        s_sub_u32 s60, s60, 1
        s_and_b32 s60, s61, s60
        s_add_u32 s59, s59, s60
        s_mul_i32 s59, s59, s13
        s_lshl_b32 s59, s59, 2
        v_add_nc_u32 v7, s59, v4
.Lm_input_placed:
        // the values v[8:11] and the weights v[12:15], one wait
        global_load_dwordx4 v[8:11], v7, s[6:7]
        s_bitcmp1_b32 s15, 11
        s_cbranch_scc1 .Lm_normed
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lm_fetched
        global_load_dwordx4 v[12:15], v4, s[8:9]
.Lm_fetched:
        s_wait_loadcnt 0x0
        // the lane's squares in ascending order, then the wave's by the xor butterfly
        v_mul_f32 v16, v8, v8
        v_mul_f32 v17, v9, v9
        v_add_f32 v16, v16, v17
        v_mul_f32 v17, v10, v10
        v_add_f32 v16, v16, v17
        v_mul_f32 v17, v11, v11
        v_add_f32 v16, v16, v17
        ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_add_f32 v16, v16, v17
        ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_add_f32 v16, v16, v17
        ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_add_f32 v16, v16, v17
        ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_add_f32 v16, v16, v17
        ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_add_f32 v16, v16, v17
        // r = 1 / sqrt(sum / W + eps) into v20
        v_mov_b32 v18, s16
        v_div_scale_f32 v21, null, v18, v18, v16
        v_rcp_f32 v22, v21
        v_xor_b32 v21, 0x80000000, v21
        v_fma_f32 v23, v21, v22, 1.0
        v_fmac_f32 v22, v23, v22
        v_div_scale_f32 v23, vcc_lo, v16, v18, v16
        v_mul_f32 v24, v23, v22
        v_fma_f32 v25, v21, v24, v23
        v_fmac_f32 v24, v25, v22
        v_fmac_f32 v23, v21, v24
        v_div_fmas_f32 v21, v23, v22, v24
        v_div_fixup_f32 v19, v21, v18, v16
        v_add_f32 v19, s14, v19
        v_sqrt_f32 v19, v19
        v_mov_b32 v18, 1.0
        v_div_scale_f32 v21, null, v19, v19, v18
        v_rcp_f32 v22, v21
        v_xor_b32 v21, 0x80000000, v21
        v_fma_f32 v23, v21, v22, 1.0
        v_fmac_f32 v22, v23, v22
        v_div_scale_f32 v23, vcc_lo, v18, v19, v18
        v_mul_f32 v24, v23, v22
        v_fma_f32 v25, v21, v24, v23
        v_fmac_f32 v24, v25, v22
        v_fmac_f32 v23, v21, v24
        s_wait_alu 0xfffd
        v_div_fmas_f32 v21, v23, v22, v24
        v_div_fixup_f32 v20, v21, v19, v18
        // (x * r) * w, or x * r
        v_mul_f32 v8, v8, v20
        v_mul_f32 v9, v9, v20
        v_mul_f32 v10, v10, v20
        v_mul_f32 v11, v11, v20
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lm_normed
        v_mul_f32 v8, v8, v12
        v_mul_f32 v9, v9, v13
        v_mul_f32 v10, v10, v14
        v_mul_f32 v11, v11, v15
.Lm_normed:
        s_wait_loadcnt 0x0
        s_bitcmp1_b32 s15, 2
        s_cbranch_scc0 .Lm_rotated
        // s37 the angle row's bytes: the row's position (its entry at byte 8) * W * 4; v5 the lane's pairs, 8i
        s_lshr_b32 s37, s61, s38
        s_lshl_b32 s37, s37, 4
        s_load_dword s37, s[42:43], s37 offset:0x8
        s_wait_kmcnt 0x0
        s_mul_i32 s37, s37, s13
        s_lshl_b32 s37, s37, 2
        v_lshlrev_b32 v5, 3, v1
        v_add_nc_u32 v5, s37, v5
        s_mov_b32 s39, 256
        global_load_dwordx2 v[24:25], v5, s[40:41]
        v_add_nc_u32 v5, s39, v5
        global_load_dwordx2 v[26:27], v5, s[40:41]
        s_wait_loadcnt 0x0
        v_mul_f32 v28, v8, v24
        v_mul_f32 v29, v9, v26
        v_mul_f32 v30, v9, v24
        v_mul_f32 v31, v8, v26
        v_sub_f32 v8, v28, v29
        v_add_f32 v9, v30, v31
        v_mul_f32 v28, v10, v25
        v_mul_f32 v29, v11, v27
        v_mul_f32 v30, v11, v25
        v_mul_f32 v31, v10, v27
        v_sub_f32 v10, v28, v29
        v_add_f32 v11, v30, v31
.Lm_rotated:
        // the stored head, where an output is named
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Lm_stored
        global_store_dwordx4 v2, v[8:11], s[4:5]
.Lm_stored:
        s_bitcmp1_b32 s15, 3
        s_cbranch_scc0 .Lm_pooled
        // s48 the row (t >> s38), s49 its head; the row's entry: its seat's table row s[52:53], its pool position s55
        s_lshr_b32 s48, s61, s38
        s_lshl_b32 s49, 1, s38
        s_sub_u32 s49, s49, 1
        s_and_b32 s49, s61, s49
        s_lshl_b32 s48, s48, 4
        s_load_dwordx4 s[52:55], s[42:43], s48
        s_wait_kmcnt 0x0
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lm_pooled
        s_lshr_b32 s50, s55, 4
        s_lshl_b32 s50, s50, 2
        s_load_dword s51, s[52:53], s50
        s_wait_kmcnt 0x0
        // pool row 16 * block + p % 16, its bytes from the pool, then the head's first element's
        s_and_b32 s50, s55, 15
        s_lshl_b32 s51, s51, 4
        s_or_b32 s51, s51, s50
        s_mul_i32 s56, s51, s46
        s_mul_hi_u32 s57, s51, s46
        s_add_u32 s56, s44, s56
        s_addc_u32 s57, s45, s57
        s_mul_i32 s50, s49, s13
        s_add_u32 s50, s50, s47
        s_lshl_b32 s50, s50, 1
        s_add_u32 s56, s56, s50
        s_addc_u32 s57, s57, 0
        // the lane's four halves, 8i bytes into the head
        v_cvt_f16_f32 v28, v8
        v_cvt_f16_f32 v29, v9
        v_cvt_f16_f32 v30, v10
        v_cvt_f16_f32 v31, v11
        v_pack_b32_f16 v32, v28, v29
        v_pack_b32_f16 v33, v30, v31
        v_lshlrev_b32 v6, 3, v1
        global_store_dwordx2 v6, v[32:33], s[56:57]
.Lm_pooled:
.Lm_end:
        s_endpgm
