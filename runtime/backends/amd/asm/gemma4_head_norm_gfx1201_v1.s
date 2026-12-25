// =============================================================================
// File: gemma4_head_norm_gfx1201_v1.s
// Description: Project-owned gfx1201 head norm of Gemma 4 (the query, key and value head norms, their rotary and their pool write): one wave a segment of 256 or 512 values and eight a workgroup, lane i holding values 32w + i + 256j, each of the eight sums of squares in ascending j, swizzled by the xor butterfly and added by the norm's fixed tree, r = 1 / sqrt(sum / W + eps) by the IEEE division over v_sqrt_f32, (x * r) * w or x * r, rotated with the partner in the lane's own registers, written into the output and the paged pool: the norm program's bits with no group segment; denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_head_norm_gfx1201_v1.s
// =============================================================================

        .text
        // s61 the wave's segment of the chain: 8 * workgroup + wave, then of its block
        v_lshrrev_b32 v3, 5, v0
        v_readfirstlane_b32 s61, v3
        s_lshl_b32 s60, ttmp9, 3
        s_add_u32 s61, s61, s60
        v_and_b32 v1, 31, v0
.Lh_block:
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_wait_kmcnt 0x0
        s_cmp_lt_u32 s61, s12
        s_cbranch_scc1 .Lh_block_found
        s_bitcmp1_b32 s15, 4
        s_cbranch_scc0 .Lh_end
        s_sub_u32 s61, s61, s12
        s_add_u32 s0, s0, 128
        s_addc_u32 s1, s1, 0
        s_branch .Lh_block
.Lh_block_found:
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
        // v2 the lane's byte offset in the output: segment t's row, then 4i
        s_mul_i32 s17, s61, s13
        s_lshl_b32 s17, s17, 2
        v_lshlrev_b32 v2, 2, v1
        v_add_nc_u32 v2, s17, v2
        // v7 the lane's input byte offset: the segment's own, or segment (t >> s38) * s58 + (t & (2^s38 - 1))
        v_mov_b32 v7, v2
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lh_input_placed
        s_lshr_b32 s59, s61, s38
        s_mul_i32 s59, s59, s58
        s_lshl_b32 s60, 1, s38
        s_sub_u32 s60, s60, 1
        s_and_b32 s60, s61, s60
        s_add_u32 s59, s59, s60
        s_mul_i32 s59, s59, s13
        s_lshl_b32 s59, s59, 2
        v_lshlrev_b32 v7, 2, v1
        v_add_nc_u32 v7, s59, v7
.Lh_input_placed:
        s_lshr_b32 s18, s13, 8
        // every load before one wait: the values and the weights (v4 the weight's byte offset 4i)
        v_lshlrev_b32 v4, 2, v1
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Lh_fetched0
        global_load_dword v8, v7, s[6:7] offset:0
        global_load_dword v10, v7, s[6:7] offset:128
        global_load_dword v12, v7, s[6:7] offset:256
        global_load_dword v14, v7, s[6:7] offset:384
        global_load_dword v16, v7, s[6:7] offset:512
        global_load_dword v18, v7, s[6:7] offset:640
        global_load_dword v20, v7, s[6:7] offset:768
        global_load_dword v22, v7, s[6:7] offset:896
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lh_fetched0
        global_load_dword v24, v4, s[8:9] offset:0
        global_load_dword v26, v4, s[8:9] offset:128
        global_load_dword v28, v4, s[8:9] offset:256
        global_load_dword v30, v4, s[8:9] offset:384
        global_load_dword v32, v4, s[8:9] offset:512
        global_load_dword v34, v4, s[8:9] offset:640
        global_load_dword v36, v4, s[8:9] offset:768
        global_load_dword v38, v4, s[8:9] offset:896
.Lh_fetched0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Lh_fetched1
        global_load_dword v9, v7, s[6:7] offset:1024
        global_load_dword v11, v7, s[6:7] offset:1152
        global_load_dword v13, v7, s[6:7] offset:1280
        global_load_dword v15, v7, s[6:7] offset:1408
        global_load_dword v17, v7, s[6:7] offset:1536
        global_load_dword v19, v7, s[6:7] offset:1664
        global_load_dword v21, v7, s[6:7] offset:1792
        global_load_dword v23, v7, s[6:7] offset:1920
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lh_fetched1
        global_load_dword v25, v4, s[8:9] offset:1024
        global_load_dword v27, v4, s[8:9] offset:1152
        global_load_dword v29, v4, s[8:9] offset:1280
        global_load_dword v31, v4, s[8:9] offset:1408
        global_load_dword v33, v4, s[8:9] offset:1536
        global_load_dword v35, v4, s[8:9] offset:1664
        global_load_dword v37, v4, s[8:9] offset:1792
        global_load_dword v39, v4, s[8:9] offset:1920
.Lh_fetched1:
        s_wait_loadcnt 0x0
        // the eight sums v[40:47], each the squares of lane 32w + i of the norm's workgroup in ascending order
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Lh_squared0
        v_mul_f32 v48, v8, v8
        v_add_f32 v40, v40, v48
        v_mul_f32 v49, v10, v10
        v_add_f32 v41, v41, v49
        v_mul_f32 v50, v12, v12
        v_add_f32 v42, v42, v50
        v_mul_f32 v51, v14, v14
        v_add_f32 v43, v43, v51
        v_mul_f32 v52, v16, v16
        v_add_f32 v44, v44, v52
        v_mul_f32 v53, v18, v18
        v_add_f32 v45, v45, v53
        v_mul_f32 v54, v20, v20
        v_add_f32 v46, v46, v54
        v_mul_f32 v55, v22, v22
        v_add_f32 v47, v47, v55
.Lh_squared0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Lh_squared1
        v_mul_f32 v48, v9, v9
        v_add_f32 v40, v40, v48
        v_mul_f32 v49, v11, v11
        v_add_f32 v41, v41, v49
        v_mul_f32 v50, v13, v13
        v_add_f32 v42, v42, v50
        v_mul_f32 v51, v15, v15
        v_add_f32 v43, v43, v51
        v_mul_f32 v52, v17, v17
        v_add_f32 v44, v44, v52
        v_mul_f32 v53, v19, v19
        v_add_f32 v45, v45, v53
        v_mul_f32 v54, v21, v21
        v_add_f32 v46, v46, v54
        v_mul_f32 v55, v23, v23
        v_add_f32 v47, v47, v55
.Lh_squared1:
        // each sum's wave butterfly, the norm's
        ds_swizzle_b32 v48, v40 offset:swizzle(SWAP,1)
        ds_swizzle_b32 v49, v41 offset:swizzle(SWAP,1)
        ds_swizzle_b32 v50, v42 offset:swizzle(SWAP,1)
        ds_swizzle_b32 v51, v43 offset:swizzle(SWAP,1)
        ds_swizzle_b32 v52, v44 offset:swizzle(SWAP,1)
        ds_swizzle_b32 v53, v45 offset:swizzle(SWAP,1)
        ds_swizzle_b32 v54, v46 offset:swizzle(SWAP,1)
        ds_swizzle_b32 v55, v47 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_add_f32 v40, v40, v48
        v_add_f32 v41, v41, v49
        v_add_f32 v42, v42, v50
        v_add_f32 v43, v43, v51
        v_add_f32 v44, v44, v52
        v_add_f32 v45, v45, v53
        v_add_f32 v46, v46, v54
        v_add_f32 v47, v47, v55
        ds_swizzle_b32 v48, v40 offset:swizzle(SWAP,2)
        ds_swizzle_b32 v49, v41 offset:swizzle(SWAP,2)
        ds_swizzle_b32 v50, v42 offset:swizzle(SWAP,2)
        ds_swizzle_b32 v51, v43 offset:swizzle(SWAP,2)
        ds_swizzle_b32 v52, v44 offset:swizzle(SWAP,2)
        ds_swizzle_b32 v53, v45 offset:swizzle(SWAP,2)
        ds_swizzle_b32 v54, v46 offset:swizzle(SWAP,2)
        ds_swizzle_b32 v55, v47 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_add_f32 v40, v40, v48
        v_add_f32 v41, v41, v49
        v_add_f32 v42, v42, v50
        v_add_f32 v43, v43, v51
        v_add_f32 v44, v44, v52
        v_add_f32 v45, v45, v53
        v_add_f32 v46, v46, v54
        v_add_f32 v47, v47, v55
        ds_swizzle_b32 v48, v40 offset:swizzle(SWAP,4)
        ds_swizzle_b32 v49, v41 offset:swizzle(SWAP,4)
        ds_swizzle_b32 v50, v42 offset:swizzle(SWAP,4)
        ds_swizzle_b32 v51, v43 offset:swizzle(SWAP,4)
        ds_swizzle_b32 v52, v44 offset:swizzle(SWAP,4)
        ds_swizzle_b32 v53, v45 offset:swizzle(SWAP,4)
        ds_swizzle_b32 v54, v46 offset:swizzle(SWAP,4)
        ds_swizzle_b32 v55, v47 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_add_f32 v40, v40, v48
        v_add_f32 v41, v41, v49
        v_add_f32 v42, v42, v50
        v_add_f32 v43, v43, v51
        v_add_f32 v44, v44, v52
        v_add_f32 v45, v45, v53
        v_add_f32 v46, v46, v54
        v_add_f32 v47, v47, v55
        ds_swizzle_b32 v48, v40 offset:swizzle(SWAP,8)
        ds_swizzle_b32 v49, v41 offset:swizzle(SWAP,8)
        ds_swizzle_b32 v50, v42 offset:swizzle(SWAP,8)
        ds_swizzle_b32 v51, v43 offset:swizzle(SWAP,8)
        ds_swizzle_b32 v52, v44 offset:swizzle(SWAP,8)
        ds_swizzle_b32 v53, v45 offset:swizzle(SWAP,8)
        ds_swizzle_b32 v54, v46 offset:swizzle(SWAP,8)
        ds_swizzle_b32 v55, v47 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_add_f32 v40, v40, v48
        v_add_f32 v41, v41, v49
        v_add_f32 v42, v42, v50
        v_add_f32 v43, v43, v51
        v_add_f32 v44, v44, v52
        v_add_f32 v45, v45, v53
        v_add_f32 v46, v46, v54
        v_add_f32 v47, v47, v55
        ds_swizzle_b32 v48, v40 offset:swizzle(SWAP,16)
        ds_swizzle_b32 v49, v41 offset:swizzle(SWAP,16)
        ds_swizzle_b32 v50, v42 offset:swizzle(SWAP,16)
        ds_swizzle_b32 v51, v43 offset:swizzle(SWAP,16)
        ds_swizzle_b32 v52, v44 offset:swizzle(SWAP,16)
        ds_swizzle_b32 v53, v45 offset:swizzle(SWAP,16)
        ds_swizzle_b32 v54, v46 offset:swizzle(SWAP,16)
        ds_swizzle_b32 v55, v47 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_add_f32 v40, v40, v48
        v_add_f32 v41, v41, v49
        v_add_f32 v42, v42, v50
        v_add_f32 v43, v43, v51
        v_add_f32 v44, v44, v52
        v_add_f32 v45, v45, v53
        v_add_f32 v46, v46, v54
        v_add_f32 v47, v47, v55
        // the norm's fixed tree over its eight waves' sums
        v_add_f32 v40, v40, v41
        v_add_f32 v42, v42, v43
        v_add_f32 v44, v44, v45
        v_add_f32 v46, v46, v47
        v_add_f32 v40, v40, v42
        v_add_f32 v44, v44, v46
        v_add_f32 v40, v40, v44
        // r = 1 / sqrt(sum / W + eps) into v58
        v_mov_b32 v56, s16
        v_div_scale_f32 v48, null, v56, v56, v40
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v40, v56, v40
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v57, v48, v56, v40
        v_add_f32 v57, s14, v57
        v_sqrt_f32 v57, v57
        v_mov_b32 v56, 1.0
        v_div_scale_f32 v48, null, v57, v57, v56
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v56, v57, v56
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v58, v48, v57, v56
        // (x * r) * w, or x * r
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Lh_applied0
        v_mul_f32 v8, v8, v58
        v_mul_f32 v10, v10, v58
        v_mul_f32 v12, v12, v58
        v_mul_f32 v14, v14, v58
        v_mul_f32 v16, v16, v58
        v_mul_f32 v18, v18, v58
        v_mul_f32 v20, v20, v58
        v_mul_f32 v22, v22, v58
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lh_applied0
        v_mul_f32 v8, v8, v24
        v_mul_f32 v10, v10, v26
        v_mul_f32 v12, v12, v28
        v_mul_f32 v14, v14, v30
        v_mul_f32 v16, v16, v32
        v_mul_f32 v18, v18, v34
        v_mul_f32 v20, v20, v36
        v_mul_f32 v22, v22, v38
.Lh_applied0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Lh_applied1
        v_mul_f32 v9, v9, v58
        v_mul_f32 v11, v11, v58
        v_mul_f32 v13, v13, v58
        v_mul_f32 v15, v15, v58
        v_mul_f32 v17, v17, v58
        v_mul_f32 v19, v19, v58
        v_mul_f32 v21, v21, v58
        v_mul_f32 v23, v23, v58
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lh_applied1
        v_mul_f32 v9, v9, v25
        v_mul_f32 v11, v11, v27
        v_mul_f32 v13, v13, v29
        v_mul_f32 v15, v15, v31
        v_mul_f32 v17, v17, v33
        v_mul_f32 v19, v19, v35
        v_mul_f32 v21, v21, v37
        v_mul_f32 v23, v23, v39
.Lh_applied1:
        s_bitcmp1_b32 s15, 2
        s_cbranch_scc0 .Lh_rotated
        // s37 the angle row's bytes: the row's position (its entry at byte 8) * W * 4; s39 W/2's bytes
        s_lshr_b32 s37, s61, s38
        s_lshl_b32 s37, s37, 4
        s_load_dword s37, s[42:43], s37 offset:0x8
        s_wait_kmcnt 0x0
        s_mul_i32 s37, s37, s13
        s_lshl_b32 s37, s37, 2
        s_lshl_b32 s39, s13, 1
        v_add_nc_u32 v5, s37, v4
        // pair p's cosine and sine: c at v[64 + k], s at v[72 + k], pair k = the lane's p = 32k + i
        s_cmp_eq_u32 s18, 1
        s_cbranch_scc0 .Lh_rotary512
        global_load_dword v64, v5, s[40:41] offset:0
        global_load_dword v72, v5, s[40:41] offset:512
        global_load_dword v65, v5, s[40:41] offset:128
        global_load_dword v73, v5, s[40:41] offset:640
        global_load_dword v66, v5, s[40:41] offset:256
        global_load_dword v74, v5, s[40:41] offset:768
        global_load_dword v67, v5, s[40:41] offset:384
        global_load_dword v75, v5, s[40:41] offset:896
        s_wait_loadcnt 0x0
        v_mul_f32 v80, v8, v64
        v_mul_f32 v81, v16, v72
        v_mul_f32 v82, v16, v64
        v_mul_f32 v83, v8, v72
        v_sub_f32 v8, v80, v81
        v_add_f32 v16, v82, v83
        v_mul_f32 v80, v10, v65
        v_mul_f32 v81, v18, v73
        v_mul_f32 v82, v18, v65
        v_mul_f32 v83, v10, v73
        v_sub_f32 v10, v80, v81
        v_add_f32 v18, v82, v83
        v_mul_f32 v80, v12, v66
        v_mul_f32 v81, v20, v74
        v_mul_f32 v82, v20, v66
        v_mul_f32 v83, v12, v74
        v_sub_f32 v12, v80, v81
        v_add_f32 v20, v82, v83
        v_mul_f32 v80, v14, v67
        v_mul_f32 v81, v22, v75
        v_mul_f32 v82, v22, v67
        v_mul_f32 v83, v14, v75
        v_sub_f32 v14, v80, v81
        v_add_f32 v22, v82, v83
        s_branch .Lh_rotated
.Lh_rotary512:
        global_load_dword v64, v5, s[40:41] offset:0
        global_load_dword v72, v5, s[40:41] offset:1024
        global_load_dword v65, v5, s[40:41] offset:128
        global_load_dword v73, v5, s[40:41] offset:1152
        global_load_dword v66, v5, s[40:41] offset:256
        global_load_dword v74, v5, s[40:41] offset:1280
        global_load_dword v67, v5, s[40:41] offset:384
        global_load_dword v75, v5, s[40:41] offset:1408
        global_load_dword v68, v5, s[40:41] offset:512
        global_load_dword v76, v5, s[40:41] offset:1536
        global_load_dword v69, v5, s[40:41] offset:640
        global_load_dword v77, v5, s[40:41] offset:1664
        global_load_dword v70, v5, s[40:41] offset:768
        global_load_dword v78, v5, s[40:41] offset:1792
        global_load_dword v71, v5, s[40:41] offset:896
        global_load_dword v79, v5, s[40:41] offset:1920
        s_wait_loadcnt 0x0
        v_mul_f32 v80, v8, v64
        v_mul_f32 v81, v9, v72
        v_mul_f32 v82, v9, v64
        v_mul_f32 v83, v8, v72
        v_sub_f32 v8, v80, v81
        v_add_f32 v9, v82, v83
        v_mul_f32 v80, v10, v65
        v_mul_f32 v81, v11, v73
        v_mul_f32 v82, v11, v65
        v_mul_f32 v83, v10, v73
        v_sub_f32 v10, v80, v81
        v_add_f32 v11, v82, v83
        v_mul_f32 v80, v12, v66
        v_mul_f32 v81, v13, v74
        v_mul_f32 v82, v13, v66
        v_mul_f32 v83, v12, v74
        v_sub_f32 v12, v80, v81
        v_add_f32 v13, v82, v83
        v_mul_f32 v80, v14, v67
        v_mul_f32 v81, v15, v75
        v_mul_f32 v82, v15, v67
        v_mul_f32 v83, v14, v75
        v_sub_f32 v14, v80, v81
        v_add_f32 v15, v82, v83
        v_mul_f32 v80, v16, v68
        v_mul_f32 v81, v17, v76
        v_mul_f32 v82, v17, v68
        v_mul_f32 v83, v16, v76
        v_sub_f32 v16, v80, v81
        v_add_f32 v17, v82, v83
        v_mul_f32 v80, v18, v69
        v_mul_f32 v81, v19, v77
        v_mul_f32 v82, v19, v69
        v_mul_f32 v83, v18, v77
        v_sub_f32 v18, v80, v81
        v_add_f32 v19, v82, v83
        v_mul_f32 v80, v20, v70
        v_mul_f32 v81, v21, v78
        v_mul_f32 v82, v21, v70
        v_mul_f32 v83, v20, v78
        v_sub_f32 v20, v80, v81
        v_add_f32 v21, v82, v83
        v_mul_f32 v80, v22, v71
        v_mul_f32 v81, v23, v79
        v_mul_f32 v82, v23, v71
        v_mul_f32 v83, v22, v79
        v_sub_f32 v22, v80, v81
        v_add_f32 v23, v82, v83
.Lh_rotated:
        // the stored segment
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Lh_stored0
        global_store_dword v2, v8, s[4:5] offset:0
        global_store_dword v2, v10, s[4:5] offset:128
        global_store_dword v2, v12, s[4:5] offset:256
        global_store_dword v2, v14, s[4:5] offset:384
        global_store_dword v2, v16, s[4:5] offset:512
        global_store_dword v2, v18, s[4:5] offset:640
        global_store_dword v2, v20, s[4:5] offset:768
        global_store_dword v2, v22, s[4:5] offset:896
.Lh_stored0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Lh_stored1
        global_store_dword v2, v9, s[4:5] offset:1024
        global_store_dword v2, v11, s[4:5] offset:1152
        global_store_dword v2, v13, s[4:5] offset:1280
        global_store_dword v2, v15, s[4:5] offset:1408
        global_store_dword v2, v17, s[4:5] offset:1536
        global_store_dword v2, v19, s[4:5] offset:1664
        global_store_dword v2, v21, s[4:5] offset:1792
        global_store_dword v2, v23, s[4:5] offset:1920
.Lh_stored1:
        s_bitcmp1_b32 s15, 3
        s_cbranch_scc0 .Lh_pooled
        // s48 the row (t >> s38), s49 its head; the row's entry: its seat's table row s[52:53], its pool position s55
        s_lshr_b32 s48, s61, s38
        s_lshl_b32 s49, 1, s38
        s_sub_u32 s49, s49, 1
        s_and_b32 s49, s61, s49
        s_lshl_b32 s48, s48, 4
        s_load_dwordx4 s[52:55], s[42:43], s48
        s_wait_kmcnt 0x0
        // **a row whose entry names no table row writes no pool row** (ADR-0049 amendment of 2026-12-12): a sliced
        // group's card holds only its own slice's rows, the others' entries null
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lh_pooled
        s_lshr_b32 s50, s55, 4
        s_lshl_b32 s50, s50, 2
        s_load_dword s51, s[52:53], s50
        s_wait_kmcnt 0x0
        // pool row 16 * block + p % 16, its bytes from the pool
        s_and_b32 s50, s55, 15
        s_lshl_b32 s51, s51, 4
        s_or_b32 s51, s51, s50
        s_mul_i32 s56, s51, s46
        s_mul_hi_u32 s57, s51, s46
        s_add_u32 s56, s44, s56
        s_addc_u32 s57, s45, s57
        // s50 the head's first element: the place's offset plus head * W
        s_mul_i32 s50, s49, s13
        s_add_u32 s50, s50, s47
        s_and_b32 s59, s15, 0x60
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s59, 0
        s_cbranch_scc0 .Lh_pool_codes
        // halves: two bytes an element
        s_lshl_b32 s50, s50, 1
        s_add_u32 s56, s56, s50
        s_addc_u32 s57, s57, 0
        v_lshlrev_b32 v6, 1, v1
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Lh_p_done0
        v_cvt_f16_f32 v48, v8
        global_store_short v6, v48, s[56:57] offset:0
        v_cvt_f16_f32 v49, v10
        global_store_short v6, v49, s[56:57] offset:64
        v_cvt_f16_f32 v50, v12
        global_store_short v6, v50, s[56:57] offset:128
        v_cvt_f16_f32 v51, v14
        global_store_short v6, v51, s[56:57] offset:192
        v_cvt_f16_f32 v52, v16
        global_store_short v6, v52, s[56:57] offset:256
        v_cvt_f16_f32 v53, v18
        global_store_short v6, v53, s[56:57] offset:320
        v_cvt_f16_f32 v54, v20
        global_store_short v6, v54, s[56:57] offset:384
        v_cvt_f16_f32 v55, v22
        global_store_short v6, v55, s[56:57] offset:448
.Lh_p_done0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Lh_p_done1
        v_cvt_f16_f32 v48, v9
        global_store_short v6, v48, s[56:57] offset:512
        v_cvt_f16_f32 v49, v11
        global_store_short v6, v49, s[56:57] offset:576
        v_cvt_f16_f32 v50, v13
        global_store_short v6, v50, s[56:57] offset:640
        v_cvt_f16_f32 v51, v15
        global_store_short v6, v51, s[56:57] offset:704
        v_cvt_f16_f32 v52, v17
        global_store_short v6, v52, s[56:57] offset:768
        v_cvt_f16_f32 v53, v19
        global_store_short v6, v53, s[56:57] offset:832
        v_cvt_f16_f32 v54, v21
        global_store_short v6, v54, s[56:57] offset:896
        v_cvt_f16_f32 v55, v23
        global_store_short v6, v55, s[56:57] offset:960
.Lh_p_done1:
        s_branch .Lh_pooled
.Lh_pool_codes:
        // **the FP8 cache**: a byte an element
        s_add_u32 s56, s56, s50
        s_addc_u32 s57, s57, 0
        // s59 the factor a code is formed with (keys: the key scale; values: one), s[24:25] the clamp
        s_bitcmp1_b32 s15, 5
        s_cselect_b32 s59, 0x41800000, 1.0
        s_mov_b32 s24, 0xc3e00000
        s_mov_b32 s25, 0x43e00000
        // v6 the lane's byte in its run of 32: the lane itself for keys, its value run's place for values
        v_mov_b32 v6, v1
        s_bitcmp1_b32 s15, 6
        s_cbranch_scc0 .Lh_pool_placed
        v_and_b32 v48, 15, v1
        v_lshlrev_b32 v48, 1, v48
        v_bfe_u32 v49, v1, 4, 1
        v_or_b32 v6, v48, v49
.Lh_pool_placed:
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Lh_c_done0
        s_wait_alu 0xfffe
        v_mul_f32 v48, s59, v8
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:0
        v_mul_f32 v48, s59, v10
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:32
        v_mul_f32 v48, s59, v12
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:64
        v_mul_f32 v48, s59, v14
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:96
        v_mul_f32 v48, s59, v16
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:128
        v_mul_f32 v48, s59, v18
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:160
        v_mul_f32 v48, s59, v20
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:192
        v_mul_f32 v48, s59, v22
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:224
.Lh_c_done0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Lh_c_done1
        s_wait_alu 0xfffe
        v_mul_f32 v48, s59, v9
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:256
        v_mul_f32 v48, s59, v11
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:288
        v_mul_f32 v48, s59, v13
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:320
        v_mul_f32 v48, s59, v15
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:352
        v_mul_f32 v48, s59, v17
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:384
        v_mul_f32 v48, s59, v19
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:416
        v_mul_f32 v48, s59, v21
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:448
        v_mul_f32 v48, s59, v23
        v_med3_num_f32 v49, v48, s24, s25
        v_mul_f32 v50, 0, v48
        v_add_f32 v49, v49, v50
        v_cvt_pk_fp8_f32 v51, v49, v49
        global_store_b8 v6, v51, s[56:57] offset:480
.Lh_c_done1:
.Lh_pooled:
.Lh_end:
        s_endpgm
