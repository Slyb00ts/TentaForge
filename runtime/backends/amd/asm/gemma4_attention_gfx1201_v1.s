// =============================================================================
// File: gemma4_attention_gfx1201_v1.s
// Description: Project-owned gfx1201 attention of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a row's query head over its seat's half-precision keys and values in the paged pool (blocks of 16 positions through the row's seat's own table row, a layer's heads at its place's offset), the sliding mask max(0, p + 1 - window) ..= p, scale 1, tiles of 256 positions under the running maximum, the scores' products added in ascending order, the weighted values in ascending position, the total by the IEEE division; every order the row's own, so a row's bits are the same alone and in any batch; denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_attention_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] q, s[8:9] keys, s[10:11] values, s[14:15] rows
        // s16 row bytes, s17 place offset, s18 head, s19 window, s20 log2(heads), s21 log2(group)
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x30
        s_load_dwordx2 s[20:21], s[0:1], 0x40
        s_wait_kmcnt 0x0
        // s22 row, s23 query head, s24 key head
        s_lshr_b32 s22, ttmp9, s20
        s_lshl_b32 s23, 1, s20
        s_sub_u32 s23, s23, 1
        s_and_b32 s23, ttmp9, s23
        s_lshr_b32 s24, s23, s21
        // s[12:13] the row's seat's table row, s26 its first entry (0), s27 the position
        s_lshl_b32 s25, s22, 4
        s_load_dwordx4 s[36:39], s[14:15], s25
        s_wait_kmcnt 0x0
        s_mov_b32 s12, s36
        s_mov_b32 s13, s37
        s_mov_b32 s26, 0
        s_mov_b32 s27, s38
        // s28 = p + 1; s29 the first visible position; s30 the visible positions
        s_add_u32 s28, s27, 1
        s_mov_b32 s29, 0
        s_cmp_eq_u32 s19, 0
        s_cbranch_scc1 .La_low
        s_cmp_le_u32 s28, s19
        s_cbranch_scc1 .La_low
        s_sub_u32 s29, s28, s19
.La_low:
        s_sub_u32 s30, s28, s29
        // s31: the head's first query value in bytes (row * heads + head is the workgroup)
        s_mul_i32 s31, ttmp9, s18
        s_lshl_b32 s31, s31, 2
        // s32: the key head's bytes within a pool row, (offset + key head * head) * 2
        s_mul_i32 s32, s24, s18
        s_add_u32 s32, s32, s17
        s_lshl_b32 s32, s32, 1
        // s33: values a lane holds, 1 or 2
        s_lshr_b32 s33, s18, 8
        // the query head into the group segment: lane l its values l and l + 256
        v_lshlrev_b32 v1, 2, v0
        v_add_nc_u32 v2, s31, v1
        global_load_dword v4, v2, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v1, v4
        s_cmp_lt_u32 s33, 2
        s_cbranch_scc1 .La_q_done
        global_load_dword v4, v2, s[6:7] offset:1024
        s_wait_loadcnt 0x0
        ds_store_b32 v1, v4 offset:1024
.La_q_done:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v40, 0xff800000
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        // v[48:49]: the keys' base plus the key head's bytes
        v_mov_b32 v48, s8
        v_mov_b32 v49, s9
        v_add_co_u32 v48, vcc_lo, v48, s32
        v_add_co_ci_u32_e32 v49, vcc_lo, 0, v49, vcc_lo
        s_mov_b32 s34, 0
.La_tile:
        // lane j scores position low + tile + j where it is visible
        v_mov_b32 v44, 0xff800000
        v_add_nc_u32 v5, s34, v0
        v_cmp_gt_u32 vcc_lo, s30, v5
        s_and_saveexec_b32 s61, vcc_lo
        s_cbranch_execz .La_scored
        v_add_nc_u32 v5, s29, v5
        // v6: the block's table entry; v7 its block; v8 the pool row
        v_lshrrev_b32 v6, 4, v5
        v_add_nc_u32 v6, s26, v6
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v7, v6, s[12:13]
        s_wait_loadcnt 0x0
        v_and_b32 v9, 15, v5
        v_lshl_or_b32 v8, v7, 4, v9
        v_mad_u64_u32 v[46:47], null, v8, s16, v[48:49]
        v_mov_b32 v44, 0
        s_mov_b32 s35, 0
.La_dot:
        global_load_dwordx4 v[50:53], v[46:47], off
        v_mov_b32 v10, s35
        ds_load_b128 v[54:57], v10
        ds_load_b128 v[58:61], v10 offset:16
        s_wait_loadcnt 0x0
        s_wait_dscnt 0x0
        v_cvt_f32_f16 v11, v50
        v_lshrrev_b32 v12, 16, v50
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v44, v54, v11
        v_fmac_f32 v44, v55, v12
        v_cvt_f32_f16 v11, v51
        v_lshrrev_b32 v12, 16, v51
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v44, v56, v11
        v_fmac_f32 v44, v57, v12
        v_cvt_f32_f16 v11, v52
        v_lshrrev_b32 v12, 16, v52
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v44, v58, v11
        v_fmac_f32 v44, v59, v12
        v_cvt_f32_f16 v11, v53
        v_lshrrev_b32 v12, 16, v53
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v44, v60, v11
        v_fmac_f32 v44, v61, v12
        v_add_co_u32 v46, vcc_lo, v46, 16
        v_add_co_ci_u32_e32 v47, vcc_lo, 0, v47, vcc_lo
        s_add_u32 s35, s35, 32
        s_lshl_b32 s36, s18, 2
        s_cmp_lt_u32 s35, s36
        s_cbranch_scc1 .La_dot
        // a visible position's -inf score (an infinite key or query) is NaN, never a weight of zero
        v_cmp_class_f32 vcc_lo, v44, 0x4
        v_cndmask_b32_e64 v44, v44, 0x7fc00000, vcc_lo
.La_scored:
        s_mov_b32 exec_lo, -1
        // the tile's maximum, M' = max(M, it), the correction and the weights
        v_mov_b32 v13, v44
        ds_swizzle_b32 v14, v13 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_max_num_f32 v13, v13, v14
        ds_swizzle_b32 v14, v13 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_max_num_f32 v13, v13, v14
        ds_swizzle_b32 v14, v13 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_max_num_f32 v13, v13, v14
        ds_swizzle_b32 v14, v13 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_max_num_f32 v13, v13, v14
        ds_swizzle_b32 v14, v13 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_max_num_f32 v13, v13, v14
        v_and_b32 v3, 31, v0
        v_cmp_eq_u32 vcc_lo, 0, v3
        s_and_saveexec_b32 s60, vcc_lo
        v_lshrrev_b32 v3, 5, v0
        v_lshlrev_b32 v3, 2, v3
        ds_store_b32 v3, v13 offset:3072
        s_mov_b32 exec_lo, s60
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v3, 0
        ds_load_b32 v15, v3 offset:3072
        ds_load_b32 v16, v3 offset:3076
        ds_load_b32 v17, v3 offset:3080
        ds_load_b32 v18, v3 offset:3084
        ds_load_b32 v19, v3 offset:3088
        ds_load_b32 v20, v3 offset:3092
        ds_load_b32 v21, v3 offset:3096
        ds_load_b32 v22, v3 offset:3100
        s_wait_dscnt 0x0
        v_max_num_f32 v15, v15, v16
        v_max_num_f32 v17, v17, v18
        v_max_num_f32 v19, v19, v20
        v_max_num_f32 v21, v21, v22
        v_max_num_f32 v15, v15, v17
        v_max_num_f32 v19, v19, v21
        v_max_num_f32 v13, v15, v19
        v_max_num_f32 v13, v40, v13
        v_sub_f32 v45, v40, v13
        v_mul_f32 v45, 0x3fb8aa3b, v45
        v_exp_f32 v45, v45
        v_mov_b32 v40, v13
        v_sub_f32 v44, v44, v40
        v_mul_f32 v44, 0x3fb8aa3b, v44
        v_exp_f32 v44, v44
        ds_store_b32 v1, v44 offset:2048
        v_mov_b32 v13, v44
        ds_swizzle_b32 v14, v13 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_add_f32 v13, v13, v14
        ds_swizzle_b32 v14, v13 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_add_f32 v13, v13, v14
        ds_swizzle_b32 v14, v13 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_add_f32 v13, v13, v14
        ds_swizzle_b32 v14, v13 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_add_f32 v13, v13, v14
        ds_swizzle_b32 v14, v13 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_add_f32 v13, v13, v14
        v_and_b32 v3, 31, v0
        v_cmp_eq_u32 vcc_lo, 0, v3
        s_and_saveexec_b32 s60, vcc_lo
        v_lshrrev_b32 v3, 5, v0
        v_lshlrev_b32 v3, 2, v3
        ds_store_b32 v3, v13 offset:3104
        s_mov_b32 exec_lo, s60
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v3, 0
        ds_load_b32 v15, v3 offset:3104
        ds_load_b32 v16, v3 offset:3108
        ds_load_b32 v17, v3 offset:3112
        ds_load_b32 v18, v3 offset:3116
        ds_load_b32 v19, v3 offset:3120
        ds_load_b32 v20, v3 offset:3124
        ds_load_b32 v21, v3 offset:3128
        ds_load_b32 v22, v3 offset:3132
        s_wait_dscnt 0x0
        v_add_f32 v15, v15, v16
        v_add_f32 v17, v17, v18
        v_add_f32 v19, v19, v20
        v_add_f32 v21, v21, v22
        v_add_f32 v15, v15, v17
        v_add_f32 v19, v19, v21
        v_add_f32 v13, v15, v19
        v_mul_f32 v41, v41, v45
        v_add_f32 v41, v41, v13
        v_mul_f32 v42, v42, v45
        v_mul_f32 v43, v43, v45
        // s37: the tile's visible positions, at most 256
        s_sub_u32 s37, s30, s34
        s_min_u32 s37, s37, 256
        s_mov_b32 s38, 0
.La_value:
        // s39 the position; s40 its block (scalar); s[42:43] its value row
        s_add_u32 s39, s29, s34
        s_add_u32 s39, s39, s38
        s_lshr_b32 s40, s39, 4
        s_add_u32 s40, s40, s26
        s_lshl_b32 s40, s40, 2
        s_load_dword s41, s[12:13], s40
        s_wait_kmcnt 0x0
        s_and_b32 s40, s39, 15
        s_lshl_b32 s41, s41, 4
        s_or_b32 s41, s41, s40
        s_mul_i32 s42, s41, s16
        s_mul_hi_u32 s43, s41, s16
        s_add_u32 s42, s42, s10
        s_addc_u32 s43, s43, s11
        s_add_u32 s42, s42, s32
        s_addc_u32 s43, s43, 0
        v_lshlrev_b32 v15, 1, v0
        global_load_u16 v16, v15, s[42:43]
        s_lshl_b32 s44, s38, 2
        v_mov_b32 v17, s44
        ds_load_b32 v18, v17 offset:2048
        s_wait_loadcnt 0x0
        s_wait_dscnt 0x0
        v_cvt_f32_f16 v16, v16
        v_fmac_f32 v42, v18, v16
        s_cmp_lt_u32 s33, 2
        s_cbranch_scc1 .La_value_next
        global_load_u16 v16, v15, s[42:43] offset:512
        s_wait_loadcnt 0x0
        v_cvt_f32_f16 v16, v16
        v_fmac_f32 v43, v18, v16
.La_value_next:
        s_add_u32 s38, s38, 1
        s_cmp_lt_u32 s38, s37
        s_cbranch_scc1 .La_value
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_add_u32 s34, s34, 256
        s_cmp_lt_u32 s34, s30
        s_cbranch_scc1 .La_tile
        // the answer: the sums over the weights' total
        v_add_nc_u32 v2, s31, v1
        v_div_scale_f32 v21, null, v41, v41, v42
        v_rcp_f32 v22, v21
        v_xor_b32 v21, 0x80000000, v21
        v_fma_f32 v23, v21, v22, 1.0
        v_fmac_f32 v22, v23, v22
        v_div_scale_f32 v23, vcc_lo, v42, v41, v42
        v_mul_f32 v24, v23, v22
        v_fma_f32 v25, v21, v24, v23
        v_fmac_f32 v24, v25, v22
        v_fmac_f32 v23, v21, v24
        v_div_fmas_f32 v21, v23, v22, v24
        v_div_fixup_f32 v20, v21, v41, v42
        global_store_dword v2, v20, s[4:5]
        s_cmp_lt_u32 s33, 2
        s_cbranch_scc1 .La_end
        v_div_scale_f32 v21, null, v41, v41, v43
        v_rcp_f32 v22, v21
        v_xor_b32 v21, 0x80000000, v21
        v_fma_f32 v23, v21, v22, 1.0
        v_fmac_f32 v22, v23, v22
        v_div_scale_f32 v23, vcc_lo, v43, v41, v43
        v_mul_f32 v24, v23, v22
        v_fma_f32 v25, v21, v24, v23
        v_fmac_f32 v24, v25, v22
        v_fmac_f32 v23, v21, v24
        v_div_fmas_f32 v21, v23, v22, v24
        v_div_fixup_f32 v20, v21, v41, v43
        global_store_dword v2, v20, s[4:5] offset:1024
.La_end:
        s_endpgm
