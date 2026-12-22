// =============================================================================
// File: nano_product_gfx1201_v1.s
// Description: Nano matrix vector product over unmodified F32, BF16, Q8_0, MXFP4, K and IQ blocks.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_product_gfx1201_v1.s
// =============================================================================

        .text
        // weights, input, output, block count, GGUF type, indexed lane table
        // type bit 31 stores (16 * tanh(max(sum, 0) / 16))^2 instead of the row sum
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_mov_b32 s12, ttmp9
        s_lshl_b32 s13, s12, 2
        v_mov_b32 v1, s13
        v_lshlrev_b32 v2, 2, v0
        v_mov_b32 v3, 0
        v_and_b32 v4, 15, v0
        v_lshrrev_b32 v5, 4, v0
        v_lshlrev_b32 v5, 2, v5
        s_mov_b32 s16, 0x76543210
        s_mov_b32 s17, 0xfedcba98
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Ldone
        s_lshr_b32 s24, s11, 31
        s_and_b32 s11, s11, 0x7fffffff
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc0 .Lnext0
        s_mul_i32 s14, s10, 128
        s_mul_i32 s14, s14, s12
        v_mov_b32 v6, s14
.Lloop0:
        global_load_dword v7, v2, s[6:7]
        v_lshlrev_b32 v9, 2, v0
        v_add_u32 v9, v6, v9
        global_load_dword v8, v9, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fma_f32 v3, v8, v7, v3
        v_add_u32 v6, 128, v6
        v_add_u32 v2, 128, v2
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lloop0
        s_branch .Lreduce
.Lnext0:
        s_cmp_eq_u32 s11, 8
        s_cbranch_scc0 .Lnext8
        s_mul_i32 s14, s10, 34
        s_mul_i32 s14, s14, s12
        v_mov_b32 v6, s14
.Lloop8:
        global_load_dword v7, v2, s[6:7]
        global_load_ushort v10, v6, s[4:5]
        v_add_u32 v9, v6, v0
        global_load_sbyte v8, v9, s[4:5] offset:2
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_f16_e32 v10, v10
        v_cvt_f32_i32 v8, v8
        v_mul_f32 v8, v10, v8
        v_fma_f32 v3, v8, v7, v3
        v_add_u32 v6, 34, v6
        v_add_u32 v2, 128, v2
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lloop8
        s_branch .Lreduce
.Lnext8:
        s_cmp_eq_u32 s11, 30
        s_cbranch_scc0 .Lnext30
        s_mul_i32 s14, s10, 64
        s_mul_i32 s14, s14, s12
        v_mov_b32 v6, s14
.Lloop30:
        global_load_dword v7, v2, s[6:7]
        v_lshlrev_b32 v9, 1, v0
        v_add_u32 v9, v6, v9
        global_load_ushort v8, v9, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v8, 16, v8
        v_fma_f32 v3, v8, v7, v3
        v_add_u32 v6, 64, v6
        v_add_u32 v2, 128, v2
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lloop30
        s_branch .Lreduce
.Lnext30:
        s_cmp_eq_u32 s11, 39
        s_cbranch_scc0 .Lnext39
        s_mul_i32 s14, s10, 17
        s_mul_i32 s14, s14, s12
        v_mov_b32 v6, s14
.Lloop39:
        global_load_dword v7, v2, s[6:7]
        global_load_ubyte v10, v6, s[4:5]
        v_add_u32 v9, v6, v4
        global_load_ubyte v8, v9, s[4:5] offset:1
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshrrev_b32 v8, v5, v8
        v_and_b32 v9, 7, v8
        v_lshlrev_b32 v9, 2, v9
        v_mov_b32 v11, 0xc8643210
        v_lshrrev_b32 v9, v9, v11
        v_and_b32 v9, 15, v9
        v_cvt_f32_u32 v9, v9
        v_mul_f32 v9, 0.5, v9
        v_and_b32 v8, 8, v8
        v_lshlrev_b32 v8, 28, v8
        v_or_b32 v8, v8, v9
        v_lshlrev_b32 v11, 23, v10
        v_cmp_eq_u32 vcc_lo, 0, v10
        v_mov_b32 v12, 0x00400000
        v_cndmask_b32 v11, v11, v12, vcc_lo
        v_cmp_eq_u32 vcc_lo, 255, v10
        v_mov_b32 v12, 0x7fc00000
        v_cndmask_b32 v11, v11, v12, vcc_lo
        v_mul_f32 v8, v8, v11
        v_fma_f32 v3, v8, v7, v3
        v_add_u32 v6, 17, v6
        v_add_u32 v2, 128, v2
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lloop39
        s_branch .Lreduce
.Lnext39:
        s_cmp_eq_u32 s11, 12
        s_cbranch_scc0 .Lskip12
        s_mov_b32 s18, 144
        s_branch .Lindexed
.Lskip12:
        s_cmp_eq_u32 s11, 13
        s_cbranch_scc0 .Lskip13
        s_mov_b32 s18, 176
        s_branch .Lindexed
.Lskip13:
        s_cmp_eq_u32 s11, 14
        s_cbranch_scc0 .Lskip14
        s_mov_b32 s18, 210
        s_branch .Lindexed
.Lskip14:
        s_cmp_eq_u32 s11, 16
        s_cbranch_scc0 .Lskip16
        s_mov_b32 s18, 66
        s_branch .Lindexed
.Lskip16:
        s_cmp_eq_u32 s11, 17
        s_cbranch_scc0 .Lskip17
        s_mov_b32 s18, 74
        s_branch .Lindexed
.Lskip17:
        s_cmp_eq_u32 s11, 18
        s_cbranch_scc0 .Lskip18
        s_mov_b32 s18, 98
        s_branch .Lindexed
.Lskip18:
        s_cmp_eq_u32 s11, 19
        s_cbranch_scc0 .Lskip19
        s_mov_b32 s18, 50
        s_branch .Lindexed
.Lskip19:
        s_cmp_eq_u32 s11, 21
        s_cbranch_scc0 .Lskip21
        s_mov_b32 s18, 110
        s_branch .Lindexed
.Lskip21:
        s_cmp_eq_u32 s11, 22
        s_cbranch_scc0 .Lskip22
        s_mov_b32 s18, 82
        s_branch .Lindexed
.Lskip22:
        s_cmp_eq_u32 s11, 23
        s_cbranch_scc0 .Lskip23
        s_mov_b32 s18, 136
        s_branch .Lindexed
.Lskip23:
        s_branch .Ldone
.Lindexed:
        s_load_dwordx2 s[20:21], s[0:1], 0x20
        s_sub_u32 s19, s18, 1
        s_mul_i32 s14, s10, s18
        s_mul_i32 s14, s14, s12
        v_mov_b32 v14, s14
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
.Lkblock:
        s_mov_b32 s15, 8
        v_lshlrev_b32 v15, 4, v0
        s_cmp_eq_u32 s11, 14
        s_cbranch_scc1 .Lq6scale
        global_load_ushort v11, v14, s[4:5]
        global_load_ushort v12, v14, s[4:5] offset:2
        s_branch .Lconvert
.Lq6scale:
        global_load_ushort v11, v14, s[4:5] offset:208
.Lconvert:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_f16_e32 v11, v11
.Lsub:
        global_load_dwordx4 v[4:7], v15, s[20:21]
        global_load_dword v13, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_bfe_u32 v16, v4, 3, 8
        v_add_u32 v17, 1, v16
        v_min_u32 v17, s19, v17
        v_add_u32 v16, v14, v16
        v_add_u32 v17, v14, v17
        global_load_ubyte v18, v16, s[4:5]
        global_load_ubyte v19, v17, s[4:5]
        v_bfe_u32 v20, v4, 0, 3
        v_bfe_u32 v21, v4, 11, 4
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v19, 8, v19
        v_or_b32 v18, v18, v19
        v_bfe_u32 v18, v18, v20, v21
        v_mov_b32 v8, v18
        v_mov_b32 v22, v21
        v_bfe_u32 v16, v4, 19, 8
        v_add_u32 v17, 1, v16
        v_min_u32 v17, s19, v17
        v_add_u32 v16, v14, v16
        v_add_u32 v17, v14, v17
        global_load_ubyte v18, v16, s[4:5]
        global_load_ubyte v19, v17, s[4:5]
        v_bfe_u32 v20, v4, 16, 3
        v_bfe_u32 v21, v4, 27, 4
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v19, 8, v19
        v_or_b32 v18, v18, v19
        v_bfe_u32 v18, v18, v20, v21
        v_lshlrev_b32 v18, v22, v18
        v_or_b32 v8, v8, v18
        v_bfe_u32 v16, v5, 3, 8
        v_add_u32 v17, 1, v16
        v_min_u32 v17, s19, v17
        v_add_u32 v16, v14, v16
        v_add_u32 v17, v14, v17
        global_load_ubyte v18, v16, s[4:5]
        global_load_ubyte v19, v17, s[4:5]
        v_bfe_u32 v20, v5, 0, 3
        v_bfe_u32 v21, v5, 11, 4
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v19, 8, v19
        v_or_b32 v18, v18, v19
        v_bfe_u32 v18, v18, v20, v21
        v_mov_b32 v9, v18
        v_mov_b32 v22, v21
        v_bfe_u32 v16, v5, 19, 8
        v_add_u32 v17, 1, v16
        v_min_u32 v17, s19, v17
        v_add_u32 v16, v14, v16
        v_add_u32 v17, v14, v17
        global_load_ubyte v18, v16, s[4:5]
        global_load_ubyte v19, v17, s[4:5]
        v_bfe_u32 v20, v5, 16, 3
        v_bfe_u32 v21, v5, 27, 4
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v19, 8, v19
        v_or_b32 v18, v18, v19
        v_bfe_u32 v18, v18, v20, v21
        v_lshlrev_b32 v18, v22, v18
        v_or_b32 v9, v9, v18
        v_bfe_u32 v16, v6, 3, 8
        v_add_u32 v17, 1, v16
        v_min_u32 v17, s19, v17
        v_add_u32 v16, v14, v16
        v_add_u32 v17, v14, v17
        global_load_ubyte v18, v16, s[4:5]
        global_load_ubyte v19, v17, s[4:5]
        v_bfe_u32 v20, v6, 0, 3
        v_bfe_u32 v21, v6, 11, 4
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v19, 8, v19
        v_or_b32 v18, v18, v19
        v_bfe_u32 v18, v18, v20, v21
        v_mov_b32 v10, v18
        v_mov_b32 v22, v21
        v_bfe_u32 v16, v6, 19, 8
        v_add_u32 v17, 1, v16
        v_min_u32 v17, s19, v17
        v_add_u32 v16, v14, v16
        v_add_u32 v17, v14, v17
        global_load_ubyte v18, v16, s[4:5]
        global_load_ubyte v19, v17, s[4:5]
        v_bfe_u32 v20, v6, 16, 3
        v_bfe_u32 v21, v6, 27, 4
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v19, 8, v19
        v_or_b32 v18, v18, v19
        v_bfe_u32 v18, v18, v20, v21
        v_lshlrev_b32 v18, v22, v18
        v_or_b32 v10, v10, v18
        s_cmp_gt_u32 s11, 13
        s_cbranch_scc1 .Lsigned
        v_cvt_f32_f16_e32 v16, v12
        v_mul_lo_u32 v8, v8, v9
        v_cvt_f32_i32 v8, v8
        v_cvt_f32_i32 v10, v10
        v_mul_f32 v16, v16, v10
        v_fma_f32 v8, v11, v8, -v16
        s_branch .Lacc
.Lsigned:
        s_cmp_lg_u32 s11, 14
        s_cbranch_scc1 .Lbook
        v_bfe_i32 v9, v9, 0, 8
        v_add_u32 v8, -32, v8
        s_branch .Lscaled
.Lbook:
        s_cmp_lg_u32 s11, 23
        s_cbranch_scc1 .Lgrid
        v_add_u32 v8, 4224, v8
        global_load_sbyte v8, v8, s[20:21]
        v_add_u32 v9, -32, v9
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lscaled:
        v_cvt_f32_i32 v9, v9
        v_cvt_f32_i32 v8, v8
        v_mul_f32 v9, v11, v9
        v_mul_f32 v8, v9, v8
        s_branch .Lacc
.Lgrid:
        s_cmp_eq_u32 s11, 18
        s_cselect_b32 s22, 2, 3
        s_cmp_eq_u32 s11, 21
        s_cselect_b32 s22, 2, s22
        v_lshlrev_b32 v8, s22, v8
        v_and_b32 v16, 255, v7
        v_add_u32 v8, v16, v8
        v_add_u32 v8, 4224, v8
        global_load_ubyte v8, v8, s[20:21]
        v_add_u32 v9, v9, v9
        v_add_u32 v9, 1, v9
        v_cvt_f32_i32 v9, v9
        v_mul_f32 v9, v11, v9
        s_cmp_gt_u32 s11, 18
        s_cbranch_scc1 .Lliteral
        v_add_u32 v10, 4096, v10
        global_load_ubyte v10, v10, s[20:21]
        v_lshrrev_b32 v7, 8, v7
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_bfe_u32 v10, v10, v7, 1
.Lliteral:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 31, v10
        s_cmp_lg_u32 s11, 19
        s_cbranch_scc1 .Lsign
        v_bfe_i32 v8, v8, 0, 8
        v_cvt_f32_i32 v8, v8
        v_or_b32 v10, 0x3e000000, v10
        v_add_f32 v8, v8, v10
        s_branch .Lapply
.Lsign:
        s_cmp_eq_u32 s11, 18
        s_mov_b32 s23, 0x3e000000
        s_cselect_b32 s23, 0x3e800000, s23
        s_cmp_eq_u32 s11, 21
        s_cselect_b32 s23, 0x3f800000, s23
        v_or_b32 v10, s23, v10
        v_cvt_f32_i32 v8, v8
        v_mul_f32 v8, v8, v10
.Lapply:
        v_mul_f32 v8, v9, v8
.Lacc:
        v_fma_f32 v3, v8, v13, v3
        v_add_u32 v2, 128, v2
        v_add_u32 v15, 512, v15
        s_sub_u32 s15, s15, 1
        s_cmp_lg_u32 s15, 0
        s_cbranch_scc1 .Lsub
        v_add_u32 v14, s18, v14
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lkblock
.Lreduce:
        v_permlanex16_b32 v9, v3, s16, s17
        v_add_f32 v3, v3, v9
        v_add_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v3, v3, v3 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v3, v3, v3 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, 1
        s_cmp_eq_u32 s24, 0
        s_cbranch_scc1 .Lstore
        v_mov_b32 v4, 0
        v_maximum_f32 v3, v3, v4
        v_mul_f32 v5, 0x3d800000, v3
        v_mul_f32 v8, 0xc038aa3b, v5
        v_exp_f32 v8, v8
        v_mul_f32 v6, v5, v5
        v_mov_b32 v7, 0x3cb327a4
        v_fma_f32 v7, v7, v6, 0xbd5d0dd1
        v_sub_f32 v9, 1.0, v8
        v_add_f32 v10, 1.0, v8
        v_rcp_f32 v10, v10
        v_fma_f32 v7, v7, v6, 0x3e088889
        v_fma_f32 v7, v7, v6, 0xbeaaaaab
        v_fma_f32 v7, v7, v6, 1.0
        v_mul_f32 v7, v7, v5
        v_mul_f32 v11, v9, v10
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v5
        v_cndmask_b32 v3, v11, v7, vcc_lo
        v_mul_f32 v3, 0x41800000, v3
        v_mul_f32 v3, v3, v3
.Lstore:
        global_store_dword v1, v3, s[8:9]
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
