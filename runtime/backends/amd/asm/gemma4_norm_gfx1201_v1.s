// =============================================================================
// File: gemma4_norm_gfx1201_v1.s
// Description: Project-owned gfx1201 root-mean-square norm of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a segment of W values (a multiple of 256 up to 2048), each lane's squares in ascending order, the wave's by the ds_swizzle xor butterfly, the eight waves' by a fixed tree, r = 1 / sqrt(sum / W + eps) by the IEEE division over v_sqrt_f32, (x * r) * w or x * r, written or added into the output, then multiplied by a scale where one is given; denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_norm_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] x, s[8:9] weight, s[10:11] scale, s12 segments, s13 W, s14 eps, s15 flags, s16 W as f32
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dword s16, s[0:1], 0x30
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 ttmp9, s12
        s_cbranch_scc1 .Ln_end
        // v1: the lane's first element; v2 its byte offset in the segment's rows
        s_mul_i32 s17, ttmp9, s13
        v_add_nc_u32 v1, s17, v0
        v_lshlrev_b32 v2, 2, v1
        s_lshr_b32 s18, s13, 8
        v_mov_b32 v24, 0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_loaded0
        global_load_dword v8, v2, s[6:7] offset:0
        s_wait_loadcnt 0x0
        v_mul_f32 v25, v8, v8
        v_add_f32 v24, v24, v25
.Ln_loaded0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_loaded1
        global_load_dword v9, v2, s[6:7] offset:1024
        s_wait_loadcnt 0x0
        v_mul_f32 v25, v9, v9
        v_add_f32 v24, v24, v25
.Ln_loaded1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_loaded2
        global_load_dword v10, v2, s[6:7] offset:2048
        s_wait_loadcnt 0x0
        v_mul_f32 v25, v10, v10
        v_add_f32 v24, v24, v25
.Ln_loaded2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_loaded3
        global_load_dword v11, v2, s[6:7] offset:3072
        s_wait_loadcnt 0x0
        v_mul_f32 v25, v11, v11
        v_add_f32 v24, v24, v25
.Ln_loaded3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_loaded4
        global_load_dword v12, v2, s[6:7] offset:4096
        s_wait_loadcnt 0x0
        v_mul_f32 v25, v12, v12
        v_add_f32 v24, v24, v25
.Ln_loaded4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_loaded5
        global_load_dword v13, v2, s[6:7] offset:5120
        s_wait_loadcnt 0x0
        v_mul_f32 v25, v13, v13
        v_add_f32 v24, v24, v25
.Ln_loaded5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_loaded6
        global_load_dword v14, v2, s[6:7] offset:6144
        s_wait_loadcnt 0x0
        v_mul_f32 v25, v14, v14
        v_add_f32 v24, v24, v25
.Ln_loaded6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_loaded7
        global_load_dword v15, v2, s[6:7] offset:7168
        s_wait_loadcnt 0x0
        v_mul_f32 v25, v15, v15
        v_add_f32 v24, v24, v25
.Ln_loaded7:
        // the wave's sum by the xor butterfly, every lane the same value
        ds_swizzle_b32 v25, v24 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_add_f32 v24, v24, v25
        ds_swizzle_b32 v25, v24 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_add_f32 v24, v24, v25
        ds_swizzle_b32 v25, v24 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_add_f32 v24, v24, v25
        ds_swizzle_b32 v25, v24 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_add_f32 v24, v24, v25
        ds_swizzle_b32 v25, v24 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_add_f32 v24, v24, v25
        // the eight waves' sums through the group segment, added by the fixed tree
        v_lshrrev_b32 v3, 5, v0
        v_and_b32 v4, 31, v0
        v_cmp_eq_u32 vcc_lo, 0, v4
        s_and_saveexec_b32 s19, vcc_lo
        v_lshlrev_b32 v3, 2, v3
        ds_store_b32 v3, v24
        s_mov_b32 exec_lo, s19
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v3, 0
        ds_load_b32 v26, v3 offset:0
        ds_load_b32 v27, v3 offset:4
        ds_load_b32 v28, v3 offset:8
        ds_load_b32 v29, v3 offset:12
        ds_load_b32 v30, v3 offset:16
        ds_load_b32 v31, v3 offset:20
        ds_load_b32 v32, v3 offset:24
        ds_load_b32 v33, v3 offset:28
        s_wait_dscnt 0x0
        v_add_f32 v26, v26, v27
        v_add_f32 v28, v28, v29
        v_add_f32 v30, v30, v31
        v_add_f32 v32, v32, v33
        v_add_f32 v26, v26, v28
        v_add_f32 v30, v30, v32
        v_add_f32 v24, v26, v30
        // r = 1 / sqrt(sum / W + eps)
        v_mov_b32 v26, s16
        v_div_scale_f32 v40, null, v26, v26, v24
        v_rcp_f32 v41, v40
        v_xor_b32 v40, 0x80000000, v40
        v_fma_f32 v42, v40, v41, 1.0
        v_fmac_f32 v41, v42, v41
        v_div_scale_f32 v42, vcc_lo, v24, v26, v24
        v_mul_f32 v43, v42, v41
        v_fma_f32 v44, v40, v43, v42
        v_fmac_f32 v43, v44, v41
        v_fmac_f32 v42, v40, v43
        v_div_fmas_f32 v40, v42, v41, v43
        v_div_fixup_f32 v27, v40, v26, v24
        v_add_f32 v27, s14, v27
        v_sqrt_f32 v27, v27
        v_mov_b32 v26, 1.0
        v_div_scale_f32 v40, null, v27, v27, v26
        v_rcp_f32 v41, v40
        v_xor_b32 v40, 0x80000000, v40
        v_fma_f32 v42, v40, v41, 1.0
        v_fmac_f32 v41, v42, v41
        v_div_scale_f32 v42, vcc_lo, v26, v27, v26
        v_mul_f32 v43, v42, v41
        v_fma_f32 v44, v40, v43, v42
        v_fmac_f32 v43, v44, v41
        v_fmac_f32 v42, v40, v43
        v_div_fmas_f32 v40, v42, v41, v43
        v_div_fixup_f32 v28, v40, v27, v26
        s_cmp_eq_u64 s[10:11], 0
        s_cselect_b32 s20, 0, 1
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Ln_no_scale
        s_load_dword s21, s[10:11], 0x0
        s_wait_kmcnt 0x0
.Ln_no_scale:
        // v29: the weight's byte offset (the lane's place in the segment)
        v_lshlrev_b32 v29, 2, v0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_done0
        v_mul_f32 v8, v8, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_unweighted0
        global_load_dword v16, v29, s[8:9] offset:0
        s_wait_loadcnt 0x0
        v_mul_f32 v8, v8, v16
.Ln_unweighted0:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_written0
        global_load_dword v16, v2, s[4:5] offset:0
        s_wait_loadcnt 0x0
        v_add_f32 v8, v16, v8
.Ln_written0:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_store0
        v_mul_f32 v8, s21, v8
.Ln_store0:
        global_store_dword v2, v8, s[4:5] offset:0
.Ln_done0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_done1
        v_mul_f32 v9, v9, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_unweighted1
        global_load_dword v17, v29, s[8:9] offset:1024
        s_wait_loadcnt 0x0
        v_mul_f32 v9, v9, v17
.Ln_unweighted1:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_written1
        global_load_dword v17, v2, s[4:5] offset:1024
        s_wait_loadcnt 0x0
        v_add_f32 v9, v17, v9
.Ln_written1:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_store1
        v_mul_f32 v9, s21, v9
.Ln_store1:
        global_store_dword v2, v9, s[4:5] offset:1024
.Ln_done1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_done2
        v_mul_f32 v10, v10, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_unweighted2
        global_load_dword v18, v29, s[8:9] offset:2048
        s_wait_loadcnt 0x0
        v_mul_f32 v10, v10, v18
.Ln_unweighted2:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_written2
        global_load_dword v18, v2, s[4:5] offset:2048
        s_wait_loadcnt 0x0
        v_add_f32 v10, v18, v10
.Ln_written2:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_store2
        v_mul_f32 v10, s21, v10
.Ln_store2:
        global_store_dword v2, v10, s[4:5] offset:2048
.Ln_done2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_done3
        v_mul_f32 v11, v11, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_unweighted3
        global_load_dword v19, v29, s[8:9] offset:3072
        s_wait_loadcnt 0x0
        v_mul_f32 v11, v11, v19
.Ln_unweighted3:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_written3
        global_load_dword v19, v2, s[4:5] offset:3072
        s_wait_loadcnt 0x0
        v_add_f32 v11, v19, v11
.Ln_written3:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_store3
        v_mul_f32 v11, s21, v11
.Ln_store3:
        global_store_dword v2, v11, s[4:5] offset:3072
.Ln_done3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_done4
        v_mul_f32 v12, v12, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_unweighted4
        global_load_dword v20, v29, s[8:9] offset:4096
        s_wait_loadcnt 0x0
        v_mul_f32 v12, v12, v20
.Ln_unweighted4:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_written4
        global_load_dword v20, v2, s[4:5] offset:4096
        s_wait_loadcnt 0x0
        v_add_f32 v12, v20, v12
.Ln_written4:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_store4
        v_mul_f32 v12, s21, v12
.Ln_store4:
        global_store_dword v2, v12, s[4:5] offset:4096
.Ln_done4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_done5
        v_mul_f32 v13, v13, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_unweighted5
        global_load_dword v21, v29, s[8:9] offset:5120
        s_wait_loadcnt 0x0
        v_mul_f32 v13, v13, v21
.Ln_unweighted5:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_written5
        global_load_dword v21, v2, s[4:5] offset:5120
        s_wait_loadcnt 0x0
        v_add_f32 v13, v21, v13
.Ln_written5:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_store5
        v_mul_f32 v13, s21, v13
.Ln_store5:
        global_store_dword v2, v13, s[4:5] offset:5120
.Ln_done5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_done6
        v_mul_f32 v14, v14, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_unweighted6
        global_load_dword v22, v29, s[8:9] offset:6144
        s_wait_loadcnt 0x0
        v_mul_f32 v14, v14, v22
.Ln_unweighted6:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_written6
        global_load_dword v22, v2, s[4:5] offset:6144
        s_wait_loadcnt 0x0
        v_add_f32 v14, v22, v14
.Ln_written6:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_store6
        v_mul_f32 v14, s21, v14
.Ln_store6:
        global_store_dword v2, v14, s[4:5] offset:6144
.Ln_done6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_done7
        v_mul_f32 v15, v15, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_unweighted7
        global_load_dword v23, v29, s[8:9] offset:7168
        s_wait_loadcnt 0x0
        v_mul_f32 v15, v15, v23
.Ln_unweighted7:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_written7
        global_load_dword v23, v2, s[4:5] offset:7168
        s_wait_loadcnt 0x0
        v_add_f32 v15, v23, v15
.Ln_written7:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_store7
        v_mul_f32 v15, s21, v15
.Ln_store7:
        global_store_dword v2, v15, s[4:5] offset:7168
.Ln_done7:
.Ln_end:
        s_endpgm
