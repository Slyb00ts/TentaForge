// =============================================================================
// File: gemma4_norm_gfx1201_v1.s
// Description: Project-owned gfx1201 root-mean-square norm of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a segment of W values (a multiple of 256 up to 3840), each lane's squares in ascending order, the wave's by the ds_swizzle xor butterfly, the eight waves' by a fixed tree, r = 1 / sqrt(sum / W + eps) by the IEEE division over v_sqrt_f32, (x * r) * w or x * r, written or added into the output, then multiplied by a scale where one is given; a second norm of the stored segment where one is asked, and the half-precision tile of the last stored where one is given; denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_norm_gfx1201_v1.s
// =============================================================================

        .text
        // s61 the workgroup's segment of its block: the chain's blocks of 128 bytes taken in turn while the
        // segment lies past a block's segments and its flag bit 4 says another block follows (s[0:1] moved to it)
        s_mov_b32 s61, ttmp9
.Ln_block:
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_wait_kmcnt 0x0
        s_cmp_lt_u32 s61, s12
        s_cbranch_scc1 .Ln_block_found
        s_bitcmp1_b32 s15, 4
        s_cbranch_scc0 .Ln_end
        s_sub_u32 s61, s61, s12
        s_add_u32 s0, s0, 128
        s_addc_u32 s1, s1, 0
        s_branch .Ln_block
.Ln_block_found:
        // s[4:5] out, s[6:7] x, s[8:9] weight, s[10:11] scale, s12 segments, s13 W, s14 eps, s15 flags, s16 W as f32, s[22:23] tile, s[32:33] the second weight, s[34:35] the second output
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dword s16, s[0:1], 0x30
        s_load_dwordx2 s[22:23], s[0:1], 0x38
        s_load_dwordx4 s[32:35], s[0:1], 0x40
        // s[40:41] the angle table, s38 log2 of the segments a row, s[42:43] the row table
        s_load_dwordx2 s[40:41], s[0:1], 0x50
        s_load_dword s38, s[0:1], 0x58
        s_load_dwordx2 s[42:43], s[0:1], 0x60
        // s[44:45] the pool, s46 its row's bytes, s47 the place's element offset
        s_load_dwordx4 s[44:47], s[0:1], 0x68
        // s58 the input's segments a row, or 0 where the input's segments lie back to back
        s_load_dword s58, s[0:1], 0x78
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 s61, s12
        s_cbranch_scc1 .Ln_end
        // v1: the lane's first element; v2 its byte offset in the segment's rows
        s_mul_i32 s17, s61, s13
        v_add_nc_u32 v1, s17, v0
        v_lshlrev_b32 v2, 2, v1
        // v7 the lane's input byte offset: the segment's own, or where s58 names the input's segments a row,
        // segment (t >> s38) · s58 + (t & (2^s38 - 1)) of the input
        v_mov_b32 v7, v2
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Ln_input_placed
        s_lshr_b32 s59, s61, s38
        s_mul_i32 s59, s59, s58
        s_lshl_b32 s60, 1, s38
        s_sub_u32 s60, s60, 1
        s_and_b32 s60, s61, s60
        s_add_u32 s59, s59, s60
        s_mul_i32 s59, s59, s13
        v_add_nc_u32 v7, s59, v0
        v_lshlrev_b32 v7, 2, v7
.Ln_input_placed:
        s_lshr_b32 s18, s13, 8
        // every load of the norm issued before one wait: the lane's values, its weights and the output it adds into
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_fetched0
        global_load_dword v8, v7, s[6:7] offset:0
.Ln_fetched0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_fetched1
        global_load_dword v9, v7, s[6:7] offset:1024
.Ln_fetched1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_fetched2
        global_load_dword v10, v7, s[6:7] offset:2048
.Ln_fetched2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_fetched3
        global_load_dword v11, v7, s[6:7] offset:3072
.Ln_fetched3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_fetched4
        global_load_dword v12, v7, s[6:7] offset:4096
.Ln_fetched4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_fetched5
        global_load_dword v13, v7, s[6:7] offset:5120
.Ln_fetched5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_fetched6
        global_load_dword v14, v7, s[6:7] offset:6144
.Ln_fetched6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_fetched7
        global_load_dword v15, v7, s[6:7] offset:7168
.Ln_fetched7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_fetched8
        global_load_dword v16, v7, s[6:7] offset:8192
.Ln_fetched8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_fetched9
        global_load_dword v17, v7, s[6:7] offset:9216
.Ln_fetched9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_fetched10
        global_load_dword v18, v7, s[6:7] offset:10240
.Ln_fetched10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_fetched11
        global_load_dword v19, v7, s[6:7] offset:11264
.Ln_fetched11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_fetched12
        global_load_dword v20, v7, s[6:7] offset:12288
.Ln_fetched12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_fetched13
        global_load_dword v21, v7, s[6:7] offset:13312
.Ln_fetched13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_fetched14
        global_load_dword v22, v7, s[6:7] offset:14336
.Ln_fetched14:
        // a pair's fold (flag bit 9): the received partial's values beside the input's, f32 or BF16
        s_bitcmp1_b32 s15, 9
        s_cbranch_scc0 .Ln_fold_issued
        s_load_dwordx2 s[28:29], s[0:1], 0x80
        s_load_dword s30, s[0:1], 0x88
        s_wait_kmcnt 0x0
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc1 .Ln_fold_bf16
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_fold_f0
        global_load_dword v30, v7, s[28:29] offset:0
.Ln_fold_f0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_fold_f1
        global_load_dword v31, v7, s[28:29] offset:1024
.Ln_fold_f1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_fold_f2
        global_load_dword v32, v7, s[28:29] offset:2048
.Ln_fold_f2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_fold_f3
        global_load_dword v33, v7, s[28:29] offset:3072
.Ln_fold_f3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_fold_f4
        global_load_dword v34, v7, s[28:29] offset:4096
.Ln_fold_f4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_fold_f5
        global_load_dword v35, v7, s[28:29] offset:5120
.Ln_fold_f5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_fold_f6
        global_load_dword v36, v7, s[28:29] offset:6144
.Ln_fold_f6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_fold_f7
        global_load_dword v37, v7, s[28:29] offset:7168
.Ln_fold_f7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_fold_f8
        global_load_dword v38, v7, s[28:29] offset:8192
.Ln_fold_f8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_fold_f9
        global_load_dword v39, v7, s[28:29] offset:9216
.Ln_fold_f9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_fold_f10
        global_load_dword v40, v7, s[28:29] offset:10240
.Ln_fold_f10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_fold_f11
        global_load_dword v41, v7, s[28:29] offset:11264
.Ln_fold_f11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_fold_f12
        global_load_dword v42, v7, s[28:29] offset:12288
.Ln_fold_f12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_fold_f13
        global_load_dword v43, v7, s[28:29] offset:13312
.Ln_fold_f13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_fold_f14
        global_load_dword v44, v7, s[28:29] offset:14336
.Ln_fold_f14:
        s_branch .Ln_fold_issued
.Ln_fold_bf16:
        v_lshrrev_b32 v6, 1, v7
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_fold_b0
        global_load_u16 v30, v6, s[28:29] offset:0
.Ln_fold_b0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_fold_b1
        global_load_u16 v31, v6, s[28:29] offset:512
.Ln_fold_b1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_fold_b2
        global_load_u16 v32, v6, s[28:29] offset:1024
.Ln_fold_b2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_fold_b3
        global_load_u16 v33, v6, s[28:29] offset:1536
.Ln_fold_b3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_fold_b4
        global_load_u16 v34, v6, s[28:29] offset:2048
.Ln_fold_b4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_fold_b5
        global_load_u16 v35, v6, s[28:29] offset:2560
.Ln_fold_b5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_fold_b6
        global_load_u16 v36, v6, s[28:29] offset:3072
.Ln_fold_b6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_fold_b7
        global_load_u16 v37, v6, s[28:29] offset:3584
.Ln_fold_b7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_fold_b8
        global_load_u16 v38, v6, s[28:29] offset:4096
.Ln_fold_b8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_fold_b9
        global_load_u16 v39, v6, s[28:29] offset:4608
.Ln_fold_b9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_fold_b10
        global_load_u16 v40, v6, s[28:29] offset:5120
.Ln_fold_b10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_fold_b11
        global_load_u16 v41, v6, s[28:29] offset:5632
.Ln_fold_b11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_fold_b12
        global_load_u16 v42, v6, s[28:29] offset:6144
.Ln_fold_b12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_fold_b13
        global_load_u16 v43, v6, s[28:29] offset:6656
.Ln_fold_b13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_fold_b14
        global_load_u16 v44, v6, s[28:29] offset:7168
.Ln_fold_b14:
.Ln_fold_issued:
        // the scale's word asked beside the loads, waited on only where it is applied
        s_cmp_eq_u64 s[10:11], 0
        s_cselect_b32 s20, 0, 1
        s_cbranch_scc1 .Ln_no_scale
        s_load_dword s21, s[10:11], 0x0
.Ln_no_scale:
        v_lshlrev_b32 v29, 2, v0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_a_fetched0
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight0
        global_load_dword v52, v29, s[8:9] offset:0
.Ln_a_no_weight0:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched0
        global_load_dword v67, v2, s[4:5] offset:0
.Ln_a_fetched0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_a_fetched1
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight1
        global_load_dword v53, v29, s[8:9] offset:1024
.Ln_a_no_weight1:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched1
        global_load_dword v68, v2, s[4:5] offset:1024
.Ln_a_fetched1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_a_fetched2
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight2
        global_load_dword v54, v29, s[8:9] offset:2048
.Ln_a_no_weight2:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched2
        global_load_dword v69, v2, s[4:5] offset:2048
.Ln_a_fetched2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_a_fetched3
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight3
        global_load_dword v55, v29, s[8:9] offset:3072
.Ln_a_no_weight3:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched3
        global_load_dword v70, v2, s[4:5] offset:3072
.Ln_a_fetched3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_a_fetched4
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight4
        global_load_dword v56, v29, s[8:9] offset:4096
.Ln_a_no_weight4:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched4
        global_load_dword v71, v2, s[4:5] offset:4096
.Ln_a_fetched4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_a_fetched5
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight5
        global_load_dword v57, v29, s[8:9] offset:5120
.Ln_a_no_weight5:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched5
        global_load_dword v72, v2, s[4:5] offset:5120
.Ln_a_fetched5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_a_fetched6
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight6
        global_load_dword v58, v29, s[8:9] offset:6144
.Ln_a_no_weight6:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched6
        global_load_dword v73, v2, s[4:5] offset:6144
.Ln_a_fetched6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_a_fetched7
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight7
        global_load_dword v59, v29, s[8:9] offset:7168
.Ln_a_no_weight7:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched7
        global_load_dword v74, v2, s[4:5] offset:7168
.Ln_a_fetched7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_a_fetched8
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight8
        global_load_dword v60, v29, s[8:9] offset:8192
.Ln_a_no_weight8:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched8
        global_load_dword v75, v2, s[4:5] offset:8192
.Ln_a_fetched8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_a_fetched9
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight9
        global_load_dword v61, v29, s[8:9] offset:9216
.Ln_a_no_weight9:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched9
        global_load_dword v76, v2, s[4:5] offset:9216
.Ln_a_fetched9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_a_fetched10
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight10
        global_load_dword v62, v29, s[8:9] offset:10240
.Ln_a_no_weight10:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched10
        global_load_dword v77, v2, s[4:5] offset:10240
.Ln_a_fetched10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_a_fetched11
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight11
        global_load_dword v63, v29, s[8:9] offset:11264
.Ln_a_no_weight11:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched11
        global_load_dword v78, v2, s[4:5] offset:11264
.Ln_a_fetched11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_a_fetched12
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight12
        global_load_dword v64, v29, s[8:9] offset:12288
.Ln_a_no_weight12:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched12
        global_load_dword v79, v2, s[4:5] offset:12288
.Ln_a_fetched12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_a_fetched13
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight13
        global_load_dword v65, v29, s[8:9] offset:13312
.Ln_a_no_weight13:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched13
        global_load_dword v80, v2, s[4:5] offset:13312
.Ln_a_fetched13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_a_fetched14
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight14
        global_load_dword v66, v29, s[8:9] offset:14336
.Ln_a_no_weight14:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched14
        global_load_dword v81, v2, s[4:5] offset:14336
.Ln_a_fetched14:
        s_wait_loadcnt 0x0
        s_bitcmp1_b32 s15, 9
        s_cbranch_scc0 .Ln_folded
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_fold_added0
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide0
        v_lshlrev_b32 v30, 16, v30
.Ln_fold_wide0:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own0
        v_bfe_u32 v45, v8, 16, 1
        v_add3_u32 v45, v8, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v8, v8
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v8, 0xffff0000, v45
.Ln_fold_own0:
        v_add_f32 v8, v8, v30
.Ln_fold_added0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_fold_added1
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide1
        v_lshlrev_b32 v31, 16, v31
.Ln_fold_wide1:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own1
        v_bfe_u32 v45, v9, 16, 1
        v_add3_u32 v45, v9, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v9, v9
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v9, 0xffff0000, v45
.Ln_fold_own1:
        v_add_f32 v9, v9, v31
.Ln_fold_added1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_fold_added2
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide2
        v_lshlrev_b32 v32, 16, v32
.Ln_fold_wide2:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own2
        v_bfe_u32 v45, v10, 16, 1
        v_add3_u32 v45, v10, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v10, v10
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v10, 0xffff0000, v45
.Ln_fold_own2:
        v_add_f32 v10, v10, v32
.Ln_fold_added2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_fold_added3
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide3
        v_lshlrev_b32 v33, 16, v33
.Ln_fold_wide3:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own3
        v_bfe_u32 v45, v11, 16, 1
        v_add3_u32 v45, v11, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v11, v11
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v11, 0xffff0000, v45
.Ln_fold_own3:
        v_add_f32 v11, v11, v33
.Ln_fold_added3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_fold_added4
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide4
        v_lshlrev_b32 v34, 16, v34
.Ln_fold_wide4:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own4
        v_bfe_u32 v45, v12, 16, 1
        v_add3_u32 v45, v12, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v12, v12
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v12, 0xffff0000, v45
.Ln_fold_own4:
        v_add_f32 v12, v12, v34
.Ln_fold_added4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_fold_added5
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide5
        v_lshlrev_b32 v35, 16, v35
.Ln_fold_wide5:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own5
        v_bfe_u32 v45, v13, 16, 1
        v_add3_u32 v45, v13, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v13, v13
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v13, 0xffff0000, v45
.Ln_fold_own5:
        v_add_f32 v13, v13, v35
.Ln_fold_added5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_fold_added6
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide6
        v_lshlrev_b32 v36, 16, v36
.Ln_fold_wide6:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own6
        v_bfe_u32 v45, v14, 16, 1
        v_add3_u32 v45, v14, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v14, v14
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v14, 0xffff0000, v45
.Ln_fold_own6:
        v_add_f32 v14, v14, v36
.Ln_fold_added6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_fold_added7
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide7
        v_lshlrev_b32 v37, 16, v37
.Ln_fold_wide7:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own7
        v_bfe_u32 v45, v15, 16, 1
        v_add3_u32 v45, v15, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v15, v15
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v15, 0xffff0000, v45
.Ln_fold_own7:
        v_add_f32 v15, v15, v37
.Ln_fold_added7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_fold_added8
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide8
        v_lshlrev_b32 v38, 16, v38
.Ln_fold_wide8:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own8
        v_bfe_u32 v45, v16, 16, 1
        v_add3_u32 v45, v16, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v16, v16
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v16, 0xffff0000, v45
.Ln_fold_own8:
        v_add_f32 v16, v16, v38
.Ln_fold_added8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_fold_added9
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide9
        v_lshlrev_b32 v39, 16, v39
.Ln_fold_wide9:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own9
        v_bfe_u32 v45, v17, 16, 1
        v_add3_u32 v45, v17, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v17, v17
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v17, 0xffff0000, v45
.Ln_fold_own9:
        v_add_f32 v17, v17, v39
.Ln_fold_added9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_fold_added10
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide10
        v_lshlrev_b32 v40, 16, v40
.Ln_fold_wide10:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own10
        v_bfe_u32 v45, v18, 16, 1
        v_add3_u32 v45, v18, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v18, v18
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v18, 0xffff0000, v45
.Ln_fold_own10:
        v_add_f32 v18, v18, v40
.Ln_fold_added10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_fold_added11
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide11
        v_lshlrev_b32 v41, 16, v41
.Ln_fold_wide11:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own11
        v_bfe_u32 v45, v19, 16, 1
        v_add3_u32 v45, v19, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v19, v19
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v19, 0xffff0000, v45
.Ln_fold_own11:
        v_add_f32 v19, v19, v41
.Ln_fold_added11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_fold_added12
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide12
        v_lshlrev_b32 v42, 16, v42
.Ln_fold_wide12:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own12
        v_bfe_u32 v45, v20, 16, 1
        v_add3_u32 v45, v20, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v20, v20
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v20, 0xffff0000, v45
.Ln_fold_own12:
        v_add_f32 v20, v20, v42
.Ln_fold_added12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_fold_added13
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide13
        v_lshlrev_b32 v43, 16, v43
.Ln_fold_wide13:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own13
        v_bfe_u32 v45, v21, 16, 1
        v_add3_u32 v45, v21, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v21, v21
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v21, 0xffff0000, v45
.Ln_fold_own13:
        v_add_f32 v21, v21, v43
.Ln_fold_added13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_fold_added14
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide14
        v_lshlrev_b32 v44, 16, v44
.Ln_fold_wide14:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own14
        v_bfe_u32 v45, v22, 16, 1
        v_add3_u32 v45, v22, v45, 0x7fff
        v_cmp_u_f32 vcc_lo, v22, v22
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v45, v45, 0x7fc00000, vcc_lo
        v_and_b32 v22, 0xffff0000, v45
.Ln_fold_own14:
        v_add_f32 v22, v22, v44
.Ln_fold_added14:
.Ln_folded:
        v_mov_b32 v24, 0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_a_loaded0
        v_mul_f32 v25, v8, v8
        v_add_f32 v24, v24, v25
.Ln_a_loaded0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_a_loaded1
        v_mul_f32 v25, v9, v9
        v_add_f32 v24, v24, v25
.Ln_a_loaded1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_a_loaded2
        v_mul_f32 v25, v10, v10
        v_add_f32 v24, v24, v25
.Ln_a_loaded2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_a_loaded3
        v_mul_f32 v25, v11, v11
        v_add_f32 v24, v24, v25
.Ln_a_loaded3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_a_loaded4
        v_mul_f32 v25, v12, v12
        v_add_f32 v24, v24, v25
.Ln_a_loaded4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_a_loaded5
        v_mul_f32 v25, v13, v13
        v_add_f32 v24, v24, v25
.Ln_a_loaded5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_a_loaded6
        v_mul_f32 v25, v14, v14
        v_add_f32 v24, v24, v25
.Ln_a_loaded6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_a_loaded7
        v_mul_f32 v25, v15, v15
        v_add_f32 v24, v24, v25
.Ln_a_loaded7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_a_loaded8
        v_mul_f32 v25, v16, v16
        v_add_f32 v24, v24, v25
.Ln_a_loaded8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_a_loaded9
        v_mul_f32 v25, v17, v17
        v_add_f32 v24, v24, v25
.Ln_a_loaded9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_a_loaded10
        v_mul_f32 v25, v18, v18
        v_add_f32 v24, v24, v25
.Ln_a_loaded10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_a_loaded11
        v_mul_f32 v25, v19, v19
        v_add_f32 v24, v24, v25
.Ln_a_loaded11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_a_loaded12
        v_mul_f32 v25, v20, v20
        v_add_f32 v24, v24, v25
.Ln_a_loaded12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_a_loaded13
        v_mul_f32 v25, v21, v21
        v_add_f32 v24, v24, v25
.Ln_a_loaded13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_a_loaded14
        v_mul_f32 v25, v22, v22
        v_add_f32 v24, v24, v25
.Ln_a_loaded14:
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
        ds_store_b32 v3, v24 offset:0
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
        s_wait_alu 0xfffd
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
        s_wait_alu 0xfffd
        v_div_fmas_f32 v40, v42, v41, v43
        v_div_fixup_f32 v28, v40, v27, v26
        // v29: the weight's byte offset (the lane's place in the segment)
        v_lshlrev_b32 v29, 2, v0
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_a_done0
        v_mul_f32 v8, v8, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted0
        v_mul_f32 v8, v8, v52
.Ln_a_unweighted0:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written0
        v_add_f32 v8, v67, v8
.Ln_a_written0:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store0
        v_mul_f32 v8, s21, v8
.Ln_a_store0:
        global_store_dword v2, v8, s[4:5] offset:0
.Ln_a_done0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_a_done1
        v_mul_f32 v9, v9, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted1
        v_mul_f32 v9, v9, v53
.Ln_a_unweighted1:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written1
        v_add_f32 v9, v68, v9
.Ln_a_written1:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store1
        v_mul_f32 v9, s21, v9
.Ln_a_store1:
        global_store_dword v2, v9, s[4:5] offset:1024
.Ln_a_done1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_a_done2
        v_mul_f32 v10, v10, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted2
        v_mul_f32 v10, v10, v54
.Ln_a_unweighted2:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written2
        v_add_f32 v10, v69, v10
.Ln_a_written2:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store2
        v_mul_f32 v10, s21, v10
.Ln_a_store2:
        global_store_dword v2, v10, s[4:5] offset:2048
.Ln_a_done2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_a_done3
        v_mul_f32 v11, v11, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted3
        v_mul_f32 v11, v11, v55
.Ln_a_unweighted3:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written3
        v_add_f32 v11, v70, v11
.Ln_a_written3:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store3
        v_mul_f32 v11, s21, v11
.Ln_a_store3:
        global_store_dword v2, v11, s[4:5] offset:3072
.Ln_a_done3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_a_done4
        v_mul_f32 v12, v12, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted4
        v_mul_f32 v12, v12, v56
.Ln_a_unweighted4:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written4
        v_add_f32 v12, v71, v12
.Ln_a_written4:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store4
        v_mul_f32 v12, s21, v12
.Ln_a_store4:
        global_store_dword v2, v12, s[4:5] offset:4096
.Ln_a_done4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_a_done5
        v_mul_f32 v13, v13, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted5
        v_mul_f32 v13, v13, v57
.Ln_a_unweighted5:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written5
        v_add_f32 v13, v72, v13
.Ln_a_written5:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store5
        v_mul_f32 v13, s21, v13
.Ln_a_store5:
        global_store_dword v2, v13, s[4:5] offset:5120
.Ln_a_done5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_a_done6
        v_mul_f32 v14, v14, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted6
        v_mul_f32 v14, v14, v58
.Ln_a_unweighted6:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written6
        v_add_f32 v14, v73, v14
.Ln_a_written6:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store6
        v_mul_f32 v14, s21, v14
.Ln_a_store6:
        global_store_dword v2, v14, s[4:5] offset:6144
.Ln_a_done6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_a_done7
        v_mul_f32 v15, v15, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted7
        v_mul_f32 v15, v15, v59
.Ln_a_unweighted7:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written7
        v_add_f32 v15, v74, v15
.Ln_a_written7:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store7
        v_mul_f32 v15, s21, v15
.Ln_a_store7:
        global_store_dword v2, v15, s[4:5] offset:7168
.Ln_a_done7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_a_done8
        v_mul_f32 v16, v16, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted8
        v_mul_f32 v16, v16, v60
.Ln_a_unweighted8:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written8
        v_add_f32 v16, v75, v16
.Ln_a_written8:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store8
        v_mul_f32 v16, s21, v16
.Ln_a_store8:
        global_store_dword v2, v16, s[4:5] offset:8192
.Ln_a_done8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_a_done9
        v_mul_f32 v17, v17, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted9
        v_mul_f32 v17, v17, v61
.Ln_a_unweighted9:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written9
        v_add_f32 v17, v76, v17
.Ln_a_written9:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store9
        v_mul_f32 v17, s21, v17
.Ln_a_store9:
        global_store_dword v2, v17, s[4:5] offset:9216
.Ln_a_done9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_a_done10
        v_mul_f32 v18, v18, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted10
        v_mul_f32 v18, v18, v62
.Ln_a_unweighted10:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written10
        v_add_f32 v18, v77, v18
.Ln_a_written10:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store10
        v_mul_f32 v18, s21, v18
.Ln_a_store10:
        global_store_dword v2, v18, s[4:5] offset:10240
.Ln_a_done10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_a_done11
        v_mul_f32 v19, v19, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted11
        v_mul_f32 v19, v19, v63
.Ln_a_unweighted11:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written11
        v_add_f32 v19, v78, v19
.Ln_a_written11:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store11
        v_mul_f32 v19, s21, v19
.Ln_a_store11:
        global_store_dword v2, v19, s[4:5] offset:11264
.Ln_a_done11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_a_done12
        v_mul_f32 v20, v20, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted12
        v_mul_f32 v20, v20, v64
.Ln_a_unweighted12:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written12
        v_add_f32 v20, v79, v20
.Ln_a_written12:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store12
        v_mul_f32 v20, s21, v20
.Ln_a_store12:
        global_store_dword v2, v20, s[4:5] offset:12288
.Ln_a_done12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_a_done13
        v_mul_f32 v21, v21, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted13
        v_mul_f32 v21, v21, v65
.Ln_a_unweighted13:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written13
        v_add_f32 v21, v80, v21
.Ln_a_written13:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store13
        v_mul_f32 v21, s21, v21
.Ln_a_store13:
        global_store_dword v2, v21, s[4:5] offset:13312
.Ln_a_done13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_a_done14
        v_mul_f32 v22, v22, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted14
        v_mul_f32 v22, v22, v66
.Ln_a_unweighted14:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written14
        v_add_f32 v22, v81, v22
.Ln_a_written14:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store14
        v_mul_f32 v22, s21, v22
.Ln_a_store14:
        global_store_dword v2, v22, s[4:5] offset:14336
.Ln_a_done14:
        // the second norm of the stored segment, its wave sums in their own words
        s_bitcmp1_b32 s15, 1
        s_cbranch_scc0 .Ln_tile
        v_lshlrev_b32 v29, 2, v0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_b_fetched0
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight0
        global_load_dword v52, v29, s[32:33] offset:0
.Ln_b_no_weight0:
.Ln_b_fetched0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_b_fetched1
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight1
        global_load_dword v53, v29, s[32:33] offset:1024
.Ln_b_no_weight1:
.Ln_b_fetched1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_b_fetched2
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight2
        global_load_dword v54, v29, s[32:33] offset:2048
.Ln_b_no_weight2:
.Ln_b_fetched2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_b_fetched3
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight3
        global_load_dword v55, v29, s[32:33] offset:3072
.Ln_b_no_weight3:
.Ln_b_fetched3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_b_fetched4
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight4
        global_load_dword v56, v29, s[32:33] offset:4096
.Ln_b_no_weight4:
.Ln_b_fetched4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_b_fetched5
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight5
        global_load_dword v57, v29, s[32:33] offset:5120
.Ln_b_no_weight5:
.Ln_b_fetched5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_b_fetched6
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight6
        global_load_dword v58, v29, s[32:33] offset:6144
.Ln_b_no_weight6:
.Ln_b_fetched6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_b_fetched7
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight7
        global_load_dword v59, v29, s[32:33] offset:7168
.Ln_b_no_weight7:
.Ln_b_fetched7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_b_fetched8
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight8
        global_load_dword v60, v29, s[32:33] offset:8192
.Ln_b_no_weight8:
.Ln_b_fetched8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_b_fetched9
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight9
        global_load_dword v61, v29, s[32:33] offset:9216
.Ln_b_no_weight9:
.Ln_b_fetched9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_b_fetched10
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight10
        global_load_dword v62, v29, s[32:33] offset:10240
.Ln_b_no_weight10:
.Ln_b_fetched10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_b_fetched11
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight11
        global_load_dword v63, v29, s[32:33] offset:11264
.Ln_b_no_weight11:
.Ln_b_fetched11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_b_fetched12
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight12
        global_load_dword v64, v29, s[32:33] offset:12288
.Ln_b_no_weight12:
.Ln_b_fetched12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_b_fetched13
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight13
        global_load_dword v65, v29, s[32:33] offset:13312
.Ln_b_no_weight13:
.Ln_b_fetched13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_b_fetched14
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_no_weight14
        global_load_dword v66, v29, s[32:33] offset:14336
.Ln_b_no_weight14:
.Ln_b_fetched14:
        s_wait_loadcnt 0x0
        v_mov_b32 v24, 0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_b_loaded0
        v_mul_f32 v25, v8, v8
        v_add_f32 v24, v24, v25
.Ln_b_loaded0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_b_loaded1
        v_mul_f32 v25, v9, v9
        v_add_f32 v24, v24, v25
.Ln_b_loaded1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_b_loaded2
        v_mul_f32 v25, v10, v10
        v_add_f32 v24, v24, v25
.Ln_b_loaded2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_b_loaded3
        v_mul_f32 v25, v11, v11
        v_add_f32 v24, v24, v25
.Ln_b_loaded3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_b_loaded4
        v_mul_f32 v25, v12, v12
        v_add_f32 v24, v24, v25
.Ln_b_loaded4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_b_loaded5
        v_mul_f32 v25, v13, v13
        v_add_f32 v24, v24, v25
.Ln_b_loaded5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_b_loaded6
        v_mul_f32 v25, v14, v14
        v_add_f32 v24, v24, v25
.Ln_b_loaded6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_b_loaded7
        v_mul_f32 v25, v15, v15
        v_add_f32 v24, v24, v25
.Ln_b_loaded7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_b_loaded8
        v_mul_f32 v25, v16, v16
        v_add_f32 v24, v24, v25
.Ln_b_loaded8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_b_loaded9
        v_mul_f32 v25, v17, v17
        v_add_f32 v24, v24, v25
.Ln_b_loaded9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_b_loaded10
        v_mul_f32 v25, v18, v18
        v_add_f32 v24, v24, v25
.Ln_b_loaded10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_b_loaded11
        v_mul_f32 v25, v19, v19
        v_add_f32 v24, v24, v25
.Ln_b_loaded11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_b_loaded12
        v_mul_f32 v25, v20, v20
        v_add_f32 v24, v24, v25
.Ln_b_loaded12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_b_loaded13
        v_mul_f32 v25, v21, v21
        v_add_f32 v24, v24, v25
.Ln_b_loaded13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_b_loaded14
        v_mul_f32 v25, v22, v22
        v_add_f32 v24, v24, v25
.Ln_b_loaded14:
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
        ds_store_b32 v3, v24 offset:32
        s_mov_b32 exec_lo, s19
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v3, 0
        ds_load_b32 v26, v3 offset:32
        ds_load_b32 v27, v3 offset:36
        ds_load_b32 v28, v3 offset:40
        ds_load_b32 v29, v3 offset:44
        ds_load_b32 v30, v3 offset:48
        ds_load_b32 v31, v3 offset:52
        ds_load_b32 v32, v3 offset:56
        ds_load_b32 v33, v3 offset:60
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
        s_wait_alu 0xfffd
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
        s_wait_alu 0xfffd
        v_div_fmas_f32 v40, v42, v41, v43
        v_div_fixup_f32 v28, v40, v27, v26
        // v29: the weight's byte offset (the lane's place in the segment)
        v_lshlrev_b32 v29, 2, v0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_b_done0
        v_mul_f32 v8, v8, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted0
        v_mul_f32 v8, v8, v52
.Ln_b_unweighted0:
        global_store_dword v2, v8, s[34:35] offset:0
.Ln_b_done0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_b_done1
        v_mul_f32 v9, v9, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted1
        v_mul_f32 v9, v9, v53
.Ln_b_unweighted1:
        global_store_dword v2, v9, s[34:35] offset:1024
.Ln_b_done1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_b_done2
        v_mul_f32 v10, v10, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted2
        v_mul_f32 v10, v10, v54
.Ln_b_unweighted2:
        global_store_dword v2, v10, s[34:35] offset:2048
.Ln_b_done2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_b_done3
        v_mul_f32 v11, v11, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted3
        v_mul_f32 v11, v11, v55
.Ln_b_unweighted3:
        global_store_dword v2, v11, s[34:35] offset:3072
.Ln_b_done3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_b_done4
        v_mul_f32 v12, v12, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted4
        v_mul_f32 v12, v12, v56
.Ln_b_unweighted4:
        global_store_dword v2, v12, s[34:35] offset:4096
.Ln_b_done4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_b_done5
        v_mul_f32 v13, v13, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted5
        v_mul_f32 v13, v13, v57
.Ln_b_unweighted5:
        global_store_dword v2, v13, s[34:35] offset:5120
.Ln_b_done5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_b_done6
        v_mul_f32 v14, v14, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted6
        v_mul_f32 v14, v14, v58
.Ln_b_unweighted6:
        global_store_dword v2, v14, s[34:35] offset:6144
.Ln_b_done6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_b_done7
        v_mul_f32 v15, v15, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted7
        v_mul_f32 v15, v15, v59
.Ln_b_unweighted7:
        global_store_dword v2, v15, s[34:35] offset:7168
.Ln_b_done7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_b_done8
        v_mul_f32 v16, v16, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted8
        v_mul_f32 v16, v16, v60
.Ln_b_unweighted8:
        global_store_dword v2, v16, s[34:35] offset:8192
.Ln_b_done8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_b_done9
        v_mul_f32 v17, v17, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted9
        v_mul_f32 v17, v17, v61
.Ln_b_unweighted9:
        global_store_dword v2, v17, s[34:35] offset:9216
.Ln_b_done9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_b_done10
        v_mul_f32 v18, v18, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted10
        v_mul_f32 v18, v18, v62
.Ln_b_unweighted10:
        global_store_dword v2, v18, s[34:35] offset:10240
.Ln_b_done10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_b_done11
        v_mul_f32 v19, v19, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted11
        v_mul_f32 v19, v19, v63
.Ln_b_unweighted11:
        global_store_dword v2, v19, s[34:35] offset:11264
.Ln_b_done11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_b_done12
        v_mul_f32 v20, v20, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted12
        v_mul_f32 v20, v20, v64
.Ln_b_unweighted12:
        global_store_dword v2, v20, s[34:35] offset:12288
.Ln_b_done12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_b_done13
        v_mul_f32 v21, v21, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted13
        v_mul_f32 v21, v21, v65
.Ln_b_unweighted13:
        global_store_dword v2, v21, s[34:35] offset:13312
.Ln_b_done13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_b_done14
        v_mul_f32 v22, v22, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted14
        v_mul_f32 v22, v22, v66
.Ln_b_unweighted14:
        global_store_dword v2, v22, s[34:35] offset:14336
.Ln_b_done14:
.Ln_tile:
        s_bitcmp1_b32 s15, 2
        s_cbranch_scc0 .Ln_rotated
        v_lshlrev_b32 v30, 2, v0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_r_passed0
        ds_store_b32 v30, v8 offset:64
.Ln_r_passed0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_r_passed1
        ds_store_b32 v30, v9 offset:1088
.Ln_r_passed1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_r_passed2
        ds_store_b32 v30, v10 offset:2112
.Ln_r_passed2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_r_passed3
        ds_store_b32 v30, v11 offset:3136
.Ln_r_passed3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_r_passed4
        ds_store_b32 v30, v12 offset:4160
.Ln_r_passed4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_r_passed5
        ds_store_b32 v30, v13 offset:5184
.Ln_r_passed5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_r_passed6
        ds_store_b32 v30, v14 offset:6208
.Ln_r_passed6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_r_passed7
        ds_store_b32 v30, v15 offset:7232
.Ln_r_passed7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_r_passed8
        ds_store_b32 v30, v16 offset:8256
.Ln_r_passed8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_r_passed9
        ds_store_b32 v30, v17 offset:9280
.Ln_r_passed9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_r_passed10
        ds_store_b32 v30, v18 offset:10304
.Ln_r_passed10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_r_passed11
        ds_store_b32 v30, v19 offset:11328
.Ln_r_passed11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_r_passed12
        ds_store_b32 v30, v20 offset:12352
.Ln_r_passed12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_r_passed13
        ds_store_b32 v30, v21 offset:13376
.Ln_r_passed13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_r_passed14
        ds_store_b32 v30, v22 offset:14400
.Ln_r_passed14:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // s36 W/2, s39 its bytes; s37 the row (t >> s38), its entry's position, then the angle row's bytes: position * W * 4
        s_lshr_b32 s36, s13, 1
        s_lshl_b32 s39, s36, 2
        s_lshr_b32 s37, s61, s38
        s_lshl_b32 s37, s37, 4
        s_add_u32 s42, s42, s37
        s_addc_u32 s43, s43, 0
        s_load_dword s37, s[42:43], 0x8
        s_wait_kmcnt 0x0
        s_mul_i32 s37, s37, s13
        s_lshl_b32 s37, s37, 2
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_r_done0
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 0, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v8, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v8, v51, v50, vcc_lo
        global_store_dword v2, v8, s[4:5] offset:0
.Ln_r_done0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_r_done1
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 256, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v9, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v9, v51, v50, vcc_lo
        global_store_dword v2, v9, s[4:5] offset:1024
.Ln_r_done1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_r_done2
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 512, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v10, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v10, v51, v50, vcc_lo
        global_store_dword v2, v10, s[4:5] offset:2048
.Ln_r_done2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_r_done3
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 768, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v11, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v11, v51, v50, vcc_lo
        global_store_dword v2, v11, s[4:5] offset:3072
.Ln_r_done3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_r_done4
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 1024, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v12, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v12, v51, v50, vcc_lo
        global_store_dword v2, v12, s[4:5] offset:4096
.Ln_r_done4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_r_done5
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 1280, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v13, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v13, v51, v50, vcc_lo
        global_store_dword v2, v13, s[4:5] offset:5120
.Ln_r_done5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_r_done6
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 1536, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v14, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v14, v51, v50, vcc_lo
        global_store_dword v2, v14, s[4:5] offset:6144
.Ln_r_done6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_r_done7
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 1792, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v15, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v15, v51, v50, vcc_lo
        global_store_dword v2, v15, s[4:5] offset:7168
.Ln_r_done7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_r_done8
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 2048, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v16, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v16, v51, v50, vcc_lo
        global_store_dword v2, v16, s[4:5] offset:8192
.Ln_r_done8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_r_done9
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 2304, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v17, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v17, v51, v50, vcc_lo
        global_store_dword v2, v17, s[4:5] offset:9216
.Ln_r_done9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_r_done10
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 2560, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v18, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v18, v51, v50, vcc_lo
        global_store_dword v2, v18, s[4:5] offset:10240
.Ln_r_done10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_r_done11
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 2816, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v19, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v19, v51, v50, vcc_lo
        global_store_dword v2, v19, s[4:5] offset:11264
.Ln_r_done11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_r_done12
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 3072, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v20, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v20, v51, v50, vcc_lo
        global_store_dword v2, v20, s[4:5] offset:12288
.Ln_r_done12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_r_done13
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 3328, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v21, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v21, v51, v50, vcc_lo
        global_store_dword v2, v21, s[4:5] offset:13312
.Ln_r_done13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_r_done14
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 3584, v0
        v_add_nc_u32 v41, s36, v40
        v_subrev_nc_u32 v42, s36, v40
        v_cmp_gt_u32 vcc_lo, s36, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v42, v41, vcc_lo
        v_cndmask_b32 v44, v42, v40, vcc_lo
        v_lshlrev_b32 v43, 2, v43
        ds_load_b32 v45, v43 offset:64
        v_lshlrev_b32 v44, 2, v44
        v_add_nc_u32 v44, s37, v44
        v_add_nc_u32 v31, s39, v44
        global_load_dword v46, v44, s[40:41]
        global_load_dword v47, v31, s[40:41]
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        // own * c, partner * s: a*c - b*s below the half, b*c + a*s above
        v_mul_f32 v48, v22, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v22, v51, v50, vcc_lo
        global_store_dword v2, v22, s[4:5] offset:14336
.Ln_r_done14:
.Ln_rotated:
        s_bitcmp1_b32 s15, 3
        s_cbranch_scc0 .Ln_pooled
        // s48 the row (t >> s38), s49 its head; the row's entry: its seat's table row s[52:53], its pool position s55
        s_lshr_b32 s48, s61, s38
        s_lshl_b32 s49, 1, s38
        s_sub_u32 s49, s49, 1
        s_and_b32 s49, s61, s49
        s_load_dwordx2 s[42:43], s[0:1], 0x60
        s_wait_kmcnt 0x0
        s_lshl_b32 s48, s48, 4
        s_load_dwordx4 s[52:55], s[42:43], s48
        s_wait_kmcnt 0x0
        // **a row whose entry names no table row writes no pool row** (ADR-0049 amendment of 2026-12-12)
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Ln_pooled
        s_lshr_b32 s50, s55, 4
        s_lshl_b32 s50, s50, 2
        s_load_dword s51, s[52:53], s50
        s_wait_kmcnt 0x0
        s_and_b32 s50, s15, 0x60
        s_cmp_eq_u32 s50, 0
        s_cbranch_scc0 .Ln_pool_codes
        // pool row 16 · block + p % 16; its bytes plus the place's and the head's elements, two bytes each
        s_and_b32 s50, s55, 15
        s_lshl_b32 s51, s51, 4
        s_or_b32 s51, s51, s50
        s_mul_i32 s56, s51, s46
        s_mul_hi_u32 s57, s51, s46
        s_mul_i32 s50, s49, s13
        s_add_u32 s50, s50, s47
        s_lshl_b32 s50, s50, 1
        s_add_u32 s56, s56, s50
        s_addc_u32 s57, s57, 0
        s_add_u32 s56, s44, s56
        s_addc_u32 s57, s45, s57
        v_lshlrev_b32 v30, 1, v0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_p_done0
        v_cvt_f16_f32 v40, v8
        global_store_short v30, v40, s[56:57] offset:0
.Ln_p_done0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_p_done1
        v_cvt_f16_f32 v41, v9
        global_store_short v30, v41, s[56:57] offset:512
.Ln_p_done1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_p_done2
        v_cvt_f16_f32 v42, v10
        global_store_short v30, v42, s[56:57] offset:1024
.Ln_p_done2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_p_done3
        v_cvt_f16_f32 v43, v11
        global_store_short v30, v43, s[56:57] offset:1536
.Ln_p_done3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_p_done4
        v_cvt_f16_f32 v44, v12
        global_store_short v30, v44, s[56:57] offset:2048
.Ln_p_done4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_p_done5
        v_cvt_f16_f32 v45, v13
        global_store_short v30, v45, s[56:57] offset:2560
.Ln_p_done5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_p_done6
        v_cvt_f16_f32 v46, v14
        global_store_short v30, v46, s[56:57] offset:3072
.Ln_p_done6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_p_done7
        v_cvt_f16_f32 v47, v15
        global_store_short v30, v47, s[56:57] offset:3584
.Ln_p_done7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_p_done8
        v_cvt_f16_f32 v48, v16
        global_store_short v30, v48, s[56:57] offset:4096
.Ln_p_done8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_p_done9
        v_cvt_f16_f32 v49, v17
        global_store_short v30, v49, s[56:57] offset:4608
.Ln_p_done9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_p_done10
        v_cvt_f16_f32 v50, v18
        global_store_short v30, v50, s[56:57] offset:5120
.Ln_p_done10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_p_done11
        v_cvt_f16_f32 v51, v19
        global_store_short v30, v51, s[56:57] offset:5632
.Ln_p_done11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_p_done12
        v_cvt_f16_f32 v52, v20
        global_store_short v30, v52, s[56:57] offset:6144
.Ln_p_done12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_p_done13
        v_cvt_f16_f32 v53, v21
        global_store_short v30, v53, s[56:57] offset:6656
.Ln_p_done13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_p_done14
        v_cvt_f16_f32 v54, v22
        global_store_short v30, v54, s[56:57] offset:7168
.Ln_p_done14:
        s_branch .Ln_pooled
.Ln_pool_codes:
        // **the FP8 cache**: pool row 16 · block + p % 16; its bytes plus the place's and the head's elements, a byte each
        s_and_b32 s50, s55, 15
        s_lshl_b32 s51, s51, 4
        s_or_b32 s51, s51, s50
        s_mul_i32 s56, s51, s46
        s_mul_hi_u32 s57, s51, s46
        s_mul_i32 s50, s49, s13
        s_add_u32 s50, s50, s47
        s_add_u32 s56, s56, s50
        s_addc_u32 s57, s57, 0
        s_add_u32 s56, s44, s56
        s_addc_u32 s57, s45, s57
        // s59 the factor a code is formed with (keys: the key scale; values: one), s[24:25] the clamp
        s_bitcmp1_b32 s15, 5
        s_cselect_b32 s59, 0x41800000, 1.0
        s_mov_b32 s24, 0xc3e00000
        s_mov_b32 s25, 0x43e00000
        // v30 the lane's byte in its run of 32: the lane itself for keys, its value run's place for values
        v_mov_b32 v30, v0
        s_bitcmp1_b32 s15, 6
        s_cbranch_scc0 .Ln_pool_placed
        v_and_b32 v40, 15, v0
        v_lshlrev_b32 v40, 1, v40
        v_bfe_u32 v41, v0, 4, 1
        v_and_b32 v30, 0xffffffe0, v0
        v_or3_b32 v30, v30, v40, v41
.Ln_pool_placed:
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_c_done0
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v8
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:0
.Ln_c_done0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_c_done1
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v9
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:256
.Ln_c_done1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_c_done2
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v10
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:512
.Ln_c_done2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_c_done3
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v11
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:768
.Ln_c_done3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_c_done4
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v12
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:1024
.Ln_c_done4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_c_done5
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v13
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:1280
.Ln_c_done5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_c_done6
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v14
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:1536
.Ln_c_done6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_c_done7
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v15
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:1792
.Ln_c_done7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_c_done8
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v16
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:2048
.Ln_c_done8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_c_done9
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v17
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:2304
.Ln_c_done9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_c_done10
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v18
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:2560
.Ln_c_done10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_c_done11
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v19
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:2816
.Ln_c_done11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_c_done12
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v20
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:3072
.Ln_c_done12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_c_done13
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v21
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:3328
.Ln_c_done13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_c_done14
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v22
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:3584
.Ln_c_done14:
.Ln_pooled:
        // the tile: lane q of the first W / 8 converts values 8q .. 8q + 7 of the last stored segment
        s_cmp_eq_u64 s[22:23], 0
        s_cbranch_scc1 .Ln_end
        v_lshlrev_b32 v30, 2, v0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_passed0
        ds_store_b32 v30, v8 offset:64
.Ln_passed0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_passed1
        ds_store_b32 v30, v9 offset:1088
.Ln_passed1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_passed2
        ds_store_b32 v30, v10 offset:2112
.Ln_passed2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_passed3
        ds_store_b32 v30, v11 offset:3136
.Ln_passed3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_passed4
        ds_store_b32 v30, v12 offset:4160
.Ln_passed4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_passed5
        ds_store_b32 v30, v13 offset:5184
.Ln_passed5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_passed6
        ds_store_b32 v30, v14 offset:6208
.Ln_passed6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_passed7
        ds_store_b32 v30, v15 offset:7232
.Ln_passed7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_passed8
        ds_store_b32 v30, v16 offset:8256
.Ln_passed8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_passed9
        ds_store_b32 v30, v17 offset:9280
.Ln_passed9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_passed10
        ds_store_b32 v30, v18 offset:10304
.Ln_passed10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_passed11
        ds_store_b32 v30, v19 offset:11328
.Ln_passed11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_passed12
        ds_store_b32 v30, v20 offset:12352
.Ln_passed12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_passed13
        ds_store_b32 v30, v21 offset:13376
.Ln_passed13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_passed14
        ds_store_b32 v30, v22 offset:14400
.Ln_passed14:
        s_bitcmp1_b32 s15, 8
        s_cbranch_scc0 .Ln_no_maximum
        v_mov_b32 v24, 0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_m_done0
        v_cvt_f16_f32 v25, v8
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_m_done1
        v_cvt_f16_f32 v25, v9
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_m_done2
        v_cvt_f16_f32 v25, v10
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_m_done3
        v_cvt_f16_f32 v25, v11
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_m_done4
        v_cvt_f16_f32 v25, v12
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_m_done5
        v_cvt_f16_f32 v25, v13
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_m_done6
        v_cvt_f16_f32 v25, v14
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_m_done7
        v_cvt_f16_f32 v25, v15
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_m_done8
        v_cvt_f16_f32 v25, v16
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_m_done9
        v_cvt_f16_f32 v25, v17
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_m_done10
        v_cvt_f16_f32 v25, v18
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_m_done11
        v_cvt_f16_f32 v25, v19
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_m_done12
        v_cvt_f16_f32 v25, v20
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_m_done13
        v_cvt_f16_f32 v25, v21
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_m_done14
        v_cvt_f16_f32 v25, v22
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done14:
        ds_swizzle_b32 v25, v24 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_maximum_f32 v24, v25, v24
        ds_swizzle_b32 v25, v24 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_maximum_f32 v24, v25, v24
        ds_swizzle_b32 v25, v24 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_maximum_f32 v24, v25, v24
        ds_swizzle_b32 v25, v24 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_maximum_f32 v24, v25, v24
        ds_swizzle_b32 v25, v24 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_maximum_f32 v24, v25, v24
        v_and_b32 v4, 31, v0
        v_cmp_eq_u32 vcc_lo, 0, v4
        s_and_saveexec_b32 s19, vcc_lo
        v_lshrrev_b32 v3, 5, v0
        v_lshlrev_b32 v3, 2, v3
        ds_store_b32 v3, v24 offset:15424
        s_mov_b32 exec_lo, s19
.Ln_no_maximum:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_lshr_b32 s24, s13, 3
        s_wait_dscnt 0x0
        s_bitcmp1_b32 s15, 8
        s_cbranch_scc0 .Ln_scaled
        v_mov_b32 v3, 0
        ds_load_b32 v40, v3 offset:15424
        ds_load_b32 v41, v3 offset:15428
        ds_load_b32 v42, v3 offset:15432
        ds_load_b32 v43, v3 offset:15436
        ds_load_b32 v44, v3 offset:15440
        ds_load_b32 v45, v3 offset:15444
        ds_load_b32 v46, v3 offset:15448
        ds_load_b32 v47, v3 offset:15452
        s_wait_dscnt 0x0
        v_mov_b32 v24, 0
        v_maximum_f32 v24, v40, v24
        v_maximum_f32 v24, v41, v24
        v_maximum_f32 v24, v42, v24
        v_maximum_f32 v24, v43, v24
        v_maximum_f32 v24, v44, v24
        v_maximum_f32 v24, v45, v24
        v_maximum_f32 v24, v46, v24
        v_maximum_f32 v24, v47, v24
        v_maximum_f32 v24, 0x0da24260, v24
        v_mul_f32 v26, 0x3b124925, v24
        v_rcp_f32 v27, v26
        s_mov_b32 s28, 0xc3e00000
        s_mov_b32 s29, 0x43e00000
        v_cmp_eq_u32 vcc_lo, 0, v0
        s_and_saveexec_b32 s19, vcc_lo
        s_lshl_b32 s27, s61, 2
        v_mov_b32 v3, s27
        global_store_dword v3, v26, s[42:43]
        s_mov_b32 exec_lo, s19
.Ln_scaled:
        // s25 segment t's place: (t >> 4) * 32 W + (t & 15) * 16
        s_lshr_b32 s25, s61, 4
        s_lshl_b32 s26, s13, 5
        s_wait_alu 0xfffe
        s_mul_i32 s25, s25, s26
        s_and_b32 s26, s61, 15
        s_wait_alu 0xfffe
        s_lshl_b32 s26, s26, 4
        s_wait_alu 0xfffe
        s_add_u32 s25, s25, s26
        // pass 0: lane q = 0 + the lane converts values 8q .. 8q + 7 where q < W / 8
        v_add_nc_u32 v29, 0, v0
        v_cmp_gt_u32 vcc_lo, s24, v29
        s_and_saveexec_b32 s19, vcc_lo
        s_cbranch_execz .Ln_tile_passed0
        v_lshlrev_b32 v30, 5, v29
        ds_load_b128 v[32:35], v30 offset:64
        ds_load_b128 v[36:39], v30 offset:80
        // value 8q's place: (q >> 4) * 4096 + ((q >> 1) & 7) * 512 + (q & 1) * 256
        v_lshrrev_b32 v31, 4, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v40, v29, 1, 3
        v_lshl_add_u32 v31, v40, 9, v31
        v_and_b32 v40, 1, v29
        v_lshl_add_u32 v31, v40, 8, v31
        s_wait_alu 0xfffe
        v_add_nc_u32 v31, s25, v31
        s_wait_dscnt 0x0
        // flag bit 7: the tile's halves MXFP4-quantized as MxQuantizeHalf leaves them
        s_bitcmp1_b32 s15, 7
        s_cbranch_scc1 .Ln_tile_mx0
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v40, v32
        v_cvt_f16_f32 v41, v34
        v_cvt_f16_f32 v42, v33
        v_cvt_f16_f32 v43, v35
        v_cvt_f16_f32 v44, v36
        v_cvt_f16_f32 v45, v38
        v_cvt_f16_f32 v46, v37
        v_cvt_f16_f32 v47, v39
        v_pack_b32_f16 v48, v40, v41
        v_pack_b32_f16 v49, v42, v43
        v_pack_b32_f16 v50, v44, v45
        v_pack_b32_f16 v51, v46, v47
        s_branch .Ln_tile_store0
.Ln_tile_mx0:
        v_cvt_f16_f32 v40, v32
        v_cvt_f32_f16 v32, v40
        v_cvt_f16_f32 v40, v33
        v_cvt_f32_f16 v33, v40
        v_cvt_f16_f32 v40, v34
        v_cvt_f32_f16 v34, v40
        v_cvt_f16_f32 v40, v35
        v_cvt_f32_f16 v35, v40
        v_cvt_f16_f32 v40, v36
        v_cvt_f32_f16 v36, v40
        v_cvt_f16_f32 v40, v37
        v_cvt_f32_f16 v37, v40
        v_cvt_f16_f32 v40, v38
        v_cvt_f32_f16 v38, v40
        v_cvt_f16_f32 v40, v39
        v_cvt_f32_f16 v39, v40
        v_mov_b32 v40, 0
        v_maximum_f32 v40, |v32|, v40
        v_maximum_f32 v40, |v33|, v40
        v_maximum_f32 v40, |v34|, v40
        v_maximum_f32 v40, |v35|, v40
        v_maximum_f32 v40, |v36|, v40
        v_maximum_f32 v40, |v37|, v40
        v_maximum_f32 v40, |v38|, v40
        v_maximum_f32 v40, |v39|, v40
        v_maximum_f32 v40, v40, v40 row_xmask:1
        v_maximum_f32 v40, v40, v40 row_xmask:2
        // the block's exponent, rounded to one mantissa bit; s = max(E - 129, -127), 2^s and 2^-s
        v_add_nc_u32 v40, 0x200000, v40
        v_bfe_u32 v40, v40, 23, 8
        v_subrev_nc_u32 v40, 129, v40
        v_max_i32 v40, 0xffffff81, v40
        v_add_nc_u32 v41, 127, v40
        v_lshlrev_b32 v41, 23, v41
        v_sub_nc_u32 v42, 127, v40
        v_lshlrev_b32 v42, 23, v42
        v_mul_f32 v43, v42, |v32|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v32
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v32, v46, v47
        v_mul_f32 v43, v42, |v33|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v33
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v33, v46, v47
        v_mul_f32 v43, v42, |v34|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v34
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v34, v46, v47
        v_mul_f32 v43, v42, |v35|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v35
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v35, v46, v47
        v_mul_f32 v43, v42, |v36|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v36
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v36, v46, v47
        v_mul_f32 v43, v42, |v37|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v37
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v37, v46, v47
        v_mul_f32 v43, v42, |v38|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v38
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v38, v46, v47
        v_mul_f32 v43, v42, |v39|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v39
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v39, v46, v47
        // narrowed exactly in the plain tile's slots: (0, 2), (1, 3), (4, 6), (5, 7)
        v_cvt_pk_rtz_f16_f32 v48, v32, v34
        v_cvt_pk_rtz_f16_f32 v49, v33, v35
        v_cvt_pk_rtz_f16_f32 v50, v36, v38
        v_cvt_pk_rtz_f16_f32 v51, v37, v39
.Ln_tile_store0:
        global_store_dwordx4 v31, v[48:51], s[22:23]
        s_bitcmp1_b32 s15, 8
        s_cbranch_scc0 .Ln_codes_passed0
        v_cvt_f16_f32 v52, v32
        v_cvt_f32_f16 v52, v52
        v_mul_f32 v52, v27, v52
        v_maximum_f32 v52, s28, v52
        v_minimum_f32 v52, s29, v52
        v_cvt_f16_f32 v53, v33
        v_cvt_f32_f16 v53, v53
        v_mul_f32 v53, v27, v53
        v_maximum_f32 v53, s28, v53
        v_minimum_f32 v53, s29, v53
        v_cvt_f16_f32 v54, v34
        v_cvt_f32_f16 v54, v54
        v_mul_f32 v54, v27, v54
        v_maximum_f32 v54, s28, v54
        v_minimum_f32 v54, s29, v54
        v_cvt_f16_f32 v55, v35
        v_cvt_f32_f16 v55, v55
        v_mul_f32 v55, v27, v55
        v_maximum_f32 v55, s28, v55
        v_minimum_f32 v55, s29, v55
        v_cvt_f16_f32 v56, v36
        v_cvt_f32_f16 v56, v56
        v_mul_f32 v56, v27, v56
        v_maximum_f32 v56, s28, v56
        v_minimum_f32 v56, s29, v56
        v_cvt_f16_f32 v57, v37
        v_cvt_f32_f16 v57, v57
        v_mul_f32 v57, v27, v57
        v_maximum_f32 v57, s28, v57
        v_minimum_f32 v57, s29, v57
        v_cvt_f16_f32 v58, v38
        v_cvt_f32_f16 v58, v58
        v_mul_f32 v58, v27, v58
        v_maximum_f32 v58, s28, v58
        v_minimum_f32 v58, s29, v58
        v_cvt_f16_f32 v59, v39
        v_cvt_f32_f16 v59, v59
        v_mul_f32 v59, v27, v59
        v_maximum_f32 v59, s28, v59
        v_minimum_f32 v59, s29, v59
        v_cvt_pk_fp8_f32 v60, v52, v53
        v_cvt_pk_fp8_f32 v60, v54, v55 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v61, v56, v57
        v_cvt_pk_fp8_f32 v61, v58, v59 op_sel:[0,0,1]
        v_lshrrev_b32 v62, 1, v31
        global_store_dwordx2 v62, v[60:61], s[40:41]
.Ln_codes_passed0:
.Ln_tile_passed0:
        s_mov_b32 exec_lo, s19
        // pass 1: lane q = 256 + the lane converts values 8q .. 8q + 7 where q < W / 8
        v_add_nc_u32 v29, 256, v0
        v_cmp_gt_u32 vcc_lo, s24, v29
        s_and_saveexec_b32 s19, vcc_lo
        s_cbranch_execz .Ln_tile_passed1
        v_lshlrev_b32 v30, 5, v29
        ds_load_b128 v[32:35], v30 offset:64
        ds_load_b128 v[36:39], v30 offset:80
        // value 8q's place: (q >> 4) * 4096 + ((q >> 1) & 7) * 512 + (q & 1) * 256
        v_lshrrev_b32 v31, 4, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v40, v29, 1, 3
        v_lshl_add_u32 v31, v40, 9, v31
        v_and_b32 v40, 1, v29
        v_lshl_add_u32 v31, v40, 8, v31
        s_wait_alu 0xfffe
        v_add_nc_u32 v31, s25, v31
        s_wait_dscnt 0x0
        // flag bit 7: the tile's halves MXFP4-quantized as MxQuantizeHalf leaves them
        s_bitcmp1_b32 s15, 7
        s_cbranch_scc1 .Ln_tile_mx1
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v40, v32
        v_cvt_f16_f32 v41, v34
        v_cvt_f16_f32 v42, v33
        v_cvt_f16_f32 v43, v35
        v_cvt_f16_f32 v44, v36
        v_cvt_f16_f32 v45, v38
        v_cvt_f16_f32 v46, v37
        v_cvt_f16_f32 v47, v39
        v_pack_b32_f16 v48, v40, v41
        v_pack_b32_f16 v49, v42, v43
        v_pack_b32_f16 v50, v44, v45
        v_pack_b32_f16 v51, v46, v47
        s_branch .Ln_tile_store1
.Ln_tile_mx1:
        v_cvt_f16_f32 v40, v32
        v_cvt_f32_f16 v32, v40
        v_cvt_f16_f32 v40, v33
        v_cvt_f32_f16 v33, v40
        v_cvt_f16_f32 v40, v34
        v_cvt_f32_f16 v34, v40
        v_cvt_f16_f32 v40, v35
        v_cvt_f32_f16 v35, v40
        v_cvt_f16_f32 v40, v36
        v_cvt_f32_f16 v36, v40
        v_cvt_f16_f32 v40, v37
        v_cvt_f32_f16 v37, v40
        v_cvt_f16_f32 v40, v38
        v_cvt_f32_f16 v38, v40
        v_cvt_f16_f32 v40, v39
        v_cvt_f32_f16 v39, v40
        v_mov_b32 v40, 0
        v_maximum_f32 v40, |v32|, v40
        v_maximum_f32 v40, |v33|, v40
        v_maximum_f32 v40, |v34|, v40
        v_maximum_f32 v40, |v35|, v40
        v_maximum_f32 v40, |v36|, v40
        v_maximum_f32 v40, |v37|, v40
        v_maximum_f32 v40, |v38|, v40
        v_maximum_f32 v40, |v39|, v40
        v_maximum_f32 v40, v40, v40 row_xmask:1
        v_maximum_f32 v40, v40, v40 row_xmask:2
        // the block's exponent, rounded to one mantissa bit; s = max(E - 129, -127), 2^s and 2^-s
        v_add_nc_u32 v40, 0x200000, v40
        v_bfe_u32 v40, v40, 23, 8
        v_subrev_nc_u32 v40, 129, v40
        v_max_i32 v40, 0xffffff81, v40
        v_add_nc_u32 v41, 127, v40
        v_lshlrev_b32 v41, 23, v41
        v_sub_nc_u32 v42, 127, v40
        v_lshlrev_b32 v42, 23, v42
        v_mul_f32 v43, v42, |v32|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v32
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v32, v46, v47
        v_mul_f32 v43, v42, |v33|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v33
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v33, v46, v47
        v_mul_f32 v43, v42, |v34|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v34
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v34, v46, v47
        v_mul_f32 v43, v42, |v35|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v35
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v35, v46, v47
        v_mul_f32 v43, v42, |v36|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v36
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v36, v46, v47
        v_mul_f32 v43, v42, |v37|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v37
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v37, v46, v47
        v_mul_f32 v43, v42, |v38|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v38
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v38, v46, v47
        v_mul_f32 v43, v42, |v39|
        v_add_f32 v44, v43, v43
        v_rndne_f32 v44, v44
        v_mul_f32 v44, 0.5, v44
        v_rndne_f32 v45, v43
        v_mul_f32 v46, 0.5, v43
        v_rndne_f32 v46, v46
        v_add_f32 v46, v46, v46
        v_minimum_f32 v46, 0x40c00000, v46
        v_cmp_gt_f32 vcc_lo, 4.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v45, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v46, v44, vcc_lo
        v_mul_f32 v46, v41, v46
        v_and_b32 v47, 0x80000000, v39
        v_cmp_neq_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_or_b32 v39, v46, v47
        // narrowed exactly in the plain tile's slots: (0, 2), (1, 3), (4, 6), (5, 7)
        v_cvt_pk_rtz_f16_f32 v48, v32, v34
        v_cvt_pk_rtz_f16_f32 v49, v33, v35
        v_cvt_pk_rtz_f16_f32 v50, v36, v38
        v_cvt_pk_rtz_f16_f32 v51, v37, v39
.Ln_tile_store1:
        global_store_dwordx4 v31, v[48:51], s[22:23]
        s_bitcmp1_b32 s15, 8
        s_cbranch_scc0 .Ln_codes_passed1
        v_cvt_f16_f32 v52, v32
        v_cvt_f32_f16 v52, v52
        v_mul_f32 v52, v27, v52
        v_maximum_f32 v52, s28, v52
        v_minimum_f32 v52, s29, v52
        v_cvt_f16_f32 v53, v33
        v_cvt_f32_f16 v53, v53
        v_mul_f32 v53, v27, v53
        v_maximum_f32 v53, s28, v53
        v_minimum_f32 v53, s29, v53
        v_cvt_f16_f32 v54, v34
        v_cvt_f32_f16 v54, v54
        v_mul_f32 v54, v27, v54
        v_maximum_f32 v54, s28, v54
        v_minimum_f32 v54, s29, v54
        v_cvt_f16_f32 v55, v35
        v_cvt_f32_f16 v55, v55
        v_mul_f32 v55, v27, v55
        v_maximum_f32 v55, s28, v55
        v_minimum_f32 v55, s29, v55
        v_cvt_f16_f32 v56, v36
        v_cvt_f32_f16 v56, v56
        v_mul_f32 v56, v27, v56
        v_maximum_f32 v56, s28, v56
        v_minimum_f32 v56, s29, v56
        v_cvt_f16_f32 v57, v37
        v_cvt_f32_f16 v57, v57
        v_mul_f32 v57, v27, v57
        v_maximum_f32 v57, s28, v57
        v_minimum_f32 v57, s29, v57
        v_cvt_f16_f32 v58, v38
        v_cvt_f32_f16 v58, v58
        v_mul_f32 v58, v27, v58
        v_maximum_f32 v58, s28, v58
        v_minimum_f32 v58, s29, v58
        v_cvt_f16_f32 v59, v39
        v_cvt_f32_f16 v59, v59
        v_mul_f32 v59, v27, v59
        v_maximum_f32 v59, s28, v59
        v_minimum_f32 v59, s29, v59
        v_cvt_pk_fp8_f32 v60, v52, v53
        v_cvt_pk_fp8_f32 v60, v54, v55 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v61, v56, v57
        v_cvt_pk_fp8_f32 v61, v58, v59 op_sel:[0,0,1]
        v_lshrrev_b32 v62, 1, v31
        global_store_dwordx2 v62, v[60:61], s[40:41]
.Ln_codes_passed1:
.Ln_tile_passed1:
        s_mov_b32 exec_lo, s19
.Ln_end:
        s_endpgm
