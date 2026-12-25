// =============================================================================
// File: muse_glimmer_norm_gfx1201_v1.s
// Description: Project-owned gfx1201 root-mean-square norm of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a segment of W values (a multiple of 256 up to 6656), each lane's squares in ascending order, the wave's by the ds_swizzle xor butterfly, the eight waves' by a fixed tree, r = 1 / sqrt(sum / W + eps) by the IEEE division over v_sqrt_f32, (x * r) * w or x * r, written or added into the output, then multiplied by a scale where one is given; a second norm of the stored segment where one is asked, and the half-precision tile of the last stored where one is given; denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj muse_glimmer_norm_gfx1201_v1.s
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
        // s62 the second norm's epsilon
        s_load_dword s62, s[0:1], 0x7c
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
        global_load_dword v82, v7, s[6:7] offset:0
.Ln_fetched0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_fetched1
        global_load_dword v83, v7, s[6:7] offset:1024
.Ln_fetched1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_fetched2
        global_load_dword v84, v7, s[6:7] offset:2048
.Ln_fetched2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_fetched3
        global_load_dword v85, v7, s[6:7] offset:3072
.Ln_fetched3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_fetched4
        global_load_dword v86, v7, s[6:7] offset:4096
.Ln_fetched4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_fetched5
        global_load_dword v87, v7, s[6:7] offset:5120
.Ln_fetched5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_fetched6
        global_load_dword v88, v7, s[6:7] offset:6144
.Ln_fetched6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_fetched7
        global_load_dword v89, v7, s[6:7] offset:7168
.Ln_fetched7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_fetched8
        global_load_dword v90, v7, s[6:7] offset:8192
.Ln_fetched8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_fetched9
        global_load_dword v91, v7, s[6:7] offset:9216
.Ln_fetched9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_fetched10
        global_load_dword v92, v7, s[6:7] offset:10240
.Ln_fetched10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_fetched11
        global_load_dword v93, v7, s[6:7] offset:11264
.Ln_fetched11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_fetched12
        global_load_dword v94, v7, s[6:7] offset:12288
.Ln_fetched12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_fetched13
        global_load_dword v95, v7, s[6:7] offset:13312
.Ln_fetched13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_fetched14
        global_load_dword v96, v7, s[6:7] offset:14336
.Ln_fetched14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_fetched15
        global_load_dword v97, v7, s[6:7] offset:15360
.Ln_fetched15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_fetched16
        global_load_dword v98, v7, s[6:7] offset:16384
.Ln_fetched16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_fetched17
        global_load_dword v99, v7, s[6:7] offset:17408
.Ln_fetched17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_fetched18
        global_load_dword v100, v7, s[6:7] offset:18432
.Ln_fetched18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_fetched19
        global_load_dword v101, v7, s[6:7] offset:19456
.Ln_fetched19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_fetched20
        global_load_dword v102, v7, s[6:7] offset:20480
.Ln_fetched20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_fetched21
        global_load_dword v103, v7, s[6:7] offset:21504
.Ln_fetched21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_fetched22
        global_load_dword v104, v7, s[6:7] offset:22528
.Ln_fetched22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_fetched23
        global_load_dword v105, v7, s[6:7] offset:23552
.Ln_fetched23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_fetched24
        global_load_dword v106, v7, s[6:7] offset:24576
.Ln_fetched24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_fetched25
        global_load_dword v107, v7, s[6:7] offset:25600
.Ln_fetched25:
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
        global_load_dword v160, v7, s[28:29] offset:0
.Ln_fold_f0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_fold_f1
        global_load_dword v161, v7, s[28:29] offset:1024
.Ln_fold_f1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_fold_f2
        global_load_dword v162, v7, s[28:29] offset:2048
.Ln_fold_f2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_fold_f3
        global_load_dword v163, v7, s[28:29] offset:3072
.Ln_fold_f3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_fold_f4
        global_load_dword v164, v7, s[28:29] offset:4096
.Ln_fold_f4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_fold_f5
        global_load_dword v165, v7, s[28:29] offset:5120
.Ln_fold_f5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_fold_f6
        global_load_dword v166, v7, s[28:29] offset:6144
.Ln_fold_f6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_fold_f7
        global_load_dword v167, v7, s[28:29] offset:7168
.Ln_fold_f7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_fold_f8
        global_load_dword v168, v7, s[28:29] offset:8192
.Ln_fold_f8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_fold_f9
        global_load_dword v169, v7, s[28:29] offset:9216
.Ln_fold_f9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_fold_f10
        global_load_dword v170, v7, s[28:29] offset:10240
.Ln_fold_f10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_fold_f11
        global_load_dword v171, v7, s[28:29] offset:11264
.Ln_fold_f11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_fold_f12
        global_load_dword v172, v7, s[28:29] offset:12288
.Ln_fold_f12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_fold_f13
        global_load_dword v173, v7, s[28:29] offset:13312
.Ln_fold_f13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_fold_f14
        global_load_dword v174, v7, s[28:29] offset:14336
.Ln_fold_f14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_fold_f15
        global_load_dword v175, v7, s[28:29] offset:15360
.Ln_fold_f15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_fold_f16
        global_load_dword v176, v7, s[28:29] offset:16384
.Ln_fold_f16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_fold_f17
        global_load_dword v177, v7, s[28:29] offset:17408
.Ln_fold_f17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_fold_f18
        global_load_dword v178, v7, s[28:29] offset:18432
.Ln_fold_f18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_fold_f19
        global_load_dword v179, v7, s[28:29] offset:19456
.Ln_fold_f19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_fold_f20
        global_load_dword v180, v7, s[28:29] offset:20480
.Ln_fold_f20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_fold_f21
        global_load_dword v181, v7, s[28:29] offset:21504
.Ln_fold_f21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_fold_f22
        global_load_dword v182, v7, s[28:29] offset:22528
.Ln_fold_f22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_fold_f23
        global_load_dword v183, v7, s[28:29] offset:23552
.Ln_fold_f23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_fold_f24
        global_load_dword v184, v7, s[28:29] offset:24576
.Ln_fold_f24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_fold_f25
        global_load_dword v185, v7, s[28:29] offset:25600
.Ln_fold_f25:
        s_branch .Ln_fold_issued
.Ln_fold_bf16:
        v_lshrrev_b32 v6, 1, v7
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_fold_b0
        global_load_u16 v160, v6, s[28:29] offset:0
.Ln_fold_b0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_fold_b1
        global_load_u16 v161, v6, s[28:29] offset:512
.Ln_fold_b1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_fold_b2
        global_load_u16 v162, v6, s[28:29] offset:1024
.Ln_fold_b2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_fold_b3
        global_load_u16 v163, v6, s[28:29] offset:1536
.Ln_fold_b3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_fold_b4
        global_load_u16 v164, v6, s[28:29] offset:2048
.Ln_fold_b4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_fold_b5
        global_load_u16 v165, v6, s[28:29] offset:2560
.Ln_fold_b5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_fold_b6
        global_load_u16 v166, v6, s[28:29] offset:3072
.Ln_fold_b6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_fold_b7
        global_load_u16 v167, v6, s[28:29] offset:3584
.Ln_fold_b7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_fold_b8
        global_load_u16 v168, v6, s[28:29] offset:4096
.Ln_fold_b8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_fold_b9
        global_load_u16 v169, v6, s[28:29] offset:4608
.Ln_fold_b9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_fold_b10
        global_load_u16 v170, v6, s[28:29] offset:5120
.Ln_fold_b10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_fold_b11
        global_load_u16 v171, v6, s[28:29] offset:5632
.Ln_fold_b11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_fold_b12
        global_load_u16 v172, v6, s[28:29] offset:6144
.Ln_fold_b12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_fold_b13
        global_load_u16 v173, v6, s[28:29] offset:6656
.Ln_fold_b13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_fold_b14
        global_load_u16 v174, v6, s[28:29] offset:7168
.Ln_fold_b14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_fold_b15
        global_load_u16 v175, v6, s[28:29] offset:7680
.Ln_fold_b15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_fold_b16
        global_load_u16 v176, v6, s[28:29] offset:8192
.Ln_fold_b16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_fold_b17
        global_load_u16 v177, v6, s[28:29] offset:8704
.Ln_fold_b17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_fold_b18
        global_load_u16 v178, v6, s[28:29] offset:9216
.Ln_fold_b18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_fold_b19
        global_load_u16 v179, v6, s[28:29] offset:9728
.Ln_fold_b19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_fold_b20
        global_load_u16 v180, v6, s[28:29] offset:10240
.Ln_fold_b20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_fold_b21
        global_load_u16 v181, v6, s[28:29] offset:10752
.Ln_fold_b21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_fold_b22
        global_load_u16 v182, v6, s[28:29] offset:11264
.Ln_fold_b22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_fold_b23
        global_load_u16 v183, v6, s[28:29] offset:11776
.Ln_fold_b23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_fold_b24
        global_load_u16 v184, v6, s[28:29] offset:12288
.Ln_fold_b24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_fold_b25
        global_load_u16 v185, v6, s[28:29] offset:12800
.Ln_fold_b25:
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
        global_load_dword v108, v2, s[4:5] offset:0
.Ln_a_fetched0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_a_fetched1
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight1
        global_load_dword v53, v29, s[8:9] offset:1024
.Ln_a_no_weight1:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched1
        global_load_dword v109, v2, s[4:5] offset:1024
.Ln_a_fetched1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_a_fetched2
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight2
        global_load_dword v54, v29, s[8:9] offset:2048
.Ln_a_no_weight2:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched2
        global_load_dword v110, v2, s[4:5] offset:2048
.Ln_a_fetched2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_a_fetched3
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight3
        global_load_dword v55, v29, s[8:9] offset:3072
.Ln_a_no_weight3:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched3
        global_load_dword v111, v2, s[4:5] offset:3072
.Ln_a_fetched3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_a_fetched4
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight4
        global_load_dword v56, v29, s[8:9] offset:4096
.Ln_a_no_weight4:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched4
        global_load_dword v112, v2, s[4:5] offset:4096
.Ln_a_fetched4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_a_fetched5
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight5
        global_load_dword v57, v29, s[8:9] offset:5120
.Ln_a_no_weight5:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched5
        global_load_dword v113, v2, s[4:5] offset:5120
.Ln_a_fetched5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_a_fetched6
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight6
        global_load_dword v58, v29, s[8:9] offset:6144
.Ln_a_no_weight6:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched6
        global_load_dword v114, v2, s[4:5] offset:6144
.Ln_a_fetched6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_a_fetched7
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight7
        global_load_dword v59, v29, s[8:9] offset:7168
.Ln_a_no_weight7:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched7
        global_load_dword v115, v2, s[4:5] offset:7168
.Ln_a_fetched7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_a_fetched8
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight8
        global_load_dword v60, v29, s[8:9] offset:8192
.Ln_a_no_weight8:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched8
        global_load_dword v116, v2, s[4:5] offset:8192
.Ln_a_fetched8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_a_fetched9
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight9
        global_load_dword v61, v29, s[8:9] offset:9216
.Ln_a_no_weight9:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched9
        global_load_dword v117, v2, s[4:5] offset:9216
.Ln_a_fetched9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_a_fetched10
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight10
        global_load_dword v62, v29, s[8:9] offset:10240
.Ln_a_no_weight10:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched10
        global_load_dword v118, v2, s[4:5] offset:10240
.Ln_a_fetched10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_a_fetched11
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight11
        global_load_dword v63, v29, s[8:9] offset:11264
.Ln_a_no_weight11:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched11
        global_load_dword v119, v2, s[4:5] offset:11264
.Ln_a_fetched11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_a_fetched12
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight12
        global_load_dword v64, v29, s[8:9] offset:12288
.Ln_a_no_weight12:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched12
        global_load_dword v120, v2, s[4:5] offset:12288
.Ln_a_fetched12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_a_fetched13
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight13
        global_load_dword v65, v29, s[8:9] offset:13312
.Ln_a_no_weight13:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched13
        global_load_dword v121, v2, s[4:5] offset:13312
.Ln_a_fetched13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_a_fetched14
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight14
        global_load_dword v66, v29, s[8:9] offset:14336
.Ln_a_no_weight14:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched14
        global_load_dword v122, v2, s[4:5] offset:14336
.Ln_a_fetched14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_a_fetched15
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight15
        global_load_dword v67, v29, s[8:9] offset:15360
.Ln_a_no_weight15:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched15
        global_load_dword v123, v2, s[4:5] offset:15360
.Ln_a_fetched15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_a_fetched16
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight16
        global_load_dword v68, v29, s[8:9] offset:16384
.Ln_a_no_weight16:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched16
        global_load_dword v124, v2, s[4:5] offset:16384
.Ln_a_fetched16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_a_fetched17
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight17
        global_load_dword v69, v29, s[8:9] offset:17408
.Ln_a_no_weight17:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched17
        global_load_dword v125, v2, s[4:5] offset:17408
.Ln_a_fetched17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_a_fetched18
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight18
        global_load_dword v70, v29, s[8:9] offset:18432
.Ln_a_no_weight18:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched18
        global_load_dword v126, v2, s[4:5] offset:18432
.Ln_a_fetched18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_a_fetched19
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight19
        global_load_dword v71, v29, s[8:9] offset:19456
.Ln_a_no_weight19:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched19
        global_load_dword v127, v2, s[4:5] offset:19456
.Ln_a_fetched19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_a_fetched20
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight20
        global_load_dword v72, v29, s[8:9] offset:20480
.Ln_a_no_weight20:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched20
        global_load_dword v128, v2, s[4:5] offset:20480
.Ln_a_fetched20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_a_fetched21
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight21
        global_load_dword v73, v29, s[8:9] offset:21504
.Ln_a_no_weight21:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched21
        global_load_dword v129, v2, s[4:5] offset:21504
.Ln_a_fetched21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_a_fetched22
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight22
        global_load_dword v74, v29, s[8:9] offset:22528
.Ln_a_no_weight22:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched22
        global_load_dword v130, v2, s[4:5] offset:22528
.Ln_a_fetched22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_a_fetched23
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight23
        global_load_dword v75, v29, s[8:9] offset:23552
.Ln_a_no_weight23:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched23
        global_load_dword v131, v2, s[4:5] offset:23552
.Ln_a_fetched23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_a_fetched24
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight24
        global_load_dword v76, v29, s[8:9] offset:24576
.Ln_a_no_weight24:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched24
        global_load_dword v132, v2, s[4:5] offset:24576
.Ln_a_fetched24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_a_fetched25
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_no_weight25
        global_load_dword v77, v29, s[8:9] offset:25600
.Ln_a_no_weight25:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_fetched25
        global_load_dword v133, v2, s[4:5] offset:25600
.Ln_a_fetched25:
        // the second norm's weights asked beside the first's loads
        s_bitcmp1_b32 s15, 1
        s_cbranch_scc0 .Ln_seconds_asked
        v_lshlrev_b32 v29, 2, v0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_s_fetched0
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight0
        global_load_dword v134, v29, s[32:33] offset:0
.Ln_s_no_weight0:
.Ln_s_fetched0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_s_fetched1
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight1
        global_load_dword v135, v29, s[32:33] offset:1024
.Ln_s_no_weight1:
.Ln_s_fetched1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_s_fetched2
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight2
        global_load_dword v136, v29, s[32:33] offset:2048
.Ln_s_no_weight2:
.Ln_s_fetched2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_s_fetched3
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight3
        global_load_dword v137, v29, s[32:33] offset:3072
.Ln_s_no_weight3:
.Ln_s_fetched3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_s_fetched4
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight4
        global_load_dword v138, v29, s[32:33] offset:4096
.Ln_s_no_weight4:
.Ln_s_fetched4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_s_fetched5
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight5
        global_load_dword v139, v29, s[32:33] offset:5120
.Ln_s_no_weight5:
.Ln_s_fetched5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_s_fetched6
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight6
        global_load_dword v140, v29, s[32:33] offset:6144
.Ln_s_no_weight6:
.Ln_s_fetched6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_s_fetched7
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight7
        global_load_dword v141, v29, s[32:33] offset:7168
.Ln_s_no_weight7:
.Ln_s_fetched7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_s_fetched8
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight8
        global_load_dword v142, v29, s[32:33] offset:8192
.Ln_s_no_weight8:
.Ln_s_fetched8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_s_fetched9
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight9
        global_load_dword v143, v29, s[32:33] offset:9216
.Ln_s_no_weight9:
.Ln_s_fetched9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_s_fetched10
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight10
        global_load_dword v144, v29, s[32:33] offset:10240
.Ln_s_no_weight10:
.Ln_s_fetched10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_s_fetched11
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight11
        global_load_dword v145, v29, s[32:33] offset:11264
.Ln_s_no_weight11:
.Ln_s_fetched11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_s_fetched12
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight12
        global_load_dword v146, v29, s[32:33] offset:12288
.Ln_s_no_weight12:
.Ln_s_fetched12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_s_fetched13
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight13
        global_load_dword v147, v29, s[32:33] offset:13312
.Ln_s_no_weight13:
.Ln_s_fetched13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_s_fetched14
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight14
        global_load_dword v148, v29, s[32:33] offset:14336
.Ln_s_no_weight14:
.Ln_s_fetched14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_s_fetched15
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight15
        global_load_dword v149, v29, s[32:33] offset:15360
.Ln_s_no_weight15:
.Ln_s_fetched15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_s_fetched16
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight16
        global_load_dword v150, v29, s[32:33] offset:16384
.Ln_s_no_weight16:
.Ln_s_fetched16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_s_fetched17
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight17
        global_load_dword v151, v29, s[32:33] offset:17408
.Ln_s_no_weight17:
.Ln_s_fetched17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_s_fetched18
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight18
        global_load_dword v152, v29, s[32:33] offset:18432
.Ln_s_no_weight18:
.Ln_s_fetched18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_s_fetched19
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight19
        global_load_dword v153, v29, s[32:33] offset:19456
.Ln_s_no_weight19:
.Ln_s_fetched19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_s_fetched20
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight20
        global_load_dword v154, v29, s[32:33] offset:20480
.Ln_s_no_weight20:
.Ln_s_fetched20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_s_fetched21
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight21
        global_load_dword v155, v29, s[32:33] offset:21504
.Ln_s_no_weight21:
.Ln_s_fetched21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_s_fetched22
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight22
        global_load_dword v156, v29, s[32:33] offset:22528
.Ln_s_no_weight22:
.Ln_s_fetched22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_s_fetched23
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight23
        global_load_dword v157, v29, s[32:33] offset:23552
.Ln_s_no_weight23:
.Ln_s_fetched23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_s_fetched24
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight24
        global_load_dword v158, v29, s[32:33] offset:24576
.Ln_s_no_weight24:
.Ln_s_fetched24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_s_fetched25
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_s_no_weight25
        global_load_dword v159, v29, s[32:33] offset:25600
.Ln_s_no_weight25:
.Ln_s_fetched25:
.Ln_seconds_asked:
        s_wait_loadcnt 0x0
        s_bitcmp1_b32 s15, 9
        s_cbranch_scc0 .Ln_folded
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_fold_added0
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide0
        v_lshlrev_b32 v160, 16, v160
.Ln_fold_wide0:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own0
        v_bfe_u32 v186, v82, 16, 1
        v_add3_u32 v186, v82, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v82, v82
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v82, 0xffff0000, v186
.Ln_fold_own0:
        v_add_f32 v82, v82, v160
.Ln_fold_added0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_fold_added1
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide1
        v_lshlrev_b32 v161, 16, v161
.Ln_fold_wide1:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own1
        v_bfe_u32 v186, v83, 16, 1
        v_add3_u32 v186, v83, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v83, v83
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v83, 0xffff0000, v186
.Ln_fold_own1:
        v_add_f32 v83, v83, v161
.Ln_fold_added1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_fold_added2
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide2
        v_lshlrev_b32 v162, 16, v162
.Ln_fold_wide2:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own2
        v_bfe_u32 v186, v84, 16, 1
        v_add3_u32 v186, v84, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v84, v84
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v84, 0xffff0000, v186
.Ln_fold_own2:
        v_add_f32 v84, v84, v162
.Ln_fold_added2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_fold_added3
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide3
        v_lshlrev_b32 v163, 16, v163
.Ln_fold_wide3:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own3
        v_bfe_u32 v186, v85, 16, 1
        v_add3_u32 v186, v85, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v85, v85
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v85, 0xffff0000, v186
.Ln_fold_own3:
        v_add_f32 v85, v85, v163
.Ln_fold_added3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_fold_added4
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide4
        v_lshlrev_b32 v164, 16, v164
.Ln_fold_wide4:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own4
        v_bfe_u32 v186, v86, 16, 1
        v_add3_u32 v186, v86, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v86, v86
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v86, 0xffff0000, v186
.Ln_fold_own4:
        v_add_f32 v86, v86, v164
.Ln_fold_added4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_fold_added5
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide5
        v_lshlrev_b32 v165, 16, v165
.Ln_fold_wide5:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own5
        v_bfe_u32 v186, v87, 16, 1
        v_add3_u32 v186, v87, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v87, v87
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v87, 0xffff0000, v186
.Ln_fold_own5:
        v_add_f32 v87, v87, v165
.Ln_fold_added5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_fold_added6
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide6
        v_lshlrev_b32 v166, 16, v166
.Ln_fold_wide6:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own6
        v_bfe_u32 v186, v88, 16, 1
        v_add3_u32 v186, v88, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v88, v88
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v88, 0xffff0000, v186
.Ln_fold_own6:
        v_add_f32 v88, v88, v166
.Ln_fold_added6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_fold_added7
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide7
        v_lshlrev_b32 v167, 16, v167
.Ln_fold_wide7:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own7
        v_bfe_u32 v186, v89, 16, 1
        v_add3_u32 v186, v89, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v89, v89
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v89, 0xffff0000, v186
.Ln_fold_own7:
        v_add_f32 v89, v89, v167
.Ln_fold_added7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_fold_added8
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide8
        v_lshlrev_b32 v168, 16, v168
.Ln_fold_wide8:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own8
        v_bfe_u32 v186, v90, 16, 1
        v_add3_u32 v186, v90, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v90, v90
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v90, 0xffff0000, v186
.Ln_fold_own8:
        v_add_f32 v90, v90, v168
.Ln_fold_added8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_fold_added9
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide9
        v_lshlrev_b32 v169, 16, v169
.Ln_fold_wide9:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own9
        v_bfe_u32 v186, v91, 16, 1
        v_add3_u32 v186, v91, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v91, v91
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v91, 0xffff0000, v186
.Ln_fold_own9:
        v_add_f32 v91, v91, v169
.Ln_fold_added9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_fold_added10
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide10
        v_lshlrev_b32 v170, 16, v170
.Ln_fold_wide10:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own10
        v_bfe_u32 v186, v92, 16, 1
        v_add3_u32 v186, v92, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v92, v92
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v92, 0xffff0000, v186
.Ln_fold_own10:
        v_add_f32 v92, v92, v170
.Ln_fold_added10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_fold_added11
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide11
        v_lshlrev_b32 v171, 16, v171
.Ln_fold_wide11:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own11
        v_bfe_u32 v186, v93, 16, 1
        v_add3_u32 v186, v93, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v93, v93
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v93, 0xffff0000, v186
.Ln_fold_own11:
        v_add_f32 v93, v93, v171
.Ln_fold_added11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_fold_added12
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide12
        v_lshlrev_b32 v172, 16, v172
.Ln_fold_wide12:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own12
        v_bfe_u32 v186, v94, 16, 1
        v_add3_u32 v186, v94, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v94, v94
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v94, 0xffff0000, v186
.Ln_fold_own12:
        v_add_f32 v94, v94, v172
.Ln_fold_added12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_fold_added13
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide13
        v_lshlrev_b32 v173, 16, v173
.Ln_fold_wide13:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own13
        v_bfe_u32 v186, v95, 16, 1
        v_add3_u32 v186, v95, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v95, v95
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v95, 0xffff0000, v186
.Ln_fold_own13:
        v_add_f32 v95, v95, v173
.Ln_fold_added13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_fold_added14
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide14
        v_lshlrev_b32 v174, 16, v174
.Ln_fold_wide14:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own14
        v_bfe_u32 v186, v96, 16, 1
        v_add3_u32 v186, v96, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v96, v96
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v96, 0xffff0000, v186
.Ln_fold_own14:
        v_add_f32 v96, v96, v174
.Ln_fold_added14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_fold_added15
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide15
        v_lshlrev_b32 v175, 16, v175
.Ln_fold_wide15:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own15
        v_bfe_u32 v186, v97, 16, 1
        v_add3_u32 v186, v97, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v97, v97
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v97, 0xffff0000, v186
.Ln_fold_own15:
        v_add_f32 v97, v97, v175
.Ln_fold_added15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_fold_added16
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide16
        v_lshlrev_b32 v176, 16, v176
.Ln_fold_wide16:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own16
        v_bfe_u32 v186, v98, 16, 1
        v_add3_u32 v186, v98, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v98, v98
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v98, 0xffff0000, v186
.Ln_fold_own16:
        v_add_f32 v98, v98, v176
.Ln_fold_added16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_fold_added17
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide17
        v_lshlrev_b32 v177, 16, v177
.Ln_fold_wide17:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own17
        v_bfe_u32 v186, v99, 16, 1
        v_add3_u32 v186, v99, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v99, v99
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v99, 0xffff0000, v186
.Ln_fold_own17:
        v_add_f32 v99, v99, v177
.Ln_fold_added17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_fold_added18
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide18
        v_lshlrev_b32 v178, 16, v178
.Ln_fold_wide18:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own18
        v_bfe_u32 v186, v100, 16, 1
        v_add3_u32 v186, v100, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v100, v100
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v100, 0xffff0000, v186
.Ln_fold_own18:
        v_add_f32 v100, v100, v178
.Ln_fold_added18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_fold_added19
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide19
        v_lshlrev_b32 v179, 16, v179
.Ln_fold_wide19:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own19
        v_bfe_u32 v186, v101, 16, 1
        v_add3_u32 v186, v101, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v101, v101
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v101, 0xffff0000, v186
.Ln_fold_own19:
        v_add_f32 v101, v101, v179
.Ln_fold_added19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_fold_added20
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide20
        v_lshlrev_b32 v180, 16, v180
.Ln_fold_wide20:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own20
        v_bfe_u32 v186, v102, 16, 1
        v_add3_u32 v186, v102, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v102, v102
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v102, 0xffff0000, v186
.Ln_fold_own20:
        v_add_f32 v102, v102, v180
.Ln_fold_added20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_fold_added21
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide21
        v_lshlrev_b32 v181, 16, v181
.Ln_fold_wide21:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own21
        v_bfe_u32 v186, v103, 16, 1
        v_add3_u32 v186, v103, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v103, v103
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v103, 0xffff0000, v186
.Ln_fold_own21:
        v_add_f32 v103, v103, v181
.Ln_fold_added21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_fold_added22
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide22
        v_lshlrev_b32 v182, 16, v182
.Ln_fold_wide22:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own22
        v_bfe_u32 v186, v104, 16, 1
        v_add3_u32 v186, v104, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v104, v104
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v104, 0xffff0000, v186
.Ln_fold_own22:
        v_add_f32 v104, v104, v182
.Ln_fold_added22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_fold_added23
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide23
        v_lshlrev_b32 v183, 16, v183
.Ln_fold_wide23:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own23
        v_bfe_u32 v186, v105, 16, 1
        v_add3_u32 v186, v105, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v105, v105
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v105, 0xffff0000, v186
.Ln_fold_own23:
        v_add_f32 v105, v105, v183
.Ln_fold_added23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_fold_added24
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide24
        v_lshlrev_b32 v184, 16, v184
.Ln_fold_wide24:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own24
        v_bfe_u32 v186, v106, 16, 1
        v_add3_u32 v186, v106, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v106, v106
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v106, 0xffff0000, v186
.Ln_fold_own24:
        v_add_f32 v106, v106, v184
.Ln_fold_added24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_fold_added25
        s_bitcmp1_b32 s30, 1
        s_cbranch_scc0 .Ln_fold_wide25
        v_lshlrev_b32 v185, 16, v185
.Ln_fold_wide25:
        s_bitcmp1_b32 s30, 0
        s_cbranch_scc0 .Ln_fold_own25
        v_bfe_u32 v186, v107, 16, 1
        v_add3_u32 v186, v107, v186, 0x7fff
        v_cmp_u_f32 vcc_lo, v107, v107
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_and_b32 v107, 0xffff0000, v186
.Ln_fold_own25:
        v_add_f32 v107, v107, v185
.Ln_fold_added25:
.Ln_folded:
        v_mov_b32 v24, 0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_a_loaded0
        v_mul_f32 v25, v82, v82
        v_add_f32 v24, v24, v25
.Ln_a_loaded0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_a_loaded1
        v_mul_f32 v25, v83, v83
        v_add_f32 v24, v24, v25
.Ln_a_loaded1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_a_loaded2
        v_mul_f32 v25, v84, v84
        v_add_f32 v24, v24, v25
.Ln_a_loaded2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_a_loaded3
        v_mul_f32 v25, v85, v85
        v_add_f32 v24, v24, v25
.Ln_a_loaded3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_a_loaded4
        v_mul_f32 v25, v86, v86
        v_add_f32 v24, v24, v25
.Ln_a_loaded4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_a_loaded5
        v_mul_f32 v25, v87, v87
        v_add_f32 v24, v24, v25
.Ln_a_loaded5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_a_loaded6
        v_mul_f32 v25, v88, v88
        v_add_f32 v24, v24, v25
.Ln_a_loaded6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_a_loaded7
        v_mul_f32 v25, v89, v89
        v_add_f32 v24, v24, v25
.Ln_a_loaded7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_a_loaded8
        v_mul_f32 v25, v90, v90
        v_add_f32 v24, v24, v25
.Ln_a_loaded8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_a_loaded9
        v_mul_f32 v25, v91, v91
        v_add_f32 v24, v24, v25
.Ln_a_loaded9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_a_loaded10
        v_mul_f32 v25, v92, v92
        v_add_f32 v24, v24, v25
.Ln_a_loaded10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_a_loaded11
        v_mul_f32 v25, v93, v93
        v_add_f32 v24, v24, v25
.Ln_a_loaded11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_a_loaded12
        v_mul_f32 v25, v94, v94
        v_add_f32 v24, v24, v25
.Ln_a_loaded12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_a_loaded13
        v_mul_f32 v25, v95, v95
        v_add_f32 v24, v24, v25
.Ln_a_loaded13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_a_loaded14
        v_mul_f32 v25, v96, v96
        v_add_f32 v24, v24, v25
.Ln_a_loaded14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_a_loaded15
        v_mul_f32 v25, v97, v97
        v_add_f32 v24, v24, v25
.Ln_a_loaded15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_a_loaded16
        v_mul_f32 v25, v98, v98
        v_add_f32 v24, v24, v25
.Ln_a_loaded16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_a_loaded17
        v_mul_f32 v25, v99, v99
        v_add_f32 v24, v24, v25
.Ln_a_loaded17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_a_loaded18
        v_mul_f32 v25, v100, v100
        v_add_f32 v24, v24, v25
.Ln_a_loaded18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_a_loaded19
        v_mul_f32 v25, v101, v101
        v_add_f32 v24, v24, v25
.Ln_a_loaded19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_a_loaded20
        v_mul_f32 v25, v102, v102
        v_add_f32 v24, v24, v25
.Ln_a_loaded20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_a_loaded21
        v_mul_f32 v25, v103, v103
        v_add_f32 v24, v24, v25
.Ln_a_loaded21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_a_loaded22
        v_mul_f32 v25, v104, v104
        v_add_f32 v24, v24, v25
.Ln_a_loaded22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_a_loaded23
        v_mul_f32 v25, v105, v105
        v_add_f32 v24, v24, v25
.Ln_a_loaded23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_a_loaded24
        v_mul_f32 v25, v106, v106
        v_add_f32 v24, v24, v25
.Ln_a_loaded24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_a_loaded25
        v_mul_f32 v25, v107, v107
        v_add_f32 v24, v24, v25
.Ln_a_loaded25:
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
        v_mul_f32 v82, v82, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted0
        v_mul_f32 v82, v82, v52
.Ln_a_unweighted0:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written0
        v_add_f32 v82, v108, v82
.Ln_a_written0:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store0
        v_mul_f32 v82, s21, v82
.Ln_a_store0:
        global_store_dword v2, v82, s[4:5] offset:0
.Ln_a_done0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_a_done1
        v_mul_f32 v83, v83, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted1
        v_mul_f32 v83, v83, v53
.Ln_a_unweighted1:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written1
        v_add_f32 v83, v109, v83
.Ln_a_written1:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store1
        v_mul_f32 v83, s21, v83
.Ln_a_store1:
        global_store_dword v2, v83, s[4:5] offset:1024
.Ln_a_done1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_a_done2
        v_mul_f32 v84, v84, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted2
        v_mul_f32 v84, v84, v54
.Ln_a_unweighted2:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written2
        v_add_f32 v84, v110, v84
.Ln_a_written2:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store2
        v_mul_f32 v84, s21, v84
.Ln_a_store2:
        global_store_dword v2, v84, s[4:5] offset:2048
.Ln_a_done2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_a_done3
        v_mul_f32 v85, v85, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted3
        v_mul_f32 v85, v85, v55
.Ln_a_unweighted3:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written3
        v_add_f32 v85, v111, v85
.Ln_a_written3:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store3
        v_mul_f32 v85, s21, v85
.Ln_a_store3:
        global_store_dword v2, v85, s[4:5] offset:3072
.Ln_a_done3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_a_done4
        v_mul_f32 v86, v86, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted4
        v_mul_f32 v86, v86, v56
.Ln_a_unweighted4:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written4
        v_add_f32 v86, v112, v86
.Ln_a_written4:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store4
        v_mul_f32 v86, s21, v86
.Ln_a_store4:
        global_store_dword v2, v86, s[4:5] offset:4096
.Ln_a_done4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_a_done5
        v_mul_f32 v87, v87, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted5
        v_mul_f32 v87, v87, v57
.Ln_a_unweighted5:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written5
        v_add_f32 v87, v113, v87
.Ln_a_written5:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store5
        v_mul_f32 v87, s21, v87
.Ln_a_store5:
        global_store_dword v2, v87, s[4:5] offset:5120
.Ln_a_done5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_a_done6
        v_mul_f32 v88, v88, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted6
        v_mul_f32 v88, v88, v58
.Ln_a_unweighted6:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written6
        v_add_f32 v88, v114, v88
.Ln_a_written6:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store6
        v_mul_f32 v88, s21, v88
.Ln_a_store6:
        global_store_dword v2, v88, s[4:5] offset:6144
.Ln_a_done6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_a_done7
        v_mul_f32 v89, v89, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted7
        v_mul_f32 v89, v89, v59
.Ln_a_unweighted7:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written7
        v_add_f32 v89, v115, v89
.Ln_a_written7:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store7
        v_mul_f32 v89, s21, v89
.Ln_a_store7:
        global_store_dword v2, v89, s[4:5] offset:7168
.Ln_a_done7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_a_done8
        v_mul_f32 v90, v90, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted8
        v_mul_f32 v90, v90, v60
.Ln_a_unweighted8:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written8
        v_add_f32 v90, v116, v90
.Ln_a_written8:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store8
        v_mul_f32 v90, s21, v90
.Ln_a_store8:
        global_store_dword v2, v90, s[4:5] offset:8192
.Ln_a_done8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_a_done9
        v_mul_f32 v91, v91, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted9
        v_mul_f32 v91, v91, v61
.Ln_a_unweighted9:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written9
        v_add_f32 v91, v117, v91
.Ln_a_written9:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store9
        v_mul_f32 v91, s21, v91
.Ln_a_store9:
        global_store_dword v2, v91, s[4:5] offset:9216
.Ln_a_done9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_a_done10
        v_mul_f32 v92, v92, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted10
        v_mul_f32 v92, v92, v62
.Ln_a_unweighted10:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written10
        v_add_f32 v92, v118, v92
.Ln_a_written10:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store10
        v_mul_f32 v92, s21, v92
.Ln_a_store10:
        global_store_dword v2, v92, s[4:5] offset:10240
.Ln_a_done10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_a_done11
        v_mul_f32 v93, v93, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted11
        v_mul_f32 v93, v93, v63
.Ln_a_unweighted11:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written11
        v_add_f32 v93, v119, v93
.Ln_a_written11:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store11
        v_mul_f32 v93, s21, v93
.Ln_a_store11:
        global_store_dword v2, v93, s[4:5] offset:11264
.Ln_a_done11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_a_done12
        v_mul_f32 v94, v94, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted12
        v_mul_f32 v94, v94, v64
.Ln_a_unweighted12:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written12
        v_add_f32 v94, v120, v94
.Ln_a_written12:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store12
        v_mul_f32 v94, s21, v94
.Ln_a_store12:
        global_store_dword v2, v94, s[4:5] offset:12288
.Ln_a_done12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_a_done13
        v_mul_f32 v95, v95, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted13
        v_mul_f32 v95, v95, v65
.Ln_a_unweighted13:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written13
        v_add_f32 v95, v121, v95
.Ln_a_written13:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store13
        v_mul_f32 v95, s21, v95
.Ln_a_store13:
        global_store_dword v2, v95, s[4:5] offset:13312
.Ln_a_done13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_a_done14
        v_mul_f32 v96, v96, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted14
        v_mul_f32 v96, v96, v66
.Ln_a_unweighted14:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written14
        v_add_f32 v96, v122, v96
.Ln_a_written14:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store14
        v_mul_f32 v96, s21, v96
.Ln_a_store14:
        global_store_dword v2, v96, s[4:5] offset:14336
.Ln_a_done14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_a_done15
        v_mul_f32 v97, v97, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted15
        v_mul_f32 v97, v97, v67
.Ln_a_unweighted15:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written15
        v_add_f32 v97, v123, v97
.Ln_a_written15:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store15
        v_mul_f32 v97, s21, v97
.Ln_a_store15:
        global_store_dword v2, v97, s[4:5] offset:15360
.Ln_a_done15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_a_done16
        v_mul_f32 v98, v98, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted16
        v_mul_f32 v98, v98, v68
.Ln_a_unweighted16:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written16
        v_add_f32 v98, v124, v98
.Ln_a_written16:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store16
        v_mul_f32 v98, s21, v98
.Ln_a_store16:
        global_store_dword v2, v98, s[4:5] offset:16384
.Ln_a_done16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_a_done17
        v_mul_f32 v99, v99, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted17
        v_mul_f32 v99, v99, v69
.Ln_a_unweighted17:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written17
        v_add_f32 v99, v125, v99
.Ln_a_written17:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store17
        v_mul_f32 v99, s21, v99
.Ln_a_store17:
        global_store_dword v2, v99, s[4:5] offset:17408
.Ln_a_done17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_a_done18
        v_mul_f32 v100, v100, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted18
        v_mul_f32 v100, v100, v70
.Ln_a_unweighted18:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written18
        v_add_f32 v100, v126, v100
.Ln_a_written18:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store18
        v_mul_f32 v100, s21, v100
.Ln_a_store18:
        global_store_dword v2, v100, s[4:5] offset:18432
.Ln_a_done18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_a_done19
        v_mul_f32 v101, v101, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted19
        v_mul_f32 v101, v101, v71
.Ln_a_unweighted19:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written19
        v_add_f32 v101, v127, v101
.Ln_a_written19:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store19
        v_mul_f32 v101, s21, v101
.Ln_a_store19:
        global_store_dword v2, v101, s[4:5] offset:19456
.Ln_a_done19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_a_done20
        v_mul_f32 v102, v102, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted20
        v_mul_f32 v102, v102, v72
.Ln_a_unweighted20:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written20
        v_add_f32 v102, v128, v102
.Ln_a_written20:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store20
        v_mul_f32 v102, s21, v102
.Ln_a_store20:
        global_store_dword v2, v102, s[4:5] offset:20480
.Ln_a_done20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_a_done21
        v_mul_f32 v103, v103, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted21
        v_mul_f32 v103, v103, v73
.Ln_a_unweighted21:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written21
        v_add_f32 v103, v129, v103
.Ln_a_written21:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store21
        v_mul_f32 v103, s21, v103
.Ln_a_store21:
        global_store_dword v2, v103, s[4:5] offset:21504
.Ln_a_done21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_a_done22
        v_mul_f32 v104, v104, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted22
        v_mul_f32 v104, v104, v74
.Ln_a_unweighted22:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written22
        v_add_f32 v104, v130, v104
.Ln_a_written22:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store22
        v_mul_f32 v104, s21, v104
.Ln_a_store22:
        global_store_dword v2, v104, s[4:5] offset:22528
.Ln_a_done22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_a_done23
        v_mul_f32 v105, v105, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted23
        v_mul_f32 v105, v105, v75
.Ln_a_unweighted23:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written23
        v_add_f32 v105, v131, v105
.Ln_a_written23:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store23
        v_mul_f32 v105, s21, v105
.Ln_a_store23:
        global_store_dword v2, v105, s[4:5] offset:23552
.Ln_a_done23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_a_done24
        v_mul_f32 v106, v106, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted24
        v_mul_f32 v106, v106, v76
.Ln_a_unweighted24:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written24
        v_add_f32 v106, v132, v106
.Ln_a_written24:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store24
        v_mul_f32 v106, s21, v106
.Ln_a_store24:
        global_store_dword v2, v106, s[4:5] offset:24576
.Ln_a_done24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_a_done25
        v_mul_f32 v107, v107, v28
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ln_a_unweighted25
        v_mul_f32 v107, v107, v77
.Ln_a_unweighted25:
        s_bitcmp1_b32 s15, 0
        s_cbranch_scc0 .Ln_a_written25
        v_add_f32 v107, v133, v107
.Ln_a_written25:
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ln_a_store25
        v_mul_f32 v107, s21, v107
.Ln_a_store25:
        global_store_dword v2, v107, s[4:5] offset:25600
.Ln_a_done25:
        // the second norm of the stored segment, its wave sums in their own words
        s_bitcmp1_b32 s15, 1
        s_cbranch_scc0 .Ln_tile
        v_mov_b32 v24, 0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_b_loaded0
        v_mul_f32 v25, v82, v82
        v_add_f32 v24, v24, v25
.Ln_b_loaded0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_b_loaded1
        v_mul_f32 v25, v83, v83
        v_add_f32 v24, v24, v25
.Ln_b_loaded1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_b_loaded2
        v_mul_f32 v25, v84, v84
        v_add_f32 v24, v24, v25
.Ln_b_loaded2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_b_loaded3
        v_mul_f32 v25, v85, v85
        v_add_f32 v24, v24, v25
.Ln_b_loaded3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_b_loaded4
        v_mul_f32 v25, v86, v86
        v_add_f32 v24, v24, v25
.Ln_b_loaded4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_b_loaded5
        v_mul_f32 v25, v87, v87
        v_add_f32 v24, v24, v25
.Ln_b_loaded5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_b_loaded6
        v_mul_f32 v25, v88, v88
        v_add_f32 v24, v24, v25
.Ln_b_loaded6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_b_loaded7
        v_mul_f32 v25, v89, v89
        v_add_f32 v24, v24, v25
.Ln_b_loaded7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_b_loaded8
        v_mul_f32 v25, v90, v90
        v_add_f32 v24, v24, v25
.Ln_b_loaded8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_b_loaded9
        v_mul_f32 v25, v91, v91
        v_add_f32 v24, v24, v25
.Ln_b_loaded9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_b_loaded10
        v_mul_f32 v25, v92, v92
        v_add_f32 v24, v24, v25
.Ln_b_loaded10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_b_loaded11
        v_mul_f32 v25, v93, v93
        v_add_f32 v24, v24, v25
.Ln_b_loaded11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_b_loaded12
        v_mul_f32 v25, v94, v94
        v_add_f32 v24, v24, v25
.Ln_b_loaded12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_b_loaded13
        v_mul_f32 v25, v95, v95
        v_add_f32 v24, v24, v25
.Ln_b_loaded13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_b_loaded14
        v_mul_f32 v25, v96, v96
        v_add_f32 v24, v24, v25
.Ln_b_loaded14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_b_loaded15
        v_mul_f32 v25, v97, v97
        v_add_f32 v24, v24, v25
.Ln_b_loaded15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_b_loaded16
        v_mul_f32 v25, v98, v98
        v_add_f32 v24, v24, v25
.Ln_b_loaded16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_b_loaded17
        v_mul_f32 v25, v99, v99
        v_add_f32 v24, v24, v25
.Ln_b_loaded17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_b_loaded18
        v_mul_f32 v25, v100, v100
        v_add_f32 v24, v24, v25
.Ln_b_loaded18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_b_loaded19
        v_mul_f32 v25, v101, v101
        v_add_f32 v24, v24, v25
.Ln_b_loaded19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_b_loaded20
        v_mul_f32 v25, v102, v102
        v_add_f32 v24, v24, v25
.Ln_b_loaded20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_b_loaded21
        v_mul_f32 v25, v103, v103
        v_add_f32 v24, v24, v25
.Ln_b_loaded21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_b_loaded22
        v_mul_f32 v25, v104, v104
        v_add_f32 v24, v24, v25
.Ln_b_loaded22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_b_loaded23
        v_mul_f32 v25, v105, v105
        v_add_f32 v24, v24, v25
.Ln_b_loaded23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_b_loaded24
        v_mul_f32 v25, v106, v106
        v_add_f32 v24, v24, v25
.Ln_b_loaded24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_b_loaded25
        v_mul_f32 v25, v107, v107
        v_add_f32 v24, v24, v25
.Ln_b_loaded25:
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
        v_add_f32 v27, s62, v27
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
        v_mul_f32 v82, v82, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted0
        v_mul_f32 v82, v82, v134
.Ln_b_unweighted0:
        global_store_dword v2, v82, s[34:35] offset:0
.Ln_b_done0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_b_done1
        v_mul_f32 v83, v83, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted1
        v_mul_f32 v83, v83, v135
.Ln_b_unweighted1:
        global_store_dword v2, v83, s[34:35] offset:1024
.Ln_b_done1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_b_done2
        v_mul_f32 v84, v84, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted2
        v_mul_f32 v84, v84, v136
.Ln_b_unweighted2:
        global_store_dword v2, v84, s[34:35] offset:2048
.Ln_b_done2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_b_done3
        v_mul_f32 v85, v85, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted3
        v_mul_f32 v85, v85, v137
.Ln_b_unweighted3:
        global_store_dword v2, v85, s[34:35] offset:3072
.Ln_b_done3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_b_done4
        v_mul_f32 v86, v86, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted4
        v_mul_f32 v86, v86, v138
.Ln_b_unweighted4:
        global_store_dword v2, v86, s[34:35] offset:4096
.Ln_b_done4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_b_done5
        v_mul_f32 v87, v87, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted5
        v_mul_f32 v87, v87, v139
.Ln_b_unweighted5:
        global_store_dword v2, v87, s[34:35] offset:5120
.Ln_b_done5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_b_done6
        v_mul_f32 v88, v88, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted6
        v_mul_f32 v88, v88, v140
.Ln_b_unweighted6:
        global_store_dword v2, v88, s[34:35] offset:6144
.Ln_b_done6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_b_done7
        v_mul_f32 v89, v89, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted7
        v_mul_f32 v89, v89, v141
.Ln_b_unweighted7:
        global_store_dword v2, v89, s[34:35] offset:7168
.Ln_b_done7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_b_done8
        v_mul_f32 v90, v90, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted8
        v_mul_f32 v90, v90, v142
.Ln_b_unweighted8:
        global_store_dword v2, v90, s[34:35] offset:8192
.Ln_b_done8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_b_done9
        v_mul_f32 v91, v91, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted9
        v_mul_f32 v91, v91, v143
.Ln_b_unweighted9:
        global_store_dword v2, v91, s[34:35] offset:9216
.Ln_b_done9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_b_done10
        v_mul_f32 v92, v92, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted10
        v_mul_f32 v92, v92, v144
.Ln_b_unweighted10:
        global_store_dword v2, v92, s[34:35] offset:10240
.Ln_b_done10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_b_done11
        v_mul_f32 v93, v93, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted11
        v_mul_f32 v93, v93, v145
.Ln_b_unweighted11:
        global_store_dword v2, v93, s[34:35] offset:11264
.Ln_b_done11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_b_done12
        v_mul_f32 v94, v94, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted12
        v_mul_f32 v94, v94, v146
.Ln_b_unweighted12:
        global_store_dword v2, v94, s[34:35] offset:12288
.Ln_b_done12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_b_done13
        v_mul_f32 v95, v95, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted13
        v_mul_f32 v95, v95, v147
.Ln_b_unweighted13:
        global_store_dword v2, v95, s[34:35] offset:13312
.Ln_b_done13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_b_done14
        v_mul_f32 v96, v96, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted14
        v_mul_f32 v96, v96, v148
.Ln_b_unweighted14:
        global_store_dword v2, v96, s[34:35] offset:14336
.Ln_b_done14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_b_done15
        v_mul_f32 v97, v97, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted15
        v_mul_f32 v97, v97, v149
.Ln_b_unweighted15:
        global_store_dword v2, v97, s[34:35] offset:15360
.Ln_b_done15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_b_done16
        v_mul_f32 v98, v98, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted16
        v_mul_f32 v98, v98, v150
.Ln_b_unweighted16:
        global_store_dword v2, v98, s[34:35] offset:16384
.Ln_b_done16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_b_done17
        v_mul_f32 v99, v99, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted17
        v_mul_f32 v99, v99, v151
.Ln_b_unweighted17:
        global_store_dword v2, v99, s[34:35] offset:17408
.Ln_b_done17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_b_done18
        v_mul_f32 v100, v100, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted18
        v_mul_f32 v100, v100, v152
.Ln_b_unweighted18:
        global_store_dword v2, v100, s[34:35] offset:18432
.Ln_b_done18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_b_done19
        v_mul_f32 v101, v101, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted19
        v_mul_f32 v101, v101, v153
.Ln_b_unweighted19:
        global_store_dword v2, v101, s[34:35] offset:19456
.Ln_b_done19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_b_done20
        v_mul_f32 v102, v102, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted20
        v_mul_f32 v102, v102, v154
.Ln_b_unweighted20:
        global_store_dword v2, v102, s[34:35] offset:20480
.Ln_b_done20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_b_done21
        v_mul_f32 v103, v103, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted21
        v_mul_f32 v103, v103, v155
.Ln_b_unweighted21:
        global_store_dword v2, v103, s[34:35] offset:21504
.Ln_b_done21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_b_done22
        v_mul_f32 v104, v104, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted22
        v_mul_f32 v104, v104, v156
.Ln_b_unweighted22:
        global_store_dword v2, v104, s[34:35] offset:22528
.Ln_b_done22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_b_done23
        v_mul_f32 v105, v105, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted23
        v_mul_f32 v105, v105, v157
.Ln_b_unweighted23:
        global_store_dword v2, v105, s[34:35] offset:23552
.Ln_b_done23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_b_done24
        v_mul_f32 v106, v106, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted24
        v_mul_f32 v106, v106, v158
.Ln_b_unweighted24:
        global_store_dword v2, v106, s[34:35] offset:24576
.Ln_b_done24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_b_done25
        v_mul_f32 v107, v107, v28
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_b_unweighted25
        v_mul_f32 v107, v107, v159
.Ln_b_unweighted25:
        global_store_dword v2, v107, s[34:35] offset:25600
.Ln_b_done25:
.Ln_tile:
        s_bitcmp1_b32 s15, 2
        s_cbranch_scc0 .Ln_rotated
        v_lshlrev_b32 v30, 2, v0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_r_passed0
        ds_store_b32 v30, v82 offset:64
.Ln_r_passed0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_r_passed1
        ds_store_b32 v30, v83 offset:1088
.Ln_r_passed1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_r_passed2
        ds_store_b32 v30, v84 offset:2112
.Ln_r_passed2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_r_passed3
        ds_store_b32 v30, v85 offset:3136
.Ln_r_passed3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_r_passed4
        ds_store_b32 v30, v86 offset:4160
.Ln_r_passed4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_r_passed5
        ds_store_b32 v30, v87 offset:5184
.Ln_r_passed5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_r_passed6
        ds_store_b32 v30, v88 offset:6208
.Ln_r_passed6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_r_passed7
        ds_store_b32 v30, v89 offset:7232
.Ln_r_passed7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_r_passed8
        ds_store_b32 v30, v90 offset:8256
.Ln_r_passed8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_r_passed9
        ds_store_b32 v30, v91 offset:9280
.Ln_r_passed9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_r_passed10
        ds_store_b32 v30, v92 offset:10304
.Ln_r_passed10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_r_passed11
        ds_store_b32 v30, v93 offset:11328
.Ln_r_passed11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_r_passed12
        ds_store_b32 v30, v94 offset:12352
.Ln_r_passed12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_r_passed13
        ds_store_b32 v30, v95 offset:13376
.Ln_r_passed13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_r_passed14
        ds_store_b32 v30, v96 offset:14400
.Ln_r_passed14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_r_passed15
        ds_store_b32 v30, v97 offset:15424
.Ln_r_passed15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_r_passed16
        ds_store_b32 v30, v98 offset:16448
.Ln_r_passed16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_r_passed17
        ds_store_b32 v30, v99 offset:17472
.Ln_r_passed17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_r_passed18
        ds_store_b32 v30, v100 offset:18496
.Ln_r_passed18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_r_passed19
        ds_store_b32 v30, v101 offset:19520
.Ln_r_passed19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_r_passed20
        ds_store_b32 v30, v102 offset:20544
.Ln_r_passed20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_r_passed21
        ds_store_b32 v30, v103 offset:21568
.Ln_r_passed21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_r_passed22
        ds_store_b32 v30, v104 offset:22592
.Ln_r_passed22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_r_passed23
        ds_store_b32 v30, v105 offset:23616
.Ln_r_passed23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_r_passed24
        ds_store_b32 v30, v106 offset:24640
.Ln_r_passed24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_r_passed25
        ds_store_b32 v30, v107 offset:25664
.Ln_r_passed25:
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
        v_mul_f32 v48, v82, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v82, v51, v50, vcc_lo
        global_store_dword v2, v82, s[4:5] offset:0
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
        v_mul_f32 v48, v83, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v83, v51, v50, vcc_lo
        global_store_dword v2, v83, s[4:5] offset:1024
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
        v_mul_f32 v48, v84, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v84, v51, v50, vcc_lo
        global_store_dword v2, v84, s[4:5] offset:2048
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
        v_mul_f32 v48, v85, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v85, v51, v50, vcc_lo
        global_store_dword v2, v85, s[4:5] offset:3072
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
        v_mul_f32 v48, v86, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v86, v51, v50, vcc_lo
        global_store_dword v2, v86, s[4:5] offset:4096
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
        v_mul_f32 v48, v87, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v87, v51, v50, vcc_lo
        global_store_dword v2, v87, s[4:5] offset:5120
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
        v_mul_f32 v48, v88, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v88, v51, v50, vcc_lo
        global_store_dword v2, v88, s[4:5] offset:6144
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
        v_mul_f32 v48, v89, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v89, v51, v50, vcc_lo
        global_store_dword v2, v89, s[4:5] offset:7168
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
        v_mul_f32 v48, v90, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v90, v51, v50, vcc_lo
        global_store_dword v2, v90, s[4:5] offset:8192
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
        v_mul_f32 v48, v91, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v91, v51, v50, vcc_lo
        global_store_dword v2, v91, s[4:5] offset:9216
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
        v_mul_f32 v48, v92, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v92, v51, v50, vcc_lo
        global_store_dword v2, v92, s[4:5] offset:10240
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
        v_mul_f32 v48, v93, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v93, v51, v50, vcc_lo
        global_store_dword v2, v93, s[4:5] offset:11264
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
        v_mul_f32 v48, v94, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v94, v51, v50, vcc_lo
        global_store_dword v2, v94, s[4:5] offset:12288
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
        v_mul_f32 v48, v95, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v95, v51, v50, vcc_lo
        global_store_dword v2, v95, s[4:5] offset:13312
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
        v_mul_f32 v48, v96, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v96, v51, v50, vcc_lo
        global_store_dword v2, v96, s[4:5] offset:14336
.Ln_r_done14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_r_done15
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 3840, v0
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
        v_mul_f32 v48, v97, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v97, v51, v50, vcc_lo
        global_store_dword v2, v97, s[4:5] offset:15360
.Ln_r_done15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_r_done16
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 4096, v0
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
        v_mul_f32 v48, v98, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v98, v51, v50, vcc_lo
        global_store_dword v2, v98, s[4:5] offset:16384
.Ln_r_done16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_r_done17
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 4352, v0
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
        v_mul_f32 v48, v99, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v99, v51, v50, vcc_lo
        global_store_dword v2, v99, s[4:5] offset:17408
.Ln_r_done17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_r_done18
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 4608, v0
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
        v_mul_f32 v48, v100, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v100, v51, v50, vcc_lo
        global_store_dword v2, v100, s[4:5] offset:18432
.Ln_r_done18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_r_done19
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 4864, v0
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
        v_mul_f32 v48, v101, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v101, v51, v50, vcc_lo
        global_store_dword v2, v101, s[4:5] offset:19456
.Ln_r_done19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_r_done20
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 5120, v0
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
        v_mul_f32 v48, v102, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v102, v51, v50, vcc_lo
        global_store_dword v2, v102, s[4:5] offset:20480
.Ln_r_done20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_r_done21
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 5376, v0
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
        v_mul_f32 v48, v103, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v103, v51, v50, vcc_lo
        global_store_dword v2, v103, s[4:5] offset:21504
.Ln_r_done21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_r_done22
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 5632, v0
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
        v_mul_f32 v48, v104, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v104, v51, v50, vcc_lo
        global_store_dword v2, v104, s[4:5] offset:22528
.Ln_r_done22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_r_done23
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 5888, v0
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
        v_mul_f32 v48, v105, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v105, v51, v50, vcc_lo
        global_store_dword v2, v105, s[4:5] offset:23552
.Ln_r_done23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_r_done24
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 6144, v0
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
        v_mul_f32 v48, v106, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v106, v51, v50, vcc_lo
        global_store_dword v2, v106, s[4:5] offset:24576
.Ln_r_done24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_r_done25
        // v40 e, v43 its partner, v44 the pair i
        v_add_nc_u32 v40, 6400, v0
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
        v_mul_f32 v48, v107, v46
        v_mul_f32 v49, v45, v47
        v_sub_f32 v50, v48, v49
        v_add_f32 v51, v48, v49
        v_cndmask_b32 v107, v51, v50, vcc_lo
        global_store_dword v2, v107, s[4:5] offset:25600
.Ln_r_done25:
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
        v_cvt_f16_f32 v40, v82
        global_store_short v30, v40, s[56:57] offset:0
.Ln_p_done0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_p_done1
        v_cvt_f16_f32 v41, v83
        global_store_short v30, v41, s[56:57] offset:512
.Ln_p_done1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_p_done2
        v_cvt_f16_f32 v42, v84
        global_store_short v30, v42, s[56:57] offset:1024
.Ln_p_done2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_p_done3
        v_cvt_f16_f32 v43, v85
        global_store_short v30, v43, s[56:57] offset:1536
.Ln_p_done3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_p_done4
        v_cvt_f16_f32 v44, v86
        global_store_short v30, v44, s[56:57] offset:2048
.Ln_p_done4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_p_done5
        v_cvt_f16_f32 v45, v87
        global_store_short v30, v45, s[56:57] offset:2560
.Ln_p_done5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_p_done6
        v_cvt_f16_f32 v46, v88
        global_store_short v30, v46, s[56:57] offset:3072
.Ln_p_done6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_p_done7
        v_cvt_f16_f32 v47, v89
        global_store_short v30, v47, s[56:57] offset:3584
.Ln_p_done7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_p_done8
        v_cvt_f16_f32 v48, v90
        global_store_short v30, v48, s[56:57] offset:4096
.Ln_p_done8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_p_done9
        v_cvt_f16_f32 v49, v91
        global_store_short v30, v49, s[56:57] offset:4608
.Ln_p_done9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_p_done10
        v_cvt_f16_f32 v50, v92
        global_store_short v30, v50, s[56:57] offset:5120
.Ln_p_done10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_p_done11
        v_cvt_f16_f32 v51, v93
        global_store_short v30, v51, s[56:57] offset:5632
.Ln_p_done11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_p_done12
        v_cvt_f16_f32 v52, v94
        global_store_short v30, v52, s[56:57] offset:6144
.Ln_p_done12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_p_done13
        v_cvt_f16_f32 v53, v95
        global_store_short v30, v53, s[56:57] offset:6656
.Ln_p_done13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_p_done14
        v_cvt_f16_f32 v54, v96
        global_store_short v30, v54, s[56:57] offset:7168
.Ln_p_done14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_p_done15
        v_cvt_f16_f32 v55, v97
        global_store_short v30, v55, s[56:57] offset:7680
.Ln_p_done15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_p_done16
        v_cvt_f16_f32 v56, v98
        global_store_short v30, v56, s[56:57] offset:8192
.Ln_p_done16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_p_done17
        v_cvt_f16_f32 v57, v99
        global_store_short v30, v57, s[56:57] offset:8704
.Ln_p_done17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_p_done18
        v_cvt_f16_f32 v58, v100
        global_store_short v30, v58, s[56:57] offset:9216
.Ln_p_done18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_p_done19
        v_cvt_f16_f32 v59, v101
        global_store_short v30, v59, s[56:57] offset:9728
.Ln_p_done19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_p_done20
        v_cvt_f16_f32 v60, v102
        global_store_short v30, v60, s[56:57] offset:10240
.Ln_p_done20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_p_done21
        v_cvt_f16_f32 v61, v103
        global_store_short v30, v61, s[56:57] offset:10752
.Ln_p_done21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_p_done22
        v_cvt_f16_f32 v62, v104
        global_store_short v30, v62, s[56:57] offset:11264
.Ln_p_done22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_p_done23
        v_cvt_f16_f32 v63, v105
        global_store_short v30, v63, s[56:57] offset:11776
.Ln_p_done23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_p_done24
        v_cvt_f16_f32 v64, v106
        global_store_short v30, v64, s[56:57] offset:12288
.Ln_p_done24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_p_done25
        v_cvt_f16_f32 v65, v107
        global_store_short v30, v65, s[56:57] offset:12800
.Ln_p_done25:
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
        v_mul_f32 v41, s59, v82
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:0
.Ln_c_done0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_c_done1
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v83
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:256
.Ln_c_done1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_c_done2
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v84
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:512
.Ln_c_done2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_c_done3
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v85
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:768
.Ln_c_done3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_c_done4
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v86
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:1024
.Ln_c_done4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_c_done5
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v87
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:1280
.Ln_c_done5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_c_done6
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v88
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:1536
.Ln_c_done6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_c_done7
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v89
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:1792
.Ln_c_done7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_c_done8
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v90
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:2048
.Ln_c_done8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_c_done9
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v91
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:2304
.Ln_c_done9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_c_done10
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v92
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:2560
.Ln_c_done10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_c_done11
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v93
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:2816
.Ln_c_done11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_c_done12
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v94
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:3072
.Ln_c_done12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_c_done13
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v95
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:3328
.Ln_c_done13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_c_done14
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v96
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:3584
.Ln_c_done14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_c_done15
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v97
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:3840
.Ln_c_done15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_c_done16
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v98
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:4096
.Ln_c_done16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_c_done17
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v99
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:4352
.Ln_c_done17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_c_done18
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v100
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:4608
.Ln_c_done18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_c_done19
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v101
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:4864
.Ln_c_done19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_c_done20
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v102
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:5120
.Ln_c_done20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_c_done21
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v103
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:5376
.Ln_c_done21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_c_done22
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v104
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:5632
.Ln_c_done22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_c_done23
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v105
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:5888
.Ln_c_done23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_c_done24
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v106
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:6144
.Ln_c_done24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_c_done25
        s_wait_alu 0xfffe
        v_mul_f32 v41, s59, v107
        v_med3_num_f32 v42, v41, s24, s25
        v_mul_f32 v43, 0, v41
        v_add_f32 v42, v42, v43
        v_cvt_pk_fp8_f32 v44, v42, v42
        global_store_b8 v30, v44, s[56:57] offset:6400
.Ln_c_done25:
.Ln_pooled:
        // the tile: lane q of the first W / 8 converts values 8q .. 8q + 7 of the last stored segment
        s_cmp_eq_u64 s[22:23], 0
        s_cbranch_scc1 .Ln_end
        v_lshlrev_b32 v30, 2, v0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_passed0
        ds_store_b32 v30, v82 offset:64
.Ln_passed0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_passed1
        ds_store_b32 v30, v83 offset:1088
.Ln_passed1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_passed2
        ds_store_b32 v30, v84 offset:2112
.Ln_passed2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_passed3
        ds_store_b32 v30, v85 offset:3136
.Ln_passed3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_passed4
        ds_store_b32 v30, v86 offset:4160
.Ln_passed4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_passed5
        ds_store_b32 v30, v87 offset:5184
.Ln_passed5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_passed6
        ds_store_b32 v30, v88 offset:6208
.Ln_passed6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_passed7
        ds_store_b32 v30, v89 offset:7232
.Ln_passed7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_passed8
        ds_store_b32 v30, v90 offset:8256
.Ln_passed8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_passed9
        ds_store_b32 v30, v91 offset:9280
.Ln_passed9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_passed10
        ds_store_b32 v30, v92 offset:10304
.Ln_passed10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_passed11
        ds_store_b32 v30, v93 offset:11328
.Ln_passed11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_passed12
        ds_store_b32 v30, v94 offset:12352
.Ln_passed12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_passed13
        ds_store_b32 v30, v95 offset:13376
.Ln_passed13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_passed14
        ds_store_b32 v30, v96 offset:14400
.Ln_passed14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_passed15
        ds_store_b32 v30, v97 offset:15424
.Ln_passed15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_passed16
        ds_store_b32 v30, v98 offset:16448
.Ln_passed16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_passed17
        ds_store_b32 v30, v99 offset:17472
.Ln_passed17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_passed18
        ds_store_b32 v30, v100 offset:18496
.Ln_passed18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_passed19
        ds_store_b32 v30, v101 offset:19520
.Ln_passed19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_passed20
        ds_store_b32 v30, v102 offset:20544
.Ln_passed20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_passed21
        ds_store_b32 v30, v103 offset:21568
.Ln_passed21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_passed22
        ds_store_b32 v30, v104 offset:22592
.Ln_passed22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_passed23
        ds_store_b32 v30, v105 offset:23616
.Ln_passed23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_passed24
        ds_store_b32 v30, v106 offset:24640
.Ln_passed24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_passed25
        ds_store_b32 v30, v107 offset:25664
.Ln_passed25:
        s_bitcmp1_b32 s15, 8
        s_cbranch_scc0 .Ln_no_maximum
        v_mov_b32 v24, 0
        s_cmp_ge_u32 0, s18
        s_cbranch_scc1 .Ln_m_done0
        v_cvt_f16_f32 v25, v82
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done0:
        s_cmp_ge_u32 1, s18
        s_cbranch_scc1 .Ln_m_done1
        v_cvt_f16_f32 v25, v83
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done1:
        s_cmp_ge_u32 2, s18
        s_cbranch_scc1 .Ln_m_done2
        v_cvt_f16_f32 v25, v84
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done2:
        s_cmp_ge_u32 3, s18
        s_cbranch_scc1 .Ln_m_done3
        v_cvt_f16_f32 v25, v85
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done3:
        s_cmp_ge_u32 4, s18
        s_cbranch_scc1 .Ln_m_done4
        v_cvt_f16_f32 v25, v86
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done4:
        s_cmp_ge_u32 5, s18
        s_cbranch_scc1 .Ln_m_done5
        v_cvt_f16_f32 v25, v87
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done5:
        s_cmp_ge_u32 6, s18
        s_cbranch_scc1 .Ln_m_done6
        v_cvt_f16_f32 v25, v88
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done6:
        s_cmp_ge_u32 7, s18
        s_cbranch_scc1 .Ln_m_done7
        v_cvt_f16_f32 v25, v89
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done7:
        s_cmp_ge_u32 8, s18
        s_cbranch_scc1 .Ln_m_done8
        v_cvt_f16_f32 v25, v90
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done8:
        s_cmp_ge_u32 9, s18
        s_cbranch_scc1 .Ln_m_done9
        v_cvt_f16_f32 v25, v91
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done9:
        s_cmp_ge_u32 10, s18
        s_cbranch_scc1 .Ln_m_done10
        v_cvt_f16_f32 v25, v92
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done10:
        s_cmp_ge_u32 11, s18
        s_cbranch_scc1 .Ln_m_done11
        v_cvt_f16_f32 v25, v93
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done11:
        s_cmp_ge_u32 12, s18
        s_cbranch_scc1 .Ln_m_done12
        v_cvt_f16_f32 v25, v94
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done12:
        s_cmp_ge_u32 13, s18
        s_cbranch_scc1 .Ln_m_done13
        v_cvt_f16_f32 v25, v95
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done13:
        s_cmp_ge_u32 14, s18
        s_cbranch_scc1 .Ln_m_done14
        v_cvt_f16_f32 v25, v96
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done14:
        s_cmp_ge_u32 15, s18
        s_cbranch_scc1 .Ln_m_done15
        v_cvt_f16_f32 v25, v97
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done15:
        s_cmp_ge_u32 16, s18
        s_cbranch_scc1 .Ln_m_done16
        v_cvt_f16_f32 v25, v98
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done16:
        s_cmp_ge_u32 17, s18
        s_cbranch_scc1 .Ln_m_done17
        v_cvt_f16_f32 v25, v99
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done17:
        s_cmp_ge_u32 18, s18
        s_cbranch_scc1 .Ln_m_done18
        v_cvt_f16_f32 v25, v100
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done18:
        s_cmp_ge_u32 19, s18
        s_cbranch_scc1 .Ln_m_done19
        v_cvt_f16_f32 v25, v101
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done19:
        s_cmp_ge_u32 20, s18
        s_cbranch_scc1 .Ln_m_done20
        v_cvt_f16_f32 v25, v102
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done20:
        s_cmp_ge_u32 21, s18
        s_cbranch_scc1 .Ln_m_done21
        v_cvt_f16_f32 v25, v103
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done21:
        s_cmp_ge_u32 22, s18
        s_cbranch_scc1 .Ln_m_done22
        v_cvt_f16_f32 v25, v104
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done22:
        s_cmp_ge_u32 23, s18
        s_cbranch_scc1 .Ln_m_done23
        v_cvt_f16_f32 v25, v105
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done23:
        s_cmp_ge_u32 24, s18
        s_cbranch_scc1 .Ln_m_done24
        v_cvt_f16_f32 v25, v106
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done24:
        s_cmp_ge_u32 25, s18
        s_cbranch_scc1 .Ln_m_done25
        v_cvt_f16_f32 v25, v107
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v24, |v25|, v24
.Ln_m_done25:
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
        ds_store_b32 v3, v24 offset:26688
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
        ds_load_b32 v40, v3 offset:26688
        ds_load_b32 v41, v3 offset:26692
        ds_load_b32 v42, v3 offset:26696
        ds_load_b32 v43, v3 offset:26700
        ds_load_b32 v44, v3 offset:26704
        ds_load_b32 v45, v3 offset:26708
        ds_load_b32 v46, v3 offset:26712
        ds_load_b32 v47, v3 offset:26716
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
        // pass 2: lane q = 512 + the lane converts values 8q .. 8q + 7 where q < W / 8
        v_add_nc_u32 v29, 512, v0
        v_cmp_gt_u32 vcc_lo, s24, v29
        s_and_saveexec_b32 s19, vcc_lo
        s_cbranch_execz .Ln_tile_passed2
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
        s_cbranch_scc1 .Ln_tile_mx2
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
        s_branch .Ln_tile_store2
.Ln_tile_mx2:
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
.Ln_tile_store2:
        global_store_dwordx4 v31, v[48:51], s[22:23]
        s_bitcmp1_b32 s15, 8
        s_cbranch_scc0 .Ln_codes_passed2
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
.Ln_codes_passed2:
.Ln_tile_passed2:
        s_mov_b32 exec_lo, s19
        // pass 3: lane q = 768 + the lane converts values 8q .. 8q + 7 where q < W / 8
        v_add_nc_u32 v29, 768, v0
        v_cmp_gt_u32 vcc_lo, s24, v29
        s_and_saveexec_b32 s19, vcc_lo
        s_cbranch_execz .Ln_tile_passed3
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
        s_cbranch_scc1 .Ln_tile_mx3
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
        s_branch .Ln_tile_store3
.Ln_tile_mx3:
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
.Ln_tile_store3:
        global_store_dwordx4 v31, v[48:51], s[22:23]
        s_bitcmp1_b32 s15, 8
        s_cbranch_scc0 .Ln_codes_passed3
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
.Ln_codes_passed3:
.Ln_tile_passed3:
        s_mov_b32 exec_lo, s19
.Ln_end:
        s_endpgm
