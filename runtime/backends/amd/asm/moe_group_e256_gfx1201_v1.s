// =============================================================================
// File: moe_group_e256_gfx1201_v1.s
// Description: Project-owned gfx1201 counting sort of a pass's (row, slot) pairs by expert (ADR-0066): a workgroup a range of rows, one lane an expert; each workgroup counts every pair and the pairs before its range in local memory (integer sums), the tiles of sixteen rows laid out by an ascending prefix over the experts, then each lane placing its pairs of the range in ascending (row, slot) order from the count before it, so the tile table, the sorted rows and every pair's place are a function of the routes alone.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj moe_group_e256_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] routes, s[6:7] tiles, s[8:9] slots, s[10:11] places, s12 rows, s13 tiles,
        // s[14:15] counts, s17 this workgroup, s24 its first row, s25 the row past its last
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_mov_b32 s17, ttmp9
        // v[1:4] the empty word, v7 this expert's word in local memory, its two counts zero
        v_mov_b32 v1, -1
        v_mov_b32 v2, -1
        v_mov_b32 v3, -1
        v_mov_b32 v4, -1
        v_lshlrev_b32 v7, 2, v0
        v_mov_b32 v19, 0
        ds_store_b32 v7, v19 offset:0
        ds_store_b32 v7, v19 offset:1024
        v_mov_b32 v19, 1
        s_wait_kmcnt 0x0
        s_mul_i32 s24, s17, 32
        s_add_u32 s25, s24, 32
        s_min_u32 s25, s25, s12
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // s26 the pairs, s27 the pairs before this workgroup's rows, s28 the walk's first pair
        s_lshl_b32 s26, s12, 3
        s_lshl_b32 s27, s24, 3
        s_mov_b32 s28, 0
.Lcount:
        v_add_nc_u32 v30, s28, v0
        v_mov_b32 v20, -1
        v_cmp_gt_u32 vcc_lo, s26, v30
        s_and_saveexec_b32 s29, vcc_lo
        v_lshrrev_b32 v28, 3, v30
        v_and_b32 v29, 7, v30
        v_lshlrev_b32 v29, 2, v29
        v_lshl_or_b32 v28, v28, 6, v29
        global_load_dword v20, v28, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        v_add_nc_u32 v31, 0x100, v30
        v_mov_b32 v21, -1
        v_cmp_gt_u32 vcc_lo, s26, v31
        s_and_saveexec_b32 s29, vcc_lo
        v_lshrrev_b32 v28, 3, v31
        v_and_b32 v29, 7, v31
        v_lshlrev_b32 v29, 2, v29
        v_lshl_or_b32 v28, v28, 6, v29
        global_load_dword v21, v28, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        v_add_nc_u32 v32, 0x200, v30
        v_mov_b32 v22, -1
        v_cmp_gt_u32 vcc_lo, s26, v32
        s_and_saveexec_b32 s29, vcc_lo
        v_lshrrev_b32 v28, 3, v32
        v_and_b32 v29, 7, v32
        v_lshlrev_b32 v29, 2, v29
        v_lshl_or_b32 v28, v28, 6, v29
        global_load_dword v22, v28, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        v_add_nc_u32 v33, 0x300, v30
        v_mov_b32 v23, -1
        v_cmp_gt_u32 vcc_lo, s26, v33
        s_and_saveexec_b32 s29, vcc_lo
        v_lshrrev_b32 v28, 3, v33
        v_and_b32 v29, 7, v33
        v_lshlrev_b32 v29, 2, v29
        v_lshl_or_b32 v28, v28, 6, v29
        global_load_dword v23, v28, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        v_add_nc_u32 v34, 0x400, v30
        v_mov_b32 v24, -1
        v_cmp_gt_u32 vcc_lo, s26, v34
        s_and_saveexec_b32 s29, vcc_lo
        v_lshrrev_b32 v28, 3, v34
        v_and_b32 v29, 7, v34
        v_lshlrev_b32 v29, 2, v29
        v_lshl_or_b32 v28, v28, 6, v29
        global_load_dword v24, v28, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        v_add_nc_u32 v35, 0x500, v30
        v_mov_b32 v25, -1
        v_cmp_gt_u32 vcc_lo, s26, v35
        s_and_saveexec_b32 s29, vcc_lo
        v_lshrrev_b32 v28, 3, v35
        v_and_b32 v29, 7, v35
        v_lshlrev_b32 v29, 2, v29
        v_lshl_or_b32 v28, v28, 6, v29
        global_load_dword v25, v28, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        v_add_nc_u32 v36, 0x600, v30
        v_mov_b32 v26, -1
        v_cmp_gt_u32 vcc_lo, s26, v36
        s_and_saveexec_b32 s29, vcc_lo
        v_lshrrev_b32 v28, 3, v36
        v_and_b32 v29, 7, v36
        v_lshlrev_b32 v29, 2, v29
        v_lshl_or_b32 v28, v28, 6, v29
        global_load_dword v26, v28, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        v_add_nc_u32 v37, 0x700, v30
        v_mov_b32 v27, -1
        v_cmp_gt_u32 vcc_lo, s26, v37
        s_and_saveexec_b32 s29, vcc_lo
        v_lshrrev_b32 v28, 3, v37
        v_and_b32 v29, 7, v37
        v_lshlrev_b32 v29, 2, v29
        v_lshl_or_b32 v28, v28, 6, v29
        global_load_dword v27, v28, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        s_wait_loadcnt 0x0
        v_cmp_gt_u32 vcc_lo, 256, v20
        s_and_saveexec_b32 s29, vcc_lo
        v_lshlrev_b32 v28, 2, v20
        ds_add_u32 v28, v19 offset:0
        v_cmp_gt_u32 vcc_lo, s27, v30
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_add_u32 v28, v19 offset:1024
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        v_cmp_gt_u32 vcc_lo, 256, v21
        s_and_saveexec_b32 s29, vcc_lo
        v_lshlrev_b32 v28, 2, v21
        ds_add_u32 v28, v19 offset:0
        v_cmp_gt_u32 vcc_lo, s27, v31
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_add_u32 v28, v19 offset:1024
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        v_cmp_gt_u32 vcc_lo, 256, v22
        s_and_saveexec_b32 s29, vcc_lo
        v_lshlrev_b32 v28, 2, v22
        ds_add_u32 v28, v19 offset:0
        v_cmp_gt_u32 vcc_lo, s27, v32
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_add_u32 v28, v19 offset:1024
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        v_cmp_gt_u32 vcc_lo, 256, v23
        s_and_saveexec_b32 s29, vcc_lo
        v_lshlrev_b32 v28, 2, v23
        ds_add_u32 v28, v19 offset:0
        v_cmp_gt_u32 vcc_lo, s27, v33
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_add_u32 v28, v19 offset:1024
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        v_cmp_gt_u32 vcc_lo, 256, v24
        s_and_saveexec_b32 s29, vcc_lo
        v_lshlrev_b32 v28, 2, v24
        ds_add_u32 v28, v19 offset:0
        v_cmp_gt_u32 vcc_lo, s27, v34
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_add_u32 v28, v19 offset:1024
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        v_cmp_gt_u32 vcc_lo, 256, v25
        s_and_saveexec_b32 s29, vcc_lo
        v_lshlrev_b32 v28, 2, v25
        ds_add_u32 v28, v19 offset:0
        v_cmp_gt_u32 vcc_lo, s27, v35
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_add_u32 v28, v19 offset:1024
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        v_cmp_gt_u32 vcc_lo, 256, v26
        s_and_saveexec_b32 s29, vcc_lo
        v_lshlrev_b32 v28, 2, v26
        ds_add_u32 v28, v19 offset:0
        v_cmp_gt_u32 vcc_lo, s27, v36
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_add_u32 v28, v19 offset:1024
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        v_cmp_gt_u32 vcc_lo, 256, v27
        s_and_saveexec_b32 s29, vcc_lo
        v_lshlrev_b32 v28, 2, v27
        ds_add_u32 v28, v19 offset:0
        v_cmp_gt_u32 vcc_lo, s27, v37
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_add_u32 v28, v19 offset:1024
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s29
        s_add_u32 s28, s28, 0x800
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s28, s26
        s_cbranch_scc1 .Lcount
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // v5 = this expert's pairs, v11 = its pairs before this workgroup's rows, v6 = its tiles
        ds_load_b32 v5, v7 offset:0
        ds_load_b32 v11, v7 offset:1024
        s_wait_dscnt 0x0
        v_add_nc_u32 v6, 15, v5
        v_lshrrev_b32 v6, 4, v6
        ds_store_b32 v7, v6 offset:2048
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // v8 = its first tile: the tiles of every expert below it, in ascending order; v16 = every tile
        v_mov_b32 v8, 0
        v_mov_b32 v16, 0
        v_mov_b32 v12, 0
        ds_load_b128 v[24:27], v12 offset:2048
        ds_load_b128 v[28:31], v12 offset:2064
        ds_load_b128 v[32:35], v12 offset:2080
        ds_load_b128 v[36:39], v12 offset:2096
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 0, v0
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 1, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 2, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 3, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 4, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 5, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 6, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 7, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 8, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 9, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 10, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 11, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 12, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 13, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 14, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 15, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:2112
        ds_load_b128 v[28:31], v12 offset:2128
        ds_load_b128 v[32:35], v12 offset:2144
        ds_load_b128 v[36:39], v12 offset:2160
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 16, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 17, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 18, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 19, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 20, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 21, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 22, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 23, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 24, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 25, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 26, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 27, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 28, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 29, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 30, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 31, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:2176
        ds_load_b128 v[28:31], v12 offset:2192
        ds_load_b128 v[32:35], v12 offset:2208
        ds_load_b128 v[36:39], v12 offset:2224
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 32, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 33, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 34, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 35, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 36, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 37, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 38, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 39, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 40, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 41, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 42, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 43, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 44, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 45, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 46, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 47, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:2240
        ds_load_b128 v[28:31], v12 offset:2256
        ds_load_b128 v[32:35], v12 offset:2272
        ds_load_b128 v[36:39], v12 offset:2288
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 48, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 49, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 50, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 51, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 52, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 53, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 54, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 55, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 56, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 57, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 58, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 59, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 60, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 61, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 62, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 63, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:2304
        ds_load_b128 v[28:31], v12 offset:2320
        ds_load_b128 v[32:35], v12 offset:2336
        ds_load_b128 v[36:39], v12 offset:2352
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 64, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 65, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 66, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 67, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 68, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 69, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 70, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 71, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 72, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 73, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 74, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 75, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 76, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 77, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 78, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 79, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:2368
        ds_load_b128 v[28:31], v12 offset:2384
        ds_load_b128 v[32:35], v12 offset:2400
        ds_load_b128 v[36:39], v12 offset:2416
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 80, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 81, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 82, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 83, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 84, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 85, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 86, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 87, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 88, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 89, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 90, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 91, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 92, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 93, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 94, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 95, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:2432
        ds_load_b128 v[28:31], v12 offset:2448
        ds_load_b128 v[32:35], v12 offset:2464
        ds_load_b128 v[36:39], v12 offset:2480
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 96, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 97, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 98, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 99, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 100, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 101, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 102, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 103, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 104, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 105, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 106, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 107, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 108, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 109, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 110, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 111, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:2496
        ds_load_b128 v[28:31], v12 offset:2512
        ds_load_b128 v[32:35], v12 offset:2528
        ds_load_b128 v[36:39], v12 offset:2544
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 112, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 113, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 114, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 115, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 116, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 117, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 118, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 119, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 120, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 121, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 122, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 123, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 124, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 125, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 126, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 127, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:2560
        ds_load_b128 v[28:31], v12 offset:2576
        ds_load_b128 v[32:35], v12 offset:2592
        ds_load_b128 v[36:39], v12 offset:2608
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 128, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 129, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 130, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 131, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 132, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 133, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 134, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 135, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 136, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 137, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 138, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 139, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 140, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 141, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 142, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 143, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:2624
        ds_load_b128 v[28:31], v12 offset:2640
        ds_load_b128 v[32:35], v12 offset:2656
        ds_load_b128 v[36:39], v12 offset:2672
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 144, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 145, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 146, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 147, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 148, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 149, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 150, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 151, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 152, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 153, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 154, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 155, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 156, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 157, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 158, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 159, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:2688
        ds_load_b128 v[28:31], v12 offset:2704
        ds_load_b128 v[32:35], v12 offset:2720
        ds_load_b128 v[36:39], v12 offset:2736
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 160, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 161, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 162, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 163, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 164, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 165, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 166, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 167, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 168, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 169, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 170, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 171, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 172, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 173, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 174, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 175, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:2752
        ds_load_b128 v[28:31], v12 offset:2768
        ds_load_b128 v[32:35], v12 offset:2784
        ds_load_b128 v[36:39], v12 offset:2800
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 176, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 177, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 178, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 179, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 180, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 181, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 182, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 183, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 184, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 185, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 186, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 187, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 188, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 189, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 190, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 191, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:2816
        ds_load_b128 v[28:31], v12 offset:2832
        ds_load_b128 v[32:35], v12 offset:2848
        ds_load_b128 v[36:39], v12 offset:2864
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 192, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 193, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 194, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 195, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 196, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 197, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 198, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 199, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 200, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 201, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 202, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 203, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 204, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 205, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 206, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 207, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:2880
        ds_load_b128 v[28:31], v12 offset:2896
        ds_load_b128 v[32:35], v12 offset:2912
        ds_load_b128 v[36:39], v12 offset:2928
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 208, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 209, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 210, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 211, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 212, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 213, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 214, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 215, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 216, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 217, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 218, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 219, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 220, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 221, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 222, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 223, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:2944
        ds_load_b128 v[28:31], v12 offset:2960
        ds_load_b128 v[32:35], v12 offset:2976
        ds_load_b128 v[36:39], v12 offset:2992
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 224, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 225, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 226, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 227, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 228, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 229, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 230, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 231, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 232, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 233, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 234, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 235, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 236, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 237, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 238, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 239, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        ds_load_b128 v[24:27], v12 offset:3008
        ds_load_b128 v[28:31], v12 offset:3024
        ds_load_b128 v[32:35], v12 offset:3040
        ds_load_b128 v[36:39], v12 offset:3056
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 240, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v24
        v_cmp_lt_u32_e64 s20, 241, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v25
        v_cmp_lt_u32_e64 s20, 242, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v26
        v_cmp_lt_u32_e64 s20, 243, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v27
        v_cmp_lt_u32_e64 s20, 244, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v28
        v_cmp_lt_u32_e64 s20, 245, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v29
        v_cmp_lt_u32_e64 s20, 246, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v30
        v_cmp_lt_u32_e64 s20, 247, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v31
        v_cmp_lt_u32_e64 s20, 248, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v32
        v_cmp_lt_u32_e64 s20, 249, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v33
        v_cmp_lt_u32_e64 s20, 250, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v34
        v_cmp_lt_u32_e64 s20, 251, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v35
        v_cmp_lt_u32_e64 s20, 252, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v36
        v_cmp_lt_u32_e64 s20, 253, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v37
        v_cmp_lt_u32_e64 s20, 254, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v38
        v_cmp_lt_u32_e64 s20, 255, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        v_add_nc_u32 v16, v16, v39
        // the first workgroup alone: the counts, the tile table and every padding row
        s_cmp_lg_u32 s17, 0
        s_cbranch_scc1 .Lplace_begin
        global_store_dword v7, v5, s[14:15]
        // its tiles named in the table
        v_mov_b32 v10, 0
        s_mov_b32 s21, exec_lo
.Ltiles:
        v_cmp_lt_u32 vcc_lo, v10, v6
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Ltiles_done
        v_add_nc_u32 v13, v8, v10
        v_lshlrev_b32 v13, 2, v13
        global_store_dword v13, v0, s[6:7]
        v_add_nc_u32 v10, 1, v10
        s_branch .Ltiles
.Ltiles_done:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // the table past the last tile empty
        v_add_nc_u32 v13, v16, v0
.Lpast_tiles:
        v_cmp_gt_u32 vcc_lo, s13, v13
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Lpast_tiles_done
        v_lshlrev_b32 v14, 2, v13
        global_store_dword v14, v1, s[6:7]
        v_add_nc_u32 v13, 0x100, v13
        s_branch .Lpast_tiles
.Lpast_tiles_done:
        s_mov_b32 exec_lo, s21
        // its tiles' rows past its pairs: padding rows
        v_lshlrev_b32 v12, 4, v8
        v_add_nc_u32 v13, v12, v5
        v_lshlrev_b32 v14, 4, v6
        v_add_nc_u32 v14, v12, v14
.Lpadding:
        v_cmp_lt_u32 vcc_lo, v13, v14
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Lpadding_done
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v1, s[8:9]
        v_add_nc_u32 v13, 1, v13
        s_branch .Lpadding
.Lpadding_done:
        s_mov_b32 exec_lo, s21
        // the rows past the last tile: padding, four a lane a store
        s_lshl_b32 s22, s13, 4
        v_lshlrev_b32 v13, 4, v16
        v_lshl_add_u32 v13, v0, 2, v13
.Lpast_rows:
        v_cmp_gt_u32 vcc_lo, s22, v13
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Lpast_rows_done
        v_lshlrev_b32 v15, 2, v13
        global_store_dwordx4 v15, v[1:4], s[8:9]
        v_add_nc_u32 v13, 0x400, v13
        s_branch .Lpast_rows
.Lpast_rows_done:
        s_mov_b32 exec_lo, s21
.Lplace_begin:
        // v10 = its first sorted row, v11 = its pairs placed before this workgroup's rows
        v_lshlrev_b32 v10, 4, v8
        s_mov_b32 s16, s24
        s_lshl_b32 s29, s24, 6
        s_wait_alu 0xfffe
        s_add_u32 s18, s4, s29
        s_addc_u32 s19, s5, 0
        s_sub_u32 s23, s25, s24
        s_wait_alu 0xfffe
        s_lshr_b32 s23, s23, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lplace_tail
.Lplace_block:
        s_load_dwordx8 s[40:47], s[18:19], 0x0
        s_load_dwordx8 s[48:55], s[18:19], 0x40
        s_load_dwordx8 s[56:63], s[18:19], 0x80
        s_load_dwordx8 s[64:71], s[18:19], 0xc0
        s_load_dwordx8 s[72:79], s[18:19], 0x100
        s_load_dwordx8 s[80:87], s[18:19], 0x140
        s_load_dwordx8 s[88:95], s[18:19], 0x180
        s_load_dwordx8 s[96:103], s[18:19], 0x1c0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s40, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s41, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s42, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s43, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s44, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s45, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s46, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s47, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b0_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 0
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b0_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s48, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s49, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s50, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s51, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s52, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s53, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s54, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s55, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b1_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b1_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s56, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s57, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s58, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s59, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s60, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s61, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s62, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s63, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b2_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 2
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b2_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s64, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s65, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s66, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s67, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s68, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s69, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s70, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s71, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b3_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 3
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b3_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s72, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s73, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s74, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s75, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s76, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s77, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s78, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s79, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b4_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b4_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s80, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s81, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s82, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s83, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s84, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s85, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s86, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s87, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b5_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 5
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b5_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s88, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s89, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s90, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s91, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s92, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s93, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s94, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s95, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b6_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 6
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b6_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s96, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s97, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s98, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s99, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s100, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s101, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s102, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s103, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b7_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 7
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b7_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        s_add_u32 s18, s18, 512
        s_addc_u32 s19, s19, 0
        s_add_u32 s16, s16, 8
        s_sub_u32 s23, s23, 1
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s23, 0
        s_cbranch_scc1 .Lplace_block
.Lplace_tail:
        s_cmp_lt_u32 s16, s25
        s_cbranch_scc0 .Lplace_done
.Lplace:
        s_load_dwordx8 s[40:47], s[18:19], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s40, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s41, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s42, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s43, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s44, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s45, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s46, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s47, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_t_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 0
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_t_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        s_add_u32 s18, s18, 64
        s_addc_u32 s19, s19, 0
        s_add_u32 s16, s16, 1
        s_cmp_lt_u32 s16, s25
        s_cbranch_scc1 .Lplace
.Lplace_done:
        s_endpgm
