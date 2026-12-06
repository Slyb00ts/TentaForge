// =============================================================================
// File: gemma4_interleave_gfx1201_v1.s
// Description: Project-owned gfx1201 copy of a Q4_0 or Q6_K plane into the interleaved layout (rows in groups of 32 whose 256-value steps lie together) or as it lies: one workgroup a row, one lane a step moved by loads and stores alone, a 144-byte step as nine 16-byte quads and any other as runs of halfwords.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_interleave_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] destination, s[6:7] source, s8 steps a row, s9 the mode (0 as it lies), s16 a step's bytes
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        s_load_dword s16, s[0:1], 0x18
        s_wait_kmcnt 0x0
        // s10 the row; s11 its first step in the source; s12 its first step in the destination, s14 the steps
        // between two of its steps there
        s_mov_b32 s10, ttmp9
        s_mul_i32 s11, s10, s8
        s_mov_b32 s12, s11
        s_mov_b32 s14, 1
        s_cmp_eq_u32 s9, 0
        s_cbranch_scc1 .Li_placed
        s_lshr_b32 s12, s10, 5
        s_mul_i32 s12, s12, s8
        s_lshl_b32 s12, s12, 5
        s_and_b32 s13, s10, 31
        s_add_u32 s12, s12, s13
        s_mov_b32 s14, 32
.Li_placed:
        // v1 the lane's step
        v_mov_b32 v1, v0
.Li_step:
        v_cmp_gt_u32 vcc_lo, s8, v1
        s_and_saveexec_b32 s15, vcc_lo
        s_cbranch_execz .Li_end
        // v2 the step's source bytes, v3 its destination bytes
        v_add_nc_u32 v2, s11, v1
        v_mul_u32_u24 v2, s16, v2
        v_mul_u32_u24 v3, s14, v1
        v_add_nc_u32 v3, s12, v3
        v_mul_u32_u24 v3, s16, v3
        s_cmp_eq_u32 s16, 144
        s_cbranch_scc0 .Li_halfwords
        global_load_dwordx4 v[4:7], v2, s[6:7] offset:0
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v2, s[6:7] offset:32
        global_load_dwordx4 v[16:19], v2, s[6:7] offset:48
        global_load_dwordx4 v[20:23], v2, s[6:7] offset:64
        global_load_dwordx4 v[24:27], v2, s[6:7] offset:80
        global_load_dwordx4 v[28:31], v2, s[6:7] offset:96
        global_load_dwordx4 v[32:35], v2, s[6:7] offset:112
        global_load_dwordx4 v[36:39], v2, s[6:7] offset:128
        s_wait_loadcnt 0x0
        global_store_dwordx4 v3, v[4:7], s[4:5] offset:0
        global_store_dwordx4 v3, v[8:11], s[4:5] offset:16
        global_store_dwordx4 v3, v[12:15], s[4:5] offset:32
        global_store_dwordx4 v3, v[16:19], s[4:5] offset:48
        global_store_dwordx4 v3, v[20:23], s[4:5] offset:64
        global_store_dwordx4 v3, v[24:27], s[4:5] offset:80
        global_store_dwordx4 v3, v[28:31], s[4:5] offset:96
        global_store_dwordx4 v3, v[32:35], s[4:5] offset:112
        global_store_dwordx4 v3, v[36:39], s[4:5] offset:128
        s_branch .Li_next
        // another step's width: runs of halfwords, s17 the bytes moved so far
.Li_halfwords:
        s_mov_b32 s17, 0
.Li_run:
        global_load_u16 v4, v2, s[6:7] offset:0
        global_load_u16 v5, v2, s[6:7] offset:2
        global_load_u16 v6, v2, s[6:7] offset:4
        global_load_u16 v7, v2, s[6:7] offset:6
        global_load_u16 v8, v2, s[6:7] offset:8
        global_load_u16 v9, v2, s[6:7] offset:10
        global_load_u16 v10, v2, s[6:7] offset:12
        global_load_u16 v11, v2, s[6:7] offset:14
        global_load_u16 v12, v2, s[6:7] offset:16
        global_load_u16 v13, v2, s[6:7] offset:18
        global_load_u16 v14, v2, s[6:7] offset:20
        global_load_u16 v15, v2, s[6:7] offset:22
        global_load_u16 v16, v2, s[6:7] offset:24
        global_load_u16 v17, v2, s[6:7] offset:26
        global_load_u16 v18, v2, s[6:7] offset:28
        s_wait_loadcnt 0x0
        global_store_short v3, v4, s[4:5] offset:0
        global_store_short v3, v5, s[4:5] offset:2
        global_store_short v3, v6, s[4:5] offset:4
        global_store_short v3, v7, s[4:5] offset:6
        global_store_short v3, v8, s[4:5] offset:8
        global_store_short v3, v9, s[4:5] offset:10
        global_store_short v3, v10, s[4:5] offset:12
        global_store_short v3, v11, s[4:5] offset:14
        global_store_short v3, v12, s[4:5] offset:16
        global_store_short v3, v13, s[4:5] offset:18
        global_store_short v3, v14, s[4:5] offset:20
        global_store_short v3, v15, s[4:5] offset:22
        global_store_short v3, v16, s[4:5] offset:24
        global_store_short v3, v17, s[4:5] offset:26
        global_store_short v3, v18, s[4:5] offset:28
        v_add_nc_u32 v2, 30, v2
        v_add_nc_u32 v3, 30, v3
        s_add_u32 s17, s17, 30
        s_cmp_lt_u32 s17, s16
        s_cbranch_scc1 .Li_run
.Li_next:
        s_mov_b32 exec_lo, s15
        v_add_nc_u32 v1, 64, v1
        s_branch .Li_step
.Li_end:
        s_endpgm
