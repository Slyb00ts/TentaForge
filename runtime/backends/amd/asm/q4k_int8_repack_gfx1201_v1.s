// =============================================================================
// File: q4k_int8_repack_gfx1201_v1.s
// Description: Muse Glimmer one-run Q4_K to compact codes and binary32 factor pairs in physical order.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4k_int8_repack_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_mov_b32 s12, ttmp9
        s_lshl_b32 s12, s12, 6
        v_add_u32 v1, s12, v0
        s_wait_kmcnt 0x0
        v_cmp_gt_u32 vcc_lo, s10, v1
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_mul_lo_u32 v2, 144, v1
        global_load_dwordx3 v[4:6], v2, s[6:7]
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v2, s[6:7] offset:32
        global_load_dwordx4 v[16:19], v2, s[6:7] offset:48
        global_load_dwordx4 v[20:23], v2, s[6:7] offset:64
        global_load_dwordx4 v[24:27], v2, s[6:7] offset:80
        global_load_dwordx4 v[28:31], v2, s[6:7] offset:96
        global_load_dwordx4 v[32:35], v2, s[6:7] offset:112
        global_load_dwordx4 v[36:39], v2, s[6:7] offset:128
        v_lshlrev_b32 v3, 7, v1
        v_lshlrev_b32 v1, 3, v1
        s_wait_loadcnt 0x0
        v_lshrrev_b32 v7, 16, v4
        v_cvt_f32_f16 v4, v4
        v_cvt_f32_f16 v7, v7
        v_and_b32 v5, 63, v5
        v_and_b32 v6, 63, v6
        v_cvt_f32_u32 v5, v5
        v_cvt_f32_u32 v6, v6
        v_mul_f32 v4, v4, v5
        v_mul_f32 v5, v7, v6
        v_xor_b32 v5, 0x80000000, v5
        global_store_dwordx2 v1, v[4:5], s[8:9]
        global_store_dwordx2 v3, v[8:9], s[4:5] offset:0
        global_store_dwordx2 v3, v[12:13], s[4:5] offset:8
        global_store_dwordx2 v3, v[16:17], s[4:5] offset:16
        global_store_dwordx2 v3, v[20:21], s[4:5] offset:24
        global_store_dwordx2 v3, v[24:25], s[4:5] offset:32
        global_store_dwordx2 v3, v[28:29], s[4:5] offset:40
        global_store_dwordx2 v3, v[32:33], s[4:5] offset:48
        global_store_dwordx2 v3, v[36:37], s[4:5] offset:56
        global_store_dwordx2 v3, v[10:11], s[4:5] offset:64
        global_store_dwordx2 v3, v[14:15], s[4:5] offset:72
        global_store_dwordx2 v3, v[18:19], s[4:5] offset:80
        global_store_dwordx2 v3, v[22:23], s[4:5] offset:88
        global_store_dwordx2 v3, v[26:27], s[4:5] offset:96
        global_store_dwordx2 v3, v[30:31], s[4:5] offset:104
        global_store_dwordx2 v3, v[34:35], s[4:5] offset:112
        global_store_dwordx2 v3, v[38:39], s[4:5] offset:120
        s_wait_storecnt 0x0
        s_endpgm
