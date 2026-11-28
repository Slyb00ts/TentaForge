// =============================================================================
// File: whisper_kv_store_gfx1201_v1.s
// Description: gfx1201 Whisper key and value store: one f32 row of each rounded to half precision into a seat's cache at the row's position, one row a single-wave workgroup.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj whisper_kv_store_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx2 s[16:17], s[0:1], 0x30
        s_wait_kmcnt 0x0
        s_lshl_b32 s18, ttmp9, 2
        s_load_dword s19, s[12:13], s18
        s_load_dword s20, s[14:15], s18
        s_wait_kmcnt 0x0
        // s19 seat, s20 position, s16 d, s17 seat stride
        s_mul_i32 s21, ttmp9, s16
        s_lshl_b32 s21, s21, 2
        s_add_u32 s4, s4, s21
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s21
        s_addc_u32 s7, s7, 0
        s_mul_i32 s21, s19, s17
        s_mul_i32 s22, s20, s16
        s_add_u32 s21, s21, s22
        s_lshl_b32 s21, s21, 1
        s_add_u32 s8, s8, s21
        s_addc_u32 s9, s9, 0
        s_add_u32 s10, s10, s21
        s_addc_u32 s11, s11, 0
        s_lshr_b32 s23, s16, 7
        v_lshlrev_b32 v1, 4, v0
        v_lshlrev_b32 v2, 3, v0
        s_cmp_le_u32 s23, 0
        s_cbranch_scc1 .Ldone_0
        global_load_dwordx4 v[4:7], v1, s[4:5] offset:0
        global_load_dwordx4 v[8:11], v1, s[6:7] offset:0
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v4, v4
        v_cvt_f16_f32 v5, v5
        v_cvt_f16_f32 v6, v6
        v_cvt_f16_f32 v7, v7
        v_cvt_f16_f32 v8, v8
        v_cvt_f16_f32 v9, v9
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v11, v11
        v_pack_b32_f16 v12, v4, v5
        v_pack_b32_f16 v13, v6, v7
        v_pack_b32_f16 v14, v8, v9
        v_pack_b32_f16 v15, v10, v11
        global_store_dwordx2 v2, v[12:13], s[8:9] offset:0
        global_store_dwordx2 v2, v[14:15], s[10:11] offset:0
        s_cmp_le_u32 s23, 1
        s_cbranch_scc1 .Ldone_1
        global_load_dwordx4 v[4:7], v1, s[4:5] offset:512
        global_load_dwordx4 v[8:11], v1, s[6:7] offset:512
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v4, v4
        v_cvt_f16_f32 v5, v5
        v_cvt_f16_f32 v6, v6
        v_cvt_f16_f32 v7, v7
        v_cvt_f16_f32 v8, v8
        v_cvt_f16_f32 v9, v9
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v11, v11
        v_pack_b32_f16 v12, v4, v5
        v_pack_b32_f16 v13, v6, v7
        v_pack_b32_f16 v14, v8, v9
        v_pack_b32_f16 v15, v10, v11
        global_store_dwordx2 v2, v[12:13], s[8:9] offset:256
        global_store_dwordx2 v2, v[14:15], s[10:11] offset:256
        s_cmp_le_u32 s23, 2
        s_cbranch_scc1 .Ldone_2
        global_load_dwordx4 v[4:7], v1, s[4:5] offset:1024
        global_load_dwordx4 v[8:11], v1, s[6:7] offset:1024
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v4, v4
        v_cvt_f16_f32 v5, v5
        v_cvt_f16_f32 v6, v6
        v_cvt_f16_f32 v7, v7
        v_cvt_f16_f32 v8, v8
        v_cvt_f16_f32 v9, v9
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v11, v11
        v_pack_b32_f16 v12, v4, v5
        v_pack_b32_f16 v13, v6, v7
        v_pack_b32_f16 v14, v8, v9
        v_pack_b32_f16 v15, v10, v11
        global_store_dwordx2 v2, v[12:13], s[8:9] offset:512
        global_store_dwordx2 v2, v[14:15], s[10:11] offset:512
        s_cmp_le_u32 s23, 3
        s_cbranch_scc1 .Ldone_3
        global_load_dwordx4 v[4:7], v1, s[4:5] offset:1536
        global_load_dwordx4 v[8:11], v1, s[6:7] offset:1536
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v4, v4
        v_cvt_f16_f32 v5, v5
        v_cvt_f16_f32 v6, v6
        v_cvt_f16_f32 v7, v7
        v_cvt_f16_f32 v8, v8
        v_cvt_f16_f32 v9, v9
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v11, v11
        v_pack_b32_f16 v12, v4, v5
        v_pack_b32_f16 v13, v6, v7
        v_pack_b32_f16 v14, v8, v9
        v_pack_b32_f16 v15, v10, v11
        global_store_dwordx2 v2, v[12:13], s[8:9] offset:768
        global_store_dwordx2 v2, v[14:15], s[10:11] offset:768
        s_cmp_le_u32 s23, 4
        s_cbranch_scc1 .Ldone_4
        global_load_dwordx4 v[4:7], v1, s[4:5] offset:2048
        global_load_dwordx4 v[8:11], v1, s[6:7] offset:2048
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v4, v4
        v_cvt_f16_f32 v5, v5
        v_cvt_f16_f32 v6, v6
        v_cvt_f16_f32 v7, v7
        v_cvt_f16_f32 v8, v8
        v_cvt_f16_f32 v9, v9
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v11, v11
        v_pack_b32_f16 v12, v4, v5
        v_pack_b32_f16 v13, v6, v7
        v_pack_b32_f16 v14, v8, v9
        v_pack_b32_f16 v15, v10, v11
        global_store_dwordx2 v2, v[12:13], s[8:9] offset:1024
        global_store_dwordx2 v2, v[14:15], s[10:11] offset:1024
        s_cmp_le_u32 s23, 5
        s_cbranch_scc1 .Ldone_5
        global_load_dwordx4 v[4:7], v1, s[4:5] offset:2560
        global_load_dwordx4 v[8:11], v1, s[6:7] offset:2560
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v4, v4
        v_cvt_f16_f32 v5, v5
        v_cvt_f16_f32 v6, v6
        v_cvt_f16_f32 v7, v7
        v_cvt_f16_f32 v8, v8
        v_cvt_f16_f32 v9, v9
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v11, v11
        v_pack_b32_f16 v12, v4, v5
        v_pack_b32_f16 v13, v6, v7
        v_pack_b32_f16 v14, v8, v9
        v_pack_b32_f16 v15, v10, v11
        global_store_dwordx2 v2, v[12:13], s[8:9] offset:1280
        global_store_dwordx2 v2, v[14:15], s[10:11] offset:1280
        s_cmp_le_u32 s23, 6
        s_cbranch_scc1 .Ldone_6
        global_load_dwordx4 v[4:7], v1, s[4:5] offset:3072
        global_load_dwordx4 v[8:11], v1, s[6:7] offset:3072
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v4, v4
        v_cvt_f16_f32 v5, v5
        v_cvt_f16_f32 v6, v6
        v_cvt_f16_f32 v7, v7
        v_cvt_f16_f32 v8, v8
        v_cvt_f16_f32 v9, v9
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v11, v11
        v_pack_b32_f16 v12, v4, v5
        v_pack_b32_f16 v13, v6, v7
        v_pack_b32_f16 v14, v8, v9
        v_pack_b32_f16 v15, v10, v11
        global_store_dwordx2 v2, v[12:13], s[8:9] offset:1536
        global_store_dwordx2 v2, v[14:15], s[10:11] offset:1536
        s_cmp_le_u32 s23, 7
        s_cbranch_scc1 .Ldone_7
        global_load_dwordx4 v[4:7], v1, s[4:5] offset:3584
        global_load_dwordx4 v[8:11], v1, s[6:7] offset:3584
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v4, v4
        v_cvt_f16_f32 v5, v5
        v_cvt_f16_f32 v6, v6
        v_cvt_f16_f32 v7, v7
        v_cvt_f16_f32 v8, v8
        v_cvt_f16_f32 v9, v9
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v11, v11
        v_pack_b32_f16 v12, v4, v5
        v_pack_b32_f16 v13, v6, v7
        v_pack_b32_f16 v14, v8, v9
        v_pack_b32_f16 v15, v10, v11
        global_store_dwordx2 v2, v[12:13], s[8:9] offset:1792
        global_store_dwordx2 v2, v[14:15], s[10:11] offset:1792
        s_cmp_le_u32 s23, 8
        s_cbranch_scc1 .Ldone_8
        global_load_dwordx4 v[4:7], v1, s[4:5] offset:4096
        global_load_dwordx4 v[8:11], v1, s[6:7] offset:4096
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v4, v4
        v_cvt_f16_f32 v5, v5
        v_cvt_f16_f32 v6, v6
        v_cvt_f16_f32 v7, v7
        v_cvt_f16_f32 v8, v8
        v_cvt_f16_f32 v9, v9
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v11, v11
        v_pack_b32_f16 v12, v4, v5
        v_pack_b32_f16 v13, v6, v7
        v_pack_b32_f16 v14, v8, v9
        v_pack_b32_f16 v15, v10, v11
        global_store_dwordx2 v2, v[12:13], s[8:9] offset:2048
        global_store_dwordx2 v2, v[14:15], s[10:11] offset:2048
        s_cmp_le_u32 s23, 9
        s_cbranch_scc1 .Ldone_9
        global_load_dwordx4 v[4:7], v1, s[4:5] offset:4608
        global_load_dwordx4 v[8:11], v1, s[6:7] offset:4608
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v4, v4
        v_cvt_f16_f32 v5, v5
        v_cvt_f16_f32 v6, v6
        v_cvt_f16_f32 v7, v7
        v_cvt_f16_f32 v8, v8
        v_cvt_f16_f32 v9, v9
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v11, v11
        v_pack_b32_f16 v12, v4, v5
        v_pack_b32_f16 v13, v6, v7
        v_pack_b32_f16 v14, v8, v9
        v_pack_b32_f16 v15, v10, v11
        global_store_dwordx2 v2, v[12:13], s[8:9] offset:2304
        global_store_dwordx2 v2, v[14:15], s[10:11] offset:2304
.Ldone_0:
.Ldone_1:
.Ldone_2:
.Ldone_3:
.Ldone_4:
.Ldone_5:
.Ldone_6:
.Ldone_7:
.Ldone_8:
.Ldone_9:
        s_endpgm
