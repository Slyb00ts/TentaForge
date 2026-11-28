// =============================================================================
// File: whisper_embed_gfx1201_v1.s
// Description: gfx1201 Whisper decoder input rows: the half-precision token embedding widened and the learned position row added, one row a single-wave workgroup.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj whisper_embed_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s14, s[0:1], 0x28
        s_wait_kmcnt 0x0
        s_lshl_b32 s15, ttmp9, 2
        s_load_dword s16, s[8:9], s15
        s_load_dword s17, s[10:11], s15
        s_wait_kmcnt 0x0
        // s16 token, s17 position, s14 d; the three rows
        s_mul_i32 s18, s16, s14
        s_lshl_b32 s18, s18, 1
        s_add_u32 s4, s4, s18
        s_addc_u32 s5, s5, 0
        s_mul_i32 s18, s17, s14
        s_lshl_b32 s18, s18, 2
        s_add_u32 s6, s6, s18
        s_addc_u32 s7, s7, 0
        s_mul_i32 s18, ttmp9, s14
        s_lshl_b32 s18, s18, 2
        s_add_u32 s12, s12, s18
        s_addc_u32 s13, s13, 0
        s_lshr_b32 s19, s14, 7
        v_lshlrev_b32 v1, 3, v0
        v_lshlrev_b32 v2, 4, v0
        s_cmp_le_u32 s19, 0
        s_cbranch_scc1 .Ldone_0
        global_load_dwordx2 v[4:5], v1, s[4:5] offset:0
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:0
        s_wait_loadcnt 0x0
        v_cvt_f32_f16_e32 v12, v4
        v_lshrrev_b32 v4, 16, v4
        v_cvt_f32_f16_e32 v13, v4
        v_cvt_f32_f16_e32 v14, v5
        v_lshrrev_b32 v5, 16, v5
        v_cvt_f32_f16_e32 v15, v5
        v_add_f32 v12, v12, v8
        v_add_f32 v13, v13, v9
        v_add_f32 v14, v14, v10
        v_add_f32 v15, v15, v11
        global_store_dwordx4 v2, v[12:15], s[12:13] offset:0
        s_cmp_le_u32 s19, 1
        s_cbranch_scc1 .Ldone_1
        global_load_dwordx2 v[4:5], v1, s[4:5] offset:256
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:512
        s_wait_loadcnt 0x0
        v_cvt_f32_f16_e32 v12, v4
        v_lshrrev_b32 v4, 16, v4
        v_cvt_f32_f16_e32 v13, v4
        v_cvt_f32_f16_e32 v14, v5
        v_lshrrev_b32 v5, 16, v5
        v_cvt_f32_f16_e32 v15, v5
        v_add_f32 v12, v12, v8
        v_add_f32 v13, v13, v9
        v_add_f32 v14, v14, v10
        v_add_f32 v15, v15, v11
        global_store_dwordx4 v2, v[12:15], s[12:13] offset:512
        s_cmp_le_u32 s19, 2
        s_cbranch_scc1 .Ldone_2
        global_load_dwordx2 v[4:5], v1, s[4:5] offset:512
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:1024
        s_wait_loadcnt 0x0
        v_cvt_f32_f16_e32 v12, v4
        v_lshrrev_b32 v4, 16, v4
        v_cvt_f32_f16_e32 v13, v4
        v_cvt_f32_f16_e32 v14, v5
        v_lshrrev_b32 v5, 16, v5
        v_cvt_f32_f16_e32 v15, v5
        v_add_f32 v12, v12, v8
        v_add_f32 v13, v13, v9
        v_add_f32 v14, v14, v10
        v_add_f32 v15, v15, v11
        global_store_dwordx4 v2, v[12:15], s[12:13] offset:1024
        s_cmp_le_u32 s19, 3
        s_cbranch_scc1 .Ldone_3
        global_load_dwordx2 v[4:5], v1, s[4:5] offset:768
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:1536
        s_wait_loadcnt 0x0
        v_cvt_f32_f16_e32 v12, v4
        v_lshrrev_b32 v4, 16, v4
        v_cvt_f32_f16_e32 v13, v4
        v_cvt_f32_f16_e32 v14, v5
        v_lshrrev_b32 v5, 16, v5
        v_cvt_f32_f16_e32 v15, v5
        v_add_f32 v12, v12, v8
        v_add_f32 v13, v13, v9
        v_add_f32 v14, v14, v10
        v_add_f32 v15, v15, v11
        global_store_dwordx4 v2, v[12:15], s[12:13] offset:1536
        s_cmp_le_u32 s19, 4
        s_cbranch_scc1 .Ldone_4
        global_load_dwordx2 v[4:5], v1, s[4:5] offset:1024
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:2048
        s_wait_loadcnt 0x0
        v_cvt_f32_f16_e32 v12, v4
        v_lshrrev_b32 v4, 16, v4
        v_cvt_f32_f16_e32 v13, v4
        v_cvt_f32_f16_e32 v14, v5
        v_lshrrev_b32 v5, 16, v5
        v_cvt_f32_f16_e32 v15, v5
        v_add_f32 v12, v12, v8
        v_add_f32 v13, v13, v9
        v_add_f32 v14, v14, v10
        v_add_f32 v15, v15, v11
        global_store_dwordx4 v2, v[12:15], s[12:13] offset:2048
        s_cmp_le_u32 s19, 5
        s_cbranch_scc1 .Ldone_5
        global_load_dwordx2 v[4:5], v1, s[4:5] offset:1280
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:2560
        s_wait_loadcnt 0x0
        v_cvt_f32_f16_e32 v12, v4
        v_lshrrev_b32 v4, 16, v4
        v_cvt_f32_f16_e32 v13, v4
        v_cvt_f32_f16_e32 v14, v5
        v_lshrrev_b32 v5, 16, v5
        v_cvt_f32_f16_e32 v15, v5
        v_add_f32 v12, v12, v8
        v_add_f32 v13, v13, v9
        v_add_f32 v14, v14, v10
        v_add_f32 v15, v15, v11
        global_store_dwordx4 v2, v[12:15], s[12:13] offset:2560
        s_cmp_le_u32 s19, 6
        s_cbranch_scc1 .Ldone_6
        global_load_dwordx2 v[4:5], v1, s[4:5] offset:1536
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:3072
        s_wait_loadcnt 0x0
        v_cvt_f32_f16_e32 v12, v4
        v_lshrrev_b32 v4, 16, v4
        v_cvt_f32_f16_e32 v13, v4
        v_cvt_f32_f16_e32 v14, v5
        v_lshrrev_b32 v5, 16, v5
        v_cvt_f32_f16_e32 v15, v5
        v_add_f32 v12, v12, v8
        v_add_f32 v13, v13, v9
        v_add_f32 v14, v14, v10
        v_add_f32 v15, v15, v11
        global_store_dwordx4 v2, v[12:15], s[12:13] offset:3072
        s_cmp_le_u32 s19, 7
        s_cbranch_scc1 .Ldone_7
        global_load_dwordx2 v[4:5], v1, s[4:5] offset:1792
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:3584
        s_wait_loadcnt 0x0
        v_cvt_f32_f16_e32 v12, v4
        v_lshrrev_b32 v4, 16, v4
        v_cvt_f32_f16_e32 v13, v4
        v_cvt_f32_f16_e32 v14, v5
        v_lshrrev_b32 v5, 16, v5
        v_cvt_f32_f16_e32 v15, v5
        v_add_f32 v12, v12, v8
        v_add_f32 v13, v13, v9
        v_add_f32 v14, v14, v10
        v_add_f32 v15, v15, v11
        global_store_dwordx4 v2, v[12:15], s[12:13] offset:3584
        s_cmp_le_u32 s19, 8
        s_cbranch_scc1 .Ldone_8
        global_load_dwordx2 v[4:5], v1, s[4:5] offset:2048
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:4096
        s_wait_loadcnt 0x0
        v_cvt_f32_f16_e32 v12, v4
        v_lshrrev_b32 v4, 16, v4
        v_cvt_f32_f16_e32 v13, v4
        v_cvt_f32_f16_e32 v14, v5
        v_lshrrev_b32 v5, 16, v5
        v_cvt_f32_f16_e32 v15, v5
        v_add_f32 v12, v12, v8
        v_add_f32 v13, v13, v9
        v_add_f32 v14, v14, v10
        v_add_f32 v15, v15, v11
        global_store_dwordx4 v2, v[12:15], s[12:13] offset:4096
        s_cmp_le_u32 s19, 9
        s_cbranch_scc1 .Ldone_9
        global_load_dwordx2 v[4:5], v1, s[4:5] offset:2304
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:4608
        s_wait_loadcnt 0x0
        v_cvt_f32_f16_e32 v12, v4
        v_lshrrev_b32 v4, 16, v4
        v_cvt_f32_f16_e32 v13, v4
        v_cvt_f32_f16_e32 v14, v5
        v_lshrrev_b32 v5, 16, v5
        v_cvt_f32_f16_e32 v15, v5
        v_add_f32 v12, v12, v8
        v_add_f32 v13, v13, v9
        v_add_f32 v14, v14, v10
        v_add_f32 v15, v15, v11
        global_store_dwordx4 v2, v[12:15], s[12:13] offset:4608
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
