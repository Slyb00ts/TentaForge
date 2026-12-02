// =============================================================================
// File: gemma4_kv_write_gfx1201_v1.s
// Description: Project-owned gfx1201 key/value write of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a row, its binary32 keys and values rounded to half precision (v_cvt_f16_f32, to nearest even) and stored at the layer's place in the paged pool (blocks of 16 positions through the row's seat's own table row, its address and position from the row table); denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_kv_write_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] keys, s[6:7] values, s[8:9] key pool, s[10:11] value pool, s[14:15] rows
        // s16 row bytes, s17 place offset, s18 width
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x30
        s_wait_kmcnt 0x0
        // s[12:13] the row's seat's table row, s22 its first entry (0), s23 the position
        s_lshl_b32 s21, ttmp9, 4
        s_load_dwordx4 s[36:39], s[14:15], s21
        s_wait_kmcnt 0x0
        s_mov_b32 s12, s36
        s_mov_b32 s13, s37
        s_mov_b32 s22, 0
        s_mov_b32 s23, s38
        s_lshr_b32 s24, s23, 4
        s_add_u32 s24, s24, s22
        s_lshl_b32 s24, s24, 2
        s_load_dword s25, s[12:13], s24
        s_wait_kmcnt 0x0
        // s25 the pool row; s[26:27] its bytes plus the place's
        s_and_b32 s24, s23, 15
        s_lshl_b32 s25, s25, 4
        s_or_b32 s25, s25, s24
        s_mul_i32 s26, s25, s16
        s_mul_hi_u32 s27, s25, s16
        s_lshl_b32 s24, s17, 1
        s_add_u32 s26, s26, s24
        s_addc_u32 s27, s27, 0
        s_add_u32 s28, s8, s26
        s_addc_u32 s29, s9, s27
        s_add_u32 s30, s10, s26
        s_addc_u32 s31, s11, s27
        // s32 the row's first input byte
        s_mul_i32 s32, ttmp9, s18
        s_lshl_b32 s32, s32, 2
        v_add_nc_u32 v1, 0, v0
        v_cmp_gt_u32 vcc_lo, s18, v1
        s_and_saveexec_b32 s33, vcc_lo
        s_cbranch_execz .Lw_done0
        v_lshlrev_b32 v2, 2, v1
        v_add_nc_u32 v2, s32, v2
        global_load_dword v3, v2, s[4:5]
        global_load_dword v4, v2, s[6:7]
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v3, v3
        v_cvt_f16_f32 v4, v4
        v_lshlrev_b32 v5, 1, v1
        global_store_short v5, v3, s[28:29]
        global_store_short v5, v4, s[30:31]
.Lw_done0:
        s_mov_b32 exec_lo, s33
        v_add_nc_u32 v1, 256, v0
        v_cmp_gt_u32 vcc_lo, s18, v1
        s_and_saveexec_b32 s33, vcc_lo
        s_cbranch_execz .Lw_done1
        v_lshlrev_b32 v2, 2, v1
        v_add_nc_u32 v2, s32, v2
        global_load_dword v3, v2, s[4:5]
        global_load_dword v4, v2, s[6:7]
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v3, v3
        v_cvt_f16_f32 v4, v4
        v_lshlrev_b32 v5, 1, v1
        global_store_short v5, v3, s[28:29]
        global_store_short v5, v4, s[30:31]
.Lw_done1:
        s_mov_b32 exec_lo, s33
        v_add_nc_u32 v1, 512, v0
        v_cmp_gt_u32 vcc_lo, s18, v1
        s_and_saveexec_b32 s33, vcc_lo
        s_cbranch_execz .Lw_done2
        v_lshlrev_b32 v2, 2, v1
        v_add_nc_u32 v2, s32, v2
        global_load_dword v3, v2, s[4:5]
        global_load_dword v4, v2, s[6:7]
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v3, v3
        v_cvt_f16_f32 v4, v4
        v_lshlrev_b32 v5, 1, v1
        global_store_short v5, v3, s[28:29]
        global_store_short v5, v4, s[30:31]
.Lw_done2:
        s_mov_b32 exec_lo, s33
        v_add_nc_u32 v1, 768, v0
        v_cmp_gt_u32 vcc_lo, s18, v1
        s_and_saveexec_b32 s33, vcc_lo
        s_cbranch_execz .Lw_done3
        v_lshlrev_b32 v2, 2, v1
        v_add_nc_u32 v2, s32, v2
        global_load_dword v3, v2, s[4:5]
        global_load_dword v4, v2, s[6:7]
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v3, v3
        v_cvt_f16_f32 v4, v4
        v_lshlrev_b32 v5, 1, v1
        global_store_short v5, v3, s[28:29]
        global_store_short v5, v4, s[30:31]
.Lw_done3:
        s_mov_b32 exec_lo, s33
        s_endpgm
