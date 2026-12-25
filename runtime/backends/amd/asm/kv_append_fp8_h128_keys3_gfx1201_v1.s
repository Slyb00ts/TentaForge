// =============================================================================
// File: kv_append_fp8_h128_keys3_gfx1201_v1.s
// Description: Project-owned gfx1201 batched append of the dense engine's FP8 E4M3 key and value cache over one card's share of a tensor-parallel group's key heads (ADR-0050 amendment of 2026-11-27): a cache row of 3 key heads of 128, 4 waves a position, each the arithmetic of the whole model's append for its head.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj kv_append_fp8_h128_keys3_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] keys, s[6:7] values, s[8:9] key source, s[10:11] value source,
        // s12 first position, s[16:17] the block row
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_load_dwordx2 s[16:17], s[0:1], 0x28
        s_load_dwordx4 s[60:63], s[0:1], 0x30
        s_wait_kmcnt 0x0
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s20, ttmp9
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s96, 1, s62
        s_sub_u32 s96, s96, 1
        s_and_b32 s97, ttmp9, s96
        s_lshr_b32 s20, ttmp9, s62
        s_cmp_lt_u32 s97, s63
        s_cbranch_scc1 .Lrow
        s_endpgm
.Lrow:
        s_lshl_b32 s97, s97, 7
        s_add_u32 s60, s60, s97
        s_addc_u32 s61, s61, 0
        s_load_dwordx16 s[64:79], s[60:61], 0x0
        s_load_dwordx16 s[80:95], s[60:61], 0x40
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s8, s8, s64
        s_addc_u32 s9, s9, s65
        s_add_u32 s10, s10, s66
        s_addc_u32 s11, s11, s67
        s_add_u32 s16, s16, s68
        s_addc_u32 s17, s17, s69
        s_add_u32 s12, s12, s70
.Lunfolded:
        // this wave's key head s21 and position s14
        s_and_b32 s21, s20, 3
        s_lshr_b32 s14, s20, 2
        // a wave past the share's key heads writes nothing
        s_cmp_lt_u32 s21, 3
        s_cbranch_scc1 .Lhead
        s_endpgm
.Lhead:
        // the source: 128 elements a wave, four a lane, a row of the key heads a position
        v_lshlrev_b32 v1, 4, v0
        s_mul_i32 s22, s14, 1536
        s_lshl_b32 s15, s21, 9
        s_add_u32 s22, s22, s15
        s_add_u32 s14, s12, s14
        v_add_u32 v1, s22, v1
        global_load_dwordx4 v[2:5], v1, s[8:9]
        global_load_dwordx4 v[6:9], v1, s[10:11]
        // the block the position lives in, and its place there
        s_lshr_b32 s15, s14, 4
        s_lshl_b32 s15, s15, 2
        s_load_dword s18, s[16:17], s15
        s_and_b32 s19, s14, 15
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        // s23 the key block, s24 the value block, in bytes
        s_mul_i32 s23, s18, 6336
        s_mul_i32 s24, s18, 6144
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // an element that is no finite number becomes a NaN: x + 0 * x
        v_mul_f32 v14, 0, v2
        v_add_f32 v2, v14, v2
        v_mul_f32 v14, 0, v3
        v_add_f32 v3, v14, v3
        v_mul_f32 v14, 0, v4
        v_add_f32 v4, v14, v4
        v_mul_f32 v14, 0, v5
        v_add_f32 v5, v14, v5
        // a value past the format's range is its largest magnitude: the conversion alone
        // answers the NaN code there, which is kept for what is no finite number
        s_mov_b32 s30, 0x43e00000
        s_mov_b32 s31, 0xc3e00000
        v_mul_f32 v14, 0, v6
        v_med3_num_f32 v6, v6, s31, s30
        v_add_f32 v6, v14, v6
        v_mul_f32 v14, 0, v7
        v_med3_num_f32 v7, v7, s31, s30
        v_add_f32 v7, v14, v7
        v_mul_f32 v14, 0, v8
        v_med3_num_f32 v8, v8, s31, s30
        v_add_f32 v8, v14, v8
        v_mul_f32 v14, 0, v9
        v_med3_num_f32 v9, v9, s31, s30
        v_add_f32 v9, v14, v9
        // the head's largest finite magnitude, over the wave
        v_mov_b32 v10, 0
        v_max_num_f32 v10, |v2|, v10
        v_max_num_f32 v10, |v3|, v10
        v_max_num_f32 v10, |v4|, v10
        v_max_num_f32 v10, |v5|, v10
        v_max_num_f32_dpp v10, v10, v10 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v10, v10, v10 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v10, v10, v10 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v10, v10, v10 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v14, v10, s28, s29
        v_max_num_f32 v10, v14, v10
        v_max_num_f32 v10, 0x0da24260, v10
        // the scale: seven binades under the maximum's own; its reciprocal is exact
        v_and_b32 v10, 0x7f800000, v10
        v_subrev_u32 v10, 0x03800000, v10
        v_sub_u32 v12, 0x7f000000, v10
        v_mul_f32 v2, v12, v2
        v_mul_f32 v3, v12, v3
        v_mul_f32 v4, v12, v4
        v_mul_f32 v5, v12, v5
        // the codes, four a lane: keys v16, values v17
        v_cvt_pk_fp8_f32 v16, v2, v3
        v_cvt_pk_fp8_f32 v16, v4, v5 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v17, v6, v7
        v_cvt_pk_fp8_f32 v17, v8, v9 op_sel:[0,0,1]
        // position-major, both streams: block + p * row + head * 128 + lane * 4
        s_mul_i32 s26, s19, 384
        s_lshl_b32 s27, s21, 7
        s_add_u32 s26, s26, s27
        v_lshlrev_b32 v18, 2, v0
        v_add_u32 v18, s26, v18
        v_add_u32 v19, s24, v18
        s_wait_alu 0xfffe
        v_add_u32 v18, s23, v18
        global_store_dword v18, v16, s[4:5]
        global_store_dword v19, v17, s[6:7]
        // the key scale, from lane zero: block + 16 * row + head * 64 + p * 4
        s_mul_i32 s26, s21, 64
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, 6144
        s_lshl_b32 s27, s19, 2
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s27
        s_wait_alu 0xfffe
        s_add_u32 s26, s23, s26
        s_wait_alu 0xfffe
        v_mov_b32 v20, s26
        v_cmp_eq_u32_e32 vcc_lo, 0, v0
        s_and_saveexec_b32 s27, vcc_lo
        global_store_dword v20, v10, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
