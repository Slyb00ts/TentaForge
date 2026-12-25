// =============================================================================
// File: rotary_int4_gfx1201_v1.s
// Description: Project-owned gfx1201 in-place interleaved rotary over a four-bit key cache. One thread owns one pair and one byte; the block's sixteen threads reduce the magnitude the turn produced, choose a scale from it the way the packer does, and quantize the block again — because a four-bit code carries no exponent and the old scale no longer describes the turned values.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj rotary_int4_gfx1201_v1.s
// =============================================================================

        .text
        .set ROWBYTES, 576
        .set SCALEPLANE, 512
        .if ROWBYTES != 576
        .error "the packed row and the elements it holds disagree"
        .endif
        // s[4:5] destination, s[6:7] source, s[8:9] cosine, s[10:11] sine, s12 token shift
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_wait_kmcnt 0x0
        // the pair this thread owns, flat across the whole span
        v_lshl_add_u32 v1, ttmp9, 8, v0
        // **Two addresses, both counted in bytes.** A pair is one byte of nibbles, and the
        // scale it stands under is two bytes in the row's own scale plane.
        v_lshrrev_b32 v2, 9, v1
        v_mul_u32_u24 v2, ROWBYTES, v2
        v_and_b32 v4, 511, v1
        v_add_u32 v3, v4, v2
        v_lshrrev_b32 v13, 4, v4
        v_lshlrev_b32 v13, 1, v13
        v_add_u32 v13, SCALEPLANE, v13
        v_add_u32 v13, v2, v13
        // coefficient index: the token the shift leaves, then the pair inside its head
        v_lshrrev_b32 v2, s12, v1
        v_lshlrev_b32 v2, 6, v2
        v_and_b32 v4, 63, v1
        v_add_u32 v2, v4, v2
        v_lshlrev_b32 v2, 2, v2
        global_load_ubyte v5, v3, s[6:7]
        global_load_ushort v12, v13, s[6:7]
        global_load_dword v6, v2, s[8:9]
        global_load_dword v7, v2, s[10:11]
        s_wait_loadcnt 0x0
        // the pair decoded: `(n ^ 8) - 8` is the signed code, then the block's own scale
        v_cvt_f32_f16 v12, v12
        v_and_b32 v8, 15, v5
        v_xor_b32 v8, 8, v8
        v_sub_u32 v8, v8, 8
        v_cvt_f32_i32 v8, v8
        v_mul_f32 v8, v8, v12
        v_lshrrev_b32 v9, 4, v5
        v_xor_b32 v9, 8, v9
        v_sub_u32 v9, v9, 8
        v_cvt_f32_i32 v9, v9
        v_mul_f32 v9, v9, v12
        // the turn itself, in the same order and with the same rounding as `rotary_half`
        v_mul_f32 v10, v8, v6
        v_mul_f32 v11, v9, v7
        v_sub_f32 v10, v10, v11
        v_mul_f32 v11, v8, v7
        v_mul_f32 v4, v9, v6
        v_add_f32 v11, v11, v4
        // **The block's new extreme, over the sixteen threads that hold it.** A block is
        // sixteen pairs and a row of the wave is sixteen lanes, so the four row patterns
        // reach all of it and nothing has to cross the halves of the wave.
        v_and_b32 v14, 0x7fffffff, v10
        v_and_b32 v4, 0x7fffffff, v11
        v_max_f32 v14, v14, v4
        s_nop 1
        v_max_f32 v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_max_f32 v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_max_f32 v14, v14, v14 row_half_mirror row_mask:0xf bank_mask:0xf
        v_max_f32 v14, v14, v14 row_mirror row_mask:0xf bank_mask:0xf
        // seven is the largest code this grid names, and the scale saturates where half precision
        // ends rather than becoming an infinity that would decode the whole block to infinities
        v_mul_f32 v14, 0x3e124925, v14
        v_min_f32 v14, 0x477fe000, v14
        v_cvt_f16_f32 v16, v14
        v_and_b32 v16, 0xffff, v16
        // the scale that quantizes is the scale that is stored
        v_cvt_f32_f16 v15, v16
        v_mul_f32 v17, 0x3f000000, v15
        v_mul_f32 v18, 0x3fc00000, v15
        v_mul_f32 v19, 0x40200000, v15
        v_mul_f32 v20, 0x40600000, v15
        v_mul_f32 v21, 0x40900000, v15
        v_mul_f32 v22, 0x40b00000, v15
        v_mul_f32 v23, 0x40d00000, v15
        v_and_b32 v26, 0x7fffffff, v10
        v_mov_b32 v24, 0
        v_cmp_lt_f32 vcc_lo, v17, v26
        v_add_co_ci_u32 v24, vcc_lo, v24, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v18, v26
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v24, vcc_lo, v24, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v19, v26
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v24, vcc_lo, v24, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v20, v26
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v24, vcc_lo, v24, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v21, v26
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v24, vcc_lo, v24, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v22, v26
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v24, vcc_lo, v24, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v23, v26
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v24, vcc_lo, v24, 0, vcc_lo
        // a negative value takes the two's complement of its magnitude; the grid has one zero
        v_sub_u32 v26, 0, v24
        v_cmp_gt_f32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v24, v24, v26, vcc_lo
        v_and_b32 v24, 15, v24
        v_and_b32 v26, 0x7fffffff, v11
        v_mov_b32 v25, 0
        v_cmp_lt_f32 vcc_lo, v17, v26
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v25, vcc_lo, v25, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v18, v26
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v25, vcc_lo, v25, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v19, v26
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v25, vcc_lo, v25, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v20, v26
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v25, vcc_lo, v25, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v21, v26
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v25, vcc_lo, v25, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v22, v26
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v25, vcc_lo, v25, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v23, v26
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v25, vcc_lo, v25, 0, vcc_lo
        // a negative value takes the two's complement of its magnitude; the grid has one zero
        v_sub_u32 v26, 0, v25
        v_cmp_gt_f32 vcc_lo, 0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, v25, v26, vcc_lo
        v_and_b32 v25, 15, v25
        // a block whose scale is zero holds nothing, so it stores nothing
        v_cmp_lt_f32 vcc_lo, 0, v15
        s_wait_alu 0xfffd
        v_cndmask_b32 v24, 0, v24, vcc_lo
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_lshl_or_b32 v24, v25, 4, v24
        global_store_byte v3, v24, s[4:5]
        // and one scale a block, written by the thread the block begins at
        v_and_b32 v4, 15, v1
        v_cmp_eq_u32 vcc_lo, 0, v4
        s_mov_b32 s13, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_short v13, v16, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s13
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
