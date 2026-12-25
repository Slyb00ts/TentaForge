// =============================================================================
// File: kv_append_batched_int4k_fp8v_gfx1201_v1.s
// Description: Project-owned gfx1201 batched cache append that writes the key in four bits under a half-precision scale a block of thirty-two, planar and paged, and the value in eight-bit floats. The same program as the half-precision-value variant beside it in its last four lines only: the value row is a byte an element, e4m3, no block scale.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj kv_append_batched_int4k_fp8v_gfx1201_v1.s
// =============================================================================

        .text
        // **A workgroup writes one position and a wave writes one block of it.** The block
        // table is read once for the group, and the peak a scale is chosen by never leaves a wave.
        // **The layer is named by the pointer and by nothing else.** The half-precision append takes
        // a first element beside it; here the two pools count in different units — the key row in
        // bytes, because four bits an element is not a shift of an index, and the value row in
        // elements — so one number could not serve both and the caller passes neither.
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
        s_mov_b32 s26, 0x76543210
        s_mov_b32 s27, 0xfedcba98
        v_lshl_add_u32 v1, s20, 8, v0
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[8:9]
        global_load_dword v4, v2, s[10:11]
        // where this workgroup's position stands, and where the block table says it lives
        s_lshr_b32 s14, s20, 2
        s_add_u32 s14, s12, s14
        s_lshr_b32 s15, s14, 4
        s_lshl_b32 s15, s15, 2
        s_load_dword s19, s[16:17], s15
        s_and_b32 s21, s14, 15
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s19, s19, 4
        s_wait_alu 0xfffe
        s_add_u32 s19, s19, s21
        // the same row, counted in bytes for the key and in elements for the value
        s_mul_i32 s18, s19, 576
        s_lshl_b32 s23, s19, 10
        v_and_b32 v5, 1023, v1
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the block's extreme, over the thirty-two lanes that hold it
        v_and_b32 v6, 0x7fffffff, v3
        s_nop 1
        v_max_f32 v6, v6, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_max_f32 v6, v6, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_max_f32 v6, v6, v6 row_half_mirror row_mask:0xf bank_mask:0xf
        v_max_f32 v6, v6, v6 row_mirror row_mask:0xf bank_mask:0xf
        // and across the two halves of the wave, which no row pattern reaches
        s_nop 1
        v_permlanex16_b32 v7, v6, s26, s27
        v_max_f32 v6, v6, v7
        // seven is the largest code this grid names, and the scale saturates where half precision
        // ends rather than becoming an infinity that would decode the whole block to infinities
        v_mul_f32 v6, 0x3e124925, v6
        v_min_f32 v6, 0x477fe000, v6
        v_cvt_f16_f32 v7, v6
        v_and_b32 v7, 0xffff, v7
        // the scale that quantizes is the scale that is stored
        v_cvt_f32_f16 v8, v7
        v_mul_f32 v9, 0x3f000000, v8
        v_mul_f32 v10, 0x3fc00000, v8
        v_mul_f32 v11, 0x40200000, v8
        v_mul_f32 v12, 0x40600000, v8
        v_mul_f32 v13, 0x40900000, v8
        v_mul_f32 v14, 0x40b00000, v8
        v_mul_f32 v15, 0x40d00000, v8
        v_and_b32 v16, 0x7fffffff, v3
        v_mov_b32 v17, 0
        v_cmp_lt_f32 vcc_lo, v9, v16
        v_add_co_ci_u32 v17, vcc_lo, v17, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v10, v16
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v17, vcc_lo, v17, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v11, v16
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v17, vcc_lo, v17, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v12, v16
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v17, vcc_lo, v17, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v13, v16
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v17, vcc_lo, v17, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v14, v16
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v17, vcc_lo, v17, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v15, v16
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v17, vcc_lo, v17, 0, vcc_lo
        // a negative value takes the two's complement of its magnitude; the grid has one zero
        v_sub_u32 v16, 0, v17
        v_cmp_gt_f32 vcc_lo, 0, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v16, vcc_lo
        v_and_b32 v17, 15, v17
        // a block whose scale is zero holds nothing, so it stores nothing
        v_cmp_lt_f32 vcc_lo, 0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, 0, v17, vcc_lo
        // **A byte is two elements, so an even lane writes it.** The odd neighbour's code comes
        // across by the same swap the peak's first step uses, and the odd lanes stand aside.
        s_nop 1
        v_mov_b32 v18, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_lshl_or_b32 v19, v18, 4, v17
        v_lshrrev_b32 v20, 1, v5
        v_add_u32 v20, s18, v20
        v_and_b32 v21, 1, v0
        v_cmp_eq_u32 vcc_lo, 0, v21
        s_mov_b32 s24, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_byte v20, v19, s[4:5]
        s_mov_b32 exec_lo, s24
        // and one scale a block, written by the lane the block begins at
        v_lshrrev_b32 v22, 5, v5
        v_lshlrev_b32 v22, 1, v22
        v_add_u32 v22, 512, v22
        v_add_u32 v22, s18, v22
        v_and_b32 v21, 31, v0
        v_cmp_eq_u32 vcc_lo, 0, v21
        s_mov_b32 s24, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_short v22, v7, s[4:5]
        s_mov_b32 exec_lo, s24
        // **The value is narrowed where the key was**, to the format the readers read it in: one
        // byte an element, so the element index is already the byte offset and nothing doubles
        // it, and the code the packing instruction leaves in the low byte is the one.
        v_add_u32 v23, s23, v5
        v_cvt_pk_fp8_f32 v4, v4, v4
        global_store_byte v23, v4, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
