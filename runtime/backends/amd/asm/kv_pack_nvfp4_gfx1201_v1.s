// =============================================================================
// File: kv_pack_nvfp4_gfx1201_v1.s
// Description: Project-owned gfx1201 nvfp4 key and value packing. One lane holds one block of sixteen elements, so the peak that chooses the block's scale is a chain in registers and needs no cross-lane reduction and no barrier. A row is planar — five hundred and twelve bytes of nibbles then sixty-four scale bytes — because a nine-byte block aligns nothing, and a lane writing eight bytes and one byte writes each plane at its own natural stride. Addressing is flat by row: the paged block table and the batched fold belong with the six kernels that read the cache, which must agree with this layout, and they are a later step.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj kv_pack_nvfp4_gfx1201_v1.s
// =============================================================================

// **A code is chosen by comparing against the midpoints under this block's own scale, never by
// dividing first.** The eight magnitudes `e2m1` names carry at most three significand bits and the
// scale is `e4m3` with four, so every midpoint times the scale is exact in single precision — the
// comparison is therefore the exact nearest-with-ties-to-even, while a quotient would round once on
// the way in and again on the way to a code. The midpoints alternate strict and non-strict because
// the even code alternates side: `0.25` ties down to `0`, `0.75` ties up to `1.0`, and so on all the
// way to `5.0`, which ties down to `4.0`.
.macro TF_E2M1 val, shift, dst
        v_and_b32 v35, 0x7fffffff, \val
        v_lshrrev_b32 v34, 28, \val
        v_and_b32 v34, 8, v34
        v_cmp_lt_f32 vcc_lo, v26, v35
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v34, vcc_lo, v34, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v27, v35
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v34, vcc_lo, v34, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v28, v35
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v34, vcc_lo, v34, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v29, v35
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v34, vcc_lo, v34, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v30, v35
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v34, vcc_lo, v34, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v31, v35
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v34, vcc_lo, v34, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v32, v35
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v34, vcc_lo, v34, 0, vcc_lo
        v_lshl_or_b32 \dst, v34, \shift, \dst
.endm

// One row of one stream: sixteen floats a lane, a scale a lane, eight nibble bytes a lane.
.macro TF_NVFP4_ROW src, dst
        global_load_dwordx4 v[8:11], v1, \src
        global_load_dwordx4 v[12:15], v1, \src offset:16
        global_load_dwordx4 v[16:19], v1, \src offset:32
        global_load_dwordx4 v[20:23], v1, \src offset:48
        s_wait_loadcnt 0x0
        // the block's own extreme, which is the only thing its scale is chosen by
        v_max_f32 v4, |v8|, |v9|
        v_max_f32 v4, v4, |v10|
        v_max_f32 v4, v4, |v11|
        v_max_f32 v4, v4, |v12|
        v_max_f32 v4, v4, |v13|
        v_max_f32 v4, v4, |v14|
        v_max_f32 v4, v4, |v15|
        v_max_f32 v4, v4, |v16|
        v_max_f32 v4, v4, |v17|
        v_max_f32 v4, v4, |v18|
        v_max_f32 v4, v4, |v19|
        v_max_f32 v4, v4, |v20|
        v_max_f32 v4, v4, |v21|
        v_max_f32 v4, v4, |v22|
        v_max_f32 v4, v4, |v23|
        // Six is the largest magnitude `e2m1` reaches, so this is the scale at which the block's own
        // extreme lands on that code rather than past it. The reciprocal is the multiply the
        // reference performs, not a division, so both sides round once and round the same way.
        v_mul_f32 v4, 0x3e2aaaab, v4
        v_cvt_pk_fp8_f32 v5, v4, v4
        v_and_b32 v5, 0xff, v5
        v_cvt_f32_fp8 v6, v5
        v_mul_f32 v26, 0x3e800000, v6
        v_mul_f32 v27, 0x3f400000, v6
        v_mul_f32 v28, 0x3fa00000, v6
        v_mul_f32 v29, 0x3fe00000, v6
        v_mul_f32 v30, 0x40200000, v6
        v_mul_f32 v31, 0x40600000, v6
        v_mul_f32 v32, 0x40a00000, v6
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        TF_E2M1 v8, 0, v24
        TF_E2M1 v9, 4, v24
        TF_E2M1 v10, 8, v24
        TF_E2M1 v11, 12, v24
        TF_E2M1 v12, 16, v24
        TF_E2M1 v13, 20, v24
        TF_E2M1 v14, 24, v24
        TF_E2M1 v15, 28, v24
        TF_E2M1 v16, 0, v25
        TF_E2M1 v17, 4, v25
        TF_E2M1 v18, 8, v25
        TF_E2M1 v19, 12, v25
        TF_E2M1 v20, 16, v25
        TF_E2M1 v21, 20, v25
        TF_E2M1 v22, 24, v25
        TF_E2M1 v23, 28, v25
        // A block whose scale is zero holds nothing, so it stores nothing — not even the sign of a
        // zero, which would otherwise survive as a code the decoder reads back as minus nothing.
        v_cmp_lt_f32 vcc_lo, 0, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v24, 0, v24, vcc_lo
        v_cndmask_b32 v25, 0, v25, vcc_lo
        global_store_dwordx2 v2, v[24:25], \dst
        global_store_byte v3, v5, \dst
        s_wait_storecnt 0x0
.endm

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_wait_kmcnt 0x0
        // **A workgroup packs one row of one position; a lane packs one block of it.** Sixty-four
        // lanes are the sixty-four blocks a thousand and twenty-four elements divide into, so the
        // group needs no bound and the row index is the group's own identifier.
        s_add_u32 s12, s12, ttmp9
        s_mul_i32 s13, s12, 576
        s_add_u32 s4, s4, s13
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s13
        s_addc_u32 s7, s7, 0
        s_lshl_b32 s14, ttmp9, 12
        s_add_u32 s8, s8, s14
        s_addc_u32 s9, s9, 0
        s_add_u32 s10, s10, s14
        s_addc_u32 s11, s11, 0
        v_lshlrev_b32 v1, 6, v0
        v_lshlrev_b32 v2, 3, v0
        v_add_u32 v3, 0x200, v0
        TF_NVFP4_ROW s[8:9], s[4:5]
        TF_NVFP4_ROW s[10:11], s[6:7]
        s_endpgm
