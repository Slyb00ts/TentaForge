// =============================================================================
// File: kv_pack_int4_gfx1201_v1.s
// Description: Project-owned gfx1201 INT4 key packing, paged. One lane holds one whole thirty-two element block, so the peak that chooses its scale is a chain in registers with no cross-lane reduction and no barrier, and the sixteen nibble bytes it writes are one dwordx4. A row is planar — five hundred and twelve nibble bytes then thirty-two half-precision scales — and the page is sixteen positions of it, addressed through the same block table the half-precision append walks. This is the format the resident cache holds because gfx1201 has v_dot4_i32_iu8 and no e2m1 convert; see evidence/TF-P02-067/what-reading-the-cache-costs.md.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj kv_pack_int4_gfx1201_v1.s
// =============================================================================

        .set BLOCK, 32
        .set ROWBYTES, 576
        .set SCALEPLANE, 512
        .set KVBLOCK, 16
        .set LOGKVBLOCK, 4

// **A code is chosen by comparing against the midpoints under this block's own scale, never by
// dividing.** Same arithmetic as the four-bit float packer beside it, and the same reason: a midpoint
// of a uniform grid is `k + 0.5`, which carries at most four significand bits here, and a
// half-precision scale carries eleven, so every product is exact in single precision and the
// comparison **is** nearest-with-ties-to-even. The midpoints alternate strict and non-strict because
// the even code alternates side: `0.5` ties down to `0`, `1.5` up to `2`, `2.5` down to `2`, and so on.
//
// Twenty-one instructions an element is deliberate. A packer runs once per position per layer — a
// decode step packs fifty rows, a prompt of thirty-two thousand packs one and a half million, which
// comes to under two milliseconds of a fourteen-second prefill. The **reader** is where instructions
// are counted, and there four-bit integers cost fewer than the halves they replace.
.macro TF_INT4 val, shift, dst
        v_and_b32 v48, 0x7fffffff, \val
        v_mov_b32 v47, 0
        v_cmp_lt_f32 vcc_lo, v40, v48
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v47, vcc_lo, v47, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v41, v48
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v47, vcc_lo, v47, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v42, v48
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v47, vcc_lo, v47, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v43, v48
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v47, vcc_lo, v47, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v44, v48
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v47, vcc_lo, v47, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v45, v48
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v47, vcc_lo, v47, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v46, v48
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v47, vcc_lo, v47, 0, vcc_lo
        // A negative value takes the two's complement of its magnitude. Minus zero is not negative
        // here and does not need to be: the grid has one zero and both signs of it are that code.
        v_sub_u32 v53, 0, v47
        v_cmp_gt_f32 vcc_lo, 0, \val
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, v47, v53, vcc_lo
        v_and_b32 v47, 15, v47
        v_lshl_or_b32 \dst, v47, \shift, \dst
.endm

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x10
        s_load_dwordx2 s[16:17], s[0:1], 0x18
        s_wait_kmcnt 0x0
        // **A workgroup packs one position; a lane packs one block of it.** Thirty-two lanes are the
        // thirty-two blocks a thousand and twenty-four elements divide into, so the group needs no
        // bound, and one entry of the block table serves the whole group because a position lies in
        // exactly one page.
        s_add_u32 s12, s12, ttmp9
        s_lshr_b32 s13, s12, LOGKVBLOCK
        s_lshl_b32 s13, s13, 2
        s_load_dword s14, s[16:17], s13
        s_and_b32 s15, s12, KVBLOCK-1
        s_wait_kmcnt 0x0
        s_lshl_b32 s14, s14, LOGKVBLOCK
        s_add_u32 s14, s14, s15
        s_mul_i32 s14, s14, ROWBYTES
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        s_lshl_b32 s15, ttmp9, 12
        s_add_u32 s6, s6, s15
        s_addc_u32 s7, s7, 0
        // this lane's block: thirty-two floats in, sixteen nibble bytes and one scale out
        v_lshlrev_b32 v1, 7, v0
        v_lshlrev_b32 v2, 4, v0
        v_lshlrev_b32 v3, 1, v0
        v_add_u32 v3, SCALEPLANE, v3
        global_load_dwordx4 v[8:11], v1, s[6:7]
        global_load_dwordx4 v[12:15], v1, s[6:7] offset:16
        global_load_dwordx4 v[16:19], v1, s[6:7] offset:32
        global_load_dwordx4 v[20:23], v1, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v1, s[6:7] offset:64
        global_load_dwordx4 v[28:31], v1, s[6:7] offset:80
        global_load_dwordx4 v[32:35], v1, s[6:7] offset:96
        global_load_dwordx4 v[36:39], v1, s[6:7] offset:112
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
        v_max_f32 v4, v4, |v24|
        v_max_f32 v4, v4, |v25|
        v_max_f32 v4, v4, |v26|
        v_max_f32 v4, v4, |v27|
        v_max_f32 v4, v4, |v28|
        v_max_f32 v4, v4, |v29|
        v_max_f32 v4, v4, |v30|
        v_max_f32 v4, v4, |v31|
        v_max_f32 v4, v4, |v32|
        v_max_f32 v4, v4, |v33|
        v_max_f32 v4, v4, |v34|
        v_max_f32 v4, v4, |v35|
        v_max_f32 v4, v4, |v36|
        v_max_f32 v4, v4, |v37|
        v_max_f32 v4, v4, |v38|
        v_max_f32 v4, v4, |v39|
        // Seven is the largest code this grid names, so this is the scale at which the block's own
        // extreme lands on it. The reciprocal is a multiply because this board has no
        // single-precision divide, and the reference multiplies by the same constant.
        v_mul_f32 v4, 0x3e124925, v4
        // **A scale saturates where half precision ends rather than becoming an infinity.**
        // `v_cvt_f16_f32` answers infinity above sixty-five thousand five hundred and twenty, and an
        // infinite scale decodes every element of the block to an infinity, which one position turns
        // into `exp(inf - inf)` for a whole head — the failure `NativePrefillEngine::scan_cache`
        // exists to find. The reference saturates, so this saturates, and the differential over a
        // corpus that walks the exponents is what caught the difference.
        v_min_f32 v4, 0x477fe000, v4
        v_cvt_f16_f32 v5, v4
        v_and_b32 v5, 0xffff, v5
        v_cvt_f32_f16 v6, v5
        v_mul_f32 v40, 0x3f000000, v6
        v_mul_f32 v41, 0x3fc00000, v6
        v_mul_f32 v42, 0x40200000, v6
        v_mul_f32 v43, 0x40600000, v6
        v_mul_f32 v44, 0x40900000, v6
        v_mul_f32 v45, 0x40b00000, v6
        v_mul_f32 v46, 0x40d00000, v6
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mov_b32 v52, 0
        TF_INT4 v8, 0, v49
        TF_INT4 v9, 4, v49
        TF_INT4 v10, 8, v49
        TF_INT4 v11, 12, v49
        TF_INT4 v12, 16, v49
        TF_INT4 v13, 20, v49
        TF_INT4 v14, 24, v49
        TF_INT4 v15, 28, v49
        TF_INT4 v16, 0, v50
        TF_INT4 v17, 4, v50
        TF_INT4 v18, 8, v50
        TF_INT4 v19, 12, v50
        TF_INT4 v20, 16, v50
        TF_INT4 v21, 20, v50
        TF_INT4 v22, 24, v50
        TF_INT4 v23, 28, v50
        TF_INT4 v24, 0, v51
        TF_INT4 v25, 4, v51
        TF_INT4 v26, 8, v51
        TF_INT4 v27, 12, v51
        TF_INT4 v28, 16, v51
        TF_INT4 v29, 20, v51
        TF_INT4 v30, 24, v51
        TF_INT4 v31, 28, v51
        TF_INT4 v32, 0, v52
        TF_INT4 v33, 4, v52
        TF_INT4 v34, 8, v52
        TF_INT4 v35, 12, v52
        TF_INT4 v36, 16, v52
        TF_INT4 v37, 20, v52
        TF_INT4 v38, 24, v52
        TF_INT4 v39, 28, v52
        // A block whose scale is zero holds nothing, so it stores nothing.
        v_cmp_lt_f32 vcc_lo, 0, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v49, 0, v49, vcc_lo
        v_cndmask_b32 v50, 0, v50, vcc_lo
        v_cndmask_b32 v51, 0, v51, vcc_lo
        v_cndmask_b32 v52, 0, v52, vcc_lo
        global_store_dwordx4 v2, v[49:52], s[4:5]
        global_store_short v3, v5, s[4:5]
        s_wait_storecnt 0x0
        s_endpgm
