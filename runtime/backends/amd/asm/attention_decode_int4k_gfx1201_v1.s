// =============================================================================
// File: attention_decode_int4k_gfx1201_v1.s
// Description: Project-owned gfx1201 decode attention over a four-bit integer key cache and a half-precision value cache, paged. It rotates its own query head, rotates and appends the key head its four query heads share — packing it into the format it will read — and appends the value, so the same three dispatches the half-precision variant folds in are folded in here. The key row is planar and paged: five hundred and twelve bytes of nibbles, thirty-two half-precision scales, sixteen positions to a page.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_decode_int4k_gfx1201_v1.s
// =============================================================================

        .text
        // **This is the variant beside, not the variant instead.** The half-precision decode
        // attention is unchanged and the frozen tokens still run through it. What differs here is
        // three things and nothing else:
        //
        // 1. **The key cache is four bits an element.** A lane reads eight bytes of nibbles and one
        //    half-precision scale where it read thirty-two bytes of halves, and takes the product in
        //    integers: fifteen instructions for sixteen elements against sixteen `v_fma_mix_f32`.
        //    `evidence/TF-P02-067/int4-dot-differential.txt` is that arithmetic proved bit for bit.
        // 2. **The query is quantized once per dispatch**, to eight bits under one scale for the
        //    head, and laid out evens-then-odds to meet the order the nibbles widen in.
        // 3. **The append packs what the loop reads.** A cache written in one layout and read in
        //    another agrees only by accident, so the two are written in one program.
        //
        // **Why the keys and not the values.** `evidence/TF-P02-067/what-reading-the-cache-costs.md`
        // measured the position loop at `472 GB/s` at four thousand and `605 GB/s` at thirty-two
        // thousand: bound by memory, but without the room to pay for many instructions. The key
        // product needs no element to become a number — the block's scale comes out before the sum —
        // so integers cost *fewer* instructions there. A value does become a number, because its
        // weight changes with the position, so narrowing it is a separate step with its own price.
        .set WAVES, 16
        .set LOGWAVES, 4
        .if WAVES != (1 << LOGWAVES)
        .error "the wave count and its logarithm disagree"
        .endif
        // groups of four positions in flight before any of them is folded
        .set UNROLL, 2
        // where the per-wave maxima and totals sit, above the accumulators
        .set MAXOFF, WAVES*1024
        .set SUMOFF, MAXOFF+WAVES*8
        // the packed row, and the page one entry of the block table names
        .set ROWBYTES, 576
        .set SCALEPLANE, 512
        .set LOGROWELEMENTS, 10
        .set KVBLOCK, 16
        .set LOGKVBLOCK, 4
        .set POSITIONS, 2
        .if (POSITIONS > KVBLOCK) || (KVBLOCK % POSITIONS) != 0
        .error "a wave answers positions that do not lie in one cache block, so one entry of the block table cannot address its run"
        .endif
        .if ROWBYTES != 576
        .error "the packed row and the elements it holds disagree"
        .endif
        .macro div_f32 output, numerator, denominator, temporary0, temporary1, temporary2, temporary3, temporary4
        v_div_scale_f32 \temporary0, null, \denominator, \denominator, \numerator
        v_rcp_f32 \temporary1, \temporary0
        v_xor_b32 \temporary0, 0x80000000, \temporary0
        v_fma_f32 \temporary2, \temporary0, \temporary1, 1.0
        v_fmac_f32 \temporary1, \temporary2, \temporary1
        v_div_scale_f32 \temporary2, vcc_lo, \numerator, \denominator, \numerator
        v_mul_f32 \temporary3, \temporary2, \temporary1
        v_fma_f32 \temporary4, \temporary0, \temporary3, \temporary2
        v_fmac_f32 \temporary3, \temporary4, \temporary1
        v_fmac_f32 \temporary2, \temporary0, \temporary3
        s_wait_alu 0xfffd
        v_div_fmas_f32 \temporary0, \temporary2, \temporary1, \temporary3
        v_div_fixup_f32 \output, \temporary0, \denominator, \numerator
        .endm
        // **A code is chosen by comparing against the midpoints under this block's own scale, never
        // by dividing.** A midpoint of a uniform grid is `k + 0.5`, which carries at most four
        // significand bits here, and a half-precision scale carries eleven, so every product is exact
        // in single precision and the comparison **is** nearest-with-ties-to-even. The midpoints
        // alternate strict and non-strict because the even code alternates side.
        .macro TF_INT4 val, shift, dst
        v_and_b32 v71, 0x7fffffff, \val
        v_mov_b32 v72, 0
        v_cmp_lt_f32 vcc_lo, v63, v71
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v72, vcc_lo, v72, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v64, v71
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v72, vcc_lo, v72, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v65, v71
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v72, vcc_lo, v72, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v66, v71
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v72, vcc_lo, v72, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v67, v71
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v72, vcc_lo, v72, 0, vcc_lo
        v_cmp_le_f32 vcc_lo, v68, v71
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v72, vcc_lo, v72, 0, vcc_lo
        v_cmp_lt_f32 vcc_lo, v69, v71
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v72, vcc_lo, v72, 0, vcc_lo
        // a negative value takes the two's complement of its magnitude; the grid has one zero
        v_sub_u32 v73, 0, v72
        v_cmp_gt_f32 vcc_lo, 0, \val
        s_wait_alu 0xfffd
        v_cndmask_b32 v72, v72, v73, vcc_lo
        v_and_b32 v72, 15, v72
        v_lshl_or_b32 \dst, v72, \shift, \dst
        .endm

        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        // **The history length and this stream's position come from a pointer, one entry a
        // stream**, and beside it the region's own row of the block table. A server's busy
        // seats are not a range, so the workgroup index is only a place in the batch.
        s_load_dwordx2 s[2:3], s[0:1], 0x28
        s_load_dwordx2 s[16:17], s[0:1], 0x38
        // the slices one head is cut into, as a shift and a mask, then where the slices leave their
        // maxima and totals and where they announce themselves
        s_load_dwordx2 s[40:41], s[0:1], 0x68
        s_load_dwordx4 s[44:47], s[0:1], 0x70
        s_load_dwordx4 s[24:27], s[0:1], 0x40
        s_load_dwordx4 s[28:31], s[0:1], 0x50
        s_wait_kmcnt 0x0
        v_mov_b32 v3, ttmp9
        // The identifier carries the group of heads in its low bits, then the slice, then the
        // sequence. A group is the heads one workgroup answers, and they share a key head.
        v_lshrrev_b32 v34, 4, v3
        v_and_b32 v33, s41, v34
        v_readfirstlane_b32 s39, v33
        v_lshrrev_b32 v35, s40, v34
        v_and_b32 v3, 15, v3
        v_readfirstlane_b32 s34, v35
        // the batch place shifts the activation rows, which are packed in batch order
        s_lshl_b32 s36, s34, 12
        s_lshl_b32 s37, s34, 10
        s_lshl_b32 s15, s34, 4
        s_load_dword s19, s[2:3], s15
        s_load_dwordx2 s[52:53], s[2:3], s15 offset:0x8
        s_wait_kmcnt 0x0
        // **From here `s[2:3]` is this stream's row of the block table and nothing else.**
        s_mov_b64 s[2:3], s[52:53]
        s_add_u32 s14, s19, 1
        v_lshlrev_b32 v3, 1, v3
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_readfirstlane_b32 s20, v2
        v_lshrrev_b32 v32, 2, v3
        v_lshlrev_b32 v37, 7, v3
        v_add_u32 v37, s36, v37
        v_lshlrev_b32 v38, 2, v1
        v_add_u32 v37, v37, v38
        v_lshlrev_b32 v39, 2, v37
        // the group's heads sit one after another in the query, so the second is the same address
        // half a kilobyte on
        global_load_dwordx4 v[4:7], v39, s[6:7]
        global_load_dwordx4 v[8:11], v39, s[6:7] offset:512
        // this position's rotary coefficients, and the key and value this step projected
        v_lshlrev_b32 v40, 3, v1
        s_mul_i32 s22, s19, 256
        v_add_u32 v40, s22, v40
        global_load_dwordx2 v[41:42], v40, s[24:25]
        global_load_dwordx2 v[43:44], v40, s[26:27]
        v_lshlrev_b32 v48, 7, v32
        v_add_u32 v48, v38, v48
        v_add_u32 v49, s37, v48
        v_lshlrev_b32 v49, 2, v49
        global_load_dwordx4 v[50:53], v49, s[28:29]
        global_load_dwordx4 v[54:57], v49, s[30:31]
        s_wait_loadcnt 0x0
        v_mul_f32 v45, v4, v41
        v_mul_f32 v46, v5, v43
        v_sub_f32 v45, v45, v46
        v_mul_f32 v46, v4, v43
        v_mul_f32 v5, v5, v41
        v_add_f32 v5, v46, v5
        v_mov_b32 v4, v45
        v_mul_f32 v45, v6, v42
        v_mul_f32 v46, v7, v44
        v_sub_f32 v45, v45, v46
        v_mul_f32 v46, v6, v44
        v_mul_f32 v7, v7, v42
        v_add_f32 v7, v46, v7
        v_mov_b32 v6, v45
        v_mul_f32 v45, v8, v41
        v_mul_f32 v46, v9, v43
        v_sub_f32 v45, v45, v46
        v_mul_f32 v46, v8, v43
        v_mul_f32 v9, v9, v41
        v_add_f32 v9, v46, v9
        v_mov_b32 v8, v45
        v_mul_f32 v45, v10, v42
        v_mul_f32 v46, v11, v44
        v_sub_f32 v45, v45, v46
        v_mul_f32 v46, v10, v44
        v_mul_f32 v11, v11, v42
        v_add_f32 v11, v46, v11
        v_mov_b32 v10, v45
        v_mul_f32 v45, v50, v41
        v_mul_f32 v46, v51, v43
        v_sub_f32 v45, v45, v46
        v_mul_f32 v46, v50, v43
        v_mul_f32 v51, v51, v41
        v_add_f32 v51, v46, v51
        v_mov_b32 v50, v45
        v_mul_f32 v45, v52, v42
        v_mul_f32 v46, v53, v44
        v_sub_f32 v45, v45, v46
        v_mul_f32 v46, v52, v44
        v_mul_f32 v53, v53, v42
        v_add_f32 v53, v46, v53
        v_mov_b32 v52, v45
        // where this position's row begins, through the same table the loop reads
        s_lshr_b32 s52, s19, LOGKVBLOCK
        s_lshl_b32 s52, s52, 2
        s_load_dword s53, s[2:3], s52
        s_and_b32 s54, s19, KVBLOCK-1
        s_wait_kmcnt 0x0
        s_lshl_b32 s53, s53, LOGKVBLOCK
        s_add_u32 s53, s53, s54
        s_mul_i32 s56, s53, ROWBYTES
        s_lshl_b32 s57, s53, LOGROWELEMENTS
        v_lshlrev_b32 v58, 6, v32
        v_lshlrev_b32 v59, 1, v1
        v_add_u32 v58, v58, v59
        v_add_u32 v58, s56, v58
        v_lshlrev_b32 v59, 3, v32
        v_lshrrev_b32 v71, 3, v1
        v_lshlrev_b32 v71, 1, v71
        v_add_u32 v59, v59, v71
        v_add_u32 v59, SCALEPLANE, v59
        v_add_u32 v59, s56, v59
        // the block's extreme, over the eight lanes that hold it
        v_max_f32 v60, |v50|, |v51|
        v_max_f32 v60, v60, |v52|
        v_max_f32 v60, v60, |v53|
        s_nop 1
        v_max_f32 v60, v60, v60 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_max_f32 v60, v60, v60 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_max_f32 v60, v60, v60 row_half_mirror row_mask:0xf bank_mask:0xf
        // seven is the largest code this grid names, and the scale saturates in half precision
        v_mul_f32 v60, 0x3e124925, v60
        v_min_f32 v60, 0x477fe000, v60
        v_cvt_f16_f32 v61, v60
        v_and_b32 v61, 0xffff, v61
        v_cvt_f32_f16 v62, v61
        v_mul_f32 v63, 0x3f000000, v62
        v_mul_f32 v64, 0x3fc00000, v62
        v_mul_f32 v65, 0x40200000, v62
        v_mul_f32 v66, 0x40600000, v62
        v_mul_f32 v67, 0x40900000, v62
        v_mul_f32 v68, 0x40b00000, v62
        v_mul_f32 v69, 0x40d00000, v62
        v_mov_b32 v70, 0
        TF_INT4 v50, 0, v70
        TF_INT4 v51, 4, v70
        TF_INT4 v52, 8, v70
        TF_INT4 v53, 12, v70
        // a block whose scale is zero holds nothing, so it stores nothing
        v_cmp_lt_f32 vcc_lo, 0, v62
        s_wait_alu 0xfffd
        v_cndmask_b32 v70, 0, v70, vcc_lo
        global_store_short v58, v70, s[8:9]
        v_and_b32 v71, 7, v1
        v_cmp_eq_u32_e32 vcc_lo, 0, v71
        s_mov_b32 s24, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_short v59, v61, s[8:9]
        s_mov_b32 exec_lo, s24
        // the value stays half precision, and is appended where it always was
        v_add_u32 v74, s57, v48
        v_lshlrev_b32 v74, 1, v74
        v_cvt_f16_f32 v54, v54
        v_cvt_f16_f32 v55, v55
        v_cvt_f16_f32 v56, v56
        v_cvt_f16_f32 v57, v57
        v_pack_b32_f16 v54, v54, v55
        v_pack_b32_f16 v55, v56, v57
        global_store_dwordx2 v74, v[54:55], s[10:11]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // **Where this wave reads the cache.** A lane holds sixteen elements of the head, so the
        // eight lanes of a group cover it, and the key head comes from the group rather than from
        // one of its heads — so the two halves of the wave issue the same addresses.
        v_and_b32 v30, 7, v1
        v_lshrrev_b32 v31, 3, v1
        v_and_b32 v31, 1, v31
        // **The query arrives four elements a lane and the loop wants sixteen.** It goes through
        // local memory once, inside the wave, so a wait is enough and no barrier is needed — and
        // it is the wave's own block of the accumulator area, which nothing has written yet.
        v_lshlrev_b32 v20, 10, v2
        v_lshlrev_b32 v21, 4, v1
        v_add_u32 v21, v20, v21
        ds_store_b128 v21, v[4:7]
        ds_store_b128 v21, v[8:11] offset:512
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        // each half of the wave reads back the head it answers
        v_lshrrev_b32 v23, 4, v1
        v_lshlrev_b32 v22, 9, v23
        v_add_u32 v22, v20, v22
        v_lshlrev_b32 v23, 6, v30
        v_add_u32 v22, v22, v23
        ds_load_b128 v[4:7], v22
        ds_load_b128 v[8:11], v22 offset:16
        ds_load_b128 v[12:15], v22 offset:32
        ds_load_b128 v[16:19], v22 offset:48
        s_wait_dscnt 0x0
        // the head's own extreme, sixteen elements in the lane and then eight lanes of it
        v_max_f32 v20, |v4|, |v5|
        v_max_f32 v20, v20, |v6|
        v_max_f32 v20, v20, |v7|
        v_max_f32 v20, v20, |v8|
        v_max_f32 v20, v20, |v9|
        v_max_f32 v20, v20, |v10|
        v_max_f32 v20, v20, |v11|
        v_max_f32 v20, v20, |v12|
        v_max_f32 v20, v20, |v13|
        v_max_f32 v20, v20, |v14|
        v_max_f32 v20, v20, |v15|
        v_max_f32 v20, v20, |v16|
        v_max_f32 v20, v20, |v17|
        v_max_f32 v20, v20, |v18|
        v_max_f32 v20, v20, |v19|
        s_nop 1
        v_max_f32 v20, v20, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_max_f32 v20, v20, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_max_f32 v20, v20, v20 row_half_mirror row_mask:0xf bank_mask:0xf
        // the scale and its reciprocal, the way this kernel already quantizes to Q8_1
        v_mov_b32 v21, 0x42fe0000
        div_f32 v22, v20, v21, v24, v25, v26, v27, v28
        v_mov_b32 v21, 0x3f800000
        div_f32 v23, v21, v22, v24, v25, v26, v27, v28
        v_cmp_neq_f32_e32 vcc_lo, 0, v22
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v23, 0, v23, vcc_lo
        // **Evens then odds, because that is the order a dword of nibbles widens into.** A dword
        // of eight nibbles gives elements 0,2,4,6 in one register and 1,3,5,7 in the other, so the
        // query is packed to meet them and the loop pays nothing for the order.
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        v_mov_b32 v60, 0
        v_mov_b32 v61, 0
        v_mul_f32 v34, v4, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v58, v34, 0, v58
        v_mul_f32 v34, v6, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v58, v34, 8, v58
        v_mul_f32 v34, v8, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v58, v34, 16, v58
        v_mul_f32 v34, v10, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v58, v34, 24, v58
        v_mul_f32 v34, v5, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v59, v34, 0, v59
        v_mul_f32 v34, v7, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v59, v34, 8, v59
        v_mul_f32 v34, v9, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v59, v34, 16, v59
        v_mul_f32 v34, v11, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v59, v34, 24, v59
        v_mul_f32 v34, v12, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v60, v34, 0, v60
        v_mul_f32 v34, v14, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v60, v34, 8, v60
        v_mul_f32 v34, v16, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v60, v34, 16, v60
        v_mul_f32 v34, v18, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v60, v34, 24, v60
        v_mul_f32 v34, v13, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v61, v34, 0, v61
        v_mul_f32 v34, v15, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v61, v34, 8, v61
        v_mul_f32 v34, v17, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v61, v34, 16, v61
        v_mul_f32 v34, v19, v23
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_and_b32 v34, 0xff, v34
        v_lshl_or_b32 v61, v34, 24, v61
        v_mov_b32 v4, v58
        v_mov_b32 v5, v59
        v_mov_b32 v6, v60
        v_mov_b32 v7, v61
        // the bias of the unsigned widening: eight times the query's sum over this lane
        v_mov_b32 v34, 0x01010101
        v_mov_b32 v8, 0
        v_dot4_i32_iu8 v8, v4, v34, v8 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v8, v5, v34, v8 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v8, v6, v34, v8 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v8, v7, v34, v8 neg_lo:[1,0,0]
        v_lshlrev_b32 v8, 3, v8
        v_sub_u32 v8, 0, v8
        // what the summed score is multiplied by: the query's scale and the head's own
        v_mov_b32 v9, 0x3db504f3
        v_mul_f32 v9, v22, v9
        // the value cache, in elements, because it is still half precision
        v_lshlrev_b32 v33, LOGROWELEMENTS, v31
        v_lshlrev_b32 v34, 7, v32
        v_add_u32 v33, v33, v34
        v_lshlrev_b32 v34, 4, v30
        v_add_u32 v33, v33, v34
        // the key cache, in bytes, because four bits an element is not a shift of an index
        v_mul_u32_u24 v24, ROWBYTES, v31
        v_lshlrev_b32 v34, 6, v32
        v_add_u32 v24, v24, v34
        v_lshlrev_b32 v34, 3, v30
        v_add_u32 v24, v24, v34
        // and the scale of the block those elements sit in, two lanes to a block
        v_mul_u32_u24 v25, ROWBYTES, v31
        v_add_u32 v25, SCALEPLANE, v25
        v_lshlrev_b32 v34, 3, v32
        v_add_u32 v25, v25, v34
        v_lshrrev_b32 v34, 1, v30
        v_lshlrev_b32 v34, 1, v34
        v_add_u32 v25, v25, v34
        v_mov_b32 v56, 0xff800000
        v_mov_b32 v57, 0
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mov_b32 v52, 0
        v_mov_b32 v53, 0
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        s_mov_b32 s48, WAVES*2
        s_lshl_b32 s48, s48, s40
        s_mul_i32 s49, s48, UNROLL
        s_mul_i32 s50, s48, UNROLL-1
        s_add_u32 s50, s50, 2
        s_lshl_b32 s43, s39, LOGWAVES+1
        // where this wave's run of positions starts, which is its own count of them
        s_lshl_b32 s22, s20, 1
        s_wait_alu 0xfffe
        s_add_u32 s22, s43, s22
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s22, s14
        s_cbranch_scc1 .Lmerge
.Lwide:
        s_wait_alu 0xfffe
        s_add_u32 s38, s22, s50
        s_cmp_gt_u32 s38, s14
        s_cbranch_scc1 .Lgroup
        s_lshr_b32 s52, s22, LOGKVBLOCK
        s_lshl_b32 s52, s52, 2
        s_load_dword s53, s[2:3], s52
        s_and_b32 s54, s22, KVBLOCK-1
        s_wait_kmcnt 0x0
        s_lshl_b32 s53, s53, LOGKVBLOCK
        s_add_u32 s53, s53, s54
        s_mul_i32 s56, s53, ROWBYTES
        s_lshl_b32 s57, s53, LOGROWELEMENTS
        s_wait_alu 0xfffe
        v_add_u32 v27, s56, v24
        v_add_u32 v26, s56, v25
        v_add_u32 v29, s57, v33
        v_lshlrev_b32 v29, 1, v29
        global_load_dwordx2 v[58:59], v27, s[8:9]
        global_load_ushort v60, v26, s[8:9]
        global_load_dwordx4 v[61:64], v29, s[10:11]
        global_load_dwordx4 v[65:68], v29, s[10:11] offset:16
        s_add_u32 s58, s22, s48
        s_lshr_b32 s52, s58, LOGKVBLOCK
        s_lshl_b32 s52, s52, 2
        s_load_dword s53, s[2:3], s52
        s_and_b32 s54, s58, KVBLOCK-1
        s_wait_kmcnt 0x0
        s_lshl_b32 s53, s53, LOGKVBLOCK
        s_add_u32 s53, s53, s54
        s_mul_i32 s56, s53, ROWBYTES
        s_lshl_b32 s57, s53, LOGROWELEMENTS
        s_wait_alu 0xfffe
        v_add_u32 v27, s56, v24
        v_add_u32 v26, s56, v25
        v_add_u32 v29, s57, v33
        v_lshlrev_b32 v29, 1, v29
        global_load_dwordx2 v[69:70], v27, s[8:9]
        global_load_ushort v71, v26, s[8:9]
        global_load_dwordx4 v[72:75], v29, s[10:11]
        global_load_dwordx4 v[76:79], v29, s[10:11] offset:16
        s_wait_loadcnt 0x4
        v_xor_b32 v16, 0x88888888, v58
        v_xor_b32 v18, 0x88888888, v59
        v_and_b32 v17, 0x0f0f0f0f, v16
        v_lshrrev_b32 v16, 4, v16
        v_and_b32 v16, 0x0f0f0f0f, v16
        v_and_b32 v19, 0x0f0f0f0f, v18
        v_lshrrev_b32 v18, 4, v18
        v_and_b32 v18, 0x0f0f0f0f, v18
        v_dot4_i32_iu8 v20, v4, v17, v8 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v20, v5, v16, v20 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v20, v6, v19, v20 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v20, v7, v18, v20 neg_lo:[1,0,0]
        v_cvt_f32_i32 v20, v20
        v_cvt_f32_f16 v34, v60
        v_mul_f32 v20, v20, v34
        s_nop 1
        v_add_f32 v20, v20, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v20, v20, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v20, v20, v20 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v20, v9, v20
        v_max_f32 v21, v56, v20
        v_sub_f32 v22, v56, v21
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v22, v22
        v_sub_f32 v23, v20, v21
        v_mul_f32 v23, 0x3fb8aa3b, v23
        v_exp_f32 v23, v23
        v_mov_b32 v56, v21
        v_mul_f32 v57, v57, v22
        v_add_f32 v57, v57, v23
        v_mul_f32 v40, v40, v22
        v_fma_mix_f32 v40, v23, v61, v40 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v41, v41, v22
        v_fma_mix_f32 v41, v23, v61, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v42, v42, v22
        v_fma_mix_f32 v42, v23, v62, v42 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v43, v43, v22
        v_fma_mix_f32 v43, v23, v62, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v44, v44, v22
        v_fma_mix_f32 v44, v23, v63, v44 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v45, v45, v22
        v_fma_mix_f32 v45, v23, v63, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v46, v46, v22
        v_fma_mix_f32 v46, v23, v64, v46 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v47, v47, v22
        v_fma_mix_f32 v47, v23, v64, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v48, v48, v22
        v_fma_mix_f32 v48, v23, v65, v48 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v49, v49, v22
        v_fma_mix_f32 v49, v23, v65, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v50, v50, v22
        v_fma_mix_f32 v50, v23, v66, v50 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v51, v51, v22
        v_fma_mix_f32 v51, v23, v66, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v52, v52, v22
        v_fma_mix_f32 v52, v23, v67, v52 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v53, v53, v22
        v_fma_mix_f32 v53, v23, v67, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v54, v54, v22
        v_fma_mix_f32 v54, v23, v68, v54 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v55, v55, v22
        v_fma_mix_f32 v55, v23, v68, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_xor_b32 v16, 0x88888888, v69
        v_xor_b32 v18, 0x88888888, v70
        v_and_b32 v17, 0x0f0f0f0f, v16
        v_lshrrev_b32 v16, 4, v16
        v_and_b32 v16, 0x0f0f0f0f, v16
        v_and_b32 v19, 0x0f0f0f0f, v18
        v_lshrrev_b32 v18, 4, v18
        v_and_b32 v18, 0x0f0f0f0f, v18
        v_dot4_i32_iu8 v20, v4, v17, v8 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v20, v5, v16, v20 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v20, v6, v19, v20 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v20, v7, v18, v20 neg_lo:[1,0,0]
        v_cvt_f32_i32 v20, v20
        v_cvt_f32_f16 v34, v71
        v_mul_f32 v20, v20, v34
        s_nop 1
        v_add_f32 v20, v20, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v20, v20, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v20, v20, v20 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v20, v9, v20
        v_max_f32 v21, v56, v20
        v_sub_f32 v22, v56, v21
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v22, v22
        v_sub_f32 v23, v20, v21
        v_mul_f32 v23, 0x3fb8aa3b, v23
        v_exp_f32 v23, v23
        v_mov_b32 v56, v21
        v_mul_f32 v57, v57, v22
        v_add_f32 v57, v57, v23
        v_mul_f32 v40, v40, v22
        v_fma_mix_f32 v40, v23, v72, v40 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v41, v41, v22
        v_fma_mix_f32 v41, v23, v72, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v42, v42, v22
        v_fma_mix_f32 v42, v23, v73, v42 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v43, v43, v22
        v_fma_mix_f32 v43, v23, v73, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v44, v44, v22
        v_fma_mix_f32 v44, v23, v74, v44 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v45, v45, v22
        v_fma_mix_f32 v45, v23, v74, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v46, v46, v22
        v_fma_mix_f32 v46, v23, v75, v46 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v47, v47, v22
        v_fma_mix_f32 v47, v23, v75, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v48, v48, v22
        v_fma_mix_f32 v48, v23, v76, v48 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v49, v49, v22
        v_fma_mix_f32 v49, v23, v76, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v50, v50, v22
        v_fma_mix_f32 v50, v23, v77, v50 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v51, v51, v22
        v_fma_mix_f32 v51, v23, v77, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v52, v52, v22
        v_fma_mix_f32 v52, v23, v78, v52 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v53, v53, v22
        v_fma_mix_f32 v53, v23, v78, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v54, v54, v22
        v_fma_mix_f32 v54, v23, v79, v54 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v55, v55, v22
        v_fma_mix_f32 v55, v23, v79, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s22, s22, s49
        s_branch .Lwide
        // What the cache has left over when it is not a whole turn. A group whose position is past
        // the end is masked off entirely — its eight lanes share the predicate, so the reduction
        // inside the group never reads a lane the mask has turned off.
.Lgroup:
        s_lshr_b32 s52, s22, LOGKVBLOCK
        s_lshl_b32 s52, s52, 2
        s_load_dword s53, s[2:3], s52
        s_and_b32 s54, s22, KVBLOCK-1
        s_wait_kmcnt 0x0
        s_lshl_b32 s53, s53, LOGKVBLOCK
        s_add_u32 s53, s53, s54
        s_mul_i32 s56, s53, ROWBYTES
        s_lshl_b32 s57, s53, LOGROWELEMENTS
        s_wait_alu 0xfffe
        v_add_u32 v27, s56, v24
        v_add_u32 v26, s56, v25
        v_add_u32 v29, s57, v33
        v_lshlrev_b32 v29, 1, v29
        v_mov_b32 v34, s22
        v_add_u32 v34, v31, v34
        v_cmp_lt_u32 vcc_lo, v34, s14
        s_mov_b32 s24, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_load_dwordx2 v[58:59], v27, s[8:9]
        global_load_ushort v60, v26, s[8:9]
        global_load_dwordx4 v[61:64], v29, s[10:11]
        global_load_dwordx4 v[65:68], v29, s[10:11] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_xor_b32 v16, 0x88888888, v58
        v_xor_b32 v18, 0x88888888, v59
        v_and_b32 v17, 0x0f0f0f0f, v16
        v_lshrrev_b32 v16, 4, v16
        v_and_b32 v16, 0x0f0f0f0f, v16
        v_and_b32 v19, 0x0f0f0f0f, v18
        v_lshrrev_b32 v18, 4, v18
        v_and_b32 v18, 0x0f0f0f0f, v18
        v_dot4_i32_iu8 v20, v4, v17, v8 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v20, v5, v16, v20 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v20, v6, v19, v20 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v20, v7, v18, v20 neg_lo:[1,0,0]
        v_cvt_f32_i32 v20, v20
        v_cvt_f32_f16 v34, v60
        v_mul_f32 v20, v20, v34
        s_nop 1
        v_add_f32 v20, v20, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v20, v20, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v20, v20, v20 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v20, v9, v20
        v_max_f32 v21, v56, v20
        v_sub_f32 v22, v56, v21
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v22, v22
        v_sub_f32 v23, v20, v21
        v_mul_f32 v23, 0x3fb8aa3b, v23
        v_exp_f32 v23, v23
        v_mov_b32 v56, v21
        v_mul_f32 v57, v57, v22
        v_add_f32 v57, v57, v23
        v_mul_f32 v40, v40, v22
        v_fma_mix_f32 v40, v23, v61, v40 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v41, v41, v22
        v_fma_mix_f32 v41, v23, v61, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v42, v42, v22
        v_fma_mix_f32 v42, v23, v62, v42 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v43, v43, v22
        v_fma_mix_f32 v43, v23, v62, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v44, v44, v22
        v_fma_mix_f32 v44, v23, v63, v44 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v45, v45, v22
        v_fma_mix_f32 v45, v23, v63, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v46, v46, v22
        v_fma_mix_f32 v46, v23, v64, v46 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v47, v47, v22
        v_fma_mix_f32 v47, v23, v64, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v48, v48, v22
        v_fma_mix_f32 v48, v23, v65, v48 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v49, v49, v22
        v_fma_mix_f32 v49, v23, v65, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v50, v50, v22
        v_fma_mix_f32 v50, v23, v66, v50 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v51, v51, v22
        v_fma_mix_f32 v51, v23, v66, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v52, v52, v22
        v_fma_mix_f32 v52, v23, v67, v52 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v53, v53, v22
        v_fma_mix_f32 v53, v23, v67, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v54, v54, v22
        v_fma_mix_f32 v54, v23, v68, v54 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v55, v55, v22
        v_fma_mix_f32 v55, v23, v68, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_mov_b32 exec_lo, s24
        s_add_u32 s22, s22, s48
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s22, s14
        s_cbranch_scc1 .Lgroup
.Lmerge:
        // **The four groups of a wave are folded in registers before local memory sees them.**
        // Each holds its own maximum, total and row over the positions it answered. Doing it here
        // rather than through local memory keeps the slot count at one a wave, which is what the
        // merge below and the size the host declares are both written for.
        s_mov_b32 s60, 0x76543210
        s_mov_b32 s61, 0xfedcba98
        v_mov_b32 v24, v56 row_ror:8 row_mask:0xf bank_mask:0xf
        v_max_f32 v25, v56, v24
        v_max_f32 v25, v25, 0xff7fffff
        v_sub_f32 v22, v56, v25
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v22, v22
        v_sub_f32 v23, v24, v25
        v_mul_f32 v23, 0x3fb8aa3b, v23
        v_exp_f32 v23, v23
        v_mov_b32 v56, v25
        v_mov_b32 v26, v57 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v57, v57, v22
        v_fmac_f32 v57, v26, v23
        v_mov_b32 v27, v40 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v40, v40, v22
        v_fmac_f32 v40, v27, v23
        v_mov_b32 v27, v41 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v41, v41, v22
        v_fmac_f32 v41, v27, v23
        v_mov_b32 v27, v42 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v42, v42, v22
        v_fmac_f32 v42, v27, v23
        v_mov_b32 v27, v43 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v43, v43, v22
        v_fmac_f32 v43, v27, v23
        v_mov_b32 v27, v44 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v44, v44, v22
        v_fmac_f32 v44, v27, v23
        v_mov_b32 v27, v45 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v45, v45, v22
        v_fmac_f32 v45, v27, v23
        v_mov_b32 v27, v46 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v46, v46, v22
        v_fmac_f32 v46, v27, v23
        v_mov_b32 v27, v47 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v47, v47, v22
        v_fmac_f32 v47, v27, v23
        v_mov_b32 v27, v48 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v48, v48, v22
        v_fmac_f32 v48, v27, v23
        v_mov_b32 v27, v49 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v49, v49, v22
        v_fmac_f32 v49, v27, v23
        v_mov_b32 v27, v50 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v50, v50, v22
        v_fmac_f32 v50, v27, v23
        v_mov_b32 v27, v51 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v51, v51, v22
        v_fmac_f32 v51, v27, v23
        v_mov_b32 v27, v52 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v52, v52, v22
        v_fmac_f32 v52, v27, v23
        v_mov_b32 v27, v53 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v53, v53, v22
        v_fmac_f32 v53, v27, v23
        v_mov_b32 v27, v54 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v54, v54, v22
        v_fmac_f32 v54, v27, v23
        v_mov_b32 v27, v55 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v55, v55, v22
        v_fmac_f32 v55, v27, v23
        // the first eight lanes of each half now hold that half's whole row, sixteen elements each,
        // and write it in the element order the merge below reads
        v_lshrrev_b32 v36, 4, v1
        v_lshlrev_b32 v35, 10, v2
        v_lshlrev_b32 v27, 9, v36
        v_add_u32 v35, v35, v27
        v_lshlrev_b32 v27, 6, v30
        v_add_u32 v35, v35, v27
        v_and_b32 v27, 15, v1
        v_cmp_gt_u32 vcc_lo, 8, v27
        s_mov_b32 s24, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_store_b128 v35, v[40:43]
        ds_store_b128 v35, v[44:47] offset:16
        ds_store_b128 v35, v[48:51] offset:32
        ds_store_b128 v35, v[52:55] offset:48
        s_mov_b32 exec_lo, s24
        // a slot a head a wave, so the merge below can read one head's rows with a stride
        v_lshlrev_b32 v28, 1, v2
        v_add_u32 v28, v28, v36
        v_lshlrev_b32 v28, 2, v28
        v_cmp_eq_u32_e32 vcc_lo, 0, v27
        s_and_saveexec_b32 s24, vcc_lo
        ds_store_b32 v28, v56 offset:MAXOFF
        ds_store_b32 v28, v57 offset:SUMOFF
        s_mov_b32 exec_lo, s24
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // **One wave a head from here on.** The merge below is the same work for every wave that
        // runs it, so having thirty-two waves compute it and one publish was a redundancy the single
        // head could afford. With a head to each of the first waves it is not a redundancy any more:
        // wave zero answers the group's first head and wave one its second.
        v_cmp_gt_u32 vcc_lo, 2, v2
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Ldone
        // this wave's head of the group, and where its own row and totals sit
        v_add_u32 v3, v2, v3
        v_lshlrev_b32 v37, 7, v3
        v_add_u32 v37, s36, v37
        v_lshlrev_b32 v34, 2, v1
        v_add_u32 v37, v37, v34
        v_lshlrev_b32 v28, 2, v2
        // **The waves fold one after another rather than through a tree.** A tree needs a register
        // per wave, which compiles the wave count into the register allocation — and raising that
        // count is the whole point of naming it. This costs twelve registers at any width.
        v_mov_b32 v56, 0xff800000
        .set i, 0
        .rept WAVES
        ds_load_b32 v40, v28 offset:MAXOFF+8*i
        s_wait_dscnt 0x0
        v_max_f32 v56, v56, v40
        .set i, i+1
        .endr
        // **A slice of the cache can be empty**, and then every wave of it holds the maximum this
        // fold starts from. Subtracting that from itself is not a very small number, it is a NaN, and
        // one NaN reaching a total poisons the whole head. Clamping to the largest finite magnitude
        // leaves any real maximum untouched and turns an empty slice's weight into zero.
        v_max_f32 v56, v56, 0xff7fffff
        v_mov_b32 v60, 0
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        v_lshlrev_b32 v35, 4, v1
        v_lshlrev_b32 v34, 9, v2
        v_add_u32 v35, v35, v34
        .set i, 0
        .rept WAVES
        ds_load_b32 v40, v28 offset:MAXOFF+8*i
        ds_load_b32 v48, v28 offset:SUMOFF+8*i
        ds_load_b128 v[16:19], v35 offset:1024*i
        s_wait_dscnt 0x0
        v_sub_f32 v41, v40, v56
        v_mul_f32 v41, 0x3fb8aa3b, v41
        v_exp_f32 v41, v41
        s_nop 1
        v_fmac_f32 v60, v48, v41
        v_fmac_f32 v8, v16, v41
        v_fmac_f32 v9, v17, v41
        v_fmac_f32 v10, v18, v41
        v_fmac_f32 v11, v19, v41
        .set i, i+1
        .endr
        // **The slices of one head are folded across workgroups, not only across waves.** A
        // workgroup lives on one compute unit and this model has thirty-two heads on a board of
        // sixty-four, so cutting a head into slices is the only way the second half of the card sees
        // this work at all. Each slice publishes the row it accumulated together with its maximum and
        // its total; the slice that finds itself last folds them and writes the answer. Nobody waits
        // on anybody, so a head with more slices than the board holds at once cannot deadlock.
        //
        // The fold is the same rule as the one across waves above — a maximum, then a weighted sum —
        // and it is associative, so cutting a head differently changes only the order of the
        // roundings.
        s_cmp_eq_u32 s41, 0
        s_cbranch_scc1 .Lwhole
        v_readfirstlane_b32 s52, v3
        s_lshl_b32 s53, s52, s40
        s_add_u32 s54, s53, s39
        s_add_u32 s58, s41, 1
        v_lshlrev_b32 v68, 4, v1
        // this slice's maximum and total
        s_lshl_b32 s55, s54, 4
        v_mov_b32 v63, s55
        v_mov_b32 v57, v60
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_mov_b32 s56, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_dwordx2 v63, v[56:57], s[44:45] scope:SCOPE_DEV
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s56
        // and the row it accumulated, four elements a lane
        s_lshl_b32 s55, s54, 9
        s_wait_alu 0xfffe
        v_mov_b32 v67, s55
        v_add_u32 v67, v68, v67
        global_store_dwordx4 v67, v[8:11], s[12:13] scope:SCOPE_DEV
        s_wait_storecnt 0x0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // announce the slice
        v_mov_b32 v64, s52
        v_lshlrev_b32 v64, 2, v64
        v_mov_b32 v65, 1
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_mov_b32 s56, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_atomic_add_u32 v66, v64, v65, s[46:47] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s56
        v_readfirstlane_b32 s57, v66
        s_add_u32 s57, s57, 1
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s57, s58
        s_cbranch_scc1 .Ldone
        // the last slice folds every slice of this head
        s_lshl_b32 s59, s53, 4
        s_lshl_b32 s61, s53, 9
        v_mov_b32 v56, 0xff800000
        v_mov_b32 v63, s59
        s_mov_b32 s60, 0
.Lslicemax:
        global_load_dwordx2 v[58:59], v63, s[44:45] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_max_f32 v56, v56, v58
        v_add_u32 v63, 16, v63
        s_add_u32 s60, s60, 1
        s_cmp_lt_u32 s60, s58
        s_cbranch_scc1 .Lslicemax
        v_max_f32 v56, v56, 0xff7fffff
        v_mov_b32 v60, 0
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        v_mov_b32 v63, s59
        v_mov_b32 v67, s61
        v_add_u32 v67, v68, v67
        s_mov_b32 s60, 0
.Lslicefold:
        global_load_dwordx2 v[58:59], v63, s[44:45] scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v67, s[12:13] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_sub_f32 v41, v58, v56
        v_mul_f32 v41, 0x3fb8aa3b, v41
        v_exp_f32 v41, v41
        s_nop 1
        v_fmac_f32 v60, v59, v41
        v_fmac_f32 v8, v16, v41
        v_fmac_f32 v9, v17, v41
        v_fmac_f32 v10, v18, v41
        v_fmac_f32 v11, v19, v41
        v_add_u32 v63, 16, v63
        v_add_u32 v67, 512, v67
        s_wait_alu 0xfffe
        s_add_u32 s60, s60, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s60, s58
        s_cbranch_scc1 .Lslicefold
        // the counter goes back to zero for the next step: every other slice of this head has
        // already passed it, so there is nobody left to race with
        v_mov_b32 v65, 0
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_mov_b32 s56, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_dword v64, v65, s[46:47] scope:SCOPE_DEV
        s_wait_storecnt 0x0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s56
.Lwhole:
        v_rcp_f32 v60, v60
        v_mov_b32 v61, 0
        v_mov_b32 v62, 0
        v_mul_f32 v8, v8, v60
        v_mul_f32 v9, v9, v60
        v_mul_f32 v10, v10, v60
        v_mul_f32 v11, v11, v60
        v_lshlrev_b32 v39, 2, v37
        // every wave that got this far owns a head of its own, so none of them stands aside
        s_mov_b32 s25, exec_lo
        global_store_dwordx4 v39, v[8:11], s[4:5]
        s_cmp_lg_u64 s[16:17], 0
        s_cbranch_scc0 .Ldone
        v_and_b32 v20, 0x7fffffff, v8
        v_and_b32 v21, 0x7fffffff, v9
        v_and_b32 v22, 0x7fffffff, v10
        v_and_b32 v23, 0x7fffffff, v11
        v_max_f32 v20, v20, v21
        v_max_f32 v22, v22, v23
        v_max_f32 v20, v20, v22
        s_nop 3
        v_max_f32 v20, v20, v20 row_shr:1 bound_ctrl:0
        v_max_f32 v20, v20, v20 row_shr:2 bound_ctrl:0
        v_max_f32 v20, v20, v20 row_shr:4 bound_ctrl:0
        s_nop 3
        v_readlane_b32 s26, v20, 7
        v_readlane_b32 s27, v20, 15
        v_readlane_b32 s28, v20, 23
        v_readlane_b32 s29, v20, 31
        v_lshrrev_b32 v35, 3, v1
        v_mov_b32 v20, s26
        v_mov_b32 v21, s27
        v_cmp_le_u32_e32 vcc_lo, 1, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v20, v20, v21, vcc_lo
        v_mov_b32 v21, s28
        v_cmp_le_u32_e32 vcc_lo, 2, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v20, v20, v21, vcc_lo
        v_mov_b32 v21, s29
        v_cmp_le_u32_e32 vcc_lo, 3, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v20, v20, v21, vcc_lo
        v_mov_b32 v21, 0x42fe0000
        div_f32 v24, v20, v21, v30, v31, v32, v33, v34
        v_mov_b32 v21, 0x3f800000
        div_f32 v25, v21, v24, v30, v31, v32, v33, v34
        v_cmp_neq_f32_e32 vcc_lo, 0, v24
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v25, 0, v25, vcc_lo
        v_mul_f32 v26, v8, v25
        v_mul_f32 v27, v9, v25
        v_mul_f32 v28, v10, v25
        v_mul_f32 v29, v11, v25
        v_rndne_f32 v26, v26
        v_rndne_f32 v27, v27
        v_rndne_f32 v28, v28
        v_rndne_f32 v29, v29
        v_cvt_i32_f32 v26, v26
        v_cvt_i32_f32 v27, v27
        v_cvt_i32_f32 v28, v28
        v_cvt_i32_f32 v29, v29
        v_and_b32 v26, 0xff, v26
        v_and_b32 v27, 0xff, v27
        v_and_b32 v28, 0xff, v28
        v_and_b32 v29, 0xff, v29
        v_lshl_or_b32 v26, v27, 8, v26
        v_lshl_or_b32 v26, v28, 16, v26
        v_lshl_or_b32 v26, v29, 24, v26
        v_lshlrev_b32 v30, 2, v3
        v_add_u32 v30, v30, v35
        v_mul_u32_u24 v31, 36, v30
        v_and_b32 v32, 7, v1
        v_lshlrev_b32 v32, 2, v32
        v_add_u32 v33, v31, v32
        global_store_dword v33, v26, s[16:17] offset:4
        v_cmp_eq_u32_e32 vcc_lo, 0, v32
        s_and_saveexec_b32 s30, vcc_lo
        global_store_dword v31, v24, s[16:17]
        s_mov_b32 exec_lo, s30
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s25
        s_endpgm
