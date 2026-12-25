// =============================================================================
// File: attention_decode_fused_fp8_h12_gfx1201_v1.s
// Description: Project-owned gfx1201 fused decode attention over the dense engine's FP8 cache of one card's share of a tensor-parallel group's heads (ADR-0050 amendment of 2026-11-27): 12 heads of one hundred and twenty-eight over 3 key heads, a query row of 1536 and a cache row of 384 elements. The whole model's FP8 program's transformation emitted at this geometry, so every head answers what it answers.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_decode_fused_fp8_h12_gfx1201_v1.s
// =============================================================================

        .text
        // **The shape of the workgroup, in one place.** Thirty-two waves, and a wave takes four
        // positions of the cache at a time rather than one: its lanes are four groups of eight,
        // each group answering its own position and holding sixteen elements of the head a lane.
        //
        // **This is what the stage costs, and the cost is instruction count.** Measured by
        // removal, one instruction in the position fold is worth about `37 us` a token over a
        // response of four thousand. One position to a wave paid two things per position that this
        // shape pays once per four: a reduction across all thirty-two lanes, and the softmax
        // bookkeeping, which every lane computes redundantly because the whole wave shares one
        // position. Eight lanes to a position makes the reduction three instructions instead of
        // six, and divides the bookkeeping by four.
        //
        // **It is not the same arithmetic to the last bit.** The dot product is summed over a
        // different tree — sixteen elements in a lane and then eight lanes, where it was four and
        // then thirty-two — so the roundings differ. Nothing else about the answer changes.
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
        .set KVBLOCK, 16
        .set LOGKVBLOCK, 4
        .set POSITIONS, 2
        .if (POSITIONS > KVBLOCK) || (KVBLOCK % POSITIONS) != 0
        .error "a wave answers positions that do not lie in one cache block, so one entry of the block table cannot address its run"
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

        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dwordx2 s[2:3], s[0:1], 0x28
        s_load_dword s18, s[0:1], 0x34
        s_load_dwordx2 s[16:17], s[0:1], 0x38
        // the slices one head is cut into, as a shift and a mask, then where the slices leave their
        // maxima and totals and where they announce themselves
        s_load_dwordx2 s[40:41], s[0:1], 0x68
        s_load_dwordx4 s[44:47], s[0:1], 0x70
        // **How many of a head's slices one workgroup walks, as a shift** (the word at 0x80; zero is
        // one slice a workgroup). A slice is folded the same way whichever workgroup walks it, so the
        // answer's bits follow the slices alone and the grid is free to follow the pass: `s79` and
        // `s80` cut the identifier by the workgroups, `s81` is the stride between one workgroup's
        // slices.
        s_load_dword s78, s[0:1], 0x80
        s_load_dwordx4 s[24:27], s[0:1], 0x40
        s_load_dwordx4 s[28:31], s[0:1], 0x50
        s_load_dword s33, s[0:1], 0x64
        s_wait_kmcnt 0x0
        s_sub_u32 s79, s40, s78
        s_lshr_b32 s80, s41, s78
        s_add_u32 s81, s80, 1
        v_mov_b32 v3, ttmp9
        // The identifier carries the group of heads in its low bits, then the slice, then the
        // sequence. A group is the heads one workgroup answers, and they share a key head, so its
        // cache is read once for all of them rather than once for each.
        v_lshrrev_b32 v34, 3, v3
        v_and_b32 v33, s80, v34
        v_readfirstlane_b32 s39, v33
        v_lshrrev_b32 v67, s79, v34
        // `v3` carries the group's **first** head from here on, not the group: everything below it —
        // the key head, the query address, the row a slice publishes — is written against a head, and
        // the group's other heads are that one plus the wave's half.
        v_and_b32 v3, 7, v3
        v_readfirstlane_b32 s34, v67
        s_mul_i32 s36, s34, 1536
        s_mul_i32 s37, s34, 384
        s_lshl_b32 s15, s34, 4
        s_load_dword s19, s[2:3], s15
        s_load_dword s32, s[2:3], s15 offset:0x4
        s_load_dwordx2 s[52:53], s[2:3], s15 offset:0x8
        s_wait_kmcnt 0x0
        s_mov_b64 s[2:3], s[52:53]
        s_add_u32 s14, s19, 1
        // **Each sequence of the dispatch folds its slices in a scratch block of its own**, the
        // stride between blocks read at 0x30: a dispatch of several sliced rows then runs them at
        // once, each over the same block layout one row alone uses. A stride of zero is the
        // one-row dispatch, unchanged.
        s_load_dword s62, s[0:1], 0x30
        s_wait_kmcnt 0x0
        s_mul_i32 s62, s62, s34
        s_add_u32 s12, s12, s62
        s_addc_u32 s13, s13, 0
        s_add_u32 s44, s44, s62
        s_addc_u32 s45, s45, 0
        s_add_u32 s46, s46, s62
        s_addc_u32 s47, s47, 0
        // a padding group of a share whose groups are no power of two answers nothing
        v_cmp_gt_u32 vcc_lo, 6, v3
        s_cbranch_vccz .Lidle
        v_lshlrev_b32 v3, 1, v3
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_readfirstlane_b32 s20, v2
        v_lshlrev_b32 v37, 7, v3
        v_add_u32 v37, s36, v37
        v_lshlrev_b32 v38, 2, v1
        v_add_u32 v37, v37, v38
        v_lshlrev_b32 v39, 2, v37
        // the group's heads sit one after another in the query, so the second is the same address
        // half a kilobyte on
        global_load_dwordx4 v[4:7], v39, s[6:7]
        global_load_dwordx4 v[8:11], v39, s[6:7] offset:512
        v_lshlrev_b32 v40, 3, v1
        s_mul_i32 s22, s19, 256
        v_add_u32 v40, s22, v40
        global_load_dwordx2 v[41:42], v40, s[24:25]
        global_load_dwordx2 v[43:44], v40, s[26:27]
        v_lshrrev_b32 v48, 2, v3
        v_lshlrev_b32 v48, 7, v48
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
        s_lshr_b32 s52, s19, LOGKVBLOCK
        s_lshl_b32 s52, s52, 2
        s_load_dword s53, s[2:3], s52
        s_and_b32 s54, s19, KVBLOCK-1
        s_wait_kmcnt 0x0
        s_mul_i32 s23, s53, 6336
        s_mul_i32 s53, s53, 6144
        s_mul_i32 s52, s54, 384
        s_lshl_b32 s54, s54, 2
        s_wait_alu 0xfffe
        s_add_u32 s51, s23, s54
        s_add_u32 s51, s51, 6144
        s_add_u32 s23, s23, s52
        s_add_u32 s53, s53, s52
        v_mov_b32 v62, 0x43e00000
        v_mov_b32 v63, 0xc3e00000
        s_mov_b32 s35, 0x76543210
        s_mov_b32 s42, 0xfedcba98
        v_mul_f32 v58, 0, v50
        v_add_f32 v50, v58, v50
        v_mul_f32 v58, 0, v51
        v_add_f32 v51, v58, v51
        v_mul_f32 v58, 0, v52
        v_add_f32 v52, v58, v52
        v_mul_f32 v58, 0, v53
        v_add_f32 v53, v58, v53
        v_mul_f32 v58, 0, v54
        v_med3_num_f32 v54, v54, v63, v62
        v_add_f32 v54, v58, v54
        v_mul_f32 v58, 0, v55
        v_med3_num_f32 v55, v55, v63, v62
        v_add_f32 v55, v58, v55
        v_mul_f32 v58, 0, v56
        v_med3_num_f32 v56, v56, v63, v62
        v_add_f32 v56, v58, v56
        v_mul_f32 v58, 0, v57
        v_med3_num_f32 v57, v57, v63, v62
        v_add_f32 v57, v58, v57
        v_mov_b32 v59, 0
        v_max_num_f32 v59, |v50|, v59
        v_max_num_f32 v59, |v51|, v59
        v_max_num_f32 v59, |v52|, v59
        v_max_num_f32 v59, |v53|, v59
        v_max_num_f32_dpp v59, v59, v59 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v59, v59, v59 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v59, v59, v59 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v59, v59, v59 row_xmask:8 row_mask:0xf bank_mask:0xf
        s_nop 1
        v_permlanex16_b32 v58, v59, s35, s42
        v_max_num_f32 v59, v58, v59
        v_max_num_f32 v59, 0x0da24260, v59
        v_and_b32 v59, 0x7f800000, v59
        v_subrev_u32 v59, 0x03800000, v59
        v_sub_u32 v60, 0x7f000000, v59
        v_mul_f32 v50, v60, v50
        v_mul_f32 v51, v60, v51
        v_mul_f32 v52, v60, v52
        v_mul_f32 v53, v60, v53
        v_cvt_pk_fp8_f32 v61, v50, v51
        v_cvt_pk_fp8_f32 v61, v52, v53 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v64, v54, v55
        v_cvt_pk_fp8_f32 v64, v56, v57 op_sel:[0,0,1]
        s_wait_alu 0xfffe
        v_add_u32 v65, s23, v48
        v_add_u32 v66, s53, v48
        global_store_dword v65, v61, s[8:9]
        global_store_dword v66, v64, s[10:11]
        v_lshrrev_b32 v68, 2, v3
        v_lshlrev_b32 v68, 6, v68
        v_add_u32 v68, s51, v68
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_saveexec_b32 s21, vcc_lo
        global_store_dword v68, v59, s[8:9]
        s_mov_b32 exec_lo, s21
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // **A nonzero word at 0x60 asks for the append alone.** A verify pass appends every row of
        // a run before any row attends, and that first pass needs nothing past this point.
        s_load_dword s63, s[0:1], 0x60
        s_wait_kmcnt 0x0
        s_cmp_lg_u32 s63, 0
        s_cbranch_scc1 .Ldone
        // Where this wave reads the cache. A lane holds sixteen elements of the head, so the
        // eight lanes of a group cover it — and the key head comes from the group of heads rather
        // than from one of them, so the two halves of the wave read the same bytes at the same
        // address and the coalescer merges them into one request.
        v_lshrrev_b32 v33, 2, v3
        v_lshlrev_b32 v33, 7, v33
        v_mov_b32 v34, 0
        v_add_u32 v33, v33, v34
        // which position of this wave's run the lane's group answers
        v_lshrrev_b32 v31, 3, v1
        v_and_b32 v31, 1, v31
        v_mul_u32_u24 v34, 384, v31
        v_add_u32 v33, v33, v34
        v_and_b32 v30, 7, v1
        v_lshlrev_b32 v34, 4, v30
        v_add_u32 v33, v33, v34
        v_mov_b32 v28, v33
        v_lshrrev_b32 v26, 2, v3
        v_lshlrev_b32 v26, 6, v26
        v_lshlrev_b32 v24, 2, v31
        v_add_u32 v26, v26, v24
        s_wait_loadcnt 0x0
        // **The query arrives four elements a lane and the loop wants sixteen.** It goes through
        // local memory once, inside the wave, so a wait is enough and no barrier is needed — and
        // it is the wave's own block of the accumulator area, which nothing has written yet.
        v_lshlrev_b32 v20, 10, v2
        v_lshlrev_b32 v21, 4, v1
        v_add_u32 v21, v20, v21
        ds_store_b128 v21, v[4:7]
        ds_store_b128 v21, v[8:11] offset:512
        s_wait_dscnt 0x0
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
        // one slice of the head from here to its publication; a walk comes back for the next
.Lslice:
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
        s_mov_b32 s21, WAVES*4096
        s_lshl_b32 s21, s21, s40
        s_mov_b32 s48, WAVES*2
        s_lshl_b32 s48, s48, s40
        s_mul_i32 s49, s48, UNROLL
        s_mul_i32 s50, s48, UNROLL-1
        s_wait_alu 0xfffe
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
        s_wait_alu 0xfffe
        s_lshl_b32 s52, s52, 2
        s_load_dword s53, s[2:3], s52
        s_and_b32 s54, s22, KVBLOCK-1
        s_wait_kmcnt 0x0
        s_mul_i32 s23, s53, 6336
        s_mul_i32 s53, s53, 6144
        s_wait_alu 0xfffe
        s_mul_i32 s52, s54, 384
        s_lshl_b32 s54, s54, 2
        s_wait_alu 0xfffe
        s_add_u32 s51, s23, s54
        s_wait_alu 0xfffe
        s_add_u32 s51, s51, 6144
        s_add_u32 s23, s23, s52
        s_add_u32 s53, s53, s52
        s_wait_alu 0xfffe
        v_mov_b32 v29, s53
        v_add_u32 v29, v28, v29
        v_add_u32 v27, s23, v28
        v_add_u32 v25, s51, v26
        global_load_dwordx4 v[58:61], v27, s[8:9]
        global_load_dword v62, v25, s[8:9]
        global_load_dwordx4 v[66:69], v29, s[10:11]
        s_add_u32 s55, s22, s48
        s_wait_alu 0xfffe
        s_lshr_b32 s52, s55, LOGKVBLOCK
        s_wait_alu 0xfffe
        s_lshl_b32 s52, s52, 2
        s_load_dword s53, s[2:3], s52
        s_and_b32 s54, s55, KVBLOCK-1
        s_wait_kmcnt 0x0
        s_mul_i32 s23, s53, 6336
        s_mul_i32 s53, s53, 6144
        s_wait_alu 0xfffe
        s_mul_i32 s52, s54, 384
        s_lshl_b32 s54, s54, 2
        s_wait_alu 0xfffe
        s_add_u32 s51, s23, s54
        s_wait_alu 0xfffe
        s_add_u32 s51, s51, 6144
        s_add_u32 s23, s23, s52
        s_add_u32 s53, s53, s52
        s_wait_alu 0xfffe
        v_mov_b32 v29, s53
        v_add_u32 v29, v28, v29
        v_add_u32 v27, s23, v28
        v_add_u32 v25, s51, v26
        global_load_dwordx4 v[74:77], v27, s[8:9]
        global_load_dword v78, v25, s[8:9]
        global_load_dwordx4 v[82:85], v29, s[10:11]
        s_wait_loadcnt 0x3
        v_cvt_pk_f32_fp8 v[63:64], v58 op_sel:[0,0]
        v_fma_f32 v20, v4, v63, 0
        v_fmac_f32 v20, v5, v64
        v_cvt_pk_f32_fp8 v[63:64], v58 op_sel:[1,0]
        v_fmac_f32 v20, v6, v63
        v_fmac_f32 v20, v7, v64
        v_cvt_pk_f32_fp8 v[63:64], v59 op_sel:[0,0]
        v_fmac_f32 v20, v8, v63
        v_fmac_f32 v20, v9, v64
        v_cvt_pk_f32_fp8 v[63:64], v59 op_sel:[1,0]
        v_fmac_f32 v20, v10, v63
        v_fmac_f32 v20, v11, v64
        v_cvt_pk_f32_fp8 v[63:64], v60 op_sel:[0,0]
        v_fmac_f32 v20, v12, v63
        v_fmac_f32 v20, v13, v64
        v_cvt_pk_f32_fp8 v[63:64], v60 op_sel:[1,0]
        v_fmac_f32 v20, v14, v63
        v_fmac_f32 v20, v15, v64
        v_cvt_pk_f32_fp8 v[63:64], v61 op_sel:[0,0]
        v_fmac_f32 v20, v16, v63
        v_fmac_f32 v20, v17, v64
        v_cvt_pk_f32_fp8 v[63:64], v61 op_sel:[1,0]
        v_fmac_f32 v20, v18, v63
        v_fmac_f32 v20, v19, v64
        s_nop 1
        v_add_f32 v20, v20, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v20, v20, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v20, v20, v20 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v20, 0x3db504f3, v20
        v_mul_f32 v20, v20, v62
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
        v_cvt_pk_f32_fp8 v[63:64], v66 op_sel:[0,0]
        v_mul_f32 v40, v40, v22
        v_fmac_f32 v40, v23, v63
        v_mul_f32 v41, v41, v22
        v_fmac_f32 v41, v23, v64
        v_cvt_pk_f32_fp8 v[63:64], v66 op_sel:[1,0]
        v_mul_f32 v42, v42, v22
        v_fmac_f32 v42, v23, v63
        v_mul_f32 v43, v43, v22
        v_fmac_f32 v43, v23, v64
        v_cvt_pk_f32_fp8 v[63:64], v67 op_sel:[0,0]
        v_mul_f32 v44, v44, v22
        v_fmac_f32 v44, v23, v63
        v_mul_f32 v45, v45, v22
        v_fmac_f32 v45, v23, v64
        v_cvt_pk_f32_fp8 v[63:64], v67 op_sel:[1,0]
        v_mul_f32 v46, v46, v22
        v_fmac_f32 v46, v23, v63
        v_mul_f32 v47, v47, v22
        v_fmac_f32 v47, v23, v64
        v_cvt_pk_f32_fp8 v[63:64], v68 op_sel:[0,0]
        v_mul_f32 v48, v48, v22
        v_fmac_f32 v48, v23, v63
        v_mul_f32 v49, v49, v22
        v_fmac_f32 v49, v23, v64
        v_cvt_pk_f32_fp8 v[63:64], v68 op_sel:[1,0]
        v_mul_f32 v50, v50, v22
        v_fmac_f32 v50, v23, v63
        v_mul_f32 v51, v51, v22
        v_fmac_f32 v51, v23, v64
        v_cvt_pk_f32_fp8 v[63:64], v69 op_sel:[0,0]
        v_mul_f32 v52, v52, v22
        v_fmac_f32 v52, v23, v63
        v_mul_f32 v53, v53, v22
        v_fmac_f32 v53, v23, v64
        v_cvt_pk_f32_fp8 v[63:64], v69 op_sel:[1,0]
        v_mul_f32 v54, v54, v22
        v_fmac_f32 v54, v23, v63
        v_mul_f32 v55, v55, v22
        v_fmac_f32 v55, v23, v64
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_pk_f32_fp8 v[79:80], v74 op_sel:[0,0]
        v_fma_f32 v20, v4, v79, 0
        v_fmac_f32 v20, v5, v80
        v_cvt_pk_f32_fp8 v[79:80], v74 op_sel:[1,0]
        v_fmac_f32 v20, v6, v79
        v_fmac_f32 v20, v7, v80
        v_cvt_pk_f32_fp8 v[79:80], v75 op_sel:[0,0]
        v_fmac_f32 v20, v8, v79
        v_fmac_f32 v20, v9, v80
        v_cvt_pk_f32_fp8 v[79:80], v75 op_sel:[1,0]
        v_fmac_f32 v20, v10, v79
        v_fmac_f32 v20, v11, v80
        v_cvt_pk_f32_fp8 v[79:80], v76 op_sel:[0,0]
        v_fmac_f32 v20, v12, v79
        v_fmac_f32 v20, v13, v80
        v_cvt_pk_f32_fp8 v[79:80], v76 op_sel:[1,0]
        v_fmac_f32 v20, v14, v79
        v_fmac_f32 v20, v15, v80
        v_cvt_pk_f32_fp8 v[79:80], v77 op_sel:[0,0]
        v_fmac_f32 v20, v16, v79
        v_fmac_f32 v20, v17, v80
        v_cvt_pk_f32_fp8 v[79:80], v77 op_sel:[1,0]
        v_fmac_f32 v20, v18, v79
        v_fmac_f32 v20, v19, v80
        s_nop 1
        v_add_f32 v20, v20, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v20, v20, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v20, v20, v20 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v20, 0x3db504f3, v20
        v_mul_f32 v20, v20, v78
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
        v_cvt_pk_f32_fp8 v[79:80], v82 op_sel:[0,0]
        v_mul_f32 v40, v40, v22
        v_fmac_f32 v40, v23, v79
        v_mul_f32 v41, v41, v22
        v_fmac_f32 v41, v23, v80
        v_cvt_pk_f32_fp8 v[79:80], v82 op_sel:[1,0]
        v_mul_f32 v42, v42, v22
        v_fmac_f32 v42, v23, v79
        v_mul_f32 v43, v43, v22
        v_fmac_f32 v43, v23, v80
        v_cvt_pk_f32_fp8 v[79:80], v83 op_sel:[0,0]
        v_mul_f32 v44, v44, v22
        v_fmac_f32 v44, v23, v79
        v_mul_f32 v45, v45, v22
        v_fmac_f32 v45, v23, v80
        v_cvt_pk_f32_fp8 v[79:80], v83 op_sel:[1,0]
        v_mul_f32 v46, v46, v22
        v_fmac_f32 v46, v23, v79
        v_mul_f32 v47, v47, v22
        v_fmac_f32 v47, v23, v80
        v_cvt_pk_f32_fp8 v[79:80], v84 op_sel:[0,0]
        v_mul_f32 v48, v48, v22
        v_fmac_f32 v48, v23, v79
        v_mul_f32 v49, v49, v22
        v_fmac_f32 v49, v23, v80
        v_cvt_pk_f32_fp8 v[79:80], v84 op_sel:[1,0]
        v_mul_f32 v50, v50, v22
        v_fmac_f32 v50, v23, v79
        v_mul_f32 v51, v51, v22
        v_fmac_f32 v51, v23, v80
        v_cvt_pk_f32_fp8 v[79:80], v85 op_sel:[0,0]
        v_mul_f32 v52, v52, v22
        v_fmac_f32 v52, v23, v79
        v_mul_f32 v53, v53, v22
        v_fmac_f32 v53, v23, v80
        v_cvt_pk_f32_fp8 v[79:80], v85 op_sel:[1,0]
        v_mul_f32 v54, v54, v22
        v_fmac_f32 v54, v23, v79
        v_mul_f32 v55, v55, v22
        v_fmac_f32 v55, v23, v80
        s_add_u32 s22, s22, s49
        s_branch .Lwide
        // What the cache has left over when it is not a whole turn. A group whose position is past
        // the end is masked off entirely — its eight lanes share the predicate, so the reduction
        // inside the group never reads a lane the mask has turned off.
.Lgroup:
        s_lshr_b32 s52, s22, LOGKVBLOCK
        s_wait_alu 0xfffe
        s_lshl_b32 s52, s52, 2
        s_load_dword s53, s[2:3], s52
        s_and_b32 s54, s22, KVBLOCK-1
        s_wait_kmcnt 0x0
        s_mul_i32 s23, s53, 6336
        s_mul_i32 s53, s53, 6144
        s_wait_alu 0xfffe
        s_mul_i32 s52, s54, 384
        s_lshl_b32 s54, s54, 2
        s_wait_alu 0xfffe
        s_add_u32 s51, s23, s54
        s_wait_alu 0xfffe
        s_add_u32 s51, s51, 6144
        s_add_u32 s23, s23, s52
        s_add_u32 s53, s53, s52
        s_wait_alu 0xfffe
        v_mov_b32 v29, s53
        v_add_u32 v29, v28, v29
        v_add_u32 v27, s23, v28
        v_add_u32 v25, s51, v26
        v_mov_b32 v24, s22
        v_add_u32 v24, v31, v24
        v_cmp_lt_u32 vcc_lo, v24, s14
        s_mov_b32 s24, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_load_dwordx4 v[58:61], v27, s[8:9]
        global_load_dword v62, v25, s[8:9]
        global_load_dwordx4 v[66:69], v29, s[10:11]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_pk_f32_fp8 v[63:64], v58 op_sel:[0,0]
        v_fma_f32 v20, v4, v63, 0
        v_fmac_f32 v20, v5, v64
        v_cvt_pk_f32_fp8 v[63:64], v58 op_sel:[1,0]
        v_fmac_f32 v20, v6, v63
        v_fmac_f32 v20, v7, v64
        v_cvt_pk_f32_fp8 v[63:64], v59 op_sel:[0,0]
        v_fmac_f32 v20, v8, v63
        v_fmac_f32 v20, v9, v64
        v_cvt_pk_f32_fp8 v[63:64], v59 op_sel:[1,0]
        v_fmac_f32 v20, v10, v63
        v_fmac_f32 v20, v11, v64
        v_cvt_pk_f32_fp8 v[63:64], v60 op_sel:[0,0]
        v_fmac_f32 v20, v12, v63
        v_fmac_f32 v20, v13, v64
        v_cvt_pk_f32_fp8 v[63:64], v60 op_sel:[1,0]
        v_fmac_f32 v20, v14, v63
        v_fmac_f32 v20, v15, v64
        v_cvt_pk_f32_fp8 v[63:64], v61 op_sel:[0,0]
        v_fmac_f32 v20, v16, v63
        v_fmac_f32 v20, v17, v64
        v_cvt_pk_f32_fp8 v[63:64], v61 op_sel:[1,0]
        v_fmac_f32 v20, v18, v63
        v_fmac_f32 v20, v19, v64
        s_nop 1
        v_add_f32 v20, v20, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v20, v20, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v20, v20, v20 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v20, 0x3db504f3, v20
        v_mul_f32 v20, v20, v62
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
        v_cvt_pk_f32_fp8 v[63:64], v66 op_sel:[0,0]
        v_mul_f32 v40, v40, v22
        v_fmac_f32 v40, v23, v63
        v_mul_f32 v41, v41, v22
        v_fmac_f32 v41, v23, v64
        v_cvt_pk_f32_fp8 v[63:64], v66 op_sel:[1,0]
        v_mul_f32 v42, v42, v22
        v_fmac_f32 v42, v23, v63
        v_mul_f32 v43, v43, v22
        v_fmac_f32 v43, v23, v64
        v_cvt_pk_f32_fp8 v[63:64], v67 op_sel:[0,0]
        v_mul_f32 v44, v44, v22
        v_fmac_f32 v44, v23, v63
        v_mul_f32 v45, v45, v22
        v_fmac_f32 v45, v23, v64
        v_cvt_pk_f32_fp8 v[63:64], v67 op_sel:[1,0]
        v_mul_f32 v46, v46, v22
        v_fmac_f32 v46, v23, v63
        v_mul_f32 v47, v47, v22
        v_fmac_f32 v47, v23, v64
        v_cvt_pk_f32_fp8 v[63:64], v68 op_sel:[0,0]
        v_mul_f32 v48, v48, v22
        v_fmac_f32 v48, v23, v63
        v_mul_f32 v49, v49, v22
        v_fmac_f32 v49, v23, v64
        v_cvt_pk_f32_fp8 v[63:64], v68 op_sel:[1,0]
        v_mul_f32 v50, v50, v22
        v_fmac_f32 v50, v23, v63
        v_mul_f32 v51, v51, v22
        v_fmac_f32 v51, v23, v64
        v_cvt_pk_f32_fp8 v[63:64], v69 op_sel:[0,0]
        v_mul_f32 v52, v52, v22
        v_fmac_f32 v52, v23, v63
        v_mul_f32 v53, v53, v22
        v_fmac_f32 v53, v23, v64
        v_cvt_pk_f32_fp8 v[63:64], v69 op_sel:[1,0]
        v_mul_f32 v54, v54, v22
        v_fmac_f32 v54, v23, v63
        v_mul_f32 v55, v55, v22
        v_fmac_f32 v55, v23, v64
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
        s_mov_b32 s82, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Lnext
        // the merge below takes the head and half the query's registers: a walk needs them again
        v_mov_b32 v70, v3
        v_mov_b32 v71, v8
        v_mov_b32 v72, v9
        v_mov_b32 v73, v10
        v_mov_b32 v74, v11
        v_mov_b32 v75, v16
        v_mov_b32 v76, v17
        v_mov_b32 v77, v18
        v_mov_b32 v78, v19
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
        s_wait_alu 0xfffe
        s_add_u32 s54, s53, s39
        s_add_u32 s58, s41, 1
        v_lshlrev_b32 v68, 4, v1
        // this slice's maximum and total
        s_wait_alu 0xfffe
        s_lshl_b32 s55, s54, 4
        s_wait_alu 0xfffe
        v_mov_b32 v63, s55
        v_mov_b32 v57, v60
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_mov_b32 s56, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_dwordx2 v63, v[56:57], s[44:45] scope:SCOPE_DEV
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
        s_wait_alu 0xf1ff
        v_mov_b32 v64, s52
        v_lshlrev_b32 v64, 2, v64
        v_mov_b32 v65, 1
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_mov_b32 s56, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_atomic_add_u32 v66, v64, v65, s[46:47] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s56
        v_readfirstlane_b32 s57, v66
        s_add_u32 s57, s57, 1
        s_cmp_lg_u32 s57, s58
        s_cbranch_scc1 .Lheld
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
        // **A walk.** A wave that merged gets its registers back; every wave then takes the
        // workgroup's next slice, or ends where there is none. The second barrier keeps a wave from
        // writing the next slice's rows into local memory while the merging waves still read this
        // slice's (held before the next slice's rows instead, so the others work through the
        // publication, it measured the same). The slice that announces last is some workgroup's
        // last, so the fold above never comes back here.
.Lheld:
        v_mov_b32 v3, v70
        v_mov_b32 v8, v71
        v_mov_b32 v9, v72
        v_mov_b32 v10, v73
        v_mov_b32 v11, v74
        v_mov_b32 v16, v75
        v_mov_b32 v17, v76
        v_mov_b32 v18, v77
        v_mov_b32 v19, v78
.Lnext:
        s_mov_b32 exec_lo, s82
        s_add_u32 s39, s39, s81
        s_cmp_gt_u32 s39, s41
        s_cbranch_scc1 .Lwalked
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v28, v33
        v_lshrrev_b32 v26, 2, v3
        v_lshlrev_b32 v26, 6, v26
        v_lshlrev_b32 v24, 2, v31
        v_add_u32 v26, v26, v24
        s_branch .Lslice
.Lwalked:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
.Lidle:
        s_endpgm
