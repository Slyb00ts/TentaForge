// =============================================================================
// File: graph_conv_pointwise_tile_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph Conv-11 (1x1 pointwise, and a row convolution of one input row and a kernel of one row over the virtual channels c * kw + t) and MatMul-9 as a tiled product: 32 output channels by 32 pixels a workgroup of 64 lanes, 4 by 4 a lane, input channels staged 16 at a time in local memory (16-byte loads for every whole chunk whose reads lie in the tensors; the next chunk loaded while the current one is walked) and walked in ascending order with one rounded product and one rounded sum each (dual-issue pairs reading four register banks), then the bias and the F1 Relu select or the SiLU epilogue (the chain's Sigmoid and Mul); single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_conv_pointwise_tile_gfx1201_v1.s
// =============================================================================

        .text
        // the 144-byte block: pointers, shapes, divisors and flags (see graph_conv.rs)
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx16 s[20:35], s[0:1], 0x40
        s_load_dwordx2 s[36:37], s[0:1], 0x80
        s_load_dwordx2 s[100:101], s[0:1], 0x88
        s_wait_kmcnt 0x0
        // the workgroup's pixel block s39, channel tile s41 and batch s42 (one group)
        s_lshl_b32 s38, ttmp9, 1
        s_mul_hi_u32 s38, s38, s29
        s_lshr_b32 s38, s38, s30
        s_mul_i32 s39, s38, s28
        s_sub_u32 s39, ttmp9, s39
        s_lshl_b32 s40, s38, 1
        s_mul_hi_u32 s40, s40, s32
        s_lshr_b32 s40, s40, s33
        s_mul_i32 s41, s40, s31
        s_sub_u32 s41, s38, s41
        s_lshl_b32 s42, s40, 1
        s_mul_hi_u32 s42, s42, s35
        s_lshr_b32 s42, s42, s36
        // s44 = P = Ho * Wo; s45 = the first pixel, s46 = the first output channel
        s_mul_i32 s44, s24, s25
        s_mul_i32 s45, s39, 32
        s_mul_i32 s46, s41, 32
        // s60 = H * W, s61 = K = C * kw (the virtual input channels), s62 = (kw - 1) | pl | (Wo ^ W): a row convolution
        s_mul_i32 s60, s13, s14
        s_mul_i32 s61, s12, s19
        s_sub_u32 s62, s19, 1
        s_or_b32 s62, s62, s23
        // one tap and padding on the right alone is a row convolution too: its result is wider than its row
        s_xor_b32 s49, s25, s14
        s_or_b32 s62, s62, s49
        // x and dst move to this batch: n * C * H * W and n * M * P elements
        s_mul_i32 s49, s42, s12
        s_mul_i32 s49, s49, s60
        s_lshl_b32 s49, s49, 2
        s_add_u32 s6, s6, s49
        s_addc_u32 s7, s7, 0
        s_mul_i32 s49, s42, s17
        s_mul_i32 s49, s49, s44
        s_lshl_b32 s49, s49, 2
        s_add_u32 s4, s4, s49
        s_addc_u32 s5, s5, 0
        // a MatMul with batched weights: w moves to this batch, n * M * K elements
        s_bitcmp1_b32 s37, 2
        s_cbranch_scc0 .Lweights_placed
        s_mul_i32 s49, s42, s17
        s_mul_i32 s49, s49, s61
        s_lshl_b32 s49, s49, 2
        s_add_u32 s8, s8, s49
        s_addc_u32 s9, s9, 0
.Lweights_placed:
        // v1 = tx (lane & 7), v2 = ty (lane >> 3)
        v_and_b32 v1, 7, v0
        v_lshrrev_b32 v2, 3, v0
        // the input chunk's staging: v3 = the pixel (lane & 31) + p0, v4 = its row (lane >> 5)
        v_and_b32 v3, 31, v0
        v_add_nc_u32 v3, s45, v3
        v_lshrrev_b32 v4, 5, v0
        v_cmp_gt_u32_e64 s53, s44, v3
        // the weight chunk's staging: v5 = the channel (lane >> 4) + m0, v6 = its column (lane & 15)
        v_lshrrev_b32 v18, 4, v0
        v_add_nc_u32 v5, s46, v18
        v_and_b32 v6, 15, v0
        // local addresses: v19 the input chunk's store, v20 the weight chunk's
        v_lshlrev_b32 v19, 2, v0
        v_mul_u32_u24 v20, 144, v6
        v_lshlrev_b32 v21, 2, v18
        v_add_nc_u32 v20, v20, v21
        // the lane's four pixels and four channels: v64 = p0 + 4 tx, v65 = m0 + 4 ty
        v_lshlrev_b32 v64, 2, v1
        v_add_nc_u32 v64, s45, v64
        v_lshlrev_b32 v65, 2, v2
        v_add_nc_u32 v65, s46, v65
        v_mov_b32 v32, 0
        v_mov_b32 v40, 0
        v_mov_b32 v48, 0
        v_mov_b32 v56, 0
        v_mov_b32 v33, 0
        v_mov_b32 v41, 0
        v_mov_b32 v49, 0
        v_mov_b32 v57, 0
        v_mov_b32 v36, 0
        v_mov_b32 v44, 0
        v_mov_b32 v52, 0
        v_mov_b32 v60, 0
        v_mov_b32 v37, 0
        v_mov_b32 v45, 0
        v_mov_b32 v53, 0
        v_mov_b32 v61, 0
        // a row convolution (kw > 1 or pl > 0): its steps over the virtual channels c * kw + t
        s_cmp_eq_u32 s62, 0
        s_cbranch_scc1 .Lrow_setup_done
        s_mul_i32 s70, s19, s101
        s_sub_u32 s63, s14, s70
        s_lshl_b32 s63, s63, 2
        s_mov_b32 s71, 0
        s_mov_b32 s64, 16
.Lrow_divide_chunk:
        s_cmp_lt_u32 s64, s19
        s_cbranch_scc1 .Lrow_divided_chunk
        s_sub_u32 s64, s64, s19
        s_add_u32 s71, s71, 1
        s_branch .Lrow_divide_chunk
.Lrow_divided_chunk:
        s_mul_i32 s65, s71, s14
        s_mul_i32 s70, s64, s101
        s_add_u32 s65, s65, s70
        s_lshl_b32 s65, s65, 2
        s_mov_b32 s71, 0
        s_mov_b32 s66, 2
.Lrow_divide_pair:
        s_cmp_lt_u32 s66, s19
        s_cbranch_scc1 .Lrow_divided_pair
        s_sub_u32 s66, s66, s19
        s_add_u32 s71, s71, 1
        s_branch .Lrow_divide_pair
.Lrow_divided_pair:
        s_mul_i32 s67, s71, s14
        s_mul_i32 s70, s66, s101
        s_add_u32 s67, s67, s70
        s_lshl_b32 s67, s67, 2
        // the general road: the first value's virtual channel v4, and the lane's column p - pl
        v_mov_b32 v84, v4
        v_mul_u32_u24 v85, s101, v84
        v_lshlrev_b32 v85, 2, v85
.Lrow_split_general:
        v_cmp_le_u32 vcc_lo, s19, v84
        s_cmp_eq_u32 vcc_lo, 0
        s_cbranch_scc1 .Lrow_split_done_general
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v84, s19, v84
        v_add_nc_u32 v85, s63, v85
        s_mov_b32 exec_lo, s54
        s_branch .Lrow_split_general
.Lrow_split_done_general:
        v_subrev_nc_u32 v92, s23, v3
        v_lshlrev_b32 v93, 2, v92
.Lrow_setup_done:
        // s68 = the fast road's limit: a chunk with c0 + 16 <= s68 stages through 16-byte loads
        s_cmp_lg_u32 s62, 0
        s_cbranch_scc1 .Lfast_limit_row
        s_mov_b32 s68, s61
        s_add_u32 s59, s45, 32
        s_cmp_gt_u32 s59, s44
        s_cbranch_scc0 .Lfast_limit_done
        // the block passes the plane: the chunks of the last channel (the last side - 1 of a plane under a tile) are the general road's
        s_cmp_ge_u32 s44, 32
        s_cselect_b32 s59, 1, 31
        s_min_u32 s59, s59, s61
        s_sub_u32 s68, s61, s59
        s_branch .Lfast_limit_done
.Lfast_limit_row:
        // a row convolution: P % 4, K % 16, an interior tile, taps inside the row
        s_and_b32 s58, s44, 3
        s_and_b32 s59, s61, 15
        s_or_b32 s58, s58, s59
        s_add_u32 s59, s45, 32
        s_cmp_gt_u32 s59, s44
        s_cselect_b32 s59, 1, 0
        s_or_b32 s58, s58, s59
        s_add_u32 s59, s46, 32
        s_cmp_gt_u32 s59, s17
        s_cselect_b32 s59, 1, 0
        s_or_b32 s57, s58, s59
        s_cmp_lt_u32 s45, s23
        s_cselect_b32 s59, 1, 0
        s_or_b32 s57, s57, s59
        s_sub_u32 s58, s19, 1
        s_mul_i32 s58, s58, s101
        s_add_u32 s58, s58, s45
        s_add_u32 s58, s58, 32
        s_add_u32 s59, s14, s23
        s_cmp_gt_u32 s58, s59
        s_cselect_b32 s59, 1, 0
        s_or_b32 s57, s57, s59
        s_cmp_eq_u32 s57, 0
        s_cselect_b32 s68, s61, 0
.Lfast_limit_done:
        s_cmp_lt_u32 s68, 16
        s_cbranch_scc1 .Lfast_setup_done
        // inputs: row lane >> 3 (+ 8 a pass), pixels p0 + 4 (lane & 7) .. + 3
        v_and_b32 v16, 7, v0
        v_lshlrev_b32 v16, 2, v16
        v_add_nc_u32 v16, s45, v16
        s_cmp_lg_u32 s62, 0
        s_cbranch_scc1 .Lfast_row_inputs
        v_lshrrev_b32 v15, 3, v0
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v16
        v_lshlrev_b32 v68, 2, v15
        s_mul_i32 s58, s60, 32
        v_add_nc_u32 v69, s58, v68
        s_mul_i32 s59, s60, 64
        s_branch .Lfast_weights
.Lfast_row_inputs:
        // a row convolution: each pass's virtual channel split into its channel and tap
        v_subrev_nc_u32 v16, s23, v16
        v_lshlrev_b32 v16, 2, v16
        v_lshrrev_b32 v80, 3, v0
        v_mul_u32_u24 v68, s101, v80
        v_lshlrev_b32 v68, 2, v68
.Lrow_split_fast0:
        v_cmp_le_u32 vcc_lo, s19, v80
        s_cmp_eq_u32 vcc_lo, 0
        s_cbranch_scc1 .Lrow_split_done_fast0
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v80, s19, v80
        v_add_nc_u32 v68, s63, v68
        s_mov_b32 exec_lo, s54
        s_branch .Lrow_split_fast0
.Lrow_split_done_fast0:
        v_add_nc_u32 v68, v68, v16
        v_lshrrev_b32 v81, 3, v0
        v_add_nc_u32 v81, 8, v81
        v_mul_u32_u24 v69, s101, v81
        v_lshlrev_b32 v69, 2, v69
.Lrow_split_fast1:
        v_cmp_le_u32 vcc_lo, s19, v81
        s_cmp_eq_u32 vcc_lo, 0
        s_cbranch_scc1 .Lrow_split_done_fast1
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v81, s19, v81
        v_add_nc_u32 v69, s63, v69
        s_mov_b32 exec_lo, s54
        s_branch .Lrow_split_fast1
.Lrow_split_done_fast1:
        v_add_nc_u32 v69, v69, v16
.Lfast_weights:
        // weights: output m0 + (lane >> 2) (+ 16 a pass), inputs c0 + 4 (lane & 3) .. + 3
        v_lshrrev_b32 v15, 2, v0
        v_add_nc_u32 v15, s46, v15
        v_add_nc_u32 v16, 0, v15
        v_cmp_gt_u32_e64 s72, s17, v16
        v_add_nc_u32 v16, 16, v15
        v_cmp_gt_u32_e64 s73, s17, v16
        // a lane past M loads nothing: its weights stay the zeros written here
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_mul_lo_u32 v15, v15, s61
        v_and_b32 v16, 3, v0
        v_lshlrev_b32 v16, 2, v16
        v_add_nc_u32 v15, v15, v16
        v_lshlrev_b32 v72, 2, v15
        s_mul_i32 s58, s61, 64
        s_wait_alu 0xfffe
        v_add_nc_u32 v73, s58, v72
        // local stores: the inputs at 16 lane, the weights at 4 (lane & 3) rows + 4 (lane >> 2)
        v_lshlrev_b32 v76, 4, v0
        v_and_b32 v15, 3, v0
        v_mul_u32_u24 v15, 576, v15
        v_lshrrev_b32 v16, 2, v0
        v_lshlrev_b32 v16, 2, v16
        v_add_nc_u32 v77, v15, v16
.Lfast_setup_done:
        // s47 = c0, the chunk's first virtual input channel; the first chunk's loads
        s_mov_b32 s47, 0
        // the chunk's road: fast while c0 + 16 is within the limit
        s_wait_alu 0xfffe
        s_add_u32 s58, s47, 16
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s58, s68
        s_cselect_b32 s57, 1, 0
        s_cbranch_scc1 .Lgeneral_loads_first
        // the fast road: 16-byte loads, then each offset steps one chunk
        global_load_b128 v[7:10], v68, s[6:7]
        global_load_b128 v[11:14], v69, s[6:7]
        s_and_saveexec_b32 s54, s72
        global_load_b128 v[24:27], v72, s[8:9]
        s_mov_b32 exec_lo, s54
        s_and_saveexec_b32 s54, s73
        global_load_b128 v[28:31], v73, s[8:9]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v72, 64, v72
        v_add_nc_u32 v73, 64, v73
        s_cmp_lg_u32 s62, 0
        s_cbranch_scc1 .Lfast_row_step_first
        v_add_nc_u32 v68, s59, v68
        v_add_nc_u32 v69, s59, v69
.Lfast_row_stepped_first:
        s_branch .Lloads_done_first
.Lgeneral_loads_first:
        // the input rows c0 + row + 2r at pixel p, zero outside
        v_add_nc_u32 v16, s47, v4
        s_cmp_lg_u32 s62, 0
        s_cbranch_scc1 .Lgeneral_row_inputs_first
        v_mov_b32 v7, 0
        v_add_nc_u32 v15, 0, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v7, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v8, 0
        v_add_nc_u32 v15, 2, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v8, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v9, 0
        v_add_nc_u32 v15, 4, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v9, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v10, 0
        v_add_nc_u32 v15, 6, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v10, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v11, 0
        v_add_nc_u32 v15, 8, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v11, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v12, 0
        v_add_nc_u32 v15, 10, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v12, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v13, 0
        v_add_nc_u32 v15, 12, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v13, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v14, 0
        v_add_nc_u32 v15, 14, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v14, v15, s[6:7]
        s_mov_b32 exec_lo, s54
.Lgeneral_inputs_done_first:
        // the weights of channels m0 + ch + 4r at input c0 + column, zero outside
        v_add_nc_u32 v17, s47, v6
        v_cmp_gt_u32_e64 s55, s61, v17
        v_mov_b32 v24, 0
        v_add_nc_u32 v15, 0, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v24, v15, s[8:9]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v25, 0
        v_add_nc_u32 v15, 4, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v25, v15, s[8:9]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v26, 0
        v_add_nc_u32 v15, 8, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v26, v15, s[8:9]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v27, 0
        v_add_nc_u32 v15, 12, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v27, v15, s[8:9]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v28, 0
        v_add_nc_u32 v15, 16, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v28, v15, s[8:9]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v29, 0
        v_add_nc_u32 v15, 20, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v29, v15, s[8:9]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v30, 0
        v_add_nc_u32 v15, 24, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v30, v15, s[8:9]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v31, 0
        v_add_nc_u32 v15, 28, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v31, v15, s[8:9]
        s_mov_b32 exec_lo, s54
.Lloads_done_first:
.Lchunk:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // every lane is done with the previous chunk before it is overwritten
        s_barrier_signal -1
        s_barrier_wait -1
        s_cmp_lg_u32 s57, 0
        s_cbranch_scc1 .Lgeneral_stores
        ds_store_b128 v76, v[7:10] offset:0
        ds_store_b128 v76, v[11:14] offset:1024
        ds_store_b32 v77, v24 offset:2048
        ds_store_b32 v77, v25 offset:2192
        ds_store_b32 v77, v26 offset:2336
        ds_store_b32 v77, v27 offset:2480
        ds_store_b32 v77, v28 offset:2112
        ds_store_b32 v77, v29 offset:2256
        ds_store_b32 v77, v30 offset:2400
        ds_store_b32 v77, v31 offset:2544
        s_branch .Lstores_done
.Lgeneral_stores:
        ds_store_b32 v19, v7 offset:0
        ds_store_b32 v19, v8 offset:256
        ds_store_b32 v19, v9 offset:512
        ds_store_b32 v19, v10 offset:768
        ds_store_b32 v19, v11 offset:1024
        ds_store_b32 v19, v12 offset:1280
        ds_store_b32 v19, v13 offset:1536
        ds_store_b32 v19, v14 offset:1792
        ds_store_b32 v20, v24 offset:2048
        ds_store_b32 v20, v25 offset:2064
        ds_store_b32 v20, v26 offset:2080
        ds_store_b32 v20, v27 offset:2096
        ds_store_b32 v20, v28 offset:2112
        ds_store_b32 v20, v29 offset:2128
        ds_store_b32 v20, v30 offset:2144
        ds_store_b32 v20, v31 offset:2160
.Lstores_done:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // s48 = the chunk's real channels, min(16, C - c0); the next chunk's loads issued now
        s_sub_u32 s48, s61, s47
        s_min_u32 s48, s48, 16
        s_add_u32 s47, s47, 16
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s47, s61
        s_cbranch_scc0 .Lwalk
        // the chunk's road: fast while c0 + 16 is within the limit
        s_add_u32 s58, s47, 16
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s58, s68
        s_cselect_b32 s57, 1, 0
        s_cbranch_scc1 .Lgeneral_loads_next
        // the fast road: 16-byte loads, then each offset steps one chunk
        global_load_b128 v[7:10], v68, s[6:7]
        global_load_b128 v[11:14], v69, s[6:7]
        s_and_saveexec_b32 s54, s72
        global_load_b128 v[24:27], v72, s[8:9]
        s_mov_b32 exec_lo, s54
        s_and_saveexec_b32 s54, s73
        global_load_b128 v[28:31], v73, s[8:9]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v72, 64, v72
        v_add_nc_u32 v73, 64, v73
        s_cmp_lg_u32 s62, 0
        s_cbranch_scc1 .Lfast_row_step_next
        v_add_nc_u32 v68, s59, v68
        v_add_nc_u32 v69, s59, v69
.Lfast_row_stepped_next:
        s_branch .Lloads_done_next
.Lgeneral_loads_next:
        // the input rows c0 + row + 2r at pixel p, zero outside
        v_add_nc_u32 v16, s47, v4
        s_cmp_lg_u32 s62, 0
        s_cbranch_scc1 .Lgeneral_row_inputs_next
        v_mov_b32 v7, 0
        v_add_nc_u32 v15, 0, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v7, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v8, 0
        v_add_nc_u32 v15, 2, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v8, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v9, 0
        v_add_nc_u32 v15, 4, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v9, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v10, 0
        v_add_nc_u32 v15, 6, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v10, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v11, 0
        v_add_nc_u32 v15, 8, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v11, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v12, 0
        v_add_nc_u32 v15, 10, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v12, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v13, 0
        v_add_nc_u32 v15, 12, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v13, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v14, 0
        v_add_nc_u32 v15, 14, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s60
        v_add_nc_u32 v15, v15, v3
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v14, v15, s[6:7]
        s_mov_b32 exec_lo, s54
.Lgeneral_inputs_done_next:
        // the weights of channels m0 + ch + 4r at input c0 + column, zero outside
        v_add_nc_u32 v17, s47, v6
        v_cmp_gt_u32_e64 s55, s61, v17
        v_mov_b32 v24, 0
        v_add_nc_u32 v15, 0, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v24, v15, s[8:9]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v25, 0
        v_add_nc_u32 v15, 4, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v25, v15, s[8:9]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v26, 0
        v_add_nc_u32 v15, 8, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v26, v15, s[8:9]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v27, 0
        v_add_nc_u32 v15, 12, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v27, v15, s[8:9]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v28, 0
        v_add_nc_u32 v15, 16, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v28, v15, s[8:9]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v29, 0
        v_add_nc_u32 v15, 20, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v29, v15, s[8:9]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v30, 0
        v_add_nc_u32 v15, 24, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v30, v15, s[8:9]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v31, 0
        v_add_nc_u32 v15, 28, v5
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_b32 vcc_lo, vcc_lo, s55
        s_and_saveexec_b32 s54, vcc_lo
        v_mul_lo_u32 v15, v15, s61
        v_add_nc_u32 v15, v15, v17
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v31, v15, s[8:9]
        s_mov_b32 exec_lo, s54
.Lloads_done_next:
.Lwalk:
        v_lshlrev_b32 v22, 4, v1
        v_lshlrev_b32 v23, 4, v2
        s_mov_b32 s50, 0
        // a whole chunk is walked as one pipeline; a short one (the last) channel by channel
        s_cmp_eq_u32 s48, 16
        s_cbranch_scc0 .Lquad
        ds_load_b64 v[96:97], v22 offset:0
        ds_load_b64 v[100:101], v22 offset:8
        ds_load_b64 v[98:99], v23 offset:2048
        ds_load_b64 v[102:103], v23 offset:2056
        ds_load_b64 v[104:105], v22 offset:128
        ds_load_b64 v[108:109], v22 offset:136
        ds_load_b64 v[106:107], v23 offset:2192
        ds_load_b64 v[110:111], v23 offset:2200
        ds_load_b64 v[112:113], v22 offset:256
        ds_load_b64 v[116:117], v22 offset:264
        ds_load_b64 v[114:115], v23 offset:2336
        ds_load_b64 v[118:119], v23 offset:2344
        ds_load_b64 v[120:121], v22 offset:384
        ds_load_b64 v[124:125], v22 offset:392
        ds_load_b64 v[122:123], v23 offset:2480
        ds_load_b64 v[126:127], v23 offset:2488
        ds_load_b64 v[128:129], v22 offset:512
        ds_load_b64 v[132:133], v22 offset:520
        ds_load_b64 v[130:131], v23 offset:2624
        ds_load_b64 v[134:135], v23 offset:2632
        ds_load_b64 v[136:137], v22 offset:640
        ds_load_b64 v[140:141], v22 offset:648
        ds_load_b64 v[138:139], v23 offset:2768
        ds_load_b64 v[142:143], v23 offset:2776
        ds_load_b64 v[144:145], v22 offset:768
        ds_load_b64 v[148:149], v22 offset:776
        ds_load_b64 v[146:147], v23 offset:2912
        ds_load_b64 v[150:151], v23 offset:2920
        ds_load_b64 v[152:153], v22 offset:896
        ds_load_b64 v[156:157], v22 offset:904
        ds_load_b64 v[154:155], v23 offset:3056
        ds_load_b64 v[158:159], v23 offset:3064
        s_wait_dscnt 0x1c
        v_mul_f32 v34, v96, v98
        v_mul_f32 v35, v97, v98
        v_mul_f32 v38, v100, v98
        v_mul_f32 v39, v101, v98
        v_mul_f32 v42, v96, v99
        v_mul_f32 v43, v97, v99
        v_mul_f32 v46, v100, v99
        v_mul_f32 v47, v101, v99
        v_mul_f32 v50, v96, v102
        v_mul_f32 v51, v97, v102
        v_mul_f32 v54, v100, v102
        v_mul_f32 v55, v101, v102
        v_mul_f32 v58, v96, v103
        v_mul_f32 v59, v97, v103
        v_mul_f32 v62, v100, v103
        v_mul_f32 v63, v101, v103
        ds_load_b64 v[96:97], v22 offset:1024
        ds_load_b64 v[100:101], v22 offset:1032
        ds_load_b64 v[98:99], v23 offset:3200
        ds_load_b64 v[102:103], v23 offset:3208
        s_wait_dscnt 0x1c
        v_dual_mul_f32 v66, v104, v106 :: v_dual_add_f32 v41, v41, v43
        v_dual_mul_f32 v67, v105, v106 :: v_dual_add_f32 v40, v40, v35
        v_dual_mul_f32 v70, v108, v106 :: v_dual_add_f32 v45, v45, v59
        v_dual_mul_f32 v71, v109, v106 :: v_dual_add_f32 v44, v44, v51
        v_dual_mul_f32 v74, v104, v107 :: v_dual_add_f32 v33, v33, v42
        v_dual_mul_f32 v75, v105, v107 :: v_dual_add_f32 v32, v32, v34
        v_dual_mul_f32 v78, v108, v107 :: v_dual_add_f32 v37, v37, v58
        v_dual_mul_f32 v79, v109, v107 :: v_dual_add_f32 v36, v36, v50
        v_dual_mul_f32 v82, v104, v110 :: v_dual_add_f32 v57, v57, v47
        v_dual_mul_f32 v83, v105, v110 :: v_dual_add_f32 v56, v56, v39
        v_dual_mul_f32 v86, v108, v110 :: v_dual_add_f32 v61, v61, v63
        v_dual_mul_f32 v87, v109, v110 :: v_dual_add_f32 v60, v60, v55
        v_dual_mul_f32 v90, v104, v111 :: v_dual_add_f32 v49, v49, v46
        v_dual_mul_f32 v91, v105, v111 :: v_dual_add_f32 v48, v48, v38
        v_dual_mul_f32 v94, v108, v111 :: v_dual_add_f32 v53, v53, v62
        v_dual_mul_f32 v95, v109, v111 :: v_dual_add_f32 v52, v52, v54
        ds_load_b64 v[104:105], v22 offset:1152
        ds_load_b64 v[108:109], v22 offset:1160
        ds_load_b64 v[106:107], v23 offset:3344
        ds_load_b64 v[110:111], v23 offset:3352
        s_wait_dscnt 0x1c
        v_dual_mul_f32 v34, v112, v114 :: v_dual_add_f32 v41, v41, v75
        v_dual_mul_f32 v35, v113, v114 :: v_dual_add_f32 v40, v40, v67
        v_dual_mul_f32 v38, v116, v114 :: v_dual_add_f32 v45, v45, v91
        v_dual_mul_f32 v39, v117, v114 :: v_dual_add_f32 v44, v44, v83
        v_dual_mul_f32 v42, v112, v115 :: v_dual_add_f32 v33, v33, v74
        v_dual_mul_f32 v43, v113, v115 :: v_dual_add_f32 v32, v32, v66
        v_dual_mul_f32 v46, v116, v115 :: v_dual_add_f32 v37, v37, v90
        v_dual_mul_f32 v47, v117, v115 :: v_dual_add_f32 v36, v36, v82
        v_dual_mul_f32 v50, v112, v118 :: v_dual_add_f32 v57, v57, v79
        v_dual_mul_f32 v51, v113, v118 :: v_dual_add_f32 v56, v56, v71
        v_dual_mul_f32 v54, v116, v118 :: v_dual_add_f32 v61, v61, v95
        v_dual_mul_f32 v55, v117, v118 :: v_dual_add_f32 v60, v60, v87
        v_dual_mul_f32 v58, v112, v119 :: v_dual_add_f32 v49, v49, v78
        v_dual_mul_f32 v59, v113, v119 :: v_dual_add_f32 v48, v48, v70
        v_dual_mul_f32 v62, v116, v119 :: v_dual_add_f32 v53, v53, v94
        v_dual_mul_f32 v63, v117, v119 :: v_dual_add_f32 v52, v52, v86
        ds_load_b64 v[112:113], v22 offset:1280
        ds_load_b64 v[116:117], v22 offset:1288
        ds_load_b64 v[114:115], v23 offset:3488
        ds_load_b64 v[118:119], v23 offset:3496
        s_wait_dscnt 0x1c
        v_dual_mul_f32 v66, v120, v122 :: v_dual_add_f32 v41, v41, v43
        v_dual_mul_f32 v67, v121, v122 :: v_dual_add_f32 v40, v40, v35
        v_dual_mul_f32 v70, v124, v122 :: v_dual_add_f32 v45, v45, v59
        v_dual_mul_f32 v71, v125, v122 :: v_dual_add_f32 v44, v44, v51
        v_dual_mul_f32 v74, v120, v123 :: v_dual_add_f32 v33, v33, v42
        v_dual_mul_f32 v75, v121, v123 :: v_dual_add_f32 v32, v32, v34
        v_dual_mul_f32 v78, v124, v123 :: v_dual_add_f32 v37, v37, v58
        v_dual_mul_f32 v79, v125, v123 :: v_dual_add_f32 v36, v36, v50
        v_dual_mul_f32 v82, v120, v126 :: v_dual_add_f32 v57, v57, v47
        v_dual_mul_f32 v83, v121, v126 :: v_dual_add_f32 v56, v56, v39
        v_dual_mul_f32 v86, v124, v126 :: v_dual_add_f32 v61, v61, v63
        v_dual_mul_f32 v87, v125, v126 :: v_dual_add_f32 v60, v60, v55
        v_dual_mul_f32 v90, v120, v127 :: v_dual_add_f32 v49, v49, v46
        v_dual_mul_f32 v91, v121, v127 :: v_dual_add_f32 v48, v48, v38
        v_dual_mul_f32 v94, v124, v127 :: v_dual_add_f32 v53, v53, v62
        v_dual_mul_f32 v95, v125, v127 :: v_dual_add_f32 v52, v52, v54
        ds_load_b64 v[120:121], v22 offset:1408
        ds_load_b64 v[124:125], v22 offset:1416
        ds_load_b64 v[122:123], v23 offset:3632
        ds_load_b64 v[126:127], v23 offset:3640
        s_wait_dscnt 0x1c
        v_dual_mul_f32 v34, v128, v130 :: v_dual_add_f32 v41, v41, v75
        v_dual_mul_f32 v35, v129, v130 :: v_dual_add_f32 v40, v40, v67
        v_dual_mul_f32 v38, v132, v130 :: v_dual_add_f32 v45, v45, v91
        v_dual_mul_f32 v39, v133, v130 :: v_dual_add_f32 v44, v44, v83
        v_dual_mul_f32 v42, v128, v131 :: v_dual_add_f32 v33, v33, v74
        v_dual_mul_f32 v43, v129, v131 :: v_dual_add_f32 v32, v32, v66
        v_dual_mul_f32 v46, v132, v131 :: v_dual_add_f32 v37, v37, v90
        v_dual_mul_f32 v47, v133, v131 :: v_dual_add_f32 v36, v36, v82
        v_dual_mul_f32 v50, v128, v134 :: v_dual_add_f32 v57, v57, v79
        v_dual_mul_f32 v51, v129, v134 :: v_dual_add_f32 v56, v56, v71
        v_dual_mul_f32 v54, v132, v134 :: v_dual_add_f32 v61, v61, v95
        v_dual_mul_f32 v55, v133, v134 :: v_dual_add_f32 v60, v60, v87
        v_dual_mul_f32 v58, v128, v135 :: v_dual_add_f32 v49, v49, v78
        v_dual_mul_f32 v59, v129, v135 :: v_dual_add_f32 v48, v48, v70
        v_dual_mul_f32 v62, v132, v135 :: v_dual_add_f32 v53, v53, v94
        v_dual_mul_f32 v63, v133, v135 :: v_dual_add_f32 v52, v52, v86
        ds_load_b64 v[128:129], v22 offset:1536
        ds_load_b64 v[132:133], v22 offset:1544
        ds_load_b64 v[130:131], v23 offset:3776
        ds_load_b64 v[134:135], v23 offset:3784
        s_wait_dscnt 0x1c
        v_dual_mul_f32 v66, v136, v138 :: v_dual_add_f32 v41, v41, v43
        v_dual_mul_f32 v67, v137, v138 :: v_dual_add_f32 v40, v40, v35
        v_dual_mul_f32 v70, v140, v138 :: v_dual_add_f32 v45, v45, v59
        v_dual_mul_f32 v71, v141, v138 :: v_dual_add_f32 v44, v44, v51
        v_dual_mul_f32 v74, v136, v139 :: v_dual_add_f32 v33, v33, v42
        v_dual_mul_f32 v75, v137, v139 :: v_dual_add_f32 v32, v32, v34
        v_dual_mul_f32 v78, v140, v139 :: v_dual_add_f32 v37, v37, v58
        v_dual_mul_f32 v79, v141, v139 :: v_dual_add_f32 v36, v36, v50
        v_dual_mul_f32 v82, v136, v142 :: v_dual_add_f32 v57, v57, v47
        v_dual_mul_f32 v83, v137, v142 :: v_dual_add_f32 v56, v56, v39
        v_dual_mul_f32 v86, v140, v142 :: v_dual_add_f32 v61, v61, v63
        v_dual_mul_f32 v87, v141, v142 :: v_dual_add_f32 v60, v60, v55
        v_dual_mul_f32 v90, v136, v143 :: v_dual_add_f32 v49, v49, v46
        v_dual_mul_f32 v91, v137, v143 :: v_dual_add_f32 v48, v48, v38
        v_dual_mul_f32 v94, v140, v143 :: v_dual_add_f32 v53, v53, v62
        v_dual_mul_f32 v95, v141, v143 :: v_dual_add_f32 v52, v52, v54
        ds_load_b64 v[136:137], v22 offset:1664
        ds_load_b64 v[140:141], v22 offset:1672
        ds_load_b64 v[138:139], v23 offset:3920
        ds_load_b64 v[142:143], v23 offset:3928
        s_wait_dscnt 0x1c
        v_dual_mul_f32 v34, v144, v146 :: v_dual_add_f32 v41, v41, v75
        v_dual_mul_f32 v35, v145, v146 :: v_dual_add_f32 v40, v40, v67
        v_dual_mul_f32 v38, v148, v146 :: v_dual_add_f32 v45, v45, v91
        v_dual_mul_f32 v39, v149, v146 :: v_dual_add_f32 v44, v44, v83
        v_dual_mul_f32 v42, v144, v147 :: v_dual_add_f32 v33, v33, v74
        v_dual_mul_f32 v43, v145, v147 :: v_dual_add_f32 v32, v32, v66
        v_dual_mul_f32 v46, v148, v147 :: v_dual_add_f32 v37, v37, v90
        v_dual_mul_f32 v47, v149, v147 :: v_dual_add_f32 v36, v36, v82
        v_dual_mul_f32 v50, v144, v150 :: v_dual_add_f32 v57, v57, v79
        v_dual_mul_f32 v51, v145, v150 :: v_dual_add_f32 v56, v56, v71
        v_dual_mul_f32 v54, v148, v150 :: v_dual_add_f32 v61, v61, v95
        v_dual_mul_f32 v55, v149, v150 :: v_dual_add_f32 v60, v60, v87
        v_dual_mul_f32 v58, v144, v151 :: v_dual_add_f32 v49, v49, v78
        v_dual_mul_f32 v59, v145, v151 :: v_dual_add_f32 v48, v48, v70
        v_dual_mul_f32 v62, v148, v151 :: v_dual_add_f32 v53, v53, v94
        v_dual_mul_f32 v63, v149, v151 :: v_dual_add_f32 v52, v52, v86
        ds_load_b64 v[144:145], v22 offset:1792
        ds_load_b64 v[148:149], v22 offset:1800
        ds_load_b64 v[146:147], v23 offset:4064
        ds_load_b64 v[150:151], v23 offset:4072
        s_wait_dscnt 0x1c
        v_dual_mul_f32 v66, v152, v154 :: v_dual_add_f32 v41, v41, v43
        v_dual_mul_f32 v67, v153, v154 :: v_dual_add_f32 v40, v40, v35
        v_dual_mul_f32 v70, v156, v154 :: v_dual_add_f32 v45, v45, v59
        v_dual_mul_f32 v71, v157, v154 :: v_dual_add_f32 v44, v44, v51
        v_dual_mul_f32 v74, v152, v155 :: v_dual_add_f32 v33, v33, v42
        v_dual_mul_f32 v75, v153, v155 :: v_dual_add_f32 v32, v32, v34
        v_dual_mul_f32 v78, v156, v155 :: v_dual_add_f32 v37, v37, v58
        v_dual_mul_f32 v79, v157, v155 :: v_dual_add_f32 v36, v36, v50
        v_dual_mul_f32 v82, v152, v158 :: v_dual_add_f32 v57, v57, v47
        v_dual_mul_f32 v83, v153, v158 :: v_dual_add_f32 v56, v56, v39
        v_dual_mul_f32 v86, v156, v158 :: v_dual_add_f32 v61, v61, v63
        v_dual_mul_f32 v87, v157, v158 :: v_dual_add_f32 v60, v60, v55
        v_dual_mul_f32 v90, v152, v159 :: v_dual_add_f32 v49, v49, v46
        v_dual_mul_f32 v91, v153, v159 :: v_dual_add_f32 v48, v48, v38
        v_dual_mul_f32 v94, v156, v159 :: v_dual_add_f32 v53, v53, v62
        v_dual_mul_f32 v95, v157, v159 :: v_dual_add_f32 v52, v52, v54
        ds_load_b64 v[152:153], v22 offset:1920
        ds_load_b64 v[156:157], v22 offset:1928
        ds_load_b64 v[154:155], v23 offset:4208
        ds_load_b64 v[158:159], v23 offset:4216
        s_wait_dscnt 0x1c
        v_dual_mul_f32 v34, v96, v98 :: v_dual_add_f32 v41, v41, v75
        v_dual_mul_f32 v35, v97, v98 :: v_dual_add_f32 v40, v40, v67
        v_dual_mul_f32 v38, v100, v98 :: v_dual_add_f32 v45, v45, v91
        v_dual_mul_f32 v39, v101, v98 :: v_dual_add_f32 v44, v44, v83
        v_dual_mul_f32 v42, v96, v99 :: v_dual_add_f32 v33, v33, v74
        v_dual_mul_f32 v43, v97, v99 :: v_dual_add_f32 v32, v32, v66
        v_dual_mul_f32 v46, v100, v99 :: v_dual_add_f32 v37, v37, v90
        v_dual_mul_f32 v47, v101, v99 :: v_dual_add_f32 v36, v36, v82
        v_dual_mul_f32 v50, v96, v102 :: v_dual_add_f32 v57, v57, v79
        v_dual_mul_f32 v51, v97, v102 :: v_dual_add_f32 v56, v56, v71
        v_dual_mul_f32 v54, v100, v102 :: v_dual_add_f32 v61, v61, v95
        v_dual_mul_f32 v55, v101, v102 :: v_dual_add_f32 v60, v60, v87
        v_dual_mul_f32 v58, v96, v103 :: v_dual_add_f32 v49, v49, v78
        v_dual_mul_f32 v59, v97, v103 :: v_dual_add_f32 v48, v48, v70
        v_dual_mul_f32 v62, v100, v103 :: v_dual_add_f32 v53, v53, v94
        v_dual_mul_f32 v63, v101, v103 :: v_dual_add_f32 v52, v52, v86
        s_wait_dscnt 0x18
        v_dual_mul_f32 v66, v104, v106 :: v_dual_add_f32 v41, v41, v43
        v_dual_mul_f32 v67, v105, v106 :: v_dual_add_f32 v40, v40, v35
        v_dual_mul_f32 v70, v108, v106 :: v_dual_add_f32 v45, v45, v59
        v_dual_mul_f32 v71, v109, v106 :: v_dual_add_f32 v44, v44, v51
        v_dual_mul_f32 v74, v104, v107 :: v_dual_add_f32 v33, v33, v42
        v_dual_mul_f32 v75, v105, v107 :: v_dual_add_f32 v32, v32, v34
        v_dual_mul_f32 v78, v108, v107 :: v_dual_add_f32 v37, v37, v58
        v_dual_mul_f32 v79, v109, v107 :: v_dual_add_f32 v36, v36, v50
        v_dual_mul_f32 v82, v104, v110 :: v_dual_add_f32 v57, v57, v47
        v_dual_mul_f32 v83, v105, v110 :: v_dual_add_f32 v56, v56, v39
        v_dual_mul_f32 v86, v108, v110 :: v_dual_add_f32 v61, v61, v63
        v_dual_mul_f32 v87, v109, v110 :: v_dual_add_f32 v60, v60, v55
        v_dual_mul_f32 v90, v104, v111 :: v_dual_add_f32 v49, v49, v46
        v_dual_mul_f32 v91, v105, v111 :: v_dual_add_f32 v48, v48, v38
        v_dual_mul_f32 v94, v108, v111 :: v_dual_add_f32 v53, v53, v62
        v_dual_mul_f32 v95, v109, v111 :: v_dual_add_f32 v52, v52, v54
        s_wait_dscnt 0x14
        v_dual_mul_f32 v34, v112, v114 :: v_dual_add_f32 v41, v41, v75
        v_dual_mul_f32 v35, v113, v114 :: v_dual_add_f32 v40, v40, v67
        v_dual_mul_f32 v38, v116, v114 :: v_dual_add_f32 v45, v45, v91
        v_dual_mul_f32 v39, v117, v114 :: v_dual_add_f32 v44, v44, v83
        v_dual_mul_f32 v42, v112, v115 :: v_dual_add_f32 v33, v33, v74
        v_dual_mul_f32 v43, v113, v115 :: v_dual_add_f32 v32, v32, v66
        v_dual_mul_f32 v46, v116, v115 :: v_dual_add_f32 v37, v37, v90
        v_dual_mul_f32 v47, v117, v115 :: v_dual_add_f32 v36, v36, v82
        v_dual_mul_f32 v50, v112, v118 :: v_dual_add_f32 v57, v57, v79
        v_dual_mul_f32 v51, v113, v118 :: v_dual_add_f32 v56, v56, v71
        v_dual_mul_f32 v54, v116, v118 :: v_dual_add_f32 v61, v61, v95
        v_dual_mul_f32 v55, v117, v118 :: v_dual_add_f32 v60, v60, v87
        v_dual_mul_f32 v58, v112, v119 :: v_dual_add_f32 v49, v49, v78
        v_dual_mul_f32 v59, v113, v119 :: v_dual_add_f32 v48, v48, v70
        v_dual_mul_f32 v62, v116, v119 :: v_dual_add_f32 v53, v53, v94
        v_dual_mul_f32 v63, v117, v119 :: v_dual_add_f32 v52, v52, v86
        s_wait_dscnt 0x10
        v_dual_mul_f32 v66, v120, v122 :: v_dual_add_f32 v41, v41, v43
        v_dual_mul_f32 v67, v121, v122 :: v_dual_add_f32 v40, v40, v35
        v_dual_mul_f32 v70, v124, v122 :: v_dual_add_f32 v45, v45, v59
        v_dual_mul_f32 v71, v125, v122 :: v_dual_add_f32 v44, v44, v51
        v_dual_mul_f32 v74, v120, v123 :: v_dual_add_f32 v33, v33, v42
        v_dual_mul_f32 v75, v121, v123 :: v_dual_add_f32 v32, v32, v34
        v_dual_mul_f32 v78, v124, v123 :: v_dual_add_f32 v37, v37, v58
        v_dual_mul_f32 v79, v125, v123 :: v_dual_add_f32 v36, v36, v50
        v_dual_mul_f32 v82, v120, v126 :: v_dual_add_f32 v57, v57, v47
        v_dual_mul_f32 v83, v121, v126 :: v_dual_add_f32 v56, v56, v39
        v_dual_mul_f32 v86, v124, v126 :: v_dual_add_f32 v61, v61, v63
        v_dual_mul_f32 v87, v125, v126 :: v_dual_add_f32 v60, v60, v55
        v_dual_mul_f32 v90, v120, v127 :: v_dual_add_f32 v49, v49, v46
        v_dual_mul_f32 v91, v121, v127 :: v_dual_add_f32 v48, v48, v38
        v_dual_mul_f32 v94, v124, v127 :: v_dual_add_f32 v53, v53, v62
        v_dual_mul_f32 v95, v125, v127 :: v_dual_add_f32 v52, v52, v54
        s_wait_dscnt 0xc
        v_dual_mul_f32 v34, v128, v130 :: v_dual_add_f32 v41, v41, v75
        v_dual_mul_f32 v35, v129, v130 :: v_dual_add_f32 v40, v40, v67
        v_dual_mul_f32 v38, v132, v130 :: v_dual_add_f32 v45, v45, v91
        v_dual_mul_f32 v39, v133, v130 :: v_dual_add_f32 v44, v44, v83
        v_dual_mul_f32 v42, v128, v131 :: v_dual_add_f32 v33, v33, v74
        v_dual_mul_f32 v43, v129, v131 :: v_dual_add_f32 v32, v32, v66
        v_dual_mul_f32 v46, v132, v131 :: v_dual_add_f32 v37, v37, v90
        v_dual_mul_f32 v47, v133, v131 :: v_dual_add_f32 v36, v36, v82
        v_dual_mul_f32 v50, v128, v134 :: v_dual_add_f32 v57, v57, v79
        v_dual_mul_f32 v51, v129, v134 :: v_dual_add_f32 v56, v56, v71
        v_dual_mul_f32 v54, v132, v134 :: v_dual_add_f32 v61, v61, v95
        v_dual_mul_f32 v55, v133, v134 :: v_dual_add_f32 v60, v60, v87
        v_dual_mul_f32 v58, v128, v135 :: v_dual_add_f32 v49, v49, v78
        v_dual_mul_f32 v59, v129, v135 :: v_dual_add_f32 v48, v48, v70
        v_dual_mul_f32 v62, v132, v135 :: v_dual_add_f32 v53, v53, v94
        v_dual_mul_f32 v63, v133, v135 :: v_dual_add_f32 v52, v52, v86
        s_wait_dscnt 0x8
        v_dual_mul_f32 v66, v136, v138 :: v_dual_add_f32 v41, v41, v43
        v_dual_mul_f32 v67, v137, v138 :: v_dual_add_f32 v40, v40, v35
        v_dual_mul_f32 v70, v140, v138 :: v_dual_add_f32 v45, v45, v59
        v_dual_mul_f32 v71, v141, v138 :: v_dual_add_f32 v44, v44, v51
        v_dual_mul_f32 v74, v136, v139 :: v_dual_add_f32 v33, v33, v42
        v_dual_mul_f32 v75, v137, v139 :: v_dual_add_f32 v32, v32, v34
        v_dual_mul_f32 v78, v140, v139 :: v_dual_add_f32 v37, v37, v58
        v_dual_mul_f32 v79, v141, v139 :: v_dual_add_f32 v36, v36, v50
        v_dual_mul_f32 v82, v136, v142 :: v_dual_add_f32 v57, v57, v47
        v_dual_mul_f32 v83, v137, v142 :: v_dual_add_f32 v56, v56, v39
        v_dual_mul_f32 v86, v140, v142 :: v_dual_add_f32 v61, v61, v63
        v_dual_mul_f32 v87, v141, v142 :: v_dual_add_f32 v60, v60, v55
        v_dual_mul_f32 v90, v136, v143 :: v_dual_add_f32 v49, v49, v46
        v_dual_mul_f32 v91, v137, v143 :: v_dual_add_f32 v48, v48, v38
        v_dual_mul_f32 v94, v140, v143 :: v_dual_add_f32 v53, v53, v62
        v_dual_mul_f32 v95, v141, v143 :: v_dual_add_f32 v52, v52, v54
        s_wait_dscnt 0x4
        v_dual_mul_f32 v34, v144, v146 :: v_dual_add_f32 v41, v41, v75
        v_dual_mul_f32 v35, v145, v146 :: v_dual_add_f32 v40, v40, v67
        v_dual_mul_f32 v38, v148, v146 :: v_dual_add_f32 v45, v45, v91
        v_dual_mul_f32 v39, v149, v146 :: v_dual_add_f32 v44, v44, v83
        v_dual_mul_f32 v42, v144, v147 :: v_dual_add_f32 v33, v33, v74
        v_dual_mul_f32 v43, v145, v147 :: v_dual_add_f32 v32, v32, v66
        v_dual_mul_f32 v46, v148, v147 :: v_dual_add_f32 v37, v37, v90
        v_dual_mul_f32 v47, v149, v147 :: v_dual_add_f32 v36, v36, v82
        v_dual_mul_f32 v50, v144, v150 :: v_dual_add_f32 v57, v57, v79
        v_dual_mul_f32 v51, v145, v150 :: v_dual_add_f32 v56, v56, v71
        v_dual_mul_f32 v54, v148, v150 :: v_dual_add_f32 v61, v61, v95
        v_dual_mul_f32 v55, v149, v150 :: v_dual_add_f32 v60, v60, v87
        v_dual_mul_f32 v58, v144, v151 :: v_dual_add_f32 v49, v49, v78
        v_dual_mul_f32 v59, v145, v151 :: v_dual_add_f32 v48, v48, v70
        v_dual_mul_f32 v62, v148, v151 :: v_dual_add_f32 v53, v53, v94
        v_dual_mul_f32 v63, v149, v151 :: v_dual_add_f32 v52, v52, v86
        s_wait_dscnt 0x0
        v_dual_mul_f32 v66, v152, v154 :: v_dual_add_f32 v41, v41, v43
        v_dual_mul_f32 v67, v153, v154 :: v_dual_add_f32 v40, v40, v35
        v_dual_mul_f32 v70, v156, v154 :: v_dual_add_f32 v45, v45, v59
        v_dual_mul_f32 v71, v157, v154 :: v_dual_add_f32 v44, v44, v51
        v_dual_mul_f32 v74, v152, v155 :: v_dual_add_f32 v33, v33, v42
        v_dual_mul_f32 v75, v153, v155 :: v_dual_add_f32 v32, v32, v34
        v_dual_mul_f32 v78, v156, v155 :: v_dual_add_f32 v37, v37, v58
        v_dual_mul_f32 v79, v157, v155 :: v_dual_add_f32 v36, v36, v50
        v_dual_mul_f32 v82, v152, v158 :: v_dual_add_f32 v57, v57, v47
        v_dual_mul_f32 v83, v153, v158 :: v_dual_add_f32 v56, v56, v39
        v_dual_mul_f32 v86, v156, v158 :: v_dual_add_f32 v61, v61, v63
        v_dual_mul_f32 v87, v157, v158 :: v_dual_add_f32 v60, v60, v55
        v_dual_mul_f32 v90, v152, v159 :: v_dual_add_f32 v49, v49, v46
        v_dual_mul_f32 v91, v153, v159 :: v_dual_add_f32 v48, v48, v38
        v_dual_mul_f32 v94, v156, v159 :: v_dual_add_f32 v53, v53, v62
        v_dual_mul_f32 v95, v157, v159 :: v_dual_add_f32 v52, v52, v54
        v_add_f32 v32, v32, v66
        v_add_f32 v40, v40, v67
        v_add_f32 v48, v48, v70
        v_add_f32 v56, v56, v71
        v_add_f32 v33, v33, v74
        v_add_f32 v41, v41, v75
        v_add_f32 v49, v49, v78
        v_add_f32 v57, v57, v79
        v_add_f32 v36, v36, v82
        v_add_f32 v44, v44, v83
        v_add_f32 v52, v52, v86
        v_add_f32 v60, v60, v87
        v_add_f32 v37, v37, v90
        v_add_f32 v45, v45, v91
        v_add_f32 v53, v53, v94
        v_add_f32 v61, v61, v95
        s_branch .Lwalked
.Lquad:
        s_sub_u32 s51, s48, s50
        s_cmp_lt_u32 s51, 4
        s_cbranch_scc1 .Ltail
        ds_load_b64 v[96:97], v22 offset:0
        ds_load_b64 v[100:101], v22 offset:8
        ds_load_b64 v[98:99], v23 offset:2048
        ds_load_b64 v[102:103], v23 offset:2056
        ds_load_b64 v[104:105], v22 offset:128
        ds_load_b64 v[108:109], v22 offset:136
        ds_load_b64 v[106:107], v23 offset:2192
        ds_load_b64 v[110:111], v23 offset:2200
        ds_load_b64 v[112:113], v22 offset:256
        ds_load_b64 v[116:117], v22 offset:264
        ds_load_b64 v[114:115], v23 offset:2336
        ds_load_b64 v[118:119], v23 offset:2344
        ds_load_b64 v[120:121], v22 offset:384
        ds_load_b64 v[124:125], v22 offset:392
        ds_load_b64 v[122:123], v23 offset:2480
        ds_load_b64 v[126:127], v23 offset:2488
        s_wait_dscnt 0xc
        v_mul_f32 v34, v96, v98
        v_mul_f32 v35, v97, v98
        v_mul_f32 v38, v100, v98
        v_mul_f32 v39, v101, v98
        v_mul_f32 v42, v96, v99
        v_mul_f32 v43, v97, v99
        v_mul_f32 v46, v100, v99
        v_mul_f32 v47, v101, v99
        v_mul_f32 v50, v96, v102
        v_mul_f32 v51, v97, v102
        v_mul_f32 v54, v100, v102
        v_mul_f32 v55, v101, v102
        v_mul_f32 v58, v96, v103
        v_mul_f32 v59, v97, v103
        v_mul_f32 v62, v100, v103
        v_mul_f32 v63, v101, v103
        s_wait_dscnt 0x8
        v_dual_mul_f32 v66, v104, v106 :: v_dual_add_f32 v41, v41, v43
        v_dual_mul_f32 v67, v105, v106 :: v_dual_add_f32 v40, v40, v35
        v_dual_mul_f32 v70, v108, v106 :: v_dual_add_f32 v45, v45, v59
        v_dual_mul_f32 v71, v109, v106 :: v_dual_add_f32 v44, v44, v51
        v_dual_mul_f32 v74, v104, v107 :: v_dual_add_f32 v33, v33, v42
        v_dual_mul_f32 v75, v105, v107 :: v_dual_add_f32 v32, v32, v34
        v_dual_mul_f32 v78, v108, v107 :: v_dual_add_f32 v37, v37, v58
        v_dual_mul_f32 v79, v109, v107 :: v_dual_add_f32 v36, v36, v50
        v_dual_mul_f32 v82, v104, v110 :: v_dual_add_f32 v57, v57, v47
        v_dual_mul_f32 v83, v105, v110 :: v_dual_add_f32 v56, v56, v39
        v_dual_mul_f32 v86, v108, v110 :: v_dual_add_f32 v61, v61, v63
        v_dual_mul_f32 v87, v109, v110 :: v_dual_add_f32 v60, v60, v55
        v_dual_mul_f32 v90, v104, v111 :: v_dual_add_f32 v49, v49, v46
        v_dual_mul_f32 v91, v105, v111 :: v_dual_add_f32 v48, v48, v38
        v_dual_mul_f32 v94, v108, v111 :: v_dual_add_f32 v53, v53, v62
        v_dual_mul_f32 v95, v109, v111 :: v_dual_add_f32 v52, v52, v54
        s_wait_dscnt 0x4
        v_dual_mul_f32 v34, v112, v114 :: v_dual_add_f32 v41, v41, v75
        v_dual_mul_f32 v35, v113, v114 :: v_dual_add_f32 v40, v40, v67
        v_dual_mul_f32 v38, v116, v114 :: v_dual_add_f32 v45, v45, v91
        v_dual_mul_f32 v39, v117, v114 :: v_dual_add_f32 v44, v44, v83
        v_dual_mul_f32 v42, v112, v115 :: v_dual_add_f32 v33, v33, v74
        v_dual_mul_f32 v43, v113, v115 :: v_dual_add_f32 v32, v32, v66
        v_dual_mul_f32 v46, v116, v115 :: v_dual_add_f32 v37, v37, v90
        v_dual_mul_f32 v47, v117, v115 :: v_dual_add_f32 v36, v36, v82
        v_dual_mul_f32 v50, v112, v118 :: v_dual_add_f32 v57, v57, v79
        v_dual_mul_f32 v51, v113, v118 :: v_dual_add_f32 v56, v56, v71
        v_dual_mul_f32 v54, v116, v118 :: v_dual_add_f32 v61, v61, v95
        v_dual_mul_f32 v55, v117, v118 :: v_dual_add_f32 v60, v60, v87
        v_dual_mul_f32 v58, v112, v119 :: v_dual_add_f32 v49, v49, v78
        v_dual_mul_f32 v59, v113, v119 :: v_dual_add_f32 v48, v48, v70
        v_dual_mul_f32 v62, v116, v119 :: v_dual_add_f32 v53, v53, v94
        v_dual_mul_f32 v63, v117, v119 :: v_dual_add_f32 v52, v52, v86
        s_wait_dscnt 0x0
        v_dual_mul_f32 v66, v120, v122 :: v_dual_add_f32 v41, v41, v43
        v_dual_mul_f32 v67, v121, v122 :: v_dual_add_f32 v40, v40, v35
        v_dual_mul_f32 v70, v124, v122 :: v_dual_add_f32 v45, v45, v59
        v_dual_mul_f32 v71, v125, v122 :: v_dual_add_f32 v44, v44, v51
        v_dual_mul_f32 v74, v120, v123 :: v_dual_add_f32 v33, v33, v42
        v_dual_mul_f32 v75, v121, v123 :: v_dual_add_f32 v32, v32, v34
        v_dual_mul_f32 v78, v124, v123 :: v_dual_add_f32 v37, v37, v58
        v_dual_mul_f32 v79, v125, v123 :: v_dual_add_f32 v36, v36, v50
        v_dual_mul_f32 v82, v120, v126 :: v_dual_add_f32 v57, v57, v47
        v_dual_mul_f32 v83, v121, v126 :: v_dual_add_f32 v56, v56, v39
        v_dual_mul_f32 v86, v124, v126 :: v_dual_add_f32 v61, v61, v63
        v_dual_mul_f32 v87, v125, v126 :: v_dual_add_f32 v60, v60, v55
        v_dual_mul_f32 v90, v120, v127 :: v_dual_add_f32 v49, v49, v46
        v_dual_mul_f32 v91, v121, v127 :: v_dual_add_f32 v48, v48, v38
        v_dual_mul_f32 v94, v124, v127 :: v_dual_add_f32 v53, v53, v62
        v_dual_mul_f32 v95, v125, v127 :: v_dual_add_f32 v52, v52, v54
        v_add_f32 v32, v32, v66
        v_add_f32 v40, v40, v67
        v_add_f32 v48, v48, v70
        v_add_f32 v56, v56, v71
        v_add_f32 v33, v33, v74
        v_add_f32 v41, v41, v75
        v_add_f32 v49, v49, v78
        v_add_f32 v57, v57, v79
        v_add_f32 v36, v36, v82
        v_add_f32 v44, v44, v83
        v_add_f32 v52, v52, v86
        v_add_f32 v60, v60, v87
        v_add_f32 v37, v37, v90
        v_add_f32 v45, v45, v91
        v_add_f32 v53, v53, v94
        v_add_f32 v61, v61, v95
        v_add_nc_u32 v22, 512, v22
        v_add_nc_u32 v23, 576, v23
        s_add_u32 s50, s50, 4
        s_branch .Lquad
.Ltail:
        s_cmp_ge_u32 s50, s48
        s_cbranch_scc1 .Lwalked
        ds_load_b64 v[96:97], v22 offset:0
        ds_load_b64 v[100:101], v22 offset:8
        ds_load_b64 v[98:99], v23 offset:2048
        ds_load_b64 v[102:103], v23 offset:2056
        s_wait_dscnt 0x0
        v_mul_f32 v34, v96, v98
        v_mul_f32 v35, v97, v98
        v_mul_f32 v38, v100, v98
        v_mul_f32 v39, v101, v98
        v_mul_f32 v42, v96, v99
        v_mul_f32 v43, v97, v99
        v_mul_f32 v46, v100, v99
        v_mul_f32 v47, v101, v99
        v_mul_f32 v50, v96, v102
        v_mul_f32 v51, v97, v102
        v_mul_f32 v54, v100, v102
        v_mul_f32 v55, v101, v102
        v_mul_f32 v58, v96, v103
        v_mul_f32 v59, v97, v103
        v_mul_f32 v62, v100, v103
        v_mul_f32 v63, v101, v103
        v_add_f32 v32, v32, v34
        v_add_f32 v40, v40, v35
        v_add_f32 v48, v48, v38
        v_add_f32 v56, v56, v39
        v_add_f32 v33, v33, v42
        v_add_f32 v41, v41, v43
        v_add_f32 v49, v49, v46
        v_add_f32 v57, v57, v47
        v_add_f32 v36, v36, v50
        v_add_f32 v44, v44, v51
        v_add_f32 v52, v52, v54
        v_add_f32 v60, v60, v55
        v_add_f32 v37, v37, v58
        v_add_f32 v45, v45, v59
        v_add_f32 v53, v53, v62
        v_add_f32 v61, v61, v63
        v_add_nc_u32 v22, 128, v22
        v_add_nc_u32 v23, 144, v23
        s_add_u32 s50, s50, 1
        s_branch .Ltail
.Lwalked:
        s_cmp_lt_u32 s47, s61
        s_cbranch_scc1 .Lchunk
        // the bias, after the whole sum
        s_bitcmp1_b32 s37, 1
        s_cbranch_scc0 .Lunbiased
        v_mov_b32 v26, 0
        v_add_nc_u32 v15, 0, v65
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_saveexec_b32 s54, vcc_lo
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v26, v15, s[10:11]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v27, 0
        v_add_nc_u32 v15, 1, v65
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_saveexec_b32 s54, vcc_lo
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v27, v15, s[10:11]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v28, 0
        v_add_nc_u32 v15, 2, v65
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_saveexec_b32 s54, vcc_lo
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v28, v15, s[10:11]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v29, 0
        v_add_nc_u32 v15, 3, v65
        v_cmp_gt_u32_e64 vcc_lo, s17, v15
        s_and_saveexec_b32 s54, vcc_lo
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v29, v15, s[10:11]
        s_mov_b32 exec_lo, s54
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v32, v32, v26
        v_add_f32 v40, v40, v26
        v_add_f32 v48, v48, v26
        v_add_f32 v56, v56, v26
        v_add_f32 v33, v33, v27
        v_add_f32 v41, v41, v27
        v_add_f32 v49, v49, v27
        v_add_f32 v57, v57, v27
        v_add_f32 v36, v36, v28
        v_add_f32 v44, v44, v28
        v_add_f32 v52, v52, v28
        v_add_f32 v60, v60, v28
        v_add_f32 v37, v37, v29
        v_add_f32 v45, v45, v29
        v_add_f32 v53, v53, v29
        v_add_f32 v61, v61, v29
.Lunbiased:
        // fusion F1: the Relu select
        s_bitcmp1_b32 s37, 0
        s_cbranch_scc0 .Lunrectified
        v_cmp_nge_f32 vcc_lo, 0, v32
        v_cndmask_b32 v32, 0, v32, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v40, 0, v40, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v48
        s_wait_alu 0xfffd
        v_cndmask_b32 v48, 0, v48, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v56
        s_wait_alu 0xfffd
        v_cndmask_b32 v56, 0, v56, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v33, 0, v33, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v41
        s_wait_alu 0xfffd
        v_cndmask_b32 v41, 0, v41, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v49
        s_wait_alu 0xfffd
        v_cndmask_b32 v49, 0, v49, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v57
        s_wait_alu 0xfffd
        v_cndmask_b32 v57, 0, v57, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v36
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, 0, v36, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v44, 0, v44, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v52
        s_wait_alu 0xfffd
        v_cndmask_b32 v52, 0, v52, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v60
        s_wait_alu 0xfffd
        v_cndmask_b32 v60, 0, v60, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v37
        s_wait_alu 0xfffd
        v_cndmask_b32 v37, 0, v37, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v45
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, 0, v45, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v53
        s_wait_alu 0xfffd
        v_cndmask_b32 v53, 0, v53, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v61
        s_wait_alu 0xfffd
        v_cndmask_b32 v61, 0, v61, vcc_lo
.Lunrectified:
        // the SiLU epilogue: x * sigmoid(x), the chain's Sigmoid and Mul on the same value
        s_bitcmp1_b32 s37, 4
        s_cbranch_scc0 .Lstore
        s_bitcmp1_b32 s37, 5
        s_cselect_b32 s47, -1, 0
        v_mov_b32 v105, v32
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32 v96, v32, v105, s47
        v_cndmask_b32 v97, v105, v32, s47
        v_mul_f32 v32, v96, v97
        v_mov_b32 v105, v40
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v40, v105, s47
        v_cndmask_b32 v97, v105, v40, s47
        v_mul_f32 v40, v96, v97
        v_mov_b32 v105, v48
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v48, v105, s47
        v_cndmask_b32 v97, v105, v48, s47
        v_mul_f32 v48, v96, v97
        v_mov_b32 v105, v56
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v56, v105, s47
        v_cndmask_b32 v97, v105, v56, s47
        v_mul_f32 v56, v96, v97
        v_mov_b32 v105, v33
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v33, v105, s47
        v_cndmask_b32 v97, v105, v33, s47
        v_mul_f32 v33, v96, v97
        v_mov_b32 v105, v41
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v41, v105, s47
        v_cndmask_b32 v97, v105, v41, s47
        v_mul_f32 v41, v96, v97
        v_mov_b32 v105, v49
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v49, v105, s47
        v_cndmask_b32 v97, v105, v49, s47
        v_mul_f32 v49, v96, v97
        v_mov_b32 v105, v57
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v57, v105, s47
        v_cndmask_b32 v97, v105, v57, s47
        v_mul_f32 v57, v96, v97
        v_mov_b32 v105, v36
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v36, v105, s47
        v_cndmask_b32 v97, v105, v36, s47
        v_mul_f32 v36, v96, v97
        v_mov_b32 v105, v44
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v44, v105, s47
        v_cndmask_b32 v97, v105, v44, s47
        v_mul_f32 v44, v96, v97
        v_mov_b32 v105, v52
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v52, v105, s47
        v_cndmask_b32 v97, v105, v52, s47
        v_mul_f32 v52, v96, v97
        v_mov_b32 v105, v60
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v60, v105, s47
        v_cndmask_b32 v97, v105, v60, s47
        v_mul_f32 v60, v96, v97
        v_mov_b32 v105, v37
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v37, v105, s47
        v_cndmask_b32 v97, v105, v37, s47
        v_mul_f32 v37, v96, v97
        v_mov_b32 v105, v45
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v45, v105, s47
        v_cndmask_b32 v97, v105, v45, s47
        v_mul_f32 v45, v96, v97
        v_mov_b32 v105, v53
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v53, v105, s47
        v_cndmask_b32 v97, v105, v53, s47
        v_mul_f32 v53, v96, v97
        v_mov_b32 v105, v61
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v96, 0x80000000, v105
        v_mov_b32 v97, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        v_mov_b32 v97, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v96, v97, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v97, 0xfffff000, v96
        v_sub_f32 v98, v96, v97
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v99, 0x3fb8a000, v97
        v_mul_f32 v100, 0x39a3b296, v98
        v_fmac_f32 v100, 0x3fb8a000, v98
        v_fmac_f32 v100, 0x39a3b296, v97
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v101, v99
        v_sub_f32 v99, v99, v101
        v_add_f32 v99, v99, v100
        v_exp_f32 v102, v99
        s_nop 1
        v_cvt_i32_f32 v101, v101
        v_ldexp_f32 v102, v102, v101
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v103, 1.0, v102
        v_rcp_f32 v104, v103
        s_nop 1
        v_fma_f32 v96, -v103, v104, 1.0
        v_fma_f32 v105, v96, v104, v104
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v96, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v105, v96, vcc_lo
        v_cndmask_b32 v96, v61, v105, s47
        v_cndmask_b32 v97, v105, v61, s47
        v_mul_f32 v61, v96, v97
.Lstore:
        // one store a real output: channel m0 + 4 ty + i, pixel p0 + 4 tx + j
        v_add_nc_u32 v15, 0, v65
        v_cmp_gt_u32_e64 s56, s17, v15
        v_mul_lo_u32 v16, v15, s44
        v_add_nc_u32 v21, 0, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v32, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v21, 1, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v40, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v21, 2, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v48, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v21, 3, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v56, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v15, 1, v65
        v_cmp_gt_u32_e64 s56, s17, v15
        v_mul_lo_u32 v16, v15, s44
        v_add_nc_u32 v21, 0, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v33, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v21, 1, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v41, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v21, 2, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v49, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v21, 3, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v57, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v15, 2, v65
        v_cmp_gt_u32_e64 s56, s17, v15
        v_mul_lo_u32 v16, v15, s44
        v_add_nc_u32 v21, 0, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v36, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v21, 1, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v44, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v21, 2, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v52, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v21, 3, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v60, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v15, 3, v65
        v_cmp_gt_u32_e64 s56, s17, v15
        v_mul_lo_u32 v16, v15, s44
        v_add_nc_u32 v21, 0, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v37, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v21, 1, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v45, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v21, 2, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v53, s[4:5]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v21, 3, v64
        v_cmp_gt_u32_e64 vcc_lo, s44, v21
        s_and_b32 vcc_lo, vcc_lo, s56
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v21, v16, v21
        v_lshlrev_b32 v21, 2, v21
        global_store_dword v21, v61, s[4:5]
        s_mov_b32 exec_lo, s54
        s_endpgm
        // a row convolution's chunk steps, out of the pointwise loop's line
.Lfast_row_step_first:
        v_add_nc_u32 v80, s64, v80
        v_add_nc_u32 v68, s65, v68
        v_cmp_le_u32 vcc_lo, s19, v80
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v80, s19, v80
        v_add_nc_u32 v68, s63, v68
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v81, s64, v81
        v_add_nc_u32 v69, s65, v69
        v_cmp_le_u32 vcc_lo, s19, v81
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v81, s19, v81
        v_add_nc_u32 v69, s63, v69
        s_mov_b32 exec_lo, s54
        s_branch .Lfast_row_stepped_first
.Lgeneral_row_inputs_first:
        // a row convolution: value r is virtual channel c0 + row + 2r, its column p - pl + t dw
        v_mov_b32 v88, v84
        v_mov_b32 v89, v85
        v_mov_b32 v7, 0
        v_add_nc_u32 v15, 0, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v7, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v88, s66, v88
        v_add_nc_u32 v89, s67, v89
        v_cmp_le_u32 vcc_lo, s19, v88
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v88, s19, v88
        v_add_nc_u32 v89, s63, v89
        s_mov_b32 exec_lo, s54
        v_mov_b32 v8, 0
        v_add_nc_u32 v15, 2, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v8, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v88, s66, v88
        v_add_nc_u32 v89, s67, v89
        v_cmp_le_u32 vcc_lo, s19, v88
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v88, s19, v88
        v_add_nc_u32 v89, s63, v89
        s_mov_b32 exec_lo, s54
        v_mov_b32 v9, 0
        v_add_nc_u32 v15, 4, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v9, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v88, s66, v88
        v_add_nc_u32 v89, s67, v89
        v_cmp_le_u32 vcc_lo, s19, v88
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v88, s19, v88
        v_add_nc_u32 v89, s63, v89
        s_mov_b32 exec_lo, s54
        v_mov_b32 v10, 0
        v_add_nc_u32 v15, 6, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v10, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v88, s66, v88
        v_add_nc_u32 v89, s67, v89
        v_cmp_le_u32 vcc_lo, s19, v88
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v88, s19, v88
        v_add_nc_u32 v89, s63, v89
        s_mov_b32 exec_lo, s54
        v_mov_b32 v11, 0
        v_add_nc_u32 v15, 8, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v11, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v88, s66, v88
        v_add_nc_u32 v89, s67, v89
        v_cmp_le_u32 vcc_lo, s19, v88
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v88, s19, v88
        v_add_nc_u32 v89, s63, v89
        s_mov_b32 exec_lo, s54
        v_mov_b32 v12, 0
        v_add_nc_u32 v15, 10, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v12, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v88, s66, v88
        v_add_nc_u32 v89, s67, v89
        v_cmp_le_u32 vcc_lo, s19, v88
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v88, s19, v88
        v_add_nc_u32 v89, s63, v89
        s_mov_b32 exec_lo, s54
        v_mov_b32 v13, 0
        v_add_nc_u32 v15, 12, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v13, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v88, s66, v88
        v_add_nc_u32 v89, s67, v89
        v_cmp_le_u32 vcc_lo, s19, v88
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v88, s19, v88
        v_add_nc_u32 v89, s63, v89
        s_mov_b32 exec_lo, s54
        v_mov_b32 v14, 0
        v_add_nc_u32 v15, 14, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v14, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v84, s64, v84
        v_add_nc_u32 v85, s65, v85
        v_cmp_le_u32 vcc_lo, s19, v84
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v84, s19, v84
        v_add_nc_u32 v85, s63, v85
        s_mov_b32 exec_lo, s54
        s_branch .Lgeneral_inputs_done_first
.Lfast_row_step_next:
        v_add_nc_u32 v80, s64, v80
        v_add_nc_u32 v68, s65, v68
        v_cmp_le_u32 vcc_lo, s19, v80
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v80, s19, v80
        v_add_nc_u32 v68, s63, v68
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v81, s64, v81
        v_add_nc_u32 v69, s65, v69
        v_cmp_le_u32 vcc_lo, s19, v81
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v81, s19, v81
        v_add_nc_u32 v69, s63, v69
        s_mov_b32 exec_lo, s54
        s_branch .Lfast_row_stepped_next
.Lgeneral_row_inputs_next:
        // a row convolution: value r is virtual channel c0 + row + 2r, its column p - pl + t dw
        v_mov_b32 v88, v84
        v_mov_b32 v89, v85
        v_mov_b32 v7, 0
        v_add_nc_u32 v15, 0, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v7, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v88, s66, v88
        v_add_nc_u32 v89, s67, v89
        v_cmp_le_u32 vcc_lo, s19, v88
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v88, s19, v88
        v_add_nc_u32 v89, s63, v89
        s_mov_b32 exec_lo, s54
        v_mov_b32 v8, 0
        v_add_nc_u32 v15, 2, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v8, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v88, s66, v88
        v_add_nc_u32 v89, s67, v89
        v_cmp_le_u32 vcc_lo, s19, v88
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v88, s19, v88
        v_add_nc_u32 v89, s63, v89
        s_mov_b32 exec_lo, s54
        v_mov_b32 v9, 0
        v_add_nc_u32 v15, 4, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v9, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v88, s66, v88
        v_add_nc_u32 v89, s67, v89
        v_cmp_le_u32 vcc_lo, s19, v88
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v88, s19, v88
        v_add_nc_u32 v89, s63, v89
        s_mov_b32 exec_lo, s54
        v_mov_b32 v10, 0
        v_add_nc_u32 v15, 6, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v10, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v88, s66, v88
        v_add_nc_u32 v89, s67, v89
        v_cmp_le_u32 vcc_lo, s19, v88
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v88, s19, v88
        v_add_nc_u32 v89, s63, v89
        s_mov_b32 exec_lo, s54
        v_mov_b32 v11, 0
        v_add_nc_u32 v15, 8, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v11, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v88, s66, v88
        v_add_nc_u32 v89, s67, v89
        v_cmp_le_u32 vcc_lo, s19, v88
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v88, s19, v88
        v_add_nc_u32 v89, s63, v89
        s_mov_b32 exec_lo, s54
        v_mov_b32 v12, 0
        v_add_nc_u32 v15, 10, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v12, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v88, s66, v88
        v_add_nc_u32 v89, s67, v89
        v_cmp_le_u32 vcc_lo, s19, v88
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v88, s19, v88
        v_add_nc_u32 v89, s63, v89
        s_mov_b32 exec_lo, s54
        v_mov_b32 v13, 0
        v_add_nc_u32 v15, 12, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v13, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v88, s66, v88
        v_add_nc_u32 v89, s67, v89
        v_cmp_le_u32 vcc_lo, s19, v88
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v88, s19, v88
        v_add_nc_u32 v89, s63, v89
        s_mov_b32 exec_lo, s54
        v_mov_b32 v14, 0
        v_add_nc_u32 v15, 14, v16
        v_cmp_gt_u32_e64 vcc_lo, s61, v15
        v_mul_u32_u24 v17, s101, v88
        v_add_nc_u32 v17, v17, v92
        v_cmp_gt_u32_e64 s70, s14, v17
        s_and_b32 vcc_lo, vcc_lo, s70
        s_and_b32 vcc_lo, vcc_lo, s53
        s_and_saveexec_b32 s54, vcc_lo
        v_add_nc_u32 v15, v89, v93
        global_load_dword v14, v15, s[6:7]
        s_mov_b32 exec_lo, s54
        v_add_nc_u32 v84, s64, v84
        v_add_nc_u32 v85, s65, v85
        v_cmp_le_u32 vcc_lo, s19, v84
        s_and_saveexec_b32 s54, vcc_lo
        v_subrev_nc_u32 v84, s19, v84
        v_add_nc_u32 v85, s63, v85
        s_mov_b32 exec_lo, s54
        s_branch .Lgeneral_inputs_done_next
        // never reached: every block above ends in a branch; the program ends as every program does
        s_endpgm
