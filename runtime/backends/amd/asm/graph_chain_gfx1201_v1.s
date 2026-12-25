// =============================================================================
// File: graph_chain_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph elementwise chain: up to seven Add-7, Mul-7, Sub-7 and Div-7 nodes and unary Erf-13, Tanh-13, Sin-7, Cos-7, Exp-13, Softplus-1, Relu-6, Sigmoid-6, Sqrt-6, Pow-7 (exponent 2) and Reciprocal-13 nodes in one dispatch, each after the first taking the previous result (and a binary one one operand of its own), every operand broadcast to the one result shape by per-axis strides; one destination element a thread, each operation exactly the Add, Transcend or Unary program's instructions on the same values in the same order, the intermediates never stored, single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_chain_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] geometry, s8 count, s9 rank, s10 ops, s[12:27] operands, s[28:35] operation words
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx16 s[20:35], s[0:1], 0x40
        // the HardSwish's alpha and beta (read only by that operation)
        s_load_dwordx2 s[104:105], s[0:1], 0x80
        s_wait_kmcnt 0x0
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s37, ttmp9, 8
        v_add_u32 v1, s37, v0
        v_cmp_gt_u32 vcc_lo, s8, v1
        s_and_saveexec_b32 s38, vcc_lo
        s_cbranch_execz .Ldone
        // every axis record at once: four of 64 bytes into s[40:103]
        s_load_dwordx16 s[40:55], s[6:7], 0x0
        s_load_dwordx16 s[56:71], s[6:7], 0x40
        s_load_dwordx16 s[72:87], s[6:7], 0x80
        s_load_dwordx16 s[88:103], s[6:7], 0xc0
        v_mov_b32 v2, v1
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        s_wait_kmcnt 0x0
        // the coordinates innermost axis first; axis a's record is s[40 + 16a ..]
        s_cmp_le_u32 s9, 3
        s_cbranch_scc1 .Laxis_3_done
        v_lshlrev_b32 v5, 1, v2
        v_mul_hi_u32 v5, v5, s89
        v_lshrrev_b32 v5, s90, v5
        v_mul_u32_u24 v6, v5, s88
        v_sub_u32 v6, v2, v6
        v_mov_b32 v2, v5
        v_mad_u32_u24 v10, v6, s92, v10
        v_mad_u32_u24 v11, v6, s93, v11
        v_mad_u32_u24 v12, v6, s94, v12
        v_mad_u32_u24 v13, v6, s95, v13
        v_mad_u32_u24 v14, v6, s96, v14
        v_mad_u32_u24 v15, v6, s97, v15
        v_mad_u32_u24 v16, v6, s98, v16
        v_mad_u32_u24 v17, v6, s99, v17
.Laxis_3_done:
        s_cmp_le_u32 s9, 2
        s_cbranch_scc1 .Laxis_2_done
        v_lshlrev_b32 v5, 1, v2
        v_mul_hi_u32 v5, v5, s73
        v_lshrrev_b32 v5, s74, v5
        v_mul_u32_u24 v6, v5, s72
        v_sub_u32 v6, v2, v6
        v_mov_b32 v2, v5
        v_mad_u32_u24 v10, v6, s76, v10
        v_mad_u32_u24 v11, v6, s77, v11
        v_mad_u32_u24 v12, v6, s78, v12
        v_mad_u32_u24 v13, v6, s79, v13
        v_mad_u32_u24 v14, v6, s80, v14
        v_mad_u32_u24 v15, v6, s81, v15
        v_mad_u32_u24 v16, v6, s82, v16
        v_mad_u32_u24 v17, v6, s83, v17
.Laxis_2_done:
        s_cmp_le_u32 s9, 1
        s_cbranch_scc1 .Laxis_1_done
        v_lshlrev_b32 v5, 1, v2
        v_mul_hi_u32 v5, v5, s57
        v_lshrrev_b32 v5, s58, v5
        v_mul_u32_u24 v6, v5, s56
        v_sub_u32 v6, v2, v6
        v_mov_b32 v2, v5
        v_mad_u32_u24 v10, v6, s60, v10
        v_mad_u32_u24 v11, v6, s61, v11
        v_mad_u32_u24 v12, v6, s62, v12
        v_mad_u32_u24 v13, v6, s63, v13
        v_mad_u32_u24 v14, v6, s64, v14
        v_mad_u32_u24 v15, v6, s65, v15
        v_mad_u32_u24 v16, v6, s66, v16
        v_mad_u32_u24 v17, v6, s67, v17
.Laxis_1_done:
        s_cmp_le_u32 s9, 0
        s_cbranch_scc1 .Laxis_0_done
        v_lshlrev_b32 v5, 1, v2
        v_mul_hi_u32 v5, v5, s41
        v_lshrrev_b32 v5, s42, v5
        v_mul_u32_u24 v6, v5, s40
        v_sub_u32 v6, v2, v6
        v_mov_b32 v2, v5
        v_mad_u32_u24 v10, v6, s44, v10
        v_mad_u32_u24 v11, v6, s45, v11
        v_mad_u32_u24 v12, v6, s46, v12
        v_mad_u32_u24 v13, v6, s47, v13
        v_mad_u32_u24 v14, v6, s48, v14
        v_mad_u32_u24 v15, v6, s49, v15
        v_mad_u32_u24 v16, v6, s50, v16
        v_mad_u32_u24 v17, v6, s51, v17
.Laxis_0_done:
        // every operand's element: the head's two, then one a later operation
        v_lshlrev_b32 v10, 2, v10
        global_load_dword v64, v10, s[12:13]
        v_lshlrev_b32 v11, 2, v11
        global_load_dword v65, v11, s[14:15]
        s_cmp_lt_u32 s10, 2
        s_cbranch_scc1 .Lloaded
        v_lshlrev_b32 v12, 2, v12
        global_load_dword v66, v12, s[16:17]
        s_cmp_lt_u32 s10, 3
        s_cbranch_scc1 .Lloaded
        v_lshlrev_b32 v13, 2, v13
        global_load_dword v67, v13, s[18:19]
        s_cmp_lt_u32 s10, 4
        s_cbranch_scc1 .Lloaded
        v_lshlrev_b32 v14, 2, v14
        global_load_dword v68, v14, s[20:21]
        s_cmp_lt_u32 s10, 5
        s_cbranch_scc1 .Lloaded
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v69, v15, s[22:23]
        s_cmp_lt_u32 s10, 6
        s_cbranch_scc1 .Lloaded
        v_lshlrev_b32 v16, 2, v16
        global_load_dword v70, v16, s[24:25]
        s_cmp_lt_u32 s10, 7
        s_cbranch_scc1 .Lloaded
        v_lshlrev_b32 v17, 2, v17
        global_load_dword v71, v17, s[26:27]
.Lloaded:
        // the operation words, out of the unary block's way (the axis records are spent)
        s_mov_b32 s72, s28
        s_mov_b32 s73, s29
        s_mov_b32 s74, s30
        s_mov_b32 s75, s31
        s_mov_b32 s76, s32
        s_mov_b32 s77, s33
        s_mov_b32 s78, s34
        s_mov_b32 s79, s35
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the head: operand 0 with operand 1
        v_mov_b32 v8, v64
        v_mov_b32 v9, v65
        s_wait_alu 0xfffe
        s_lshr_b32 s37, s72, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s37, 0
        s_cbranch_scc1 .Lbinary_op0
        s_mov_b32 s39, 0
        s_branch .Lunary
.Lreturn_0:
        s_branch .Ldone_op0
.Lbinary_op0:
        s_and_b32 s36, s72, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, 1
        s_cbranch_scc1 .Lmultiply_op0
        s_cmp_eq_u32 s36, 2
        s_cbranch_scc1 .Lsubtract_op0
        s_cmp_eq_u32 s36, 3
        s_cbranch_scc1 .Ldivide_op0
        v_add_f32 v72, v8, v9
        s_branch .Ldone_op0
.Lmultiply_op0:
        v_mul_f32 v72, v8, v9
        s_branch .Ldone_op0
.Lsubtract_op0:
        v_sub_f32 v72, v8, v9
        s_branch .Ldone_op0
.Ldivide_op0:
        v_div_scale_f32 v10, null, v9, v9, v8
        v_rcp_f32 v11, v10
        v_xor_b32 v10, 0x80000000, v10
        v_fma_f32 v12, v10, v11, 1.0
        v_fmac_f32 v11, v12, v11
        v_div_scale_f32 v12, vcc_lo, v8, v9, v8
        v_mul_f32 v13, v12, v11
        v_fma_f32 v14, v10, v13, v12
        v_fmac_f32 v13, v14, v11
        v_fmac_f32 v12, v10, v13
        v_div_fmas_f32 v10, v12, v11, v13
        v_div_fixup_f32 v72, v10, v9, v8
.Ldone_op0:
        // operation 1: the stream with operand 2, in the node's order
        s_cmp_le_u32 s10, 1
        s_cbranch_scc1 .Lstore
        s_bitcmp1_b32 s73, 2
        s_cbranch_scc1 .Lright_1
        v_mov_b32 v8, v72
        v_mov_b32 v9, v66
        s_branch .Lplaced_1
.Lright_1:
        v_mov_b32 v8, v66
        v_mov_b32 v9, v72
.Lplaced_1:
        s_lshr_b32 s37, s73, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s37, 0
        s_cbranch_scc1 .Lbinary_op1
        s_mov_b32 s39, 1
        s_branch .Lunary
.Lreturn_1:
        s_branch .Ldone_op1
.Lbinary_op1:
        s_and_b32 s36, s73, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, 1
        s_cbranch_scc1 .Lmultiply_op1
        s_cmp_eq_u32 s36, 2
        s_cbranch_scc1 .Lsubtract_op1
        s_cmp_eq_u32 s36, 3
        s_cbranch_scc1 .Ldivide_op1
        v_add_f32 v72, v8, v9
        s_branch .Ldone_op1
.Lmultiply_op1:
        v_mul_f32 v72, v8, v9
        s_branch .Ldone_op1
.Lsubtract_op1:
        v_sub_f32 v72, v8, v9
        s_branch .Ldone_op1
.Ldivide_op1:
        v_div_scale_f32 v10, null, v9, v9, v8
        v_rcp_f32 v11, v10
        v_xor_b32 v10, 0x80000000, v10
        v_fma_f32 v12, v10, v11, 1.0
        v_fmac_f32 v11, v12, v11
        v_div_scale_f32 v12, vcc_lo, v8, v9, v8
        v_mul_f32 v13, v12, v11
        v_fma_f32 v14, v10, v13, v12
        v_fmac_f32 v13, v14, v11
        v_fmac_f32 v12, v10, v13
        s_wait_alu 0xfffd
        v_div_fmas_f32 v10, v12, v11, v13
        v_div_fixup_f32 v72, v10, v9, v8
.Ldone_op1:
        // operation 2: the stream with operand 3, in the node's order
        s_cmp_le_u32 s10, 2
        s_cbranch_scc1 .Lstore
        s_bitcmp1_b32 s74, 2
        s_cbranch_scc1 .Lright_2
        v_mov_b32 v8, v72
        v_mov_b32 v9, v67
        s_branch .Lplaced_2
.Lright_2:
        v_mov_b32 v8, v67
        v_mov_b32 v9, v72
.Lplaced_2:
        s_lshr_b32 s37, s74, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s37, 0
        s_cbranch_scc1 .Lbinary_op2
        s_mov_b32 s39, 2
        s_branch .Lunary
.Lreturn_2:
        s_branch .Ldone_op2
.Lbinary_op2:
        s_and_b32 s36, s74, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, 1
        s_cbranch_scc1 .Lmultiply_op2
        s_cmp_eq_u32 s36, 2
        s_cbranch_scc1 .Lsubtract_op2
        s_cmp_eq_u32 s36, 3
        s_cbranch_scc1 .Ldivide_op2
        v_add_f32 v72, v8, v9
        s_branch .Ldone_op2
.Lmultiply_op2:
        v_mul_f32 v72, v8, v9
        s_branch .Ldone_op2
.Lsubtract_op2:
        v_sub_f32 v72, v8, v9
        s_branch .Ldone_op2
.Ldivide_op2:
        v_div_scale_f32 v10, null, v9, v9, v8
        v_rcp_f32 v11, v10
        v_xor_b32 v10, 0x80000000, v10
        v_fma_f32 v12, v10, v11, 1.0
        v_fmac_f32 v11, v12, v11
        v_div_scale_f32 v12, vcc_lo, v8, v9, v8
        v_mul_f32 v13, v12, v11
        v_fma_f32 v14, v10, v13, v12
        v_fmac_f32 v13, v14, v11
        v_fmac_f32 v12, v10, v13
        s_wait_alu 0xfffd
        v_div_fmas_f32 v10, v12, v11, v13
        v_div_fixup_f32 v72, v10, v9, v8
.Ldone_op2:
        // operation 3: the stream with operand 4, in the node's order
        s_cmp_le_u32 s10, 3
        s_cbranch_scc1 .Lstore
        s_bitcmp1_b32 s75, 2
        s_cbranch_scc1 .Lright_3
        v_mov_b32 v8, v72
        v_mov_b32 v9, v68
        s_branch .Lplaced_3
.Lright_3:
        v_mov_b32 v8, v68
        v_mov_b32 v9, v72
.Lplaced_3:
        s_lshr_b32 s37, s75, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s37, 0
        s_cbranch_scc1 .Lbinary_op3
        s_mov_b32 s39, 3
        s_branch .Lunary
.Lreturn_3:
        s_branch .Ldone_op3
.Lbinary_op3:
        s_and_b32 s36, s75, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, 1
        s_cbranch_scc1 .Lmultiply_op3
        s_cmp_eq_u32 s36, 2
        s_cbranch_scc1 .Lsubtract_op3
        s_cmp_eq_u32 s36, 3
        s_cbranch_scc1 .Ldivide_op3
        v_add_f32 v72, v8, v9
        s_branch .Ldone_op3
.Lmultiply_op3:
        v_mul_f32 v72, v8, v9
        s_branch .Ldone_op3
.Lsubtract_op3:
        v_sub_f32 v72, v8, v9
        s_branch .Ldone_op3
.Ldivide_op3:
        v_div_scale_f32 v10, null, v9, v9, v8
        v_rcp_f32 v11, v10
        v_xor_b32 v10, 0x80000000, v10
        v_fma_f32 v12, v10, v11, 1.0
        v_fmac_f32 v11, v12, v11
        v_div_scale_f32 v12, vcc_lo, v8, v9, v8
        v_mul_f32 v13, v12, v11
        v_fma_f32 v14, v10, v13, v12
        v_fmac_f32 v13, v14, v11
        v_fmac_f32 v12, v10, v13
        s_wait_alu 0xfffd
        v_div_fmas_f32 v10, v12, v11, v13
        v_div_fixup_f32 v72, v10, v9, v8
.Ldone_op3:
        // operation 4: the stream with operand 5, in the node's order
        s_cmp_le_u32 s10, 4
        s_cbranch_scc1 .Lstore
        s_bitcmp1_b32 s76, 2
        s_cbranch_scc1 .Lright_4
        v_mov_b32 v8, v72
        v_mov_b32 v9, v69
        s_branch .Lplaced_4
.Lright_4:
        v_mov_b32 v8, v69
        v_mov_b32 v9, v72
.Lplaced_4:
        s_lshr_b32 s37, s76, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s37, 0
        s_cbranch_scc1 .Lbinary_op4
        s_mov_b32 s39, 4
        s_branch .Lunary
.Lreturn_4:
        s_branch .Ldone_op4
.Lbinary_op4:
        s_and_b32 s36, s76, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, 1
        s_cbranch_scc1 .Lmultiply_op4
        s_cmp_eq_u32 s36, 2
        s_cbranch_scc1 .Lsubtract_op4
        s_cmp_eq_u32 s36, 3
        s_cbranch_scc1 .Ldivide_op4
        v_add_f32 v72, v8, v9
        s_branch .Ldone_op4
.Lmultiply_op4:
        v_mul_f32 v72, v8, v9
        s_branch .Ldone_op4
.Lsubtract_op4:
        v_sub_f32 v72, v8, v9
        s_branch .Ldone_op4
.Ldivide_op4:
        v_div_scale_f32 v10, null, v9, v9, v8
        v_rcp_f32 v11, v10
        v_xor_b32 v10, 0x80000000, v10
        v_fma_f32 v12, v10, v11, 1.0
        v_fmac_f32 v11, v12, v11
        v_div_scale_f32 v12, vcc_lo, v8, v9, v8
        v_mul_f32 v13, v12, v11
        v_fma_f32 v14, v10, v13, v12
        v_fmac_f32 v13, v14, v11
        v_fmac_f32 v12, v10, v13
        s_wait_alu 0xfffd
        v_div_fmas_f32 v10, v12, v11, v13
        v_div_fixup_f32 v72, v10, v9, v8
.Ldone_op4:
        // operation 5: the stream with operand 6, in the node's order
        s_cmp_le_u32 s10, 5
        s_cbranch_scc1 .Lstore
        s_bitcmp1_b32 s77, 2
        s_cbranch_scc1 .Lright_5
        v_mov_b32 v8, v72
        v_mov_b32 v9, v70
        s_branch .Lplaced_5
.Lright_5:
        v_mov_b32 v8, v70
        v_mov_b32 v9, v72
.Lplaced_5:
        s_lshr_b32 s37, s77, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s37, 0
        s_cbranch_scc1 .Lbinary_op5
        s_mov_b32 s39, 5
        s_branch .Lunary
.Lreturn_5:
        s_branch .Ldone_op5
.Lbinary_op5:
        s_and_b32 s36, s77, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, 1
        s_cbranch_scc1 .Lmultiply_op5
        s_cmp_eq_u32 s36, 2
        s_cbranch_scc1 .Lsubtract_op5
        s_cmp_eq_u32 s36, 3
        s_cbranch_scc1 .Ldivide_op5
        v_add_f32 v72, v8, v9
        s_branch .Ldone_op5
.Lmultiply_op5:
        v_mul_f32 v72, v8, v9
        s_branch .Ldone_op5
.Lsubtract_op5:
        v_sub_f32 v72, v8, v9
        s_branch .Ldone_op5
.Ldivide_op5:
        v_div_scale_f32 v10, null, v9, v9, v8
        v_rcp_f32 v11, v10
        v_xor_b32 v10, 0x80000000, v10
        v_fma_f32 v12, v10, v11, 1.0
        v_fmac_f32 v11, v12, v11
        v_div_scale_f32 v12, vcc_lo, v8, v9, v8
        v_mul_f32 v13, v12, v11
        v_fma_f32 v14, v10, v13, v12
        v_fmac_f32 v13, v14, v11
        v_fmac_f32 v12, v10, v13
        s_wait_alu 0xfffd
        v_div_fmas_f32 v10, v12, v11, v13
        v_div_fixup_f32 v72, v10, v9, v8
.Ldone_op5:
        // operation 6: the stream with operand 7, in the node's order
        s_cmp_le_u32 s10, 6
        s_cbranch_scc1 .Lstore
        s_bitcmp1_b32 s78, 2
        s_cbranch_scc1 .Lright_6
        v_mov_b32 v8, v72
        v_mov_b32 v9, v71
        s_branch .Lplaced_6
.Lright_6:
        v_mov_b32 v8, v71
        v_mov_b32 v9, v72
.Lplaced_6:
        s_lshr_b32 s37, s78, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s37, 0
        s_cbranch_scc1 .Lbinary_op6
        s_mov_b32 s39, 6
        s_branch .Lunary
.Lreturn_6:
        s_branch .Ldone_op6
.Lbinary_op6:
        s_and_b32 s36, s78, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, 1
        s_cbranch_scc1 .Lmultiply_op6
        s_cmp_eq_u32 s36, 2
        s_cbranch_scc1 .Lsubtract_op6
        s_cmp_eq_u32 s36, 3
        s_cbranch_scc1 .Ldivide_op6
        v_add_f32 v72, v8, v9
        s_branch .Ldone_op6
.Lmultiply_op6:
        v_mul_f32 v72, v8, v9
        s_branch .Ldone_op6
.Lsubtract_op6:
        v_sub_f32 v72, v8, v9
        s_branch .Ldone_op6
.Ldivide_op6:
        v_div_scale_f32 v10, null, v9, v9, v8
        v_rcp_f32 v11, v10
        v_xor_b32 v10, 0x80000000, v10
        v_fma_f32 v12, v10, v11, 1.0
        v_fmac_f32 v11, v12, v11
        v_div_scale_f32 v12, vcc_lo, v8, v9, v8
        v_mul_f32 v13, v12, v11
        v_fma_f32 v14, v10, v13, v12
        v_fmac_f32 v13, v14, v11
        v_fmac_f32 v12, v10, v13
        s_wait_alu 0xfffd
        v_div_fmas_f32 v10, v12, v11, v13
        v_div_fixup_f32 v72, v10, v9, v8
.Ldone_op6:
.Lstore:
        v_lshlrev_b32 v1, 2, v1
        global_store_dword v1, v72, s[4:5]
.Ldone:
        s_endpgm
.Lunary:
        v_mov_b32 v3, v8
        s_cmp_ge_u32 s37, 7
        s_cbranch_scc1 .Lunary_lanes
        // the transcendental program's operators: its selector is the code less one
        s_sub_u32 s37, s37, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s37, 0
        s_cbranch_scc1 .Ltranscend_erf
        // the binary64 operators: x widened exactly
        v_cvt_f64_f32 v[4:5], v3
        s_cmp_eq_u32 s37, 1
        s_cbranch_scc1 .Ltranscend_tanh
        s_cmp_eq_u32 s37, 2
        s_cbranch_scc1 .Ltranscend_sin
        s_cmp_eq_u32 s37, 3
        s_cbranch_scc1 .Ltranscend_cos
        s_cmp_eq_u32 s37, 4
        s_cbranch_scc1 .Ltranscend_exp
        // softplus: y = tenta_exp(x)
        v_mov_b32 v8, v4
        v_mov_b32 v9, v5
        // tenta-exp: the masks of NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s34, v[8:9], v[8:9]
        s_mov_b32 s40, 0xfefa39ef
        s_mov_b32 s41, 0x40862e42
        s_wait_alu 0xfffe
        v_cmp_lt_f64_e64 s35, s[40:41], v[8:9]
        s_mov_b32 s42, 0xd52d3052
        s_mov_b32 s43, 0xc0874910
        s_wait_alu 0xfffe
        v_cmp_gt_f64_e64 s36, s[42:43], v[8:9]
        // k = floor(x * INV_LN2 + 0.5)
        s_mov_b32 s44, 0x652b82fe
        s_mov_b32 s45, 0x3ff71547
        s_wait_alu 0xfffe
        v_mul_f64 v[12:13], s[44:45], v[8:9]
        v_add_f64 v[12:13], 0.5, v[12:13]
        v_floor_f64 v[12:13], v[12:13]
        v_cvt_i32_f64 v14, v[12:13]
        // r = (x - k * LN2_HI) - k * LN2_LO
        s_mov_b32 s46, 0xfee00000
        s_mov_b32 s47, 0x3fe62e42
        s_wait_alu 0xfffe
        v_mul_f64 v[16:17], s[46:47], v[12:13]
        v_add_f64 v[16:17], v[8:9], -v[16:17]
        s_mov_b32 s48, 0x35793c76
        s_mov_b32 s49, 0x3dea39ef
        s_wait_alu 0xfffe
        v_mul_f64 v[18:19], s[48:49], v[12:13]
        v_add_f64 v[16:17], v[16:17], -v[18:19]
        // Horner from c13 down
        v_mov_b32 v10, 0x13a86d09
        v_mov_b32 v11, 0x3de61246
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s50, 0xeff8d898
        s_mov_b32 s51, 0x3e21eed8
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[50:51], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s52, 0x67f544e4
        s_mov_b32 s53, 0x3e5ae645
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[52:53], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s54, 0xb7789f5c
        s_mov_b32 s55, 0x3e927e4f
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[54:55], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s56, 0xa556c734
        s_mov_b32 s57, 0x3ec71de3
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[56:57], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s58, 0x1a01a01a
        s_mov_b32 s59, 0x3efa01a0
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[58:59], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s60, 0x1a01a01a
        s_mov_b32 s61, 0x3f2a01a0
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[60:61], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s62, 0x16c16c17
        s_mov_b32 s63, 0x3f56c16c
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[62:63], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s64, 0x11111111
        s_mov_b32 s65, 0x3f811111
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[64:65], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s66, 0x55555555
        s_mov_b32 s67, 0x3fa55555
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[66:67], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0x3fc55555
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[68:69], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s70, 0x00000000
        s_mov_b32 s71, 0x3fe00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[70:71], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s40, 0x00000000
        s_mov_b32 s41, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[40:41], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s42, 0x00000000
        s_mov_b32 s43, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[42:43], v[10:11]
        // the scaling: a and b, then p = (p * 2^a) * 2^b
        v_mov_b32 v20, v14
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0x3ff
        v_add_nc_u32 v23, 0xfffffc01, v14
        v_cmp_lt_i32 vcc_lo, 0x3ff, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v22, vcc_lo
        v_cndmask_b32 v21, v21, v23, vcc_lo
        v_mov_b32 v22, 0xfffffc18
        v_add_nc_u32 v23, 0x3e8, v14
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v23, vcc_lo
        v_cndmask_b32 v21, v21, v22, vcc_lo
        v_add_nc_u32 v20, 0x3ff, v20
        v_lshlrev_b32 v25, 20, v20
        v_mov_b32 v24, 0
        v_add_nc_u32 v21, 0x3ff, v21
        v_lshlrev_b32 v27, 20, v21
        v_mov_b32 v26, 0
        v_mul_f64 v[10:11], v[10:11], v[24:25]
        v_mul_f64 v[10:11], v[10:11], v[26:27]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s36
        v_cndmask_b32_e64 v11, v11, 0, s36
        v_cndmask_b32_e64 v10, v10, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v11, v11, v22, s35
        v_cndmask_b32_e64 v10, v10, v8, s34
        v_cndmask_b32_e64 v11, v11, v9, s34
        v_cmp_u_f64_e64 s30, v[4:5], v[4:5]
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0x40430000
        s_wait_alu 0xfffe
        v_cmp_le_f64_e64 s31, s[44:45], v[4:5]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0xc0440000
        s_wait_alu 0xfffe
        v_cmp_ge_f64_e64 s32, s[46:47], v[4:5]
        s_mov_b32 s48, 0x00000000
        s_mov_b32 s49, 0x3fb00000
        s_wait_alu 0xfffe
        v_cmp_gt_f64_e64 s33, s[48:49], v[10:11]
        // y < 0.0625: y * P(y)
        v_mov_b32 v28, 0x00000000
        v_mov_b32 v29, 0xbfb00000
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s50, 0x11111111
        s_mov_b32 s51, 0x3fb11111
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[50:51], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s52, 0x92492492
        s_mov_b32 s53, 0xbfb24924
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[52:53], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s54, 0x13b13b14
        s_mov_b32 s55, 0x3fb3b13b
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[54:55], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0xbfb55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[56:57], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s58, 0x745d1746
        s_mov_b32 s59, 0x3fb745d1
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[58:59], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s60, 0x9999999a
        s_mov_b32 s61, 0xbfb99999
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[60:61], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s62, 0x1c71c71c
        s_mov_b32 s63, 0x3fbc71c7
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[62:63], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s64, 0x00000000
        s_mov_b32 s65, 0xbfc00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[64:65], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s66, 0x92492492
        s_mov_b32 s67, 0x3fc24924
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[66:67], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0xbfc55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[68:69], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s70, 0x9999999a
        s_mov_b32 s71, 0x3fc99999
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[70:71], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s40, 0x00000000
        s_mov_b32 s41, 0xbfd00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[40:41], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s42, 0x55555555
        s_mov_b32 s43, 0x3fd55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[42:43], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0xbfe00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[44:45], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[46:47], v[28:29]
        v_mul_f64 v[28:29], v[10:11], v[28:29]
        // otherwise ln(u), u = 1 + y = m * 2^e with m in [sqrt(2)/2, sqrt(2))
        v_add_f64 v[30:31], 1.0, v[10:11]
        v_bfe_u32 v36, v31, 20, 11
        v_add_nc_u32 v36, 0xfffffc01, v36
        v_mov_b32 v32, v30
        v_and_b32 v33, 0x000fffff, v31
        v_or_b32 v33, 0x3ff00000, v33
        s_mov_b32 s48, 0x667f3bcd
        s_mov_b32 s49, 0x3ff6a09e
        s_wait_alu 0xfffe
        v_cmp_lt_f64_e32 vcc_lo, s[48:49], v[32:33]
        v_mul_f64 v[34:35], 0.5, v[32:33]
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v34, vcc_lo
        v_cndmask_b32 v33, v33, v35, vcc_lo
        v_add_nc_u32 v37, 1, v36
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[38:39], -1.0, v[32:33]
        v_add_f64 v[40:41], 1.0, v[32:33]
        v_div_scale_f64 v[50:51], null, v[40:41], v[40:41], v[38:39]
        v_rcp_f64 v[52:53], v[50:51]
        s_nop 3
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_div_scale_f64 v[56:57], vcc_lo, v[38:39], v[40:41], v[38:39]
        v_mul_f64 v[58:59], v[56:57], v[52:53]
        v_fma_f64 v[60:61], -v[50:51], v[58:59], v[56:57]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[60:61], v[60:61], v[52:53], v[58:59]
        v_div_fixup_f64 v[42:43], v[60:61], v[40:41], v[38:39]
        v_mul_f64 v[44:45], v[42:43], v[42:43]
        v_mov_b32 v46, 0x590b2164
        v_mov_b32 v47, 0x3fa642c8
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s50, 0x18618618
        s_mov_b32 s51, 0x3fa86186
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[50:51], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s52, 0xbca1af28
        s_mov_b32 s53, 0x3faaf286
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[52:53], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s54, 0x1e1e1e1e
        s_mov_b32 s55, 0x3fae1e1e
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[54:55], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s56, 0x11111111
        s_mov_b32 s57, 0x3fb11111
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[56:57], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s58, 0x13b13b14
        s_mov_b32 s59, 0x3fb3b13b
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[58:59], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s60, 0x745d1746
        s_mov_b32 s61, 0x3fb745d1
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[60:61], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s62, 0x1c71c71c
        s_mov_b32 s63, 0x3fbc71c7
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[62:63], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s64, 0x92492492
        s_mov_b32 s65, 0x3fc24924
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[64:65], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s66, 0x9999999a
        s_mov_b32 s67, 0x3fc99999
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[66:67], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0x3fd55555
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[68:69], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s70, 0x00000000
        s_mov_b32 s71, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[70:71], v[46:47]
        v_mul_f64 v[42:43], 2.0, v[42:43]
        v_mul_f64 v[30:31], v[42:43], v[46:47]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[48:49], v36
        s_mov_b32 s40, 0x35793c76
        s_mov_b32 s41, 0x3dea39ef
        s_wait_alu 0xfffe
        v_mul_f64 v[44:45], s[40:41], v[48:49]
        v_add_f64 v[30:31], v[44:45], v[30:31]
        s_mov_b32 s42, 0xfee00000
        s_mov_b32 s43, 0x3fe62e42
        s_wait_alu 0xfffe
        v_mul_f64 v[44:45], s[42:43], v[48:49]
        v_add_f64 v[6:7], v[44:45], v[30:31]
        // the series below 0.0625, e^x from -40 down, x from 38 up, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v6, v6, v28, s33
        v_cndmask_b32_e64 v7, v7, v29, s33
        v_cndmask_b32_e64 v6, v6, v10, s32
        v_cndmask_b32_e64 v7, v7, v11, s32
        v_cndmask_b32_e64 v6, v6, v4, s31
        v_cndmask_b32_e64 v7, v7, v5, s31
        v_cndmask_b32_e64 v6, v6, v4, s30
        v_cndmask_b32_e64 v7, v7, v5, s30
        s_branch .Ltranscend_round
.Ltranscend_tanh:
        // tanh: the masks of NaN and x < 0; a = x < 0 ? -x : x
        v_cmp_u_f64_e64 s30, v[4:5], v[4:5]
        v_cmp_gt_f64_e64 s31, 0, v[4:5]
        v_mov_b32 v28, v4
        v_mov_b32 v29, v5
        v_xor_b32 v34, 0x80000000, v29
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v29, v29, v34, s31
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0x40340000
        s_wait_alu 0xfffe
        v_cmp_le_f64_e64 s32, s[44:45], v[28:29]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0x3fb00000
        s_wait_alu 0xfffe
        v_cmp_gt_f64_e64 s33, s[46:47], v[28:29]
        // a < 0.0625: y = x * P(x * x)
        v_mul_f64 v[30:31], v[4:5], v[4:5]
        v_mov_b32 v32, 0x452b75e3
        v_mov_b32 v33, 0xbf57da36
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s48, 0x0e157de0
        s_mov_b32 s49, 0x3f6d6d3d
        s_wait_alu 0xfffe
        v_add_f64 v[32:33], s[48:49], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s50, 0x55e6c23d
        s_mov_b32 s51, 0xbf8226e3
        s_wait_alu 0xfffe
        v_add_f64 v[32:33], s[50:51], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s52, 0x882c10fa
        s_mov_b32 s53, 0x3f9664f4
        s_wait_alu 0xfffe
        v_add_f64 v[32:33], s[52:53], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s54, 0x1ba1ba1c
        s_mov_b32 s55, 0xbfaba1ba
        s_wait_alu 0xfffe
        v_add_f64 v[32:33], s[54:55], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s56, 0x11111111
        s_mov_b32 s57, 0x3fc11111
        s_wait_alu 0xfffe
        v_add_f64 v[32:33], s[56:57], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0xbfd55555
        s_wait_alu 0xfffe
        v_add_f64 v[32:33], s[58:59], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[32:33], s[60:61], v[32:33]
        v_mul_f64 v[32:33], v[4:5], v[32:33]
        // otherwise: e = tenta_exp(2 * a), y = 1 - 2 / (e + 1), the sign of x
        v_mul_f64 v[8:9], 2.0, v[28:29]
        // tenta-exp: the masks of NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s34, v[8:9], v[8:9]
        s_mov_b32 s62, 0xfefa39ef
        s_mov_b32 s63, 0x40862e42
        s_wait_alu 0xfffe
        v_cmp_lt_f64_e64 s35, s[62:63], v[8:9]
        s_mov_b32 s64, 0xd52d3052
        s_mov_b32 s65, 0xc0874910
        s_wait_alu 0xfffe
        v_cmp_gt_f64_e64 s36, s[64:65], v[8:9]
        // k = floor(x * INV_LN2 + 0.5)
        s_mov_b32 s66, 0x652b82fe
        s_mov_b32 s67, 0x3ff71547
        s_wait_alu 0xfffe
        v_mul_f64 v[12:13], s[66:67], v[8:9]
        v_add_f64 v[12:13], 0.5, v[12:13]
        v_floor_f64 v[12:13], v[12:13]
        v_cvt_i32_f64 v14, v[12:13]
        // r = (x - k * LN2_HI) - k * LN2_LO
        s_mov_b32 s68, 0xfee00000
        s_mov_b32 s69, 0x3fe62e42
        s_wait_alu 0xfffe
        v_mul_f64 v[16:17], s[68:69], v[12:13]
        v_add_f64 v[16:17], v[8:9], -v[16:17]
        s_mov_b32 s70, 0x35793c76
        s_mov_b32 s71, 0x3dea39ef
        s_wait_alu 0xfffe
        v_mul_f64 v[18:19], s[70:71], v[12:13]
        v_add_f64 v[16:17], v[16:17], -v[18:19]
        // Horner from c13 down
        v_mov_b32 v10, 0x13a86d09
        v_mov_b32 v11, 0x3de61246
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s40, 0xeff8d898
        s_mov_b32 s41, 0x3e21eed8
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[40:41], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s42, 0x67f544e4
        s_mov_b32 s43, 0x3e5ae645
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[42:43], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s44, 0xb7789f5c
        s_mov_b32 s45, 0x3e927e4f
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[44:45], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s46, 0xa556c734
        s_mov_b32 s47, 0x3ec71de3
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[46:47], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s48, 0x1a01a01a
        s_mov_b32 s49, 0x3efa01a0
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[48:49], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s50, 0x1a01a01a
        s_mov_b32 s51, 0x3f2a01a0
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[50:51], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s52, 0x16c16c17
        s_mov_b32 s53, 0x3f56c16c
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[52:53], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s54, 0x11111111
        s_mov_b32 s55, 0x3f811111
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[54:55], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0x3fa55555
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[56:57], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0x3fc55555
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[58:59], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3fe00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[60:61], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s62, 0x00000000
        s_mov_b32 s63, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[62:63], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s64, 0x00000000
        s_mov_b32 s65, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[64:65], v[10:11]
        // the scaling: a and b, then p = (p * 2^a) * 2^b
        v_mov_b32 v20, v14
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0x3ff
        v_add_nc_u32 v23, 0xfffffc01, v14
        v_cmp_lt_i32 vcc_lo, 0x3ff, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v22, vcc_lo
        v_cndmask_b32 v21, v21, v23, vcc_lo
        v_mov_b32 v22, 0xfffffc18
        v_add_nc_u32 v23, 0x3e8, v14
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v23, vcc_lo
        v_cndmask_b32 v21, v21, v22, vcc_lo
        v_add_nc_u32 v20, 0x3ff, v20
        v_lshlrev_b32 v25, 20, v20
        v_mov_b32 v24, 0
        v_add_nc_u32 v21, 0x3ff, v21
        v_lshlrev_b32 v27, 20, v21
        v_mov_b32 v26, 0
        v_mul_f64 v[10:11], v[10:11], v[24:25]
        v_mul_f64 v[10:11], v[10:11], v[26:27]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s36
        v_cndmask_b32_e64 v11, v11, 0, s36
        v_cndmask_b32_e64 v10, v10, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v11, v11, v22, s35
        v_cndmask_b32_e64 v10, v10, v8, s34
        v_cndmask_b32_e64 v11, v11, v9, s34
        v_add_f64 v[38:39], 1.0, v[10:11]
        v_mov_b32 v36, 0x00000000
        v_mov_b32 v37, 0x40000000
        v_div_scale_f64 v[50:51], null, v[38:39], v[38:39], v[36:37]
        v_rcp_f64 v[52:53], v[50:51]
        s_nop 3
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_div_scale_f64 v[56:57], vcc_lo, v[36:37], v[38:39], v[36:37]
        v_mul_f64 v[58:59], v[56:57], v[52:53]
        v_fma_f64 v[60:61], -v[50:51], v[58:59], v[56:57]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[60:61], v[60:61], v[52:53], v[58:59]
        v_div_fixup_f64 v[40:41], v[60:61], v[38:39], v[36:37]
        v_add_f64 v[6:7], 1.0, -v[40:41]
        v_xor_b32 v34, 0x80000000, v7
        v_cndmask_b32_e64 v7, v7, v34, s31
        // the series below 0.0625, +-1 from 20, NaN itself
        v_cndmask_b32_e64 v6, v6, v32, s33
        v_cndmask_b32_e64 v7, v7, v33, s33
        v_mov_b32 v36, 0x00000000
        v_mov_b32 v37, 0x3ff00000
        v_xor_b32 v34, 0x80000000, v37
        v_cndmask_b32_e64 v37, v37, v34, s31
        v_cndmask_b32_e64 v6, v6, v36, s32
        v_cndmask_b32_e64 v7, v7, v37, s32
        v_cndmask_b32_e64 v6, v6, v4, s30
        v_cndmask_b32_e64 v7, v7, v5, s30
        s_branch .Ltranscend_round
.Ltranscend_sin:
        // the masks: outside the definition (NaN, an infinity, |x| >= 2^40)
        v_mov_b32 v28, v4
        v_and_b32 v29, 0x7fffffff, v5
        s_mov_b32 s66, 0x00000000
        s_mov_b32 s67, 0x42700000
        s_wait_alu 0xfffe
        v_cmp_nlt_f64_e64 s30, v[28:29], s[66:67]
        // k = floor(x * 2/pi + 0.5); r = ((x - k * pio2_1) - k * pio2_2) - k * pio2_3
        s_mov_b32 s68, 0x6dc9c883
        s_mov_b32 s69, 0x3fe45f30
        s_wait_alu 0xfffe
        v_mul_f64 v[30:31], s[68:69], v[4:5]
        v_add_f64 v[30:31], 0.5, v[30:31]
        v_floor_f64 v[30:31], v[30:31]
        s_mov_b32 s70, 0x54400000
        s_mov_b32 s71, 0x3ff921fb
        s_wait_alu 0xfffe
        v_mul_f64 v[34:35], s[70:71], v[30:31]
        v_add_f64 v[32:33], v[4:5], -v[34:35]
        s_mov_b32 s40, 0x1a600000
        s_mov_b32 s41, 0x3dd0b461
        s_wait_alu 0xfffe
        v_mul_f64 v[34:35], s[40:41], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        s_mov_b32 s42, 0x2e000000
        s_mov_b32 s43, 0x3ba3198a
        s_wait_alu 0xfffe
        v_mul_f64 v[34:35], s[42:43], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        // the quadrant k mod 4 (exact: k - 4 * floor(k / 4)), as an integer
        v_mul_f64 v[34:35], 0.25, v[30:31]
        v_floor_f64 v[34:35], v[34:35]
        v_mul_f64 v[34:35], 4.0, v[34:35]
        v_add_f64 v[34:35], v[30:31], -v[34:35]
        v_cvt_i32_f64 v42, v[34:35]
        // sin(r) = r * S(r * r), cos(r) = C(r * r)
        v_mul_f64 v[36:37], v[32:33], v[32:33]
        v_mov_b32 v38, 0x46814157
        v_mov_b32 v39, 0xbc62f49b
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s44, 0x7030ad4a
        s_mov_b32 s45, 0x3ce952c7
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[44:45], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s46, 0xe733b81f
        s_mov_b32 s47, 0xbd6ae7f3
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[46:47], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s48, 0x13a86d09
        s_mov_b32 s49, 0x3de61246
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[48:49], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s50, 0x67f544e4
        s_mov_b32 s51, 0xbe5ae645
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[50:51], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s52, 0xa556c734
        s_mov_b32 s53, 0x3ec71de3
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[52:53], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s54, 0x1a01a01a
        s_mov_b32 s55, 0xbf2a01a0
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[54:55], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s56, 0x11111111
        s_mov_b32 s57, 0x3f811111
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[56:57], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0xbfc55555
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[58:59], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[60:61], v[38:39]
        v_mul_f64 v[38:39], v[32:33], v[38:39]
        v_mov_b32 v40, 0x63b97d97
        v_mov_b32 v41, 0xbca68278
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s62, 0xe733b81f
        s_mov_b32 s63, 0x3d2ae7f3
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[62:63], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s64, 0xa8c07c9d
        s_mov_b32 s65, 0xbda93974
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[64:65], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s66, 0xeff8d898
        s_mov_b32 s67, 0x3e21eed8
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[66:67], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s68, 0xb7789f5c
        s_mov_b32 s69, 0xbe927e4f
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[68:69], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s70, 0x1a01a01a
        s_mov_b32 s71, 0x3efa01a0
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[70:71], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s40, 0x16c16c17
        s_mov_b32 s41, 0xbf56c16c
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[40:41], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s42, 0x55555555
        s_mov_b32 s43, 0x3fa55555
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0xbfe00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[44:45], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[46:47], v[40:41]
        // odd quadrants take the other polynomial
        v_and_b32 v43, 1, v42
        v_cmp_ne_u32_e64 s31, 0, v43
        v_mov_b32 v6, v38
        v_mov_b32 v7, v39
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v6, v6, v40, s31
        v_cndmask_b32_e64 v7, v7, v41, s31
        // sin negates in quadrants 2 and 3
        v_and_b32 v43, 2, v42
        v_cmp_ne_u32_e64 s32, 0, v43
        v_xor_b32 v43, 0x80000000, v7
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v7, v7, v43, s32
        // sin(+-0) = +-0
        v_cmp_eq_f64_e64 s33, 0, v[4:5]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v6, v6, v4, s33
        v_cndmask_b32_e64 v7, v7, v5, s33
        // outside the definition: NaN
        v_mov_b32 v34, 0x00000000
        v_mov_b32 v35, 0x7ff80000
        v_cndmask_b32_e64 v6, v6, v34, s30
        v_cndmask_b32_e64 v7, v7, v35, s30
        s_branch .Ltranscend_round
.Ltranscend_cos:
        // the masks: outside the definition (NaN, an infinity, |x| >= 2^40)
        v_mov_b32 v28, v4
        v_and_b32 v29, 0x7fffffff, v5
        s_mov_b32 s48, 0x00000000
        s_mov_b32 s49, 0x42700000
        s_wait_alu 0xfffe
        v_cmp_nlt_f64_e64 s30, v[28:29], s[48:49]
        // k = floor(x * 2/pi + 0.5); r = ((x - k * pio2_1) - k * pio2_2) - k * pio2_3
        s_mov_b32 s50, 0x6dc9c883
        s_mov_b32 s51, 0x3fe45f30
        s_wait_alu 0xfffe
        v_mul_f64 v[30:31], s[50:51], v[4:5]
        v_add_f64 v[30:31], 0.5, v[30:31]
        v_floor_f64 v[30:31], v[30:31]
        s_mov_b32 s52, 0x54400000
        s_mov_b32 s53, 0x3ff921fb
        s_wait_alu 0xfffe
        v_mul_f64 v[34:35], s[52:53], v[30:31]
        v_add_f64 v[32:33], v[4:5], -v[34:35]
        s_mov_b32 s54, 0x1a600000
        s_mov_b32 s55, 0x3dd0b461
        s_wait_alu 0xfffe
        v_mul_f64 v[34:35], s[54:55], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        s_mov_b32 s56, 0x2e000000
        s_mov_b32 s57, 0x3ba3198a
        s_wait_alu 0xfffe
        v_mul_f64 v[34:35], s[56:57], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        // the quadrant k mod 4 (exact: k - 4 * floor(k / 4)), as an integer
        v_mul_f64 v[34:35], 0.25, v[30:31]
        v_floor_f64 v[34:35], v[34:35]
        v_mul_f64 v[34:35], 4.0, v[34:35]
        v_add_f64 v[34:35], v[30:31], -v[34:35]
        v_cvt_i32_f64 v42, v[34:35]
        // sin(r) = r * S(r * r), cos(r) = C(r * r)
        v_mul_f64 v[36:37], v[32:33], v[32:33]
        v_mov_b32 v38, 0x46814157
        v_mov_b32 v39, 0xbc62f49b
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s58, 0x7030ad4a
        s_mov_b32 s59, 0x3ce952c7
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[58:59], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s60, 0xe733b81f
        s_mov_b32 s61, 0xbd6ae7f3
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[60:61], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s62, 0x13a86d09
        s_mov_b32 s63, 0x3de61246
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[62:63], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s64, 0x67f544e4
        s_mov_b32 s65, 0xbe5ae645
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[64:65], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s66, 0xa556c734
        s_mov_b32 s67, 0x3ec71de3
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[66:67], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s68, 0x1a01a01a
        s_mov_b32 s69, 0xbf2a01a0
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[68:69], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s70, 0x11111111
        s_mov_b32 s71, 0x3f811111
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[70:71], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s40, 0x55555555
        s_mov_b32 s41, 0xbfc55555
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[40:41], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s42, 0x00000000
        s_mov_b32 s43, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[38:39], s[42:43], v[38:39]
        v_mul_f64 v[38:39], v[32:33], v[38:39]
        v_mov_b32 v40, 0x63b97d97
        v_mov_b32 v41, 0xbca68278
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s44, 0xe733b81f
        s_mov_b32 s45, 0x3d2ae7f3
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[44:45], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s46, 0xa8c07c9d
        s_mov_b32 s47, 0xbda93974
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[46:47], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s48, 0xeff8d898
        s_mov_b32 s49, 0x3e21eed8
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[48:49], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s50, 0xb7789f5c
        s_mov_b32 s51, 0xbe927e4f
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[50:51], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s52, 0x1a01a01a
        s_mov_b32 s53, 0x3efa01a0
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[52:53], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s54, 0x16c16c17
        s_mov_b32 s55, 0xbf56c16c
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[54:55], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0x3fa55555
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[56:57], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s58, 0x00000000
        s_mov_b32 s59, 0xbfe00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[58:59], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[60:61], v[40:41]
        // odd quadrants take the other polynomial
        v_and_b32 v43, 1, v42
        v_cmp_ne_u32_e64 s31, 0, v43
        v_mov_b32 v6, v40
        v_mov_b32 v7, v41
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v6, v6, v38, s31
        v_cndmask_b32_e64 v7, v7, v39, s31
        // cos negates in quadrants 1 and 2: bit 0 xor bit 1
        v_lshrrev_b32 v43, 1, v42
        v_xor_b32 v43, v43, v42
        v_and_b32 v43, 1, v43
        v_cmp_ne_u32_e64 s32, 0, v43
        v_xor_b32 v43, 0x80000000, v7
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v7, v7, v43, s32
        // outside the definition: NaN
        v_mov_b32 v34, 0x00000000
        v_mov_b32 v35, 0x7ff80000
        v_cndmask_b32_e64 v6, v6, v34, s30
        v_cndmask_b32_e64 v7, v7, v35, s30
        s_branch .Ltranscend_round
.Ltranscend_exp:
        v_mov_b32 v8, v4
        v_mov_b32 v9, v5
        // tenta-exp: the masks of NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s34, v[8:9], v[8:9]
        s_mov_b32 s62, 0xfefa39ef
        s_mov_b32 s63, 0x40862e42
        s_wait_alu 0xfffe
        v_cmp_lt_f64_e64 s35, s[62:63], v[8:9]
        s_mov_b32 s64, 0xd52d3052
        s_mov_b32 s65, 0xc0874910
        s_wait_alu 0xfffe
        v_cmp_gt_f64_e64 s36, s[64:65], v[8:9]
        // k = floor(x * INV_LN2 + 0.5)
        s_mov_b32 s66, 0x652b82fe
        s_mov_b32 s67, 0x3ff71547
        s_wait_alu 0xfffe
        v_mul_f64 v[12:13], s[66:67], v[8:9]
        v_add_f64 v[12:13], 0.5, v[12:13]
        v_floor_f64 v[12:13], v[12:13]
        v_cvt_i32_f64 v14, v[12:13]
        // r = (x - k * LN2_HI) - k * LN2_LO
        s_mov_b32 s68, 0xfee00000
        s_mov_b32 s69, 0x3fe62e42
        s_wait_alu 0xfffe
        v_mul_f64 v[16:17], s[68:69], v[12:13]
        v_add_f64 v[16:17], v[8:9], -v[16:17]
        s_mov_b32 s70, 0x35793c76
        s_mov_b32 s71, 0x3dea39ef
        s_wait_alu 0xfffe
        v_mul_f64 v[18:19], s[70:71], v[12:13]
        v_add_f64 v[16:17], v[16:17], -v[18:19]
        // Horner from c13 down
        v_mov_b32 v10, 0x13a86d09
        v_mov_b32 v11, 0x3de61246
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s40, 0xeff8d898
        s_mov_b32 s41, 0x3e21eed8
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[40:41], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s42, 0x67f544e4
        s_mov_b32 s43, 0x3e5ae645
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[42:43], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s44, 0xb7789f5c
        s_mov_b32 s45, 0x3e927e4f
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[44:45], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s46, 0xa556c734
        s_mov_b32 s47, 0x3ec71de3
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[46:47], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s48, 0x1a01a01a
        s_mov_b32 s49, 0x3efa01a0
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[48:49], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s50, 0x1a01a01a
        s_mov_b32 s51, 0x3f2a01a0
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[50:51], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s52, 0x16c16c17
        s_mov_b32 s53, 0x3f56c16c
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[52:53], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s54, 0x11111111
        s_mov_b32 s55, 0x3f811111
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[54:55], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0x3fa55555
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[56:57], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0x3fc55555
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[58:59], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3fe00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[60:61], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s62, 0x00000000
        s_mov_b32 s63, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[62:63], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s64, 0x00000000
        s_mov_b32 s65, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[64:65], v[10:11]
        // the scaling: a and b, then p = (p * 2^a) * 2^b
        v_mov_b32 v20, v14
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0x3ff
        v_add_nc_u32 v23, 0xfffffc01, v14
        v_cmp_lt_i32 vcc_lo, 0x3ff, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v22, vcc_lo
        v_cndmask_b32 v21, v21, v23, vcc_lo
        v_mov_b32 v22, 0xfffffc18
        v_add_nc_u32 v23, 0x3e8, v14
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v23, vcc_lo
        v_cndmask_b32 v21, v21, v22, vcc_lo
        v_add_nc_u32 v20, 0x3ff, v20
        v_lshlrev_b32 v25, 20, v20
        v_mov_b32 v24, 0
        v_add_nc_u32 v21, 0x3ff, v21
        v_lshlrev_b32 v27, 20, v21
        v_mov_b32 v26, 0
        v_mul_f64 v[10:11], v[10:11], v[24:25]
        v_mul_f64 v[10:11], v[10:11], v[26:27]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s36
        v_cndmask_b32_e64 v11, v11, 0, s36
        v_cndmask_b32_e64 v10, v10, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v11, v11, v22, s35
        v_cndmask_b32_e64 v10, v10, v8, s34
        v_cndmask_b32_e64 v11, v11, v9, s34
        v_mov_b32 v6, v10
        v_mov_b32 v7, v11
.Ltranscend_round:
        // rounded once to binary32
        v_cvt_f32_f64 v3, v[6:7]
        s_branch .Ltranscend_end
.Ltranscend_erf:
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s30, v3, v3
        v_and_b32 v28, 0x80000000, v3
        v_and_b32 v29, 0x7fffffff, v3
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v30, v29, v29
        v_mul_f32 v30, 2.0, v30
        v_add_f32 v30, -1.0, v30
        v_mov_b32 v31, 0xaf6050a4
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x318e34b9, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xb3a14f68, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x35a4326c, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xb7931cc9, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x39641552, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xbb15c816, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x3ca2a1b4, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xbe0fe8b1, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x3f7728f6, v31
        v_mul_f32 v31, v29, v31
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v30, 0x3f2f57ac, v29
        v_add_f32 v30, 0xbfd7abd6, v30
        v_mov_b32 v32, 0x3964b69f
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x37747a27, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbad4cbbe, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3acf644c, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3b5a7ffc, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbc13dc7b, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3bf0d391, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3bd4b623, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbce90c2b, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3d38c34d, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbd388367, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3cfaac72, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbc643668, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3b7e27e8, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3f7fdf03, v32
        v_mov_b32 v33, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v32
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v33, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v29
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v31, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v29
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v33, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v32, v32, v28
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v3, v32, v3, s30
.Ltranscend_end:
        s_branch .Lunary_done
.Lunary_lanes:
        // the Unary program's operators
        s_cmp_eq_u32 s37, 8
        s_cbranch_scc1 .Lunary_sigmoid
        s_cmp_eq_u32 s37, 9
        s_cbranch_scc1 .Lunary_sqrt
        s_cmp_eq_u32 s37, 10
        s_cbranch_scc1 .Lunary_square
        s_cmp_eq_u32 s37, 11
        s_cbranch_scc1 .Lunary_reciprocal
        s_cmp_eq_u32 s37, 12
        s_cbranch_scc1 .Lunary_hardswish
        s_cmp_eq_u32 s37, 13
        s_cbranch_scc1 .Lunary_hardswish_swapped
        s_cmp_eq_u32 s37, 14
        s_cbranch_scc1 .Lunary_hardsigmoid
        v_cmp_nge_f32 vcc_lo, 0, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 0, v3, vcc_lo
        s_branch .Lunary_done
.Lunary_sigmoid:
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v4, 0x80000000, v3
        v_mov_b32 v5, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_mov_b32 v5, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v5, 0xfffff000, v4
        v_sub_f32 v6, v4, v5
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v7, 0x3fb8a000, v5
        v_mul_f32 v8, 0x39a3b296, v6
        v_fmac_f32 v8, 0x3fb8a000, v6
        v_fmac_f32 v8, 0x39a3b296, v5
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v9, v7
        v_sub_f32 v7, v7, v9
        v_add_f32 v7, v7, v8
        v_exp_f32 v10, v7
        s_nop 1
        v_cvt_i32_f32 v9, v9
        v_ldexp_f32 v10, v10, v9
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v11, 1.0, v10
        v_rcp_f32 v12, v11
        s_nop 1
        v_fma_f32 v4, -v11, v12, 1.0
        v_fma_f32 v3, v4, v12, v12
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v4, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v4, vcc_lo
        s_branch .Lunary_done
.Lunary_sqrt:
        // sqrt: an argument below 2^-96 is scaled by 2^32 first
        v_cmp_gt_f32 vcc_lo, 0x0f800000, v3
        s_mov_b32 s14, vcc_lo
        v_mul_f32 v4, 0x4f800000, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v4, vcc_lo
        // s = v_sqrt_f32(x), within one ulp; its neighbours and their residuals
        v_sqrt_f32 v4, v3
        s_nop 1
        v_add_nc_u32 v5, -1, v4
        v_fma_f32 v7, -v5, v4, v3
        v_add_nc_u32 v6, 1, v4
        v_fma_f32 v8, -v6, v4, v3
        // s = residual(s-) <= 0 ? s- : s; then s = residual(s+) > 0 ? s+ : s
        v_cmp_ge_f32 vcc_lo, 0, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v6, vcc_lo
        // the scale undone where it was applied
        v_mul_f32 v5, 0x37800000, v4
        s_mov_b32 vcc_lo, s14
        s_wait_alu 0xfffe
        v_cndmask_b32 v4, v4, v5, vcc_lo
        // a zero or +inf argument answers itself
        v_mov_b32 v5, 0x260
        v_cmp_class_f32 vcc_lo, v3, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v4, v3, vcc_lo
        s_branch .Lunary_done
.Lunary_square:
        v_mul_f32 v3, v3, v3
        s_branch .Lunary_done
.Lunary_reciprocal:
        v_mov_b32 v4, 1.0
        v_div_scale_f32 v5, null, v3, v3, v4
        v_rcp_f32 v6, v5
        v_xor_b32 v5, 0x80000000, v5
        v_fma_f32 v7, v5, v6, 1.0
        v_fmac_f32 v6, v7, v6
        v_div_scale_f32 v7, vcc_lo, v4, v3, v4
        v_mul_f32 v8, v7, v6
        v_fma_f32 v9, v5, v8, v7
        v_fmac_f32 v8, v9, v6
        v_fmac_f32 v7, v5, v8
        s_wait_alu 0xfffd
        v_div_fmas_f32 v5, v7, v6, v8
        v_div_fixup_f32 v3, v5, v3, v4
        s_branch .Lunary_done
        // HardSwish: h = HardSigmoid(t) as the Unary program computes it, then the Mul in its order
.Lunary_hardswish:
        v_mov_b32 v4, v3
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v4, s104, v4
        v_add_f32 v4, s105, v4
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, 1.0, v4, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_mul_f32 v3, v3, v4
        s_branch .Lunary_done
.Lunary_hardswish_swapped:
        v_mov_b32 v4, v3
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v4, s104, v4
        v_add_f32 v4, s105, v4
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, 1.0, v4, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_mul_f32 v3, v4, v3
        s_branch .Lunary_done
        // HardSigmoid: the Unary program's sequence on the stream
.Lunary_hardsigmoid:
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v3, s104, v3
        v_add_f32 v3, s105, v3
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 1.0, v3, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 0, v3, vcc_lo
.Lunary_done:
        v_mov_b32 v72, v3
        s_cmp_eq_u32 s39, 0
        s_cbranch_scc1 .Lreturn_0
        s_cmp_eq_u32 s39, 1
        s_cbranch_scc1 .Lreturn_1
        s_cmp_eq_u32 s39, 2
        s_cbranch_scc1 .Lreturn_2
        s_cmp_eq_u32 s39, 3
        s_cbranch_scc1 .Lreturn_3
        s_cmp_eq_u32 s39, 4
        s_cbranch_scc1 .Lreturn_4
        s_cmp_eq_u32 s39, 5
        s_cbranch_scc1 .Lreturn_5
        s_cmp_eq_u32 s39, 6
        s_cbranch_scc1 .Lreturn_6
        s_endpgm
