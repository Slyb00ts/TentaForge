// =============================================================================
// File: vits_conv_gfx1201_v1.s
// Description: Project-owned gfx1201 Piper VITS 1-D convolution, f32 [channels][time]: one wave a workgroup, sixteen output channels of a group by sixty-four time steps, input channels then taps ascending as acc + f32(w * x) from +0 (never fused) with the padding taking nothing, an optional leaky ReLU on the input, then the bias and the residual; single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj vits_conv_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] x, s[8:9] w, s[10:11] bias, s[12:13] residual
        // s14 C/g, s15 M, s16 Tin, s17 Tout, s18 K, s19 dilation, s20 pad, s21 flags
        // s22 slope, s23 M/g, s24 row, s25 tiles, s26 blocks, s27/s28 their divisor
        // s29/s30 the tiles' divisor
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx16 s[20:35], s[0:1], 0x40
        s_wait_kmcnt 0x0
        // s36 = wg / blocks, s37 = block; s38 = group, s39 = tile
        s_lshl_b32 s36, ttmp9, 1
        s_mul_hi_u32 s36, s36, s27
        s_lshr_b32 s36, s36, s28
        s_mul_i32 s37, s36, s26
        s_sub_u32 s37, ttmp9, s37
        s_lshl_b32 s38, s36, 1
        s_mul_hi_u32 s38, s38, s29
        s_lshr_b32 s38, s38, s30
        s_mul_i32 s39, s38, s25
        s_sub_u32 s39, s36, s39
        // s40 = the tile's first channel in its group, s41 = how many are real
        s_mul_i32 s40, s39, 16
        s_sub_u32 s41, s23, s40
        s_min_u32 s41, s41, 16
        // s42 = the tile's first output channel overall
        s_mul_i32 s42, s38, s23
        s_add_u32 s42, s42, s40
        // x moves to the group's first input row
        s_mul_i32 s43, s38, s14
        s_mul_i32 s44, s43, s16
        s_lshl_b32 s44, s44, 2
        s_add_u32 s6, s6, s44
        s_addc_u32 s7, s7, 0
        // w moves to the group's first row, at the tile's first channel
        s_mul_i32 s44, s43, s18
        s_mul_i32 s44, s44, s24
        s_add_u32 s44, s44, s40
        s_lshl_b32 s44, s44, 2
        s_add_u32 s8, s8, s44
        s_addc_u32 s9, s9, 0
        // s43 = a weight row in bytes, s44 = an input row in bytes, s48 = an output row
        s_lshl_b32 s43, s24, 2
        s_lshl_b32 s44, s16, 2
        s_lshl_b32 s48, s17, 2
        // dst and residual move to the tile's first output row, bias to its channel
        s_mul_i32 s49, s42, s48
        s_add_u32 s4, s4, s49
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s49
        s_addc_u32 s13, s13, 0
        s_lshl_b32 s49, s42, 2
        s_add_u32 s10, s10, s49
        s_addc_u32 s11, s11, 0
        // v1 = t0, v2 = t1 = t0 + 32; v3/v4 = their first input positions, t - pad
        s_mul_i32 s49, s37, 64
        v_add_nc_u32 v1, s49, v0
        v_add_nc_u32 v2, 32, v1
        v_subrev_nc_u32 v3, s20, v1
        v_subrev_nc_u32 v4, s20, v2
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        // s50 = two weight rows in bytes, s51 = two dilations
        s_lshl_b32 s50, s43, 1
        s_lshl_b32 s51, s19, 1
        // input channels of the group, ascending
        s_mov_b32 s45, 0
.Lchannel:
        v_mov_b32 v5, v3
        v_mov_b32 v6, v4
        s_mov_b32 s46, 0
.Ltap:
        s_cmp_ge_u32 s46, s18
        s_cbranch_scc1 .Lnext
        s_sub_u32 s52, s18, s46
        s_cmp_lt_u32 s52, 2
        s_cbranch_scc1 .Lsingle
        // two taps a wait: k into s[64:79] and v7/v8, k + 1 into s[80:95] and v51/v52
        s_load_dwordx16 s[64:79], s[8:9], 0x0
        s_load_dwordx16 s[80:95], s[8:9], s43
        v_add_nc_u32 v53, s19, v5
        v_add_nc_u32 v54, s19, v6
        v_mov_b32 v7, 0
        v_cmp_gt_u32 vcc_lo, s16, v5
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lpair0
        v_lshlrev_b32 v9, 2, v5
        global_load_dword v7, v9, s[6:7]
.Lpair0:
        s_mov_b32 exec_lo, s47
        v_mov_b32 v8, 0
        v_cmp_gt_u32 vcc_lo, s16, v6
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lpair1
        v_lshlrev_b32 v9, 2, v6
        global_load_dword v8, v9, s[6:7]
.Lpair1:
        s_mov_b32 exec_lo, s47
        v_mov_b32 v51, 0
        v_cmp_gt_u32 vcc_lo, s16, v53
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lpair2
        v_lshlrev_b32 v9, 2, v53
        global_load_dword v51, v9, s[6:7]
.Lpair2:
        s_mov_b32 exec_lo, s47
        v_mov_b32 v52, 0
        v_cmp_gt_u32 vcc_lo, s16, v54
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lpair3
        v_lshlrev_b32 v9, 2, v54
        global_load_dword v52, v9, s[6:7]
.Lpair3:
        s_mov_b32 exec_lo, s47
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_bitcmp1_b32 s21, 2
        s_cbranch_scc0 .Lpair_sloped
        v_mul_f32 v10, s22, v7
        v_cmp_le_f32 vcc_lo, 0, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v10, v7, vcc_lo
        v_mul_f32 v10, s22, v8
        v_cmp_le_f32 vcc_lo, 0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v10, v8, vcc_lo
        v_mul_f32 v10, s22, v51
        v_cmp_le_f32 vcc_lo, 0, v51
        s_wait_alu 0xfffd
        v_cndmask_b32 v51, v10, v51, vcc_lo
        v_mul_f32 v10, s22, v52
        v_cmp_le_f32 vcc_lo, 0, v52
        s_wait_alu 0xfffd
        v_cndmask_b32 v52, v10, v52, vcc_lo
.Lpair_sloped:
        v_mul_f32 v10, s64, v7
        v_dual_mul_f32 v13, s64, v8 :: v_dual_add_f32 v16, v16, v10
        v_dual_mul_f32 v10, s65, v7 :: v_dual_add_f32 v17, v17, v13
        v_dual_mul_f32 v13, s65, v8 :: v_dual_add_f32 v18, v18, v10
        v_dual_mul_f32 v10, s66, v7 :: v_dual_add_f32 v19, v19, v13
        v_dual_mul_f32 v13, s66, v8 :: v_dual_add_f32 v20, v20, v10
        v_dual_mul_f32 v10, s67, v7 :: v_dual_add_f32 v21, v21, v13
        v_dual_mul_f32 v13, s67, v8 :: v_dual_add_f32 v22, v22, v10
        v_dual_mul_f32 v10, s68, v7 :: v_dual_add_f32 v23, v23, v13
        v_dual_mul_f32 v13, s68, v8 :: v_dual_add_f32 v24, v24, v10
        v_dual_mul_f32 v10, s69, v7 :: v_dual_add_f32 v25, v25, v13
        v_dual_mul_f32 v13, s69, v8 :: v_dual_add_f32 v26, v26, v10
        v_dual_mul_f32 v10, s70, v7 :: v_dual_add_f32 v27, v27, v13
        v_dual_mul_f32 v13, s70, v8 :: v_dual_add_f32 v28, v28, v10
        v_dual_mul_f32 v10, s71, v7 :: v_dual_add_f32 v29, v29, v13
        v_dual_mul_f32 v13, s71, v8 :: v_dual_add_f32 v30, v30, v10
        v_dual_mul_f32 v10, s72, v7 :: v_dual_add_f32 v31, v31, v13
        v_dual_mul_f32 v13, s72, v8 :: v_dual_add_f32 v32, v32, v10
        v_dual_mul_f32 v10, s73, v7 :: v_dual_add_f32 v33, v33, v13
        v_dual_mul_f32 v13, s73, v8 :: v_dual_add_f32 v34, v34, v10
        v_dual_mul_f32 v10, s74, v7 :: v_dual_add_f32 v35, v35, v13
        v_dual_mul_f32 v13, s74, v8 :: v_dual_add_f32 v36, v36, v10
        v_dual_mul_f32 v10, s75, v7 :: v_dual_add_f32 v37, v37, v13
        v_dual_mul_f32 v13, s75, v8 :: v_dual_add_f32 v38, v38, v10
        v_dual_mul_f32 v10, s76, v7 :: v_dual_add_f32 v39, v39, v13
        v_dual_mul_f32 v13, s76, v8 :: v_dual_add_f32 v40, v40, v10
        v_dual_mul_f32 v10, s77, v7 :: v_dual_add_f32 v41, v41, v13
        v_dual_mul_f32 v13, s77, v8 :: v_dual_add_f32 v42, v42, v10
        v_dual_mul_f32 v10, s78, v7 :: v_dual_add_f32 v43, v43, v13
        v_dual_mul_f32 v13, s78, v8 :: v_dual_add_f32 v44, v44, v10
        v_dual_mul_f32 v10, s79, v7 :: v_dual_add_f32 v45, v45, v13
        v_dual_mul_f32 v13, s79, v8 :: v_dual_add_f32 v46, v46, v10
        v_add_f32 v47, v47, v13
        v_mul_f32 v10, s80, v51
        v_dual_mul_f32 v13, s80, v52 :: v_dual_add_f32 v16, v16, v10
        v_dual_mul_f32 v10, s81, v51 :: v_dual_add_f32 v17, v17, v13
        v_dual_mul_f32 v13, s81, v52 :: v_dual_add_f32 v18, v18, v10
        v_dual_mul_f32 v10, s82, v51 :: v_dual_add_f32 v19, v19, v13
        v_dual_mul_f32 v13, s82, v52 :: v_dual_add_f32 v20, v20, v10
        v_dual_mul_f32 v10, s83, v51 :: v_dual_add_f32 v21, v21, v13
        v_dual_mul_f32 v13, s83, v52 :: v_dual_add_f32 v22, v22, v10
        v_dual_mul_f32 v10, s84, v51 :: v_dual_add_f32 v23, v23, v13
        v_dual_mul_f32 v13, s84, v52 :: v_dual_add_f32 v24, v24, v10
        v_dual_mul_f32 v10, s85, v51 :: v_dual_add_f32 v25, v25, v13
        v_dual_mul_f32 v13, s85, v52 :: v_dual_add_f32 v26, v26, v10
        v_dual_mul_f32 v10, s86, v51 :: v_dual_add_f32 v27, v27, v13
        v_dual_mul_f32 v13, s86, v52 :: v_dual_add_f32 v28, v28, v10
        v_dual_mul_f32 v10, s87, v51 :: v_dual_add_f32 v29, v29, v13
        v_dual_mul_f32 v13, s87, v52 :: v_dual_add_f32 v30, v30, v10
        v_dual_mul_f32 v10, s88, v51 :: v_dual_add_f32 v31, v31, v13
        v_dual_mul_f32 v13, s88, v52 :: v_dual_add_f32 v32, v32, v10
        v_dual_mul_f32 v10, s89, v51 :: v_dual_add_f32 v33, v33, v13
        v_dual_mul_f32 v13, s89, v52 :: v_dual_add_f32 v34, v34, v10
        v_dual_mul_f32 v10, s90, v51 :: v_dual_add_f32 v35, v35, v13
        v_dual_mul_f32 v13, s90, v52 :: v_dual_add_f32 v36, v36, v10
        v_dual_mul_f32 v10, s91, v51 :: v_dual_add_f32 v37, v37, v13
        v_dual_mul_f32 v13, s91, v52 :: v_dual_add_f32 v38, v38, v10
        v_dual_mul_f32 v10, s92, v51 :: v_dual_add_f32 v39, v39, v13
        v_dual_mul_f32 v13, s92, v52 :: v_dual_add_f32 v40, v40, v10
        v_dual_mul_f32 v10, s93, v51 :: v_dual_add_f32 v41, v41, v13
        v_dual_mul_f32 v13, s93, v52 :: v_dual_add_f32 v42, v42, v10
        v_dual_mul_f32 v10, s94, v51 :: v_dual_add_f32 v43, v43, v13
        v_dual_mul_f32 v13, s94, v52 :: v_dual_add_f32 v44, v44, v10
        v_dual_mul_f32 v10, s95, v51 :: v_dual_add_f32 v45, v45, v13
        v_dual_mul_f32 v13, s95, v52 :: v_dual_add_f32 v46, v46, v10
        v_add_f32 v47, v47, v13
        s_add_u32 s8, s8, s50
        s_addc_u32 s9, s9, 0
        v_add_nc_u32 v5, s51, v5
        v_add_nc_u32 v6, s51, v6
        s_add_u32 s46, s46, 2
        s_branch .Ltap
.Lsingle:
        s_load_dwordx16 s[64:79], s[8:9], 0x0
        v_mov_b32 v7, 0
        v_cmp_gt_u32 vcc_lo, s16, v5
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lone0
        v_lshlrev_b32 v9, 2, v5
        global_load_dword v7, v9, s[6:7]
.Lone0:
        s_mov_b32 exec_lo, s47
        v_mov_b32 v8, 0
        v_cmp_gt_u32 vcc_lo, s16, v6
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lone1
        v_lshlrev_b32 v9, 2, v6
        global_load_dword v8, v9, s[6:7]
.Lone1:
        s_mov_b32 exec_lo, s47
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_bitcmp1_b32 s21, 2
        s_cbranch_scc0 .Lone_sloped
        v_mul_f32 v10, s22, v7
        v_cmp_le_f32 vcc_lo, 0, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v10, v7, vcc_lo
        v_mul_f32 v10, s22, v8
        v_cmp_le_f32 vcc_lo, 0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v10, v8, vcc_lo
.Lone_sloped:
        v_mul_f32 v10, s64, v7
        v_dual_mul_f32 v13, s64, v8 :: v_dual_add_f32 v16, v16, v10
        v_dual_mul_f32 v10, s65, v7 :: v_dual_add_f32 v17, v17, v13
        v_dual_mul_f32 v13, s65, v8 :: v_dual_add_f32 v18, v18, v10
        v_dual_mul_f32 v10, s66, v7 :: v_dual_add_f32 v19, v19, v13
        v_dual_mul_f32 v13, s66, v8 :: v_dual_add_f32 v20, v20, v10
        v_dual_mul_f32 v10, s67, v7 :: v_dual_add_f32 v21, v21, v13
        v_dual_mul_f32 v13, s67, v8 :: v_dual_add_f32 v22, v22, v10
        v_dual_mul_f32 v10, s68, v7 :: v_dual_add_f32 v23, v23, v13
        v_dual_mul_f32 v13, s68, v8 :: v_dual_add_f32 v24, v24, v10
        v_dual_mul_f32 v10, s69, v7 :: v_dual_add_f32 v25, v25, v13
        v_dual_mul_f32 v13, s69, v8 :: v_dual_add_f32 v26, v26, v10
        v_dual_mul_f32 v10, s70, v7 :: v_dual_add_f32 v27, v27, v13
        v_dual_mul_f32 v13, s70, v8 :: v_dual_add_f32 v28, v28, v10
        v_dual_mul_f32 v10, s71, v7 :: v_dual_add_f32 v29, v29, v13
        v_dual_mul_f32 v13, s71, v8 :: v_dual_add_f32 v30, v30, v10
        v_dual_mul_f32 v10, s72, v7 :: v_dual_add_f32 v31, v31, v13
        v_dual_mul_f32 v13, s72, v8 :: v_dual_add_f32 v32, v32, v10
        v_dual_mul_f32 v10, s73, v7 :: v_dual_add_f32 v33, v33, v13
        v_dual_mul_f32 v13, s73, v8 :: v_dual_add_f32 v34, v34, v10
        v_dual_mul_f32 v10, s74, v7 :: v_dual_add_f32 v35, v35, v13
        v_dual_mul_f32 v13, s74, v8 :: v_dual_add_f32 v36, v36, v10
        v_dual_mul_f32 v10, s75, v7 :: v_dual_add_f32 v37, v37, v13
        v_dual_mul_f32 v13, s75, v8 :: v_dual_add_f32 v38, v38, v10
        v_dual_mul_f32 v10, s76, v7 :: v_dual_add_f32 v39, v39, v13
        v_dual_mul_f32 v13, s76, v8 :: v_dual_add_f32 v40, v40, v10
        v_dual_mul_f32 v10, s77, v7 :: v_dual_add_f32 v41, v41, v13
        v_dual_mul_f32 v13, s77, v8 :: v_dual_add_f32 v42, v42, v10
        v_dual_mul_f32 v10, s78, v7 :: v_dual_add_f32 v43, v43, v13
        v_dual_mul_f32 v13, s78, v8 :: v_dual_add_f32 v44, v44, v10
        v_dual_mul_f32 v10, s79, v7 :: v_dual_add_f32 v45, v45, v13
        v_dual_mul_f32 v13, s79, v8 :: v_dual_add_f32 v46, v46, v10
        v_add_f32 v47, v47, v13
        s_add_u32 s8, s8, s43
        s_addc_u32 s9, s9, 0
        v_add_nc_u32 v5, s19, v5
        v_add_nc_u32 v6, s19, v6
        s_add_u32 s46, s46, 1
        s_branch .Ltap
.Lnext:
        s_add_u32 s6, s6, s44
        s_addc_u32 s7, s7, 0
        s_add_u32 s45, s45, 1
        s_cmp_lt_u32 s45, s14
        s_cbranch_scc1 .Lchannel
        // the bias, after the whole sum
        s_bitcmp1_b32 s21, 0
        s_cbranch_scc0 .Lunbiased
        s_load_dwordx16 s[64:79], s[10:11], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_add_f32 v16, v16, s64
        v_add_f32 v17, v17, s64
        v_add_f32 v18, v18, s65
        v_add_f32 v19, v19, s65
        v_add_f32 v20, v20, s66
        v_add_f32 v21, v21, s66
        v_add_f32 v22, v22, s67
        v_add_f32 v23, v23, s67
        v_add_f32 v24, v24, s68
        v_add_f32 v25, v25, s68
        v_add_f32 v26, v26, s69
        v_add_f32 v27, v27, s69
        v_add_f32 v28, v28, s70
        v_add_f32 v29, v29, s70
        v_add_f32 v30, v30, s71
        v_add_f32 v31, v31, s71
        v_add_f32 v32, v32, s72
        v_add_f32 v33, v33, s72
        v_add_f32 v34, v34, s73
        v_add_f32 v35, v35, s73
        v_add_f32 v36, v36, s74
        v_add_f32 v37, v37, s74
        v_add_f32 v38, v38, s75
        v_add_f32 v39, v39, s75
        v_add_f32 v40, v40, s76
        v_add_f32 v41, v41, s76
        v_add_f32 v42, v42, s77
        v_add_f32 v43, v43, s77
        v_add_f32 v44, v44, s78
        v_add_f32 v45, v45, s78
        v_add_f32 v46, v46, s79
        v_add_f32 v47, v47, s79
.Lunbiased:
        v_lshlrev_b32 v12, 2, v1
        v_lshlrev_b32 v13, 2, v2
        s_cmp_le_u32 s41, 0
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored0_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual0_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v16, v16, v14
.Lresidual0_1:
        global_store_dword v12, v16, s[4:5]
.Lstored0_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored0_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual0_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v17, v17, v14
.Lresidual0_2:
        global_store_dword v13, v17, s[4:5]
.Lstored0_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 1
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored1_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual1_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v18, v18, v14
.Lresidual1_1:
        global_store_dword v12, v18, s[4:5]
.Lstored1_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored1_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual1_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v19, v19, v14
.Lresidual1_2:
        global_store_dword v13, v19, s[4:5]
.Lstored1_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 2
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored2_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual2_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v20, v20, v14
.Lresidual2_1:
        global_store_dword v12, v20, s[4:5]
.Lstored2_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored2_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual2_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v21, v21, v14
.Lresidual2_2:
        global_store_dword v13, v21, s[4:5]
.Lstored2_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 3
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored3_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual3_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v22, v22, v14
.Lresidual3_1:
        global_store_dword v12, v22, s[4:5]
.Lstored3_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored3_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual3_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v23, v23, v14
.Lresidual3_2:
        global_store_dword v13, v23, s[4:5]
.Lstored3_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 4
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored4_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual4_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v24, v24, v14
.Lresidual4_1:
        global_store_dword v12, v24, s[4:5]
.Lstored4_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored4_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual4_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v25, v25, v14
.Lresidual4_2:
        global_store_dword v13, v25, s[4:5]
.Lstored4_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 5
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored5_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual5_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v26, v26, v14
.Lresidual5_1:
        global_store_dword v12, v26, s[4:5]
.Lstored5_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored5_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual5_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v27, v27, v14
.Lresidual5_2:
        global_store_dword v13, v27, s[4:5]
.Lstored5_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 6
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored6_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual6_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v28, v28, v14
.Lresidual6_1:
        global_store_dword v12, v28, s[4:5]
.Lstored6_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored6_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual6_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v29, v29, v14
.Lresidual6_2:
        global_store_dword v13, v29, s[4:5]
.Lstored6_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 7
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored7_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual7_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v30, v30, v14
.Lresidual7_1:
        global_store_dword v12, v30, s[4:5]
.Lstored7_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored7_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual7_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v31, v31, v14
.Lresidual7_2:
        global_store_dword v13, v31, s[4:5]
.Lstored7_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 8
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored8_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual8_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v32, v32, v14
.Lresidual8_1:
        global_store_dword v12, v32, s[4:5]
.Lstored8_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored8_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual8_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v33, v33, v14
.Lresidual8_2:
        global_store_dword v13, v33, s[4:5]
.Lstored8_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 9
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored9_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual9_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v34, v34, v14
.Lresidual9_1:
        global_store_dword v12, v34, s[4:5]
.Lstored9_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored9_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual9_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v35, v35, v14
.Lresidual9_2:
        global_store_dword v13, v35, s[4:5]
.Lstored9_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 10
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored10_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual10_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v36, v36, v14
.Lresidual10_1:
        global_store_dword v12, v36, s[4:5]
.Lstored10_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored10_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual10_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v37, v37, v14
.Lresidual10_2:
        global_store_dword v13, v37, s[4:5]
.Lstored10_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 11
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored11_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual11_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v38, v38, v14
.Lresidual11_1:
        global_store_dword v12, v38, s[4:5]
.Lstored11_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored11_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual11_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v39, v39, v14
.Lresidual11_2:
        global_store_dword v13, v39, s[4:5]
.Lstored11_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 12
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored12_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual12_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v40, v40, v14
.Lresidual12_1:
        global_store_dword v12, v40, s[4:5]
.Lstored12_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored12_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual12_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v41, v41, v14
.Lresidual12_2:
        global_store_dword v13, v41, s[4:5]
.Lstored12_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 13
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored13_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual13_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v42, v42, v14
.Lresidual13_1:
        global_store_dword v12, v42, s[4:5]
.Lstored13_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored13_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual13_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v43, v43, v14
.Lresidual13_2:
        global_store_dword v13, v43, s[4:5]
.Lstored13_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 14
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored14_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual14_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v44, v44, v14
.Lresidual14_1:
        global_store_dword v12, v44, s[4:5]
.Lstored14_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored14_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual14_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v45, v45, v14
.Lresidual14_2:
        global_store_dword v13, v45, s[4:5]
.Lstored14_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
        s_cmp_le_u32 s41, 15
        s_cbranch_scc1 .Ldone
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored15_1
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual15_1
        global_load_dword v14, v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v46, v46, v14
.Lresidual15_1:
        global_store_dword v12, v46, s[4:5]
.Lstored15_1:
        s_mov_b32 exec_lo, s47
        v_cmp_gt_u32 vcc_lo, s17, v2
        s_and_saveexec_b32 s47, vcc_lo
        s_cbranch_execz .Lstored15_2
        s_bitcmp1_b32 s21, 1
        s_cbranch_scc0 .Lresidual15_2
        global_load_dword v14, v13, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v47, v47, v14
.Lresidual15_2:
        global_store_dword v13, v47, s[4:5]
.Lstored15_2:
        s_mov_b32 exec_lo, s47
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_add_u32 s12, s12, s48
        s_addc_u32 s13, s13, 0
.Ldone:
        s_endpgm
