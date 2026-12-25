// =============================================================================
// File: graph_layernorm_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph LayerNormalization-17 over the last axis, f32: one wave a row, the row loaded a chunk of 32 at once and its sum and its sum of squared deviations added from +0 in ascending order one lane after another, the mean, variance and quotient correctly rounded divisions, the correctly rounded square root, then the scale and the optional bias, every operation separately rounded, denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_layernorm_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] x, s8 rows, s9 n, s10 f32(n), s11 epsilon
        // s[28:29] scale, s[30:31] bias, s27 flags (bit 0: a bias)
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx4 s[28:31], s[0:1], 0x10
        s_load_dwordx4 s[8:11], s[0:1], 0x20
        s_load_dword s27, s[0:1], 0x30
        s_wait_kmcnt 0x0
        // s12 = this wave's row: the workgroup's first row, then the wave
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s12, v1
        s_lshl_b32 s13, ttmp9, 3
        s_add_u32 s12, s12, s13
        s_cmp_ge_u32 s12, s8
        s_cbranch_scc1 .Ldone
        // v1 = the lane; s[16:17] the row's source, s[18:19] its destination
        v_and_b32 v1, 31, v0
        s_mul_i32 s14, s12, s9
        s_lshl_b32 s14, s14, 2
        s_add_u32 s16, s6, s14
        s_addc_u32 s17, s7, 0
        s_add_u32 s18, s4, s14
        s_addc_u32 s19, s5, 0
        // pass 1: v10 = the row's sum from +0, in ascending order
        v_mov_b32 v10, 0
        s_mov_b32 s20, 0
.Lsum:
        s_mov_b32 s21, exec_lo
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 0, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v32, v4, s[16:17]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 32, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v33, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 64, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v34, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 96, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v35, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 128, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v36, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 160, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v37, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 192, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v38, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 224, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v39, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 0
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsum_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v32
        s_mov_b32 s24, 0
.Lsum_lane0:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsum_lane0
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 32
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsum_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v33
        s_mov_b32 s24, 0
.Lsum_lane1:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsum_lane1
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 64
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsum_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v34
        s_mov_b32 s24, 0
.Lsum_lane2:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsum_lane2
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 96
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsum_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v35
        s_mov_b32 s24, 0
.Lsum_lane3:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsum_lane3
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 128
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsum_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v36
        s_mov_b32 s24, 0
.Lsum_lane4:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsum_lane4
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 160
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsum_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v37
        s_mov_b32 s24, 0
.Lsum_lane5:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsum_lane5
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 192
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsum_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v38
        s_mov_b32 s24, 0
.Lsum_lane6:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsum_lane6
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 224
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsum_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v39
        s_mov_b32 s24, 0
.Lsum_lane7:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsum_lane7
.Lsum_end:
        s_add_u32 s20, s20, 256
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s20, s9
        s_cbranch_scc1 .Lsum
        // v11 = mean = sum / f32(n), correctly rounded
        v_mov_b32 v12, s10
        v_div_scale_f32 v13, null, v12, v12, v10
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v10, v12, v10
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v11, v13, v12, v10
        // pass 2: v18 = the sum of d * d from +0, d = x - mean, each operation rounded
        v_mov_b32 v18, 0
        s_mov_b32 s20, 0
.Lsquares:
        s_mov_b32 s21, exec_lo
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 0, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v32, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 32, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v33, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 64, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v34, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 96, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v35, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 128, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v36, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 160, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v37, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 192, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v38, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 224, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v39, v4, s[16:17]
        s_mov_b32 exec_lo, s21
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 0
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsquares_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v32
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_mul_f32 v5, v5, v5
        s_mov_b32 s24, 0
.Lsquares_lane0:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v18, v18, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsquares_lane0
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 32
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsquares_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v33
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_mul_f32 v5, v5, v5
        s_mov_b32 s24, 0
.Lsquares_lane1:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v18, v18, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsquares_lane1
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 64
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsquares_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v34
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_mul_f32 v5, v5, v5
        s_mov_b32 s24, 0
.Lsquares_lane2:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v18, v18, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsquares_lane2
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 96
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsquares_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v35
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_mul_f32 v5, v5, v5
        s_mov_b32 s24, 0
.Lsquares_lane3:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v18, v18, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsquares_lane3
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 128
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsquares_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v36
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_mul_f32 v5, v5, v5
        s_mov_b32 s24, 0
.Lsquares_lane4:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v18, v18, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsquares_lane4
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 160
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsquares_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v37
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_mul_f32 v5, v5, v5
        s_mov_b32 s24, 0
.Lsquares_lane5:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v18, v18, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsquares_lane5
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 192
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsquares_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v38
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_mul_f32 v5, v5, v5
        s_mov_b32 s24, 0
.Lsquares_lane6:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v18, v18, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsquares_lane6
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 224
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lsquares_end
        s_min_u32 s26, s26, 32
        v_mov_b32 v5, v39
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_mul_f32 v5, v5, v5
        s_mov_b32 s24, 0
.Lsquares_lane7:
        s_wait_alu 0xfffe
        v_readlane_b32 s25, v5, s24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v18, v18, s25
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsquares_lane7
.Lsquares_end:
        s_add_u32 s20, s20, 256
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s20, s9
        s_cbranch_scc1 .Lsquares
        // v19 = root = sqrt(squares / f32(n) + epsilon), each step correctly rounded
        v_div_scale_f32 v13, null, v12, v12, v18
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v18, v12, v18
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v19, v13, v12, v18
        v_add_f32_e64 v19, v19, s11
        // sqrt: an argument below 2^-96 is scaled by 2^32 first
        v_cmp_gt_f32 vcc_lo, 0x0f800000, v19
        s_mov_b32 s23, vcc_lo
        v_mul_f32 v20, 0x4f800000, v19
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v19, v20, vcc_lo
        // s = v_sqrt_f32(x), within one ulp; its neighbours and their residuals
        v_sqrt_f32 v20, v19
        s_nop 1
        v_add_nc_u32 v21, -1, v20
        v_fma_f32 v23, -v21, v20, v19
        v_add_nc_u32 v22, 1, v20
        v_fma_f32 v24, -v22, v20, v19
        // s = residual(s-) <= 0 ? s- : s; then s = residual(s+) > 0 ? s+ : s
        v_cmp_ge_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v21, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v24
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v22, vcc_lo
        // the scale undone where it was applied
        v_mul_f32 v21, 0x37800000, v20
        s_mov_b32 vcc_lo, s23
        s_wait_alu 0xfffe
        v_cndmask_b32 v20, v20, v21, vcc_lo
        // a zero or +inf argument answers itself
        v_mov_b32 v21, 0x260
        v_cmp_class_f32 vcc_lo, v19, v21
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v20, v19, vcc_lo
        // pass 3: y = f32(d / root) * scale[i], + bias[i] where the flags say there is one
        s_mov_b32 s20, 0
.Lnormal:
        s_mov_b32 s21, exec_lo
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 0, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v32, v4, s[16:17]
        global_load_dword v40, v4, s[28:29]
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lnobias0
        global_load_dword v48, v4, s[30:31]
.Lnobias0:
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 32, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v33, v4, s[16:17]
        global_load_dword v41, v4, s[28:29]
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lnobias1
        global_load_dword v49, v4, s[30:31]
.Lnobias1:
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 64, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v34, v4, s[16:17]
        global_load_dword v42, v4, s[28:29]
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lnobias2
        global_load_dword v50, v4, s[30:31]
.Lnobias2:
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 96, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v35, v4, s[16:17]
        global_load_dword v43, v4, s[28:29]
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lnobias3
        global_load_dword v51, v4, s[30:31]
.Lnobias3:
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 128, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v36, v4, s[16:17]
        global_load_dword v44, v4, s[28:29]
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lnobias4
        global_load_dword v52, v4, s[30:31]
.Lnobias4:
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 160, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v37, v4, s[16:17]
        global_load_dword v45, v4, s[28:29]
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lnobias5
        global_load_dword v53, v4, s[30:31]
.Lnobias5:
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 192, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v38, v4, s[16:17]
        global_load_dword v46, v4, s[28:29]
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lnobias6
        global_load_dword v54, v4, s[30:31]
.Lnobias6:
        s_mov_b32 exec_lo, s21
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 224, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v39, v4, s[16:17]
        global_load_dword v47, v4, s[28:29]
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lnobias7
        global_load_dword v55, v4, s[30:31]
.Lnobias7:
        s_mov_b32 exec_lo, s21
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 0
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lnormal_end
        s_min_u32 s26, s26, 32
        // the chunk's lanes only: v4 = the byte offset of the lane's element
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 0, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        v_mov_b32 v5, v32
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v5, v13, v19, v5
        v_mul_f32 v5, v5, v40
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lunbiased0
        v_add_f32 v5, v5, v48
.Lunbiased0:
        global_store_dword v4, v5, s[18:19]
        s_mov_b32 exec_lo, s21
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 32
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lnormal_end
        s_min_u32 s26, s26, 32
        // the chunk's lanes only: v4 = the byte offset of the lane's element
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 32, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        v_mov_b32 v5, v33
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v5, v13, v19, v5
        v_mul_f32 v5, v5, v41
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lunbiased1
        v_add_f32 v5, v5, v49
.Lunbiased1:
        global_store_dword v4, v5, s[18:19]
        s_mov_b32 exec_lo, s21
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 64
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lnormal_end
        s_min_u32 s26, s26, 32
        // the chunk's lanes only: v4 = the byte offset of the lane's element
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 64, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        v_mov_b32 v5, v34
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v5, v13, v19, v5
        v_mul_f32 v5, v5, v42
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lunbiased2
        v_add_f32 v5, v5, v50
.Lunbiased2:
        global_store_dword v4, v5, s[18:19]
        s_mov_b32 exec_lo, s21
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 96
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lnormal_end
        s_min_u32 s26, s26, 32
        // the chunk's lanes only: v4 = the byte offset of the lane's element
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 96, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        v_mov_b32 v5, v35
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v5, v13, v19, v5
        v_mul_f32 v5, v5, v43
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lunbiased3
        v_add_f32 v5, v5, v51
.Lunbiased3:
        global_store_dword v4, v5, s[18:19]
        s_mov_b32 exec_lo, s21
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 128
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lnormal_end
        s_min_u32 s26, s26, 32
        // the chunk's lanes only: v4 = the byte offset of the lane's element
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 128, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        v_mov_b32 v5, v36
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v5, v13, v19, v5
        v_mul_f32 v5, v5, v44
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lunbiased4
        v_add_f32 v5, v5, v52
.Lunbiased4:
        global_store_dword v4, v5, s[18:19]
        s_mov_b32 exec_lo, s21
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 160
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lnormal_end
        s_min_u32 s26, s26, 32
        // the chunk's lanes only: v4 = the byte offset of the lane's element
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 160, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        v_mov_b32 v5, v37
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v5, v13, v19, v5
        v_mul_f32 v5, v5, v45
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lunbiased5
        v_add_f32 v5, v5, v53
.Lunbiased5:
        global_store_dword v4, v5, s[18:19]
        s_mov_b32 exec_lo, s21
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 192
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lnormal_end
        s_min_u32 s26, s26, 32
        // the chunk's lanes only: v4 = the byte offset of the lane's element
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 192, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        v_mov_b32 v5, v38
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v5, v13, v19, v5
        v_mul_f32 v5, v5, v46
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lunbiased6
        v_add_f32 v5, v5, v54
.Lunbiased6:
        global_store_dword v4, v5, s[18:19]
        s_mov_b32 exec_lo, s21
        s_sub_u32 s26, s9, s20
        s_sub_i32 s26, s26, 224
        s_cmp_le_i32 s26, 0
        s_cbranch_scc1 .Lnormal_end
        s_min_u32 s26, s26, 32
        // the chunk's lanes only: v4 = the byte offset of the lane's element
        v_add_nc_u32 v4, s20, v1
        v_add_nc_u32 v4, 224, v4
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_mov_b32 exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        v_mov_b32 v5, v39
        v_sub_f32 v6, v5, v11
        v_cmp_u_f32_e64 s34, v11, v11
        v_cmp_o_f32_e64 s35, v5, v5
        s_and_b32 s34, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v6, v11, s34
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v5, v13, v19, v5
        v_mul_f32 v5, v5, v47
        s_bitcmp1_b32 s27, 0
        s_cbranch_scc0 .Lunbiased7
        v_add_f32 v5, v5, v55
.Lunbiased7:
        global_store_dword v4, v5, s[18:19]
        s_mov_b32 exec_lo, s21
.Lnormal_end:
        s_add_u32 s20, s20, 256
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s20, s9
        s_cbranch_scc1 .Lnormal
.Ldone:
        s_endpgm
