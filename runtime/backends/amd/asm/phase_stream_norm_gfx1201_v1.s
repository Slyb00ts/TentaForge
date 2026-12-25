// =============================================================================
// File: phase_stream_norm_gfx1201_v1.s
// Description: Project-owned gfx1201 body of `stream_norm_gfx1201_v1.s` called by the persistent program (`phases_gfx1201_v1.s`): its workgroup id read from s92, its end a return through s[102:103], its denormal mode its launched form's.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj phase_stream_norm_gfx1201_v1.s
// =============================================================================

        .text
        // 256 threads: the whole workgroup calls it, the waves past them with no lane on, so every wave meets its barriers
        // the launched form's denormal mode (its compute_pgm_rsrc1)
        s_denorm_mode 0xf
        // s[4:5] out, s[6:7] in, s[8:9] w, s10 group, s11 groups, s12 in row stride,
        // s13 in group stride, s14 out row stride, s15 out group stride, s16 weight groups,
        // s17 eps, s18 1 / group, s19 the magic of groups
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        // s[76:77] the quarter rows or zero, s[78:79] their half form or zero
        s_load_dwordx4 s[76:79], s[0:1], 0x40
        // the write fused before the norm (zero `y`: none): s[20:21] y, s[22:23] the write's inputs, s24 y's row
        // stride, s25 the inputs' row stride, s26 the branches' first input, s27 the slices, s33 their stride
        s_load_dwordx8 s[20:27], s[0:1], 0x50
        s_load_dword s33, s[0:1], 0x70
        // s2 the slices `y` is summed over (zero or one: none), s3 the elements between two
        s_load_dwordx2 s[2:3], s[0:1], 0x74
        // s82: the quarter's half form is the products' tile (several rows) rather than one row's flat half
        s_load_dword s82, s[0:1], 0x80
        // s[84:85] a pair's received partial of `y` (zero: none), s86 the forms, s87 the real rows
        s_load_dwordx4 s[84:87], s[0:1], 0x88
        // s[28:29] where each group's scale is stored, or zero
        s_load_dwordx2 s[28:29], s[0:1], 0x98
        s_wait_kmcnt 0x0
        s_mov_b32 s89, s92
        s_mul_hi_u32 s81, s89, s19
        s_mul_i32 s83, s81, s11
        s_sub_u32 s83, s89, s83
        s_cmp_ge_u32 s83, s11
        s_cbranch_scc0 .Ln_split
        s_add_u32 s81, s81, 1
        s_sub_u32 s83, s83, s11
.Ln_split:
        s_mul_i32 s30, s81, s12
        s_mul_i32 s31, s83, s13
        s_wait_alu 0xfffe
        s_add_u32 s30, s30, s31
        s_mul_i32 s31, s81, s14
        s_mul_i32 s32, s83, s15
        s_wait_alu 0xfffe
        s_add_u32 s31, s31, s32
        s_cmp_eq_u32 s16, 1
        s_cselect_b32 s32, 0, s83
        s_wait_alu 0xfffe
        s_mul_i32 s32, s32, s10
        s_add_u32 s75, s10, 255
        s_lshr_b32 s75, s75, 8
        // the fused write's gate of this group's branch: 2 sigmoid(v), v the slices' ascending sum
        s_cmp_eq_u64 s[20:21], 0
        s_cbranch_scc1 .Ln_unwritten
        s_mul_i32 s34, s81, s25
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s26
        s_wait_alu 0xfffe
        s_add_u32 s34, s34, s83
        s_wait_alu 0xfffe
        s_lshl_b32 s34, s34, 2
        // every slice's input a lane's (at most `GATE_MOST_SLICES`, in v72 before the loads that hold it), one
        // wait, then added in ascending order
        s_lshl_b32 s36, s33, 2
        v_and_b32 v73, 31, v0
        v_cmp_gt_u32 vcc_lo, s27, v73
        s_and_saveexec_b32 s37, vcc_lo
        s_wait_alu 0xfffe
        v_mul_lo_u32 v73, s36, v73
        v_add_u32 v73, s34, v73
        global_load_dword v72, v73, s[22:23]
        s_mov_b32 exec_lo, s37
        s_wait_loadcnt 0x0
        v_readlane_b32 s35, v72, 0
        s_wait_alu 0xf1ff
        v_mov_b32 v20, s35
        s_cmp_gt_u32 s27, 1
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 1
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
        s_cmp_gt_u32 s27, 2
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 2
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
        s_cmp_gt_u32 s27, 3
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 3
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
        s_cmp_gt_u32 s27, 4
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 4
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
        s_cmp_gt_u32 s27, 5
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 5
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
        s_cmp_gt_u32 s27, 6
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 6
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
        s_cmp_gt_u32 s27, 7
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 7
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
        s_cmp_gt_u32 s27, 8
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 8
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
        s_cmp_gt_u32 s27, 9
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 9
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
        s_cmp_gt_u32 s27, 10
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 10
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
        s_cmp_gt_u32 s27, 11
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 11
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
        s_cmp_gt_u32 s27, 12
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 12
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
        s_cmp_gt_u32 s27, 13
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 13
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
        s_cmp_gt_u32 s27, 14
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 14
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
        s_cmp_gt_u32 s27, 15
        s_cbranch_scc0 .Ln_write_summed
        v_readlane_b32 s35, v72, 15
        s_wait_alu 0xf1ff
        v_add_f32 v20, s35, v20
.Ln_write_summed:
        v_mul_f32 v21, 0xbfb8aa3b, v20
        v_exp_f32 v21, v21
        s_nop 1
        v_add_f32 v21, 1.0, v21
        v_rcp_f32 v29, v21
        s_nop 1
        v_add_f32 v29, v29, v29
        s_mul_i32 s38, s81, s24
.Ln_unwritten:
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
        s_cmp_le_u32 s75, 0
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0x0, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v40, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0x100, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v41, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0x200, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v42, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0x300, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v43, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0x400, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v44, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0x500, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v45, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0x600, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v46, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0x700, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v47, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 8
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0x800, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v48, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 9
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0x900, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v49, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 10
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0xa00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v50, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 11
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0xb00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v51, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 12
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0xc00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v52, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 13
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0xd00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v53, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 14
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0xe00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v54, v4, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 15
        s_cbranch_scc1 .Ln_load_end
        v_add_u32 v3, 0xf00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v55, v4, s[6:7]
        s_mov_b32 exec_lo, s74
.Ln_load_end:
        // the write, `x = x + 2 sigmoid(v) y`, stored back into the stream before it is squared
        s_cmp_eq_u64 s[20:21], 0
        s_cbranch_scc1 .Ln_square
        s_cmp_le_u32 s75, 0
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0x0, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        s_wait_alu 0xfffe
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v56, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0x100, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v57, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0x200, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v58, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0x300, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v59, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0x400, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v60, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0x500, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v61, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0x600, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v62, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0x700, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v63, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 8
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0x800, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v64, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 9
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0x900, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v65, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 10
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0xa00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v66, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 11
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0xb00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v67, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 12
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0xc00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v68, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 13
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0xd00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v69, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 14
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0xe00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v70, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 15
        s_cbranch_scc1 .Ln_y_load_end
        v_add_u32 v3, 0xf00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v71, v21, s[20:21]
        s_mov_b32 exec_lo, s74
.Ln_y_load_end:
        // `y`'s slices, added in ascending order
        s_lshl_b32 s39, s3, 2
        s_mov_b32 s88, 1
        s_mov_b32 s40, 0
.Ln_y_slices:
        s_cmp_lt_u32 s88, s2
        s_cbranch_scc0 .Ln_y_summed
        s_wait_alu 0xfffe
        s_add_u32 s40, s40, s39
        s_cmp_le_u32 s75, 0
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0x0, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        s_wait_alu 0xfffe
        v_add_u32 v21, s40, v21
        global_load_dword v72, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0x100, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v73, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0x200, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v74, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0x300, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v75, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0x400, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v76, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0x500, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v77, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0x600, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v78, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0x700, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v79, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 8
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0x800, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v80, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 9
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0x900, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v81, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 10
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0xa00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v82, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 11
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0xb00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v83, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 12
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0xc00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v84, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 13
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0xd00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v85, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 14
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0xe00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v86, v21, s[20:21]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 15
        s_cbranch_scc1 .Ln_y_slice_end
        v_add_u32 v3, 0xf00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        v_add_u32 v21, s40, v21
        global_load_dword v87, v21, s[20:21]
        s_mov_b32 exec_lo, s74
.Ln_y_slice_end:
        s_wait_loadcnt 0x0
        s_cmp_le_u32 s75, 0
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0x0, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v56, v56, v72
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0x100, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v57, v57, v73
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0x200, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v58, v58, v74
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0x300, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v59, v59, v75
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0x400, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v60, v60, v76
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0x500, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v61, v61, v77
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0x600, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v62, v62, v78
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0x700, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v63, v63, v79
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 8
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0x800, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v64, v64, v80
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 9
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0x900, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v65, v65, v81
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 10
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0xa00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v66, v66, v82
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 11
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0xb00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v67, v67, v83
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 12
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0xc00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v68, v68, v84
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 13
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0xd00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v69, v69, v85
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 14
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0xe00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v70, v70, v86
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 15
        s_cbranch_scc1 .Ln_y_add_end
        v_add_u32 v3, 0xf00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v71, v71, v87
        s_mov_b32 exec_lo, s74
.Ln_y_add_end:
        s_add_u32 s88, s88, 1
        s_branch .Ln_y_slices
.Ln_y_summed:
        s_wait_loadcnt 0x0
        // **a pair's received partial added**, `0 + (own + received)` in the forms the all-reduce's add read
        s_cmp_eq_u64 s[84:85], 0
        s_cbranch_scc1 .Ln_unfolded
        s_cmp_ge_u32 s81, s87
        s_cbranch_scc0 .Ln_real_row
        // a padding row reads the cleared row's `+0`, as the exchange summed only the real rows
        s_cmp_le_u32 s75, 0
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0x0, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v56, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0x100, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v57, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0x200, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v58, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0x300, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v59, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0x400, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v60, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0x500, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v61, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0x600, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v62, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0x700, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v63, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 8
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0x800, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v64, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 9
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0x900, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v65, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 10
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0xa00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v66, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 11
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0xb00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v67, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 12
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0xc00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v68, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 13
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0xd00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v69, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 14
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0xe00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v70, 0
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 15
        s_cbranch_scc1 .Ln_padding_end
        v_add_u32 v3, 0xf00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v71, 0
        s_mov_b32 exec_lo, s74
.Ln_padding_end:
        s_branch .Ln_unfolded
.Ln_real_row:
        s_bitcmp1_b32 s86, 0
        s_cbranch_scc0 .Ln_own_kept
        s_cmp_le_u32 s75, 0
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0x0, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v72, v56, 16, 1
        v_add3_u32 v72, v56, 0x7fff, v72
        v_and_b32 v72, 0xffff0000, v72
        v_cmp_u_f32 vcc_lo, v56, v56
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_mov_b32 v56, v72
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0x100, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v73, v57, 16, 1
        v_add3_u32 v73, v57, 0x7fff, v73
        v_and_b32 v73, 0xffff0000, v73
        v_cmp_u_f32 vcc_lo, v57, v57
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_mov_b32 v57, v73
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0x200, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v74, v58, 16, 1
        v_add3_u32 v74, v58, 0x7fff, v74
        v_and_b32 v74, 0xffff0000, v74
        v_cmp_u_f32 vcc_lo, v58, v58
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v74, v74, 0x7fc00000, vcc_lo
        v_mov_b32 v58, v74
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0x300, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v75, v59, 16, 1
        v_add3_u32 v75, v59, 0x7fff, v75
        v_and_b32 v75, 0xffff0000, v75
        v_cmp_u_f32 vcc_lo, v59, v59
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v75, v75, 0x7fc00000, vcc_lo
        v_mov_b32 v59, v75
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0x400, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v76, v60, 16, 1
        v_add3_u32 v76, v60, 0x7fff, v76
        v_and_b32 v76, 0xffff0000, v76
        v_cmp_u_f32 vcc_lo, v60, v60
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v76, v76, 0x7fc00000, vcc_lo
        v_mov_b32 v60, v76
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0x500, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v77, v61, 16, 1
        v_add3_u32 v77, v61, 0x7fff, v77
        v_and_b32 v77, 0xffff0000, v77
        v_cmp_u_f32 vcc_lo, v61, v61
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v77, v77, 0x7fc00000, vcc_lo
        v_mov_b32 v61, v77
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0x600, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v78, v62, 16, 1
        v_add3_u32 v78, v62, 0x7fff, v78
        v_and_b32 v78, 0xffff0000, v78
        v_cmp_u_f32 vcc_lo, v62, v62
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v78, v78, 0x7fc00000, vcc_lo
        v_mov_b32 v62, v78
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0x700, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v79, v63, 16, 1
        v_add3_u32 v79, v63, 0x7fff, v79
        v_and_b32 v79, 0xffff0000, v79
        v_cmp_u_f32 vcc_lo, v63, v63
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v79, v79, 0x7fc00000, vcc_lo
        v_mov_b32 v63, v79
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 8
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0x800, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v80, v64, 16, 1
        v_add3_u32 v80, v64, 0x7fff, v80
        v_and_b32 v80, 0xffff0000, v80
        v_cmp_u_f32 vcc_lo, v64, v64
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v80, v80, 0x7fc00000, vcc_lo
        v_mov_b32 v64, v80
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 9
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0x900, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v81, v65, 16, 1
        v_add3_u32 v81, v65, 0x7fff, v81
        v_and_b32 v81, 0xffff0000, v81
        v_cmp_u_f32 vcc_lo, v65, v65
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v81, v81, 0x7fc00000, vcc_lo
        v_mov_b32 v65, v81
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 10
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0xa00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v82, v66, 16, 1
        v_add3_u32 v82, v66, 0x7fff, v82
        v_and_b32 v82, 0xffff0000, v82
        v_cmp_u_f32 vcc_lo, v66, v66
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v82, v82, 0x7fc00000, vcc_lo
        v_mov_b32 v66, v82
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 11
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0xb00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v83, v67, 16, 1
        v_add3_u32 v83, v67, 0x7fff, v83
        v_and_b32 v83, 0xffff0000, v83
        v_cmp_u_f32 vcc_lo, v67, v67
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v83, v83, 0x7fc00000, vcc_lo
        v_mov_b32 v67, v83
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 12
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0xc00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v84, v68, 16, 1
        v_add3_u32 v84, v68, 0x7fff, v84
        v_and_b32 v84, 0xffff0000, v84
        v_cmp_u_f32 vcc_lo, v68, v68
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v84, v84, 0x7fc00000, vcc_lo
        v_mov_b32 v68, v84
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 13
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0xd00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v85, v69, 16, 1
        v_add3_u32 v85, v69, 0x7fff, v85
        v_and_b32 v85, 0xffff0000, v85
        v_cmp_u_f32 vcc_lo, v69, v69
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v85, v85, 0x7fc00000, vcc_lo
        v_mov_b32 v69, v85
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 14
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0xe00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v86, v70, 16, 1
        v_add3_u32 v86, v70, 0x7fff, v86
        v_and_b32 v86, 0xffff0000, v86
        v_cmp_u_f32 vcc_lo, v70, v70
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v86, v86, 0x7fc00000, vcc_lo
        v_mov_b32 v70, v86
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 15
        s_cbranch_scc1 .Ln_own_round_end
        v_add_u32 v3, 0xf00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_bfe_u32 v87, v71, 16, 1
        v_add3_u32 v87, v71, 0x7fff, v87
        v_and_b32 v87, 0xffff0000, v87
        v_cmp_u_f32 vcc_lo, v71, v71
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v87, v87, 0x7fc00000, vcc_lo
        v_mov_b32 v71, v87
        s_mov_b32 exec_lo, s74
.Ln_own_round_end:
.Ln_own_kept:
        s_bitcmp1_b32 s86, 1
        s_cbranch_scc0 .Ln_received_f32
        s_cmp_le_u32 s75, 0
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0x0, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        s_wait_alu 0xfffe
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v72, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0x100, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v73, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0x200, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v74, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0x300, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v75, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0x400, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v76, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0x500, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v77, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0x600, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v78, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0x700, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v79, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 8
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0x800, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v80, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 9
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0x900, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v81, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 10
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0xa00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v82, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 11
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0xb00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v83, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 12
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0xc00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v84, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 13
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0xd00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v85, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 14
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0xe00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v86, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 15
        s_cbranch_scc1 .Ln_received_bf16_end
        v_add_u32 v3, 0xf00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 1, v21
        global_load_u16 v87, v21, s[84:85]
        s_mov_b32 exec_lo, s74
.Ln_received_bf16_end:
        s_wait_loadcnt 0x0
        s_cmp_le_u32 s75, 0
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0x0, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v72, 16, v72
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0x100, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v73, 16, v73
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0x200, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v74, 16, v74
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0x300, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v75, 16, v75
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0x400, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v76, 16, v76
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0x500, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v77, 16, v77
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0x600, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v78, 16, v78
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0x700, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v79, 16, v79
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 8
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0x800, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v80, 16, v80
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 9
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0x900, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v81, 16, v81
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 10
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0xa00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v82, 16, v82
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 11
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0xb00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v83, 16, v83
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 12
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0xc00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v84, 16, v84
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 13
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0xd00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v85, 16, v85
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 14
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0xe00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v86, 16, v86
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 15
        s_cbranch_scc1 .Ln_received_widened_end
        v_add_u32 v3, 0xf00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_lshlrev_b32 v87, 16, v87
        s_mov_b32 exec_lo, s74
.Ln_received_widened_end:
        s_branch .Ln_received
.Ln_received_f32:
        s_cmp_le_u32 s75, 0
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0x0, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        s_wait_alu 0xfffe
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v72, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0x100, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v73, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0x200, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v74, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0x300, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v75, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0x400, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v76, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0x500, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v77, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0x600, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v78, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0x700, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v79, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 8
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0x800, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v80, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 9
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0x900, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v81, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 10
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0xa00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v82, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 11
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0xb00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v83, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 12
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0xc00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v84, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 13
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0xd00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v85, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 14
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0xe00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v86, v21, s[84:85]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 15
        s_cbranch_scc1 .Ln_received_f32_load_end
        v_add_u32 v3, 0xf00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v21, s38, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v87, v21, s[84:85]
        s_mov_b32 exec_lo, s74
.Ln_received_f32_load_end:
.Ln_received:
        s_wait_loadcnt 0x0
        s_cmp_le_u32 s75, 0
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0x0, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v56, v56, v72
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v56, 0, v56
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0x100, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v57, v57, v73
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v57, 0, v57
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0x200, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v58, v58, v74
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v58, 0, v58
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0x300, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v59, v59, v75
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v59, 0, v59
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0x400, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v60, v60, v76
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v60, 0, v60
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0x500, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v61, v61, v77
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v61, 0, v61
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0x600, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v62, v62, v78
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v62, 0, v62
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0x700, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v63, v63, v79
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v63, 0, v63
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 8
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0x800, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v64, v64, v80
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v64, 0, v64
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 9
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0x900, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v65, v65, v81
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v65, 0, v65
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 10
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0xa00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v66, v66, v82
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v66, 0, v66
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 11
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0xb00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v67, v67, v83
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v67, 0, v67
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 12
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0xc00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v68, v68, v84
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v68, 0, v68
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 13
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0xd00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v69, v69, v85
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v69, 0, v69
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 14
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0xe00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v70, v70, v86
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v70, 0, v70
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 15
        s_cbranch_scc1 .Ln_fold_end
        v_add_u32 v3, 0xf00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_f32 v71, v71, v87
        // the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)
        v_add_f32 v71, 0, v71
        s_mov_b32 exec_lo, s74
.Ln_fold_end:
.Ln_unfolded:
        s_cmp_le_u32 s75, 0
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0x0, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v56
        v_add_f32 v40, v40, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v40, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0x100, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v57
        v_add_f32 v41, v41, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v41, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0x200, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v58
        v_add_f32 v42, v42, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v42, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0x300, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v59
        v_add_f32 v43, v43, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v43, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0x400, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v60
        v_add_f32 v44, v44, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v44, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0x500, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v61
        v_add_f32 v45, v45, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v45, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0x600, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v62
        v_add_f32 v46, v46, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v46, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0x700, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v63
        v_add_f32 v47, v47, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v47, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 8
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0x800, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v64
        v_add_f32 v48, v48, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v48, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 9
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0x900, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v65
        v_add_f32 v49, v49, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v49, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 10
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0xa00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v66
        v_add_f32 v50, v50, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v50, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 11
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0xb00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v67
        v_add_f32 v51, v51, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v51, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 12
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0xc00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v68
        v_add_f32 v52, v52, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v52, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 13
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0xd00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v69
        v_add_f32 v53, v53, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v53, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 14
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0xe00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v70
        v_add_f32 v54, v54, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v54, s[6:7]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 15
        s_cbranch_scc1 .Ln_write_end
        v_add_u32 v3, 0xf00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_mul_f32 v23, v29, v71
        v_add_f32 v55, v55, v23
        v_add_u32 v4, s30, v3
        v_lshlrev_b32 v4, 2, v4
        global_store_dword v4, v55, s[6:7]
        s_mov_b32 exec_lo, s74
.Ln_write_end:
.Ln_square:
        s_wait_loadcnt 0x0
        v_mov_b32 v2, 0
        v_fmac_f32 v2, v40, v40
        v_fmac_f32 v2, v41, v41
        v_fmac_f32 v2, v42, v42
        v_fmac_f32 v2, v43, v43
        v_fmac_f32 v2, v44, v44
        v_fmac_f32 v2, v45, v45
        v_fmac_f32 v2, v46, v46
        v_fmac_f32 v2, v47, v47
        v_fmac_f32 v2, v48, v48
        v_fmac_f32 v2, v49, v49
        v_fmac_f32 v2, v50, v50
        v_fmac_f32 v2, v51, v51
        v_fmac_f32 v2, v52, v52
        v_fmac_f32 v2, v53, v53
        v_fmac_f32 v2, v54, v54
        v_fmac_f32 v2, v55, v55
        // the weights loaded while the workgroup sums
        s_cmp_le_u32 s75, 0
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0x0, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        s_wait_alu 0xfffe
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v56, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0x100, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v57, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0x200, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v58, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0x300, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v59, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0x400, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v60, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0x500, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v61, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0x600, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v62, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0x700, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v63, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 8
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0x800, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v64, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 9
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0x900, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v65, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 10
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0xa00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v66, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 11
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0xb00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v67, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 12
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0xc00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v68, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 13
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0xd00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v69, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 14
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0xe00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v70, v20, s[8:9]
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 15
        s_cbranch_scc1 .Ln_w_load_end
        v_add_u32 v3, 0xf00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v20, s32, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v71, v20, s[8:9]
        s_mov_b32 exec_lo, s74
.Ln_w_load_end:
        v_lshlrev_b32 v6, 2, v0
        ds_store_b32 v6, v2
        s_wait_dscnt 0x0
        v_and_b32 v18, 31, v0
        v_cmp_eq_u32 vcc_lo, 0, v18
        s_and_saveexec_b32 s74, vcc_lo
        v_mov_b32 v8, 0
        ds_load_b128 v[10:13], v6 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v8, v8, v10
        v_add_f32 v8, v8, v11
        v_add_f32 v8, v8, v12
        v_add_f32 v8, v8, v13
        ds_load_b128 v[10:13], v6 offset:16
        s_wait_dscnt 0x0
        v_add_f32 v8, v8, v10
        v_add_f32 v8, v8, v11
        v_add_f32 v8, v8, v12
        v_add_f32 v8, v8, v13
        ds_load_b128 v[10:13], v6 offset:32
        s_wait_dscnt 0x0
        v_add_f32 v8, v8, v10
        v_add_f32 v8, v8, v11
        v_add_f32 v8, v8, v12
        v_add_f32 v8, v8, v13
        ds_load_b128 v[10:13], v6 offset:48
        s_wait_dscnt 0x0
        v_add_f32 v8, v8, v10
        v_add_f32 v8, v8, v11
        v_add_f32 v8, v8, v12
        v_add_f32 v8, v8, v13
        ds_load_b128 v[10:13], v6 offset:64
        s_wait_dscnt 0x0
        v_add_f32 v8, v8, v10
        v_add_f32 v8, v8, v11
        v_add_f32 v8, v8, v12
        v_add_f32 v8, v8, v13
        ds_load_b128 v[10:13], v6 offset:80
        s_wait_dscnt 0x0
        v_add_f32 v8, v8, v10
        v_add_f32 v8, v8, v11
        v_add_f32 v8, v8, v12
        v_add_f32 v8, v8, v13
        ds_load_b128 v[10:13], v6 offset:96
        s_wait_dscnt 0x0
        v_add_f32 v8, v8, v10
        v_add_f32 v8, v8, v11
        v_add_f32 v8, v8, v12
        v_add_f32 v8, v8, v13
        ds_load_b128 v[10:13], v6 offset:112
        s_wait_dscnt 0x0
        v_add_f32 v8, v8, v10
        v_add_f32 v8, v8, v11
        v_add_f32 v8, v8, v12
        v_add_f32 v8, v8, v13
        v_lshrrev_b32 v19, 5, v0
        v_lshlrev_b32 v19, 2, v19
        ds_store_b32 v19, v8 offset:1024
        s_mov_b32 exec_lo, s74
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v19, 0
        ds_load_b128 v[10:13], v19 offset:1024
        ds_load_b128 v[14:17], v19 offset:1040
        s_wait_dscnt 0x0
        v_mov_b32 v8, 0
        v_add_f32 v8, v8, v10
        v_add_f32 v8, v8, v11
        v_add_f32 v8, v8, v12
        v_add_f32 v8, v8, v13
        v_add_f32 v8, v8, v14
        v_add_f32 v8, v8, v15
        v_add_f32 v8, v8, v16
        v_add_f32 v8, v8, v17
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mul_f32 v8, s18, v8
        v_add_f32 v8, s17, v8
        v_sqrt_f32 v8, v8
        s_nop 1
        v_rcp_f32 v8, v8
        s_nop 1
        // the group's scale, by the first lane, where scales are named
        s_cmp_eq_u64 s[28:29], 0
        s_cbranch_scc1 .Ln_unscaled
        v_cmp_eq_u32 vcc_lo, 0, v0
        s_and_saveexec_b32 s43, vcc_lo
        s_mul_i32 s44, s81, s11
        s_wait_alu 0xfffe
        s_add_u32 s44, s44, s83
        s_wait_alu 0xfffe
        s_lshl_b32 s44, s44, 2
        s_wait_alu 0xfffe
        v_mov_b32 v22, s44
        global_store_dword v22, v8, s[28:29]
        s_mov_b32 exec_lo, s43
.Ln_unscaled:
        s_wait_loadcnt 0x0
        s_cmp_le_u32 s75, 0
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0x0, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v40, v8
        v_mul_f32 v5, v5, v56
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed0
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed0:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered0
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered0:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored0
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat0
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored0
.Ln_flat0:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored0
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored0:
.Ln_stored0:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0x100, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v41, v8
        v_mul_f32 v5, v5, v57
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed1
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed1:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered1
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered1:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored1
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat1
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored1
.Ln_flat1:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored1
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored1:
.Ln_stored1:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0x200, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v42, v8
        v_mul_f32 v5, v5, v58
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed2
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed2:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered2
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered2:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored2
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat2
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored2
.Ln_flat2:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored2
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored2:
.Ln_stored2:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0x300, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v43, v8
        v_mul_f32 v5, v5, v59
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed3
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed3:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered3
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered3:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored3
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat3
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored3
.Ln_flat3:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored3
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored3:
.Ln_stored3:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0x400, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v44, v8
        v_mul_f32 v5, v5, v60
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed4
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed4:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered4
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered4:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored4
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat4
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored4
.Ln_flat4:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored4
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored4:
.Ln_stored4:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0x500, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v45, v8
        v_mul_f32 v5, v5, v61
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed5
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed5:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered5
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered5:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored5
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat5
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored5
.Ln_flat5:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored5
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored5:
.Ln_stored5:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0x600, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v46, v8
        v_mul_f32 v5, v5, v62
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed6
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed6:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered6
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered6:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored6
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat6
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored6
.Ln_flat6:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored6
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored6:
.Ln_stored6:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0x700, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v47, v8
        v_mul_f32 v5, v5, v63
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed7
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed7:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered7
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered7:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored7
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat7
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored7
.Ln_flat7:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored7
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored7:
.Ln_stored7:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 8
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0x800, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v48, v8
        v_mul_f32 v5, v5, v64
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed8
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed8:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered8
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered8:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored8
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat8
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored8
.Ln_flat8:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored8
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored8:
.Ln_stored8:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 9
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0x900, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v49, v8
        v_mul_f32 v5, v5, v65
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed9
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed9:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered9
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered9:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored9
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat9
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored9
.Ln_flat9:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored9
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored9:
.Ln_stored9:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 10
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0xa00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v50, v8
        v_mul_f32 v5, v5, v66
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed10
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed10:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered10
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered10:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored10
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat10
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored10
.Ln_flat10:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored10
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored10:
.Ln_stored10:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 11
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0xb00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v51, v8
        v_mul_f32 v5, v5, v67
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed11
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed11:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered11
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered11:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored11
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat11
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored11
.Ln_flat11:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored11
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored11:
.Ln_stored11:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 12
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0xc00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v52, v8
        v_mul_f32 v5, v5, v68
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed12
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed12:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered12
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered12:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored12
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat12
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored12
.Ln_flat12:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored12
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored12:
.Ln_stored12:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 13
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0xd00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v53, v8
        v_mul_f32 v5, v5, v69
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed13
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed13:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered13
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered13:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored13
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat13
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored13
.Ln_flat13:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored13
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored13:
.Ln_stored13:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 14
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0xe00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v54, v8
        v_mul_f32 v5, v5, v70
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed14
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed14:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered14
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered14:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored14
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat14
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored14
.Ln_flat14:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored14
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored14:
.Ln_stored14:
        s_mov_b32 exec_lo, s74
        s_cmp_le_u32 s75, 15
        s_cbranch_scc1 .Ln_scale_end
        v_add_u32 v3, 0xf00, v0
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s74, vcc_lo
        v_add_u32 v22, s31, v3
        v_lshlrev_b32 v22, 2, v22
        v_mul_f32 v5, v55, v8
        v_mul_f32 v5, v5, v71
        // the rows where `out` is named (a norm that stores its scales may name none)
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Ln_unnormed15
        global_store_dword v22, v5, s[4:5]
.Ln_unnormed15:
        // the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in
        // the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        // where it is named, from the same quarter: a read whose products take the half form alone names no rows
        v_mul_f32 v23, 0.25, v5
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Ln_unquartered15
        global_store_dword v22, v23, s[76:77]
.Ln_unquartered15:
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_stored15
        s_cmp_eq_u32 s82, 0
        s_cbranch_scc1 .Ln_flat15
        // the tile: row s81, its column the element less the row's start (s81 * s14), rows s14 wide
        s_mul_i32 s41, s81, s14
        s_wait_alu 0xfffe
        v_subrev_nc_u32 v29, s41, v28
        s_lshr_b32 s42, s81, 4
        s_wait_alu 0xfffe
        s_mul_i32 s42, s42, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 5
        s_and_b32 s80, s81, 15
        s_lshl_b32 s80, s80, 4
        s_wait_alu 0xfffe
        s_add_u32 s42, s42, s80
        v_cvt_f16_f32 v30, v23
        v_lshrrev_b32 v31, 7, v29
        v_lshlrev_b32 v31, 12, v31
        v_bfe_u32 v32, v29, 4, 3
        v_lshl_add_u32 v31, v32, 9, v31
        v_bfe_u32 v32, v29, 3, 1
        v_lshl_add_u32 v31, v32, 8, v31
        v_and_b32 v32, 1, v29
        v_lshlrev_b32 v32, 1, v32
        v_bfe_u32 v33, v29, 1, 1
        v_and_b32 v34, 4, v29
        v_or_b32 v32, v32, v33
        v_or_b32 v32, v32, v34
        v_lshl_add_u32 v31, v32, 1, v31
        s_wait_alu 0xfffe
        v_add_u32 v31, s42, v31
        global_store_short v31, v30, s[78:79]
        s_branch .Ln_stored15
.Ln_flat15:
        s_cmp_eq_u64 s[78:79], 0
        s_cbranch_scc1 .Ln_half_stored15
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[78:79]
.Ln_half_stored15:
.Ln_stored15:
        s_mov_b32 exec_lo, s74
.Ln_scale_end:
        s_wait_alu 0xfffc
        s_setpc_b64 s[102:103]
