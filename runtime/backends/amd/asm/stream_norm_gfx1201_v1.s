// =============================================================================
// File: stream_norm_gfx1201_v1.s
// Description: Project-owned gfx1201 grouped root-mean-square norm (Flash-Next stream engine, TF-P02-138 F3b): one workgroup a row and group, each thread's squares in ascending element order, each wave's lanes added in lane order and the eight wave sums in wave order, then x * (1 / sqrt(sum / n + eps)) * w; a row's bits are its own.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj stream_norm_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] in, s[8:9] w, s10 group, s11 groups, s12 in row stride,
        // s13 in group stride, s14 out row stride, s15 out group stride, s16 weight groups,
        // s17 eps, s18 1 / group, s19 the magic of groups
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        // s[32:33] the quarter rows or zero, s[34:35] their half form or zero
        s_load_dwordx4 s[32:35], s[0:1], 0x40
        // the write fused before the norm (zero `y`: none): s[36:37] y, s[38:39] the write's inputs, s40 y's row
        // stride, s41 the inputs' row stride, s42 the branches' first input, s43 the slices, s44 their stride
        s_load_dwordx8 s[36:43], s[0:1], 0x50
        s_load_dword s44, s[0:1], 0x70
        // s50 the slices `y` is summed over (zero or one: none), s51 the elements between two
        s_load_dwordx2 s[50:51], s[0:1], 0x74
        s_wait_kmcnt 0x0
        s_mov_b32 s20, ttmp9
        s_mul_hi_u32 s21, s20, s19
        s_mul_i32 s22, s21, s11
        s_sub_u32 s22, s20, s22
        s_cmp_ge_u32 s22, s11
        s_cbranch_scc0 .Ln_split
        s_add_u32 s21, s21, 1
        s_sub_u32 s22, s22, s11
.Ln_split:
        s_mul_i32 s23, s21, s12
        s_mul_i32 s24, s22, s13
        s_add_u32 s23, s23, s24
        s_mul_i32 s24, s21, s14
        s_mul_i32 s25, s22, s15
        s_add_u32 s24, s24, s25
        s_cmp_eq_u32 s16, 1
        s_cselect_b32 s25, 0, s22
        s_mul_i32 s25, s25, s10
        s_add_u32 s26, s10, 255
        s_lshr_b32 s26, s26, 8
        // the fused write's gate of this group's branch: 2 sigmoid(v), v the slices' ascending sum
        s_cmp_eq_u64 s[36:37], 0
        s_cbranch_scc1 .Ln_unwritten
        s_mul_i32 s45, s21, s41
        s_add_u32 s45, s45, s42
        s_add_u32 s45, s45, s22
        s_lshl_b32 s45, s45, 2
        s_load_dword s46, s[38:39], s45
        s_wait_kmcnt 0x0
        v_mov_b32 v20, s46
        s_lshl_b32 s47, s44, 2
        s_mov_b32 s48, 1
.Ln_write_slices:
        s_cmp_lt_u32 s48, s43
        s_cbranch_scc0 .Ln_write_summed
        s_add_u32 s45, s45, s47
        s_load_dword s46, s[38:39], s45
        s_wait_kmcnt 0x0
        v_add_f32 v20, s46, v20
        s_add_u32 s48, s48, 1
        s_branch .Ln_write_slices
.Ln_write_summed:
        v_mul_f32 v21, 0xbfb8aa3b, v20
        v_exp_f32 v21, v21
        s_nop 1
        v_add_f32 v21, 1.0, v21
        v_rcp_f32 v29, v21
        s_nop 1
        v_add_f32 v29, v29, v29
        s_mul_i32 s49, s21, s40
.Ln_unwritten:
        v_mov_b32 v2, 0
        v_mov_b32 v3, v0
        s_mov_b32 s27, 0
.Ln_square:
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s28, vcc_lo
        v_add_u32 v4, s23, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v5, v4, s[6:7]
        s_wait_loadcnt 0x0
        // the write, `x = x + 2 sigmoid(v) y`, stored back into the stream before it is squared
        s_cmp_eq_u64 s[36:37], 0
        s_cbranch_scc1 .Ln_square_plain
        v_add_u32 v21, s49, v3
        v_lshlrev_b32 v21, 2, v21
        global_load_dword v22, v21, s[36:37]
        s_wait_loadcnt 0x0
        // `y`'s slices, added in ascending order
        s_lshl_b32 s53, s51, 2
        s_mov_b32 s52, 1
        v_mov_b32 v24, v21
.Ln_y_slices:
        s_cmp_lt_u32 s52, s50
        s_cbranch_scc0 .Ln_y_summed
        v_add_u32 v24, s53, v24
        global_load_dword v25, v24, s[36:37]
        s_wait_loadcnt 0x0
        v_add_f32 v22, v22, v25
        s_add_u32 s52, s52, 1
        s_branch .Ln_y_slices
.Ln_y_summed:
        v_mul_f32 v23, v29, v22
        v_add_f32 v5, v5, v23
        global_store_dword v4, v5, s[6:7]
.Ln_square_plain:
        v_fmac_f32 v2, v5, v5
        s_mov_b32 exec_lo, s28
        v_add_u32 v3, 256, v3
        s_add_u32 s27, s27, 1
        s_cmp_lt_u32 s27, s26
        s_cbranch_scc1 .Ln_square
        v_lshlrev_b32 v6, 2, v0
        ds_store_b32 v6, v2
        s_wait_dscnt 0x0
        v_and_b32 v18, 31, v0
        v_cmp_eq_u32 vcc_lo, 0, v18
        s_and_saveexec_b32 s28, vcc_lo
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
        s_mov_b32 exec_lo, s28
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
        // the written rows are read back below: every store of this thread retired first
        s_wait_storecnt 0x0
        v_mov_b32 v3, v0
        s_mov_b32 s27, 0
.Ln_scale:
        v_cmp_gt_u32 vcc_lo, s10, v3
        s_and_saveexec_b32 s28, vcc_lo
        v_add_u32 v4, s23, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v5, v4, s[6:7]
        v_add_u32 v20, s25, v3
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v21, v20, s[8:9]
        v_add_u32 v22, s24, v3
        v_lshlrev_b32 v22, 2, v22
        s_wait_loadcnt 0x0
        v_mul_f32 v5, v5, v8
        v_mul_f32 v5, v5, v21
        global_store_dword v22, v5, s[4:5]
        // the quarter rows, out * 0.25 exactly, at out's place; then their half form in the single-token
        // products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Ln_stored
        v_mul_f32 v23, 0.25, v5
        global_store_dword v22, v23, s[32:33]
        v_lshrrev_b32 v28, 2, v22
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Ln_half_stored
        v_cvt_f16_f32 v24, v23
        v_and_b32 v25, 1, v28
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v28, 1, 1
        v_and_b32 v27, -4, v28
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[34:35]
.Ln_half_stored:
.Ln_stored:
        s_mov_b32 exec_lo, s28
        v_add_u32 v3, 256, v3
        s_add_u32 s27, s27, 1
        s_cmp_lt_u32 s27, s26
        s_cbranch_scc1 .Ln_scale
        s_endpgm
