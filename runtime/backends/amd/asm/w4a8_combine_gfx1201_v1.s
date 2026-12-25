// =============================================================================
// File: w4a8_combine_gfx1201_v1.s
// Description: Project-owned gfx1201 W4A8 expert combine (ADR-0050 amendment of 2026-11-12 §8.1-8.2, TF-P02-138 F3a): one thread an element, A = +0 then A = f32(A + f32(w * y)) over a row's expert outputs in the order given (ascending expert), then P = f32(A + f32(G * h)) when a shared expert's row is given, a NaN canonical; denormals kept, nothing fused.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj w4a8_combine_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] P, s[6:7] y, s[8:9] routes, s[10:11] weights, s[12:13] shared rows,
        // s14 H, s15 ceil(H / 256), s16 its magic
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dword s16, s[0:1], 0x30
        s_wait_kmcnt 0x0
        s_mov_b32 s17, ttmp9
        s_mul_hi_u32 s18, s17, s16
        s_mul_i32 s19, s18, s15
        s_sub_u32 s19, s17, s19
        s_cmp_ge_u32 s19, s15
        s_cbranch_scc0 .Lc_split
        s_add_u32 s18, s18, 1
        s_sub_u32 s19, s19, s15
.Lc_split:
        s_lshl_b32 s19, s19, 8
        v_add_nc_u32 v1, s19, v0
        v_cmp_gt_u32 vcc_lo, s14, v1
        s_and_saveexec_b32 s20, vcc_lo
        s_cbranch_execz .Lc_end
        s_lshl_b32 s21, s18, 6
        s_load_dwordx16 s[24:39], s[8:9], s21
        s_load_dwordx16 s[40:55], s[10:11], s21
        s_wait_kmcnt 0x0
        // every named output's element, then the sum in order
        s_cmp_ge_u32 0, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s25, s14
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v4, v3, s[6:7]
        s_cmp_ge_u32 1, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s26, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v5, v3, s[6:7]
        s_cmp_ge_u32 2, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s27, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v6, v3, s[6:7]
        s_cmp_ge_u32 3, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s28, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v7, v3, s[6:7]
        s_cmp_ge_u32 4, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s29, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v8, v3, s[6:7]
        s_cmp_ge_u32 5, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s30, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v9, v3, s[6:7]
        s_cmp_ge_u32 6, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s31, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v10, v3, s[6:7]
        s_cmp_ge_u32 7, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s32, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v11, v3, s[6:7]
        s_cmp_ge_u32 8, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s33, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v12, v3, s[6:7]
        s_cmp_ge_u32 9, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s34, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v13, v3, s[6:7]
        s_cmp_ge_u32 10, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s35, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v14, v3, s[6:7]
        s_cmp_ge_u32 11, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s36, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v15, v3, s[6:7]
        s_cmp_ge_u32 12, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s37, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v16, v3, s[6:7]
        s_cmp_ge_u32 13, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s38, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v17, v3, s[6:7]
        s_cmp_ge_u32 14, s24
        s_cbranch_scc1 .Lc_loaded
        s_mul_i32 s22, s39, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v18, v3, s[6:7]
.Lc_loaded:
        s_wait_loadcnt 0x0
        v_mov_b32 v2, 0
        s_cmp_ge_u32 0, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v4, s41, v4
        v_add_f32 v2, v2, v4
        s_cmp_ge_u32 1, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v5, s42, v5
        v_add_f32 v2, v2, v5
        s_cmp_ge_u32 2, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v6, s43, v6
        v_add_f32 v2, v2, v6
        s_cmp_ge_u32 3, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v7, s44, v7
        v_add_f32 v2, v2, v7
        s_cmp_ge_u32 4, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v8, s45, v8
        v_add_f32 v2, v2, v8
        s_cmp_ge_u32 5, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v9, s46, v9
        v_add_f32 v2, v2, v9
        s_cmp_ge_u32 6, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v10, s47, v10
        v_add_f32 v2, v2, v10
        s_cmp_ge_u32 7, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v11, s48, v11
        v_add_f32 v2, v2, v11
        s_cmp_ge_u32 8, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v12, s49, v12
        v_add_f32 v2, v2, v12
        s_cmp_ge_u32 9, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v13, s50, v13
        v_add_f32 v2, v2, v13
        s_cmp_ge_u32 10, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v14, s51, v14
        v_add_f32 v2, v2, v14
        s_cmp_ge_u32 11, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v15, s52, v15
        v_add_f32 v2, v2, v15
        s_cmp_ge_u32 12, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v16, s53, v16
        v_add_f32 v2, v2, v16
        s_cmp_ge_u32 13, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v17, s54, v17
        v_add_f32 v2, v2, v17
        s_cmp_ge_u32 14, s24
        s_cbranch_scc1 .Lc_summed
        v_mul_f32 v18, s55, v18
        v_add_f32 v2, v2, v18
.Lc_summed:
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lc_alone
        s_mul_i32 s22, s18, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v20, v3, s[12:13]
        s_wait_loadcnt 0x0
        v_mul_f32 v20, s40, v20
        v_add_f32 v2, v2, v20
.Lc_alone:
        v_cmp_u_f32 vcc_lo, v2, v2
        v_cndmask_b32_e64 v2, v2, 0x7fc00000, vcc_lo
        s_mul_i32 s22, s18, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s22, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v2, s[4:5]
.Lc_end:
        s_endpgm
