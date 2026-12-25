// =============================================================================
// File: stream_ple_gate_gfx1201_v1.s
// Description: Project-owned gfx1201 n-gram gate of Flash-Next (TF-P02-138 F3b): one workgroup a row, each branch's dot of the normed key and the normed stream summed in a fixed order, the signed square root, the sigmoid, and the value scaled into the branch.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj stream_ple_gate_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] u, s[6:7] K, s[8:9] Q, s[10:11] v, s12 H, s13 branches, s14 1/sqrt(H), s15 floor
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_wait_kmcnt 0x0
        s_mov_b32 s16, ttmp9
        s_mul_i32 s24, s16, s12
        s_mul_i32 s18, s24, s13
        s_add_u32 s19, s12, 255
        s_lshr_b32 s19, s19, 8
        v_lshlrev_b32 v6, 2, v0
        s_mov_b32 s20, 0
.Lg_branch:
        s_mul_i32 s21, s20, s12
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, s18
        v_mov_b32 v2, 0
        v_mov_b32 v3, v0
        s_mov_b32 s22, 0
.Lg_dot:
        v_cmp_gt_u32 vcc_lo, s12, v3
        s_and_saveexec_b32 s23, vcc_lo
        s_wait_alu 0xfffe
        v_add_u32 v4, s21, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v5, v4, s[6:7]
        global_load_dword v7, v4, s[8:9]
        s_wait_loadcnt 0x0
        v_fmac_f32 v2, v5, v7
        s_mov_b32 exec_lo, s23
        v_add_u32 v3, 256, v3
        s_add_u32 s22, s22, 1
        s_cmp_lt_u32 s22, s19
        s_cbranch_scc1 .Lg_dot
        ds_store_b32 v6, v2
        s_wait_dscnt 0x0
        v_and_b32 v18, 31, v0
        v_cmp_eq_u32 vcc_lo, 0, v18
        s_and_saveexec_b32 s23, vcc_lo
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
        s_mov_b32 exec_lo, s23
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
        v_mul_f32 v8, s14, v8
        v_and_b32 v20, 0x7fffffff, v8
        v_max_f32 v20, s15, v20
        v_sqrt_f32 v20, v20
        s_nop 1
        v_and_b32 v21, 0x80000000, v8
        v_or_b32 v20, v21, v20
        v_cmp_eq_f32 vcc_lo, 0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v20, v20, 0, vcc_lo
        v_cmp_u_f32 vcc_lo, v8, v8
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v20, v20, v8, vcc_lo
        v_mul_f32 v23, 0xbfb8aa3b, v20
        v_exp_f32 v23, v23
        s_nop 1
        v_add_f32 v23, 1.0, v23
        v_rcp_f32 v22, v23
        s_nop 1
        v_mov_b32 v3, v0
        s_mov_b32 s22, 0
.Lg_scale:
        v_cmp_gt_u32 vcc_lo, s12, v3
        s_and_saveexec_b32 s23, vcc_lo
        v_add_u32 v4, s24, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v5, v4, s[10:11]
        v_add_u32 v4, s21, v3
        v_lshlrev_b32 v4, 2, v4
        s_wait_loadcnt 0x0
        v_mul_f32 v5, v22, v5
        global_store_dword v4, v5, s[4:5]
        s_mov_b32 exec_lo, s23
        v_add_u32 v3, 256, v3
        s_add_u32 s22, s22, 1
        s_cmp_lt_u32 s22, s19
        s_cbranch_scc1 .Lg_scale
        s_add_u32 s20, s20, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s20, s13
        s_cbranch_scc1 .Lg_branch
        s_endpgm
