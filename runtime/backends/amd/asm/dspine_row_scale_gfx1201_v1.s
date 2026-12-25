// =============================================================================
// File: dspine_row_scale_gfx1201_v1.s
// Description: Project-owned gfx1201 DSpine bridge normalization: one row a workgroup of 256 threads, norm = sqrt(max(sum of squares times the inverse divisor, FLT_MIN)) in a fixed order, the row times scale over (norm + epsilon) written out and the norm kept a row; f32 in and out.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj dspine_row_scale_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] in, s[8:9] norms, s10 width, s11 inverse divisor
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        // s12 epsilon, s13 scale
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // s14 the row, s15 its first byte
        s_mov_b32 s14, ttmp9
        s_mul_i32 s15, s14, s10
        s_lshl_b32 s15, s15, 2
        // v1 this thread's sixteen bytes of every pass, v2 its sum of squares
        v_lshlrev_b32 v1, 4, v0
        v_add_u32 v1, s15, v1
        v_mov_b32 v2, 0
        s_mov_b32 s16, 0
.Lsum:
        s_lshl_b32 s17, s16, 2
        s_wait_alu 0xfffe
        v_add_u32 v3, s17, v1
        global_load_dwordx4 v[4:7], v3, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v2, v4, v4
        v_fmac_f32 v2, v5, v5
        v_fmac_f32 v2, v6, v6
        v_fmac_f32 v2, v7, v7
        s_add_u32 s16, s16, 1024
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s16, s10
        s_cbranch_scc1 .Lsum
        v_lshlrev_b32 v8, 2, v0
        ds_store_b32 v8, v2
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // a[t] + a[t + 128] for t below 128
        v_cmp_gt_u32 vcc_lo, 128, v0
        s_and_saveexec_b32 s18, vcc_lo
        ds_load_b32 v2, v8
        ds_load_b32 v9, v8 offset:512
        s_wait_dscnt 0x0
        v_add_f32 v2, v2, v9
        ds_store_b32 v8, v2
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s18
        s_barrier_signal -1
        s_barrier_wait -1
        // a[t] + a[t + 64] for t below 64
        v_cmp_gt_u32 vcc_lo, 64, v0
        s_and_saveexec_b32 s18, vcc_lo
        ds_load_b32 v2, v8
        ds_load_b32 v9, v8 offset:256
        s_wait_dscnt 0x0
        v_add_f32 v2, v2, v9
        ds_store_b32 v8, v2
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s18
        s_barrier_signal -1
        s_barrier_wait -1
        // a[t] + a[t + 32] for t below 32
        v_cmp_gt_u32 vcc_lo, 32, v0
        s_and_saveexec_b32 s18, vcc_lo
        ds_load_b32 v2, v8
        ds_load_b32 v9, v8 offset:128
        s_wait_dscnt 0x0
        v_add_f32 v2, v2, v9
        ds_store_b32 v8, v2
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s18
        s_barrier_signal -1
        s_barrier_wait -1
        // a[t] + a[t + 16] for t below 16
        v_cmp_gt_u32 vcc_lo, 16, v0
        s_and_saveexec_b32 s18, vcc_lo
        ds_load_b32 v2, v8
        ds_load_b32 v9, v8 offset:64
        s_wait_dscnt 0x0
        v_add_f32 v2, v2, v9
        ds_store_b32 v8, v2
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s18
        s_barrier_signal -1
        s_barrier_wait -1
        // a[t] + a[t + 8] for t below 8
        v_cmp_gt_u32 vcc_lo, 8, v0
        s_and_saveexec_b32 s18, vcc_lo
        ds_load_b32 v2, v8
        ds_load_b32 v9, v8 offset:32
        s_wait_dscnt 0x0
        v_add_f32 v2, v2, v9
        ds_store_b32 v8, v2
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s18
        s_barrier_signal -1
        s_barrier_wait -1
        // a[t] + a[t + 4] for t below 4
        v_cmp_gt_u32 vcc_lo, 4, v0
        s_and_saveexec_b32 s18, vcc_lo
        ds_load_b32 v2, v8
        ds_load_b32 v9, v8 offset:16
        s_wait_dscnt 0x0
        v_add_f32 v2, v2, v9
        ds_store_b32 v8, v2
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s18
        s_barrier_signal -1
        s_barrier_wait -1
        // a[t] + a[t + 2] for t below 2
        v_cmp_gt_u32 vcc_lo, 2, v0
        s_and_saveexec_b32 s18, vcc_lo
        ds_load_b32 v2, v8
        ds_load_b32 v9, v8 offset:8
        s_wait_dscnt 0x0
        v_add_f32 v2, v2, v9
        ds_store_b32 v8, v2
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s18
        s_barrier_signal -1
        s_barrier_wait -1
        // a[t] + a[t + 1] for t below 1
        v_cmp_gt_u32 vcc_lo, 1, v0
        s_and_saveexec_b32 s18, vcc_lo
        ds_load_b32 v2, v8
        ds_load_b32 v9, v8 offset:4
        s_wait_dscnt 0x0
        v_add_f32 v2, v2, v9
        ds_store_b32 v8, v2
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s18
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v9, 0
        ds_load_b32 v2, v9
        s_wait_dscnt 0x0
        // the norm, floored, and the factor every element takes
        v_mul_f32 v2, s11, v2
        v_max_f32 v2, 0x00800000, v2
        v_sqrt_f32 v2, v2
        v_add_f32 v10, s12, v2
        v_rcp_f32 v10, v10
        v_mul_f32 v10, s13, v10
        // thread 0 keeps the norm where the caller asked for it
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lnonorm
        v_cmp_eq_u32 vcc_lo, 0, v0
        s_and_saveexec_b32 s18, vcc_lo
        s_lshl_b32 s19, s14, 2
        v_mov_b32 v11, s19
        global_store_dword v11, v2, s[8:9]
        s_mov_b32 exec_lo, s18
.Lnonorm:
        s_mov_b32 s16, 0
.Lscale:
        s_wait_alu 0xfffe
        s_lshl_b32 s17, s16, 2
        s_wait_alu 0xfffe
        v_add_u32 v3, s17, v1
        global_load_dwordx4 v[4:7], v3, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v4, v10, v4
        v_mul_f32 v5, v10, v5
        v_mul_f32 v6, v10, v6
        v_mul_f32 v7, v10, v7
        global_store_dwordx4 v3, v[4:7], s[4:5]
        s_add_u32 s16, s16, 1024
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s16, s10
        s_cbranch_scc1 .Lscale
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
