// =============================================================================
// File: stream_ple_conv_gfx1201_v1.s
// Description: Project-owned gfx1201 n-gram convolution of Flash-Next (TF-P02-138 F3b): a thread a channel walks the rows in order with its seat's last nine normed rows in registers, the dilated four-tap sum, its SiLU, and the stream's addition; the window read and written back at a seat's edges.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj stream_ple_conv_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] R, s[6:7] u, s[8:9] n, s[10:11] w, s[12:13] history, s[14:15] seats, s16 T, s17 C
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx2 s[16:17], s[0:1], 0x30
        s_wait_kmcnt 0x0
        s_lshl_b32 s18, ttmp9, 8
        v_add_u32 v1, s18, v0
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lc_end
        v_lshlrev_b32 v2, 4, v1
        global_load_dwordx4 v[4:7], v2, s[10:11]
        s_wait_loadcnt 0x0
        s_mov_b32 s19, -1
        s_mov_b32 s20, 0
.Lc_row:
        s_cmp_lt_u32 s20, s16
        s_cbranch_scc0 .Lc_finish
        s_lshl_b32 s21, s20, 2
        s_load_dword s22, s[14:15], s21
        s_wait_kmcnt 0x0
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s22, s19
        s_cbranch_scc1 .Lc_same
        s_cmp_eq_u32 s19, -1
        s_cbranch_scc1 .Lc_load
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 0
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v10, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 1
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v11, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 2
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v12, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 3
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v13, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 4
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v14, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 5
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v15, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 6
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v16, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 7
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v17, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 8
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v18, s[12:13]
.Lc_load:
        s_mul_i32 s23, s22, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 0
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v10, v3, s[12:13]
        s_mul_i32 s23, s22, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 1
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v11, v3, s[12:13]
        s_mul_i32 s23, s22, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 2
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v12, v3, s[12:13]
        s_mul_i32 s23, s22, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 3
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v13, v3, s[12:13]
        s_mul_i32 s23, s22, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 4
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v14, v3, s[12:13]
        s_mul_i32 s23, s22, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 5
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v15, v3, s[12:13]
        s_mul_i32 s23, s22, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 6
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v16, v3, s[12:13]
        s_mul_i32 s23, s22, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 7
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v17, v3, s[12:13]
        s_mul_i32 s23, s22, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 8
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v18, v3, s[12:13]
        s_wait_loadcnt 0x0
        s_mov_b32 s19, s22
.Lc_same:
        s_mul_i32 s24, s20, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s24, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v20, v3, s[8:9]
        global_load_dword v21, v3, s[6:7]
        global_load_dword v22, v3, s[4:5]
        s_wait_loadcnt 0x0
        v_mul_f32 v23, v4, v10
        v_fmac_f32 v23, v5, v13
        v_fmac_f32 v23, v6, v16
        v_fmac_f32 v23, v7, v20
        v_mul_f32 v25, 0xbfb8aa3b, v23
        v_exp_f32 v25, v25
        s_nop 1
        v_add_f32 v25, 1.0, v25
        v_rcp_f32 v26, v25
        s_nop 1
        v_mul_f32 v24, v23, v26
        v_add_f32 v24, v21, v24
        v_add_f32 v22, v22, v24
        global_store_dword v3, v22, s[4:5]
        v_mov_b32 v10, v11
        v_mov_b32 v11, v12
        v_mov_b32 v12, v13
        v_mov_b32 v13, v14
        v_mov_b32 v14, v15
        v_mov_b32 v15, v16
        v_mov_b32 v16, v17
        v_mov_b32 v17, v18
        v_mov_b32 v18, v20
        s_add_u32 s20, s20, 1
        s_branch .Lc_row
.Lc_finish:
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s19, -1
        s_cbranch_scc1 .Lc_end
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 0
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v10, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 1
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v11, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 2
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v12, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 3
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v13, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 4
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v14, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 5
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v15, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 6
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v16, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 7
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v17, s[12:13]
        s_mul_i32 s23, s19, 9
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 8
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s17
        s_wait_alu 0xfffe
        v_add_u32 v3, s23, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v18, s[12:13]
        s_wait_storecnt 0x0
.Lc_end:
        s_endpgm
