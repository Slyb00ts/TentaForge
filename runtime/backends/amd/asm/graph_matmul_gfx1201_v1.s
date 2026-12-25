// =============================================================================
// File: graph_matmul_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph MatMul-9 on ranks 2 to 4, f32, the batch axes broadcast: one output a thread, acc + f32(a * b) from +0 with k ascending, the product and the sum rounded apart, single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_matmul_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] a, s[8:9] b, s10 count, s11/s12/s13 N, s14/s15/s16 M
        // s17/s18/s19 B1, s20 K, s21/s22 a's batch strides, s23/s24 b's
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx8 s[20:27], s[0:1], 0x40
        s_wait_kmcnt 0x0
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s28, ttmp9, 8
        v_add_u32 v1, s28, v0
        v_cmp_gt_u32 vcc_lo, s10, v1
        s_and_saveexec_b32 s29, vcc_lo
        s_cbranch_execz .Ldone
        // v3 = n, v5 = m, v6 = b0, v7 = b1
        v_lshlrev_b32 v2, 1, v1
        v_mul_hi_u32 v2, v2, s12
        v_lshrrev_b32 v2, s13, v2
        v_mul_lo_u32 v3, v2, s11
        v_sub_nc_u32 v3, v1, v3
        v_lshlrev_b32 v4, 1, v2
        v_mul_hi_u32 v4, v4, s15
        v_lshrrev_b32 v4, s16, v4
        v_mul_lo_u32 v5, v4, s14
        v_sub_nc_u32 v5, v2, v5
        v_lshlrev_b32 v6, 1, v4
        v_mul_hi_u32 v6, v6, s18
        v_lshrrev_b32 v6, s19, v6
        v_mul_lo_u32 v7, v6, s17
        v_sub_nc_u32 v7, v4, v7
        // v8 = a's byte offset: b0 * as0 + b1 * as1 + m * K
        v_mul_lo_u32 v8, v6, s21
        v_mul_lo_u32 v11, v7, s22
        v_add_nc_u32 v8, v8, v11
        v_mul_lo_u32 v11, v5, s20
        v_add_nc_u32 v8, v8, v11
        v_lshlrev_b32 v8, 2, v8
        // v9 = b's byte offset: b0 * bs0 + b1 * bs1 + n; s25 = a row of b in bytes
        v_mul_lo_u32 v9, v6, s23
        v_mul_lo_u32 v11, v7, s24
        v_add_nc_u32 v9, v9, v11
        v_add_nc_u32 v9, v9, v3
        v_lshlrev_b32 v9, 2, v9
        s_lshl_b32 s25, s11, 2
        // v10 = the sum from +0; s26 = the k left
        v_mov_b32 v10, 0
        s_mov_b32 s26, s20
.Lbatch:
        s_cmp_lt_u32 s26, 4
        s_cbranch_scc1 .Ltail
        global_load_dword v11, v8, s[6:7] offset:0
        global_load_dword v12, v8, s[6:7] offset:4
        global_load_dword v13, v8, s[6:7] offset:8
        global_load_dword v14, v8, s[6:7] offset:12
        v_mov_b32 v20, v9
        s_wait_alu 0xfffe
        v_add_nc_u32 v21, s25, v20
        v_add_nc_u32 v22, s25, v21
        v_add_nc_u32 v23, s25, v22
        global_load_dword v15, v20, s[8:9]
        global_load_dword v16, v21, s[8:9]
        global_load_dword v17, v22, s[8:9]
        global_load_dword v18, v23, s[8:9]
        v_add_nc_u32 v9, s25, v23
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v19, v11, v15
        v_add_f32 v10, v10, v19
        v_mul_f32 v19, v12, v16
        v_add_f32 v10, v10, v19
        v_mul_f32 v19, v13, v17
        v_add_f32 v10, v10, v19
        v_mul_f32 v19, v14, v18
        v_add_f32 v10, v10, v19
        v_add_nc_u32 v8, 16, v8
        s_sub_u32 s26, s26, 4
        s_branch .Lbatch
.Ltail:
        s_cmp_eq_u32 s26, 0
        s_cbranch_scc1 .Lstore
        global_load_dword v11, v8, s[6:7]
        global_load_dword v15, v9, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v19, v11, v15
        v_add_f32 v10, v10, v19
        v_add_nc_u32 v8, 4, v8
        s_wait_alu 0xfffe
        v_add_nc_u32 v9, s25, v9
        s_sub_u32 s26, s26, 1
        s_branch .Ltail
.Lstore:
        v_lshlrev_b32 v1, 2, v1
        global_store_dword v1, v10, s[4:5]
.Ldone:
        s_endpgm
