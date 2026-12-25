// =============================================================================
// File: q6_gemv_gfx1201_v4.s
// Description: Accepted gfx1201 Q6_K GEMV taking Q8_1 activations, giving each lane one 32-element pair of sub-blocks, and folding an optional residual term into the row store.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q6_gemv_gfx1201_v3.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[24:25], s[0:1], 0x20
        s_waitcnt lgkmcnt(0)
        v_mov_b32 v40, ttmp9
        v_lshlrev_b32 v40, 3, v40
        v_lshrrev_b32 v33, 5, v0
        v_add_u32 v40, v40, v33
        v_and_b32 v46, 31, v0
        v_lshrrev_b32 v33, 3, v46
        v_and_b32 v34, 7, v46
        v_lshrrev_b32 v35, 2, v34
        v_and_b32 v36, 3, v34
        v_lshrrev_b32 v41, 1, v36
        v_lshlrev_b32 v41, 2, v41
        v_lshlrev_b32 v42, 1, v36
        s_mov_b32 s16, 840
        s_mov_b32 s17, 1152
        s_mov_b32 s18, 0x0f0f0f0f
        s_mov_b32 s19, 0x03030303
        s_mov_b32 s20, 0x01010101
        s_mov_b32 s21, 0xc2000000
        v_mul_lo_u32 v37, s11, v40
        v_mul_u32_u24 v38, 210, v33
        v_add_u32 v37, v37, v38
        v_lshlrev_b32 v38, 6, v35
        v_and_b32 v39, 1, v36
        v_lshlrev_b32 v39, 5, v39
        v_add_u32 v38, v38, v39
        v_add_u32 v3, v37, v38
        v_lshlrev_b32 v38, 5, v35
        v_add_u32 v4, v37, v38
        v_add_u32 v4, 128, v4
        v_lshlrev_b32 v38, 3, v35
        v_lshlrev_b32 v39, 1, v36
        v_add_u32 v38, v38, v39
        v_add_u32 v5, v37, v38
        v_add_u32 v5, 0xc0, v5
        v_add_u32 v1, 0xd0, v37
        v_lshlrev_b32 v38, 5, v46
        v_lshlrev_b32 v39, 2, v46
        v_add_u32 v2, v38, v39
        v_mov_b32 v45, 0
        s_mov_b32 s12, 0
.Lblock:
        global_load_dwordx4 v[6:9], v3, s[6:7]
        global_load_dwordx4 v[10:13], v3, s[6:7] offset:16
        global_load_dwordx4 v[14:17], v4, s[6:7]
        global_load_dwordx4 v[18:21], v4, s[6:7] offset:16
        global_load_ushort v32, v5, s[6:7]
        global_load_ushort v31, v1, s[6:7]
        global_load_dword v30, v2, s[8:9]
        global_load_dword v22, v2, s[8:9] offset:4
        global_load_dword v23, v2, s[8:9] offset:8
        global_load_dword v24, v2, s[8:9] offset:12
        global_load_dword v25, v2, s[8:9] offset:16
        global_load_dword v26, v2, s[8:9] offset:20
        global_load_dword v27, v2, s[8:9] offset:24
        global_load_dword v28, v2, s[8:9] offset:28
        global_load_dword v29, v2, s[8:9] offset:32
        v_add_u32 v3, s16, v3
        v_add_u32 v4, s16, v4
        v_add_u32 v5, s16, v5
        v_add_u32 v1, s16, v1
        v_add_u32 v2, s17, v2
        s_waitcnt vmcnt(0)
        v_lshrrev_b32 v37, v41, v6
        v_lshrrev_b32 v38, v42, v14
        v_and_b32 v38, s19, v38
        v_lshlrev_b32 v38, 4, v38
        v_and_or_b32 v6, v37, s18, v38
        v_lshrrev_b32 v37, v41, v7
        v_lshrrev_b32 v38, v42, v15
        v_and_b32 v38, s19, v38
        v_lshlrev_b32 v38, 4, v38
        v_and_or_b32 v7, v37, s18, v38
        v_lshrrev_b32 v37, v41, v8
        v_lshrrev_b32 v38, v42, v16
        v_and_b32 v38, s19, v38
        v_lshlrev_b32 v38, 4, v38
        v_and_or_b32 v8, v37, s18, v38
        v_lshrrev_b32 v37, v41, v9
        v_lshrrev_b32 v38, v42, v17
        v_and_b32 v38, s19, v38
        v_lshlrev_b32 v38, 4, v38
        v_and_or_b32 v9, v37, s18, v38
        v_lshrrev_b32 v37, v41, v10
        v_lshrrev_b32 v38, v42, v18
        v_and_b32 v38, s19, v38
        v_lshlrev_b32 v38, 4, v38
        v_and_or_b32 v10, v37, s18, v38
        v_lshrrev_b32 v37, v41, v11
        v_lshrrev_b32 v38, v42, v19
        v_and_b32 v38, s19, v38
        v_lshlrev_b32 v38, 4, v38
        v_and_or_b32 v11, v37, s18, v38
        v_lshrrev_b32 v37, v41, v12
        v_lshrrev_b32 v38, v42, v20
        v_and_b32 v38, s19, v38
        v_lshlrev_b32 v38, 4, v38
        v_and_or_b32 v12, v37, s18, v38
        v_lshrrev_b32 v37, v41, v13
        v_lshrrev_b32 v38, v42, v21
        v_and_b32 v38, s19, v38
        v_lshlrev_b32 v38, 4, v38
        v_and_or_b32 v13, v37, s18, v38
        v_bfe_i32 v34, v32, 0, 8
        v_bfe_i32 v35, v32, 8, 8
        v_cvt_f32_i32 v34, v34
        v_cvt_f32_i32 v35, v35
        v_cvt_f32_f16 v36, v31
        v_dot4_i32_iu8 v43, v6, v22, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v43, v7, v23, v43 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v43, v8, v24, v43 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v43, v9, v25, v43 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v44, v10, v26, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v44, v11, v27, v44 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v44, v12, v28, v44 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v44, v13, v29, v44 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v47, s20, v22, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v47, s20, v23, v47 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v47, s20, v24, v47 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v47, s20, v25, v47 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v48, s20, v26, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v48, s20, v27, v48 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v48, s20, v28, v48 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v48, s20, v29, v48 neg_lo:[1,1,0]
        v_cvt_f32_i32 v43, v43
        v_cvt_f32_i32 v44, v44
        v_cvt_f32_i32 v47, v47
        v_cvt_f32_i32 v48, v48
        v_fma_f32 v49, s21, v47, v43
        v_fma_f32 v50, s21, v48, v44
        v_mul_f32 v49, v49, v34
        v_fma_f32 v49, v50, v35, v49
        v_mul_f32 v49, v49, v36
        v_fma_f32 v45, v49, v30, v45
        s_add_u32 s12, s12, 4
        s_cmp_lt_u32 s12, s10
        s_cbranch_scc1 .Lblock
        v_add_f32 v45, v45, v45 row_shr:1 bound_ctrl:0
        v_add_f32 v45, v45, v45 row_shr:2 bound_ctrl:0
        v_add_f32 v45, v45, v45 row_shr:4 bound_ctrl:0
        v_add_f32 v45, v45, v45 row_shr:8 bound_ctrl:0
        v_readlane_b32 s14, v45, 15
        v_mov_b32 v28, s14
        v_add_f32 v45, v45, v28
        v_cmp_eq_u32_e32 vcc_lo, 31, v46
        s_and_saveexec_b32 s15, vcc_lo
        v_lshlrev_b32 v24, 2, v40
        s_cmp_lg_u64 s[24:25], 0
        s_cbranch_scc0 .Lstore
        global_load_dword v25, v24, s[24:25]
        s_waitcnt vmcnt(0)
        v_add_f32 v45, v45, v25
.Lstore:
        global_store_dword v24, v45, s[4:5]
        s_waitcnt vmcnt(0)
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s15
        s_endpgm
