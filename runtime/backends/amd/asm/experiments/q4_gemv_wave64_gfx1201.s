// =============================================================================
// File: q4_gemv_wave64_gfx1201.s
// Description: Experimental gfx1201 wave64 Q4_K GEMV derived from the RADV subgroup-64 schedule.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_gemv_wave64_gfx1201.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_waitcnt lgkmcnt(0)
        v_mov_b32 v40, ttmp9
        v_mov_b32 v46, v0
        v_lshrrev_b32 v28, 4, v46
        v_and_b32 v29, 15, v46
        v_lshrrev_b32 v30, 2, v29
        v_and_b32 v31, 3, v29
        v_lshrrev_b32 v32, 1, v30
        v_and_b32 v33, 1, v30
        v_lshlrev_b32 v34, 3, v31
        v_lshlrev_b32 v35, 2, v33
        v_add_u32 v34, v34, v35
        v_lshlrev_b32 v35, 5, v32
        v_add_u32 v35, v35, v34
        v_mov_b32 v45, 0
        s_mov_b32 s12, 0
.Lblock:
        v_mov_b32 v17, s12
        v_add_u32 v17, v17, v28
        v_mul_lo_u32 v18, s11, v40
        v_lshlrev_b32 v19, 7, v17
        v_lshlrev_b32 v16, 4, v17
        v_add_u32 v19, v19, v16
        v_add_u32 v3, v18, v19
        global_load_dwordx4 v[6:9], v3, s[6:7]
        v_add_u32 v1, 16, v3
        v_add_u32 v1, v1, v35
        global_load_dword v10, v1, s[6:7]
        v_add_u32 v1, 64, v1
        global_load_dword v11, v1, s[6:7]
        v_lshlrev_b32 v1, 8, v17
        v_lshlrev_b32 v2, 5, v17
        v_add_u32 v1, v1, v2
        v_lshlrev_b32 v2, 6, v32
        v_lshlrev_b32 v4, 3, v32
        v_add_u32 v2, v2, v4
        v_add_u32 v1, v1, v2
        global_load_dword v24, v1, s[8:9]
        v_add_u32 v2, 36, v1
        global_load_dword v25, v2, s[8:9]
        v_add_u32 v2, 144, v1
        global_load_dword v26, v2, s[8:9]
        v_add_u32 v2, 180, v1
        global_load_dword v27, v2, s[8:9]
        v_add_u32 v1, 4, v1
        v_add_u32 v1, v1, v34
        global_load_dword v20, v1, s[8:9]
        v_add_u32 v2, 36, v1
        global_load_dword v21, v2, s[8:9]
        v_add_u32 v2, 144, v1
        global_load_dword v22, v2, s[8:9]
        v_add_u32 v2, 180, v1
        global_load_dword v23, v2, s[8:9]
        s_waitcnt vmcnt(0)
        v_lshrrev_b32 v13, 16, v6
        v_cvt_f32_f16 v12, v6
        v_cvt_f32_f16 v13, v13
        v_lshlrev_b32 v1, 4, v32
        v_lshrrev_b32 v7, v1, v7
        v_lshrrev_b32 v8, v1, v8
        v_lshrrev_b32 v9, v1, v9
        v_and_b32 v7, 0xffff, v7
        v_and_b32 v8, 0xffff, v8
        v_and_b32 v9, 0xffff, v9
        v_lshlrev_b32 v16, 16, v8
        v_or_b32 v14, v16, v7
        v_and_b32 v16, 0xc0c0c0c0, v14
        v_lshrrev_b32 v16, 2, v16
        v_and_b32 v14, 0x3f3f3f3f, v14
        v_lshlrev_b32 v15, 12, v9
        v_or_b32 v15, v15, v9
        v_and_b32 v15, 0x0f0f0f0f, v15
        v_or_b32 v15, v15, v16
        v_and_b32 v36, 0x0f0f0f0f, v10
        v_lshrrev_b32 v37, 4, v10
        v_and_b32 v37, 0x0f0f0f0f, v37
        v_and_b32 v38, 0x0f0f0f0f, v11
        v_lshrrev_b32 v39, 4, v11
        v_and_b32 v39, 0x0f0f0f0f, v39
        v_dot4_i32_iu8 v43, v36, v20, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v44, 0x01010101, v20, 0 neg_lo:[1,1,0]
        v_cvt_f32_i32 v43, v43
        v_cvt_f32_i32 v44, v44
        v_cvt_f32_ubyte0 v41, v14
        v_cvt_f32_ubyte2 v42, v14
        v_mul_f32 v47, v12, v41
        v_mul_f32 v16, v13, v42
        v_mul_f32 v47, v47, v43
        v_fma_f32 v47, -v16, v44, v47
        v_fma_f32 v45, v47, v24, v45
        v_dot4_i32_iu8 v43, v37, v21, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v44, 0x01010101, v21, 0 neg_lo:[1,1,0]
        v_cvt_f32_i32 v43, v43
        v_cvt_f32_i32 v44, v44
        v_cvt_f32_ubyte1 v41, v14
        v_cvt_f32_ubyte3 v42, v14
        v_mul_f32 v47, v12, v41
        v_mul_f32 v16, v13, v42
        v_mul_f32 v47, v47, v43
        v_fma_f32 v47, -v16, v44, v47
        v_fma_f32 v45, v47, v25, v45
        v_dot4_i32_iu8 v43, v38, v22, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v44, 0x01010101, v22, 0 neg_lo:[1,1,0]
        v_cvt_f32_i32 v43, v43
        v_cvt_f32_i32 v44, v44
        v_cvt_f32_ubyte0 v41, v15
        v_cvt_f32_ubyte2 v42, v15
        v_mul_f32 v47, v12, v41
        v_mul_f32 v16, v13, v42
        v_mul_f32 v47, v47, v43
        v_fma_f32 v47, -v16, v44, v47
        v_fma_f32 v45, v47, v26, v45
        v_dot4_i32_iu8 v43, v39, v23, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v44, 0x01010101, v23, 0 neg_lo:[1,1,0]
        v_cvt_f32_i32 v43, v43
        v_cvt_f32_i32 v44, v44
        v_cvt_f32_ubyte1 v41, v15
        v_cvt_f32_ubyte3 v42, v15
        v_mul_f32 v47, v12, v41
        v_mul_f32 v16, v13, v42
        v_mul_f32 v47, v47, v43
        v_fma_f32 v47, -v16, v44, v47
        v_fma_f32 v45, v47, v27, v45
        s_add_u32 s12, s12, 4
        s_cmp_lt_u32 s12, s10
        s_cbranch_scc1 .Lblock
        v_add_f32 v45, v45, v45 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf fi:1
        v_add_f32 v45, v45, v45 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf fi:1
        v_add_f32 v45, v45, v45 row_half_mirror row_mask:0xf bank_mask:0xf fi:1
        v_add_f32 v45, v45, v45 row_mirror row_mask:0xf bank_mask:0xf fi:1
        v_permlanex16_b32 v47, v45, 0, 0
        v_add_f32 v45, v45, v47
        v_readlane_b32 s14, v45, 0
        v_add_f32 v45, s14, v45
        v_cmp_eq_u32_e32 vcc_lo, 63, v46
        s_and_saveexec_b32 s15, vcc_lo
        v_lshlrev_b32 v24, 2, v40
        global_store_dword v24, v45, s[4:5]
        s_waitcnt vmcnt(0)
        s_mov_b32 exec_lo, s15
        s_endpgm
