// =============================================================================
// File: head_norm_rotary_rows_gfx1201_v1.s
// Description: Project-owned gfx1201 root-mean-square norm of a head of 128 elements and the neox rotary of all of it at the row's own position read from a table, one wave a head row, with every arithmetic step in the order the separate norm and rotary programs take, so the answer is theirs bit for bit.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj head_norm_rotary_rows_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        // s[20:21] each row's position
        s_load_dwordx2 s[20:21], s[0:1], 0x30
        s_wait_kmcnt 0x0
        s_mov_b32 s16, ttmp9
        // this lane's four elements: the head row is the workgroup, a lane holds four
        v_lshlrev_b32 v1, 2, v0
        s_lshl_b32 s17, s16, 7
        v_add_u32 v4, s17, v1
        v_lshlrev_b32 v4, 2, v4
        v_lshlrev_b32 v15, 2, v1
        global_load_dwordx4 v[16:19], v4, s[6:7]
        global_load_dwordx4 v[20:23], v15, s[8:9]
        v_mov_b32 v2, 0
        s_wait_loadcnt 0x0
        v_fmac_f32 v2, v16, v16
        v_fmac_f32 v2, v17, v17
        v_fmac_f32 v2, v18, v18
        v_fmac_f32 v2, v19, v19
        // across the wave, exactly as the shared norm sums its first wave
        v_add_f32 v2, v2, v2 row_shr:1 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:2 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:4 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:8 bound_ctrl:0
        v_readlane_b32 s18, v2, 15
        v_mov_b32 v6, s18
        v_add_f32 v2, v2, v6
        v_readlane_b32 s18, v2, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v12, s18
        v_mul_f32 v12, s13, v12
        v_add_f32 v12, s12, v12
        v_sqrt_f32 v12, v12
        v_rcp_f32 v14, v12
        v_mul_f32 v16, v14, v16
        v_mul_f32 v16, v20, v16
        v_mul_f32 v17, v14, v17
        v_mul_f32 v17, v21, v17
        v_mul_f32 v18, v14, v18
        v_mul_f32 v18, v22, v18
        v_mul_f32 v19, v14, v19
        v_mul_f32 v19, v23, v19
        // the row's own position, which is the token this head belongs to
        v_mov_b32 v25, s16
        v_cvt_f32_u32 v3, s10
        v_rcp_iflag_f32 v3, v3
        s_nop 1
        v_mul_f32 v3, 0x3f7ffffc, v3
        v_cvt_f32_u32 v21, v25
        v_mul_f32 v3, v21, v3
        v_trunc_f32 v3, v3
        v_cvt_u32_f32 v3, v3
        v_mul_lo_u32 v21, s10, v3
        v_sub_u32 v21, v25, v21
        v_cmp_ge_u32 vcc_lo, v21, s10
        v_mov_b32 v25, s10
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_sub_u32 v21, v21, v25
        v_mov_b32 v25, 1
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_add_u32 v3, v3, v25
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v3, v3, s[20:21]
        s_wait_loadcnt 0x0
        v_cvt_f32_u32 v4, v3
        // each element's pair index, whichever half of the head it is in
        v_and_b32 v24, 15, v0
        v_lshlrev_b32 v24, 2, v24
        v_mov_b32 v26, s14
        v_log_f32 v26, v26
        s_nop 1
        v_add_u32 v5, 0, v24
        v_cvt_f32_u32 v5, v5
        v_add_f32 v5, v5, v5
        v_mul_f32 v5, s15, v5
        v_mul_f32 v6, v5, v26
        v_xor_b32 v6, 0x80000000, v6
        v_exp_f32 v6, v6
        s_nop 1
        v_mul_f32 v7, v4, v6
        v_mul_f32 v8, 0x3e22f983, v7
        v_fract_f32 v9, v8
        v_sin_f32 v28, v9
        v_cos_f32 v32, v9
        s_nop 1
        v_add_u32 v5, 1, v24
        v_cvt_f32_u32 v5, v5
        v_add_f32 v5, v5, v5
        v_mul_f32 v5, s15, v5
        v_mul_f32 v6, v5, v26
        v_xor_b32 v6, 0x80000000, v6
        v_exp_f32 v6, v6
        s_nop 1
        v_mul_f32 v7, v4, v6
        v_mul_f32 v8, 0x3e22f983, v7
        v_fract_f32 v9, v8
        v_sin_f32 v29, v9
        v_cos_f32 v33, v9
        s_nop 1
        v_add_u32 v5, 2, v24
        v_cvt_f32_u32 v5, v5
        v_add_f32 v5, v5, v5
        v_mul_f32 v5, s15, v5
        v_mul_f32 v6, v5, v26
        v_xor_b32 v6, 0x80000000, v6
        v_exp_f32 v6, v6
        s_nop 1
        v_mul_f32 v7, v4, v6
        v_mul_f32 v8, 0x3e22f983, v7
        v_fract_f32 v9, v8
        v_sin_f32 v30, v9
        v_cos_f32 v34, v9
        s_nop 1
        v_add_u32 v5, 3, v24
        v_cvt_f32_u32 v5, v5
        v_add_f32 v5, v5, v5
        v_mul_f32 v5, s15, v5
        v_mul_f32 v6, v5, v26
        v_xor_b32 v6, 0x80000000, v6
        v_exp_f32 v6, v6
        s_nop 1
        v_mul_f32 v7, v4, v6
        v_mul_f32 v8, 0x3e22f983, v7
        v_fract_f32 v9, v8
        v_sin_f32 v31, v9
        v_cos_f32 v35, v9
        s_nop 1
        // the partner sixteen lanes along: the other half of the head
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        v_permlanex16_b32 v36, v16, s28, s29
        v_permlanex16_b32 v37, v17, s28, s29
        v_permlanex16_b32 v38, v18, s28, s29
        v_permlanex16_b32 v39, v19, s28, s29
        // the first half takes first * cos - second * sin, the second first * sin + second * cos
        v_cmp_gt_u32 vcc_lo, 16, v0
        v_mul_f32 v40, v16, v32
        v_mul_f32 v41, v36, v28
        v_sub_f32 v40, v40, v41
        v_mul_f32 v42, v36, v28
        v_mul_f32 v43, v16, v32
        v_add_f32 v42, v42, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v16, v42, v40, vcc_lo
        v_mul_f32 v40, v17, v33
        v_mul_f32 v41, v37, v29
        v_sub_f32 v40, v40, v41
        v_mul_f32 v42, v37, v29
        v_mul_f32 v43, v17, v33
        v_add_f32 v42, v42, v43
        v_cndmask_b32 v17, v42, v40, vcc_lo
        v_mul_f32 v40, v18, v34
        v_mul_f32 v41, v38, v30
        v_sub_f32 v40, v40, v41
        v_mul_f32 v42, v38, v30
        v_mul_f32 v43, v18, v34
        v_add_f32 v42, v42, v43
        v_cndmask_b32 v18, v42, v40, vcc_lo
        v_mul_f32 v40, v19, v35
        v_mul_f32 v41, v39, v31
        v_sub_f32 v40, v40, v41
        v_mul_f32 v42, v39, v31
        v_mul_f32 v43, v19, v35
        v_add_f32 v42, v42, v43
        v_cndmask_b32 v19, v42, v40, vcc_lo
        v_lshlrev_b32 v1, 2, v0
        v_add_u32 v44, s17, v1
        v_lshlrev_b32 v44, 2, v44
        global_store_dwordx4 v44, v[16:19], s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
