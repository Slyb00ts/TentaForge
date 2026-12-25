// =============================================================================
// File: silu_half_flat_fp8_gfx1201_v1.s
// Description: gfx1201 gated activation of one token with the per-token E4M3 quantize-dequantize folded in: silu_half_flat's per-element instructions and stores, the row's largest magnitude met across workgroups by an atomic maximum, and the workgroup that closes the row rounds it to E4M3 under max|x|/448 in place.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj silu_half_flat_fp8_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_load_dwordx2 s[14:15], s[0:1], 0x28
        s_load_dword s16, s[0:1], 0x30
        // s[28:29] the codes form's E4M3 tile (zero: the halves rounded in place), s[30:31] its scale
        s_load_dwordx4 s[28:31], s[0:1], 0x38
        s_wait_kmcnt 0x0
        v_lshl_add_u32 v1, ttmp9, 8, v0
        v_lshlrev_b32 v2, 3, v1
        v_lshlrev_b32 v3, 2, v2
        v_lshlrev_b32 v4, 1, v2
        v_mov_b32 v60, 0
        s_mov_b32 s20, exec_lo
        v_cmp_gt_u32 vcc_lo, s12, v2
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Lwritten
        global_load_dwordx4 v[10:13], v3, s[6:7]
        global_load_dwordx4 v[14:17], v3, s[6:7] offset:16
        global_load_dwordx4 v[30:33], v3, s[8:9]
        global_load_dwordx4 v[34:37], v3, s[8:9] offset:16
        s_wait_loadcnt 0x0
        // the gate through its own logistic, times the up projection (silu_half_flat's)
        v_mul_f32 v18, v10, s10
        v_mul_f32 v19, v11, s10
        v_mul_f32 v20, v12, s10
        v_mul_f32 v21, v13, s10
        v_mul_f32 v22, v14, s10
        v_mul_f32 v23, v15, s10
        v_mul_f32 v24, v16, s10
        v_mul_f32 v25, v17, s10
        v_exp_f32 v18, v18
        v_exp_f32 v19, v19
        v_exp_f32 v20, v20
        v_exp_f32 v21, v21
        v_exp_f32 v22, v22
        v_exp_f32 v23, v23
        v_exp_f32 v24, v24
        v_exp_f32 v25, v25
        v_add_f32 v18, s11, v18
        v_add_f32 v19, s11, v19
        v_add_f32 v20, s11, v20
        v_add_f32 v21, s11, v21
        v_add_f32 v22, s11, v22
        v_add_f32 v23, s11, v23
        v_add_f32 v24, s11, v24
        v_add_f32 v25, s11, v25
        v_rcp_f32 v18, v18
        v_rcp_f32 v19, v19
        v_rcp_f32 v20, v20
        v_rcp_f32 v21, v21
        v_rcp_f32 v22, v22
        v_rcp_f32 v23, v23
        v_rcp_f32 v24, v24
        v_rcp_f32 v25, v25
        v_mul_f32 v10, v10, v30
        v_mul_f32 v11, v11, v31
        v_mul_f32 v12, v12, v32
        v_mul_f32 v13, v13, v33
        v_mul_f32 v14, v14, v34
        v_mul_f32 v15, v15, v35
        v_mul_f32 v16, v16, v36
        v_mul_f32 v17, v17, v37
        v_mul_f32 v10, v10, v18
        v_mul_f32 v11, v11, v19
        v_mul_f32 v12, v12, v20
        v_mul_f32 v13, v13, v21
        v_mul_f32 v14, v14, v22
        v_mul_f32 v15, v15, v23
        v_mul_f32 v16, v16, v24
        v_mul_f32 v17, v17, v25
        v_cvt_f16_f32 v18, v10
        v_cvt_f16_f32 v19, v12
        v_cvt_f16_f32 v20, v11
        v_cvt_f16_f32 v21, v13
        v_cvt_f16_f32 v22, v14
        v_cvt_f16_f32 v23, v16
        v_cvt_f16_f32 v24, v15
        v_cvt_f16_f32 v25, v17
        v_pack_b32_f16 v26, v18, v19
        v_pack_b32_f16 v27, v20, v21
        v_pack_b32_f16 v28, v22, v23
        v_pack_b32_f16 v29, v24, v25
        global_store_dwordx4 v4, v[26:29], s[4:5]
        // this lane's largest magnitude of the eight halves it wrote
        v_cvt_f32_f16 v40, v26
        v_lshrrev_b32 v41, 16, v26
        v_cvt_f32_f16 v41, v41
        v_maximum_f32 v60, |v40|, v60
        v_maximum_f32 v60, |v41|, v60
        v_cvt_f32_f16 v40, v27
        v_lshrrev_b32 v41, 16, v27
        v_cvt_f32_f16 v41, v41
        v_maximum_f32 v60, |v40|, v60
        v_maximum_f32 v60, |v41|, v60
        v_cvt_f32_f16 v40, v28
        v_lshrrev_b32 v41, 16, v28
        v_cvt_f32_f16 v41, v41
        v_maximum_f32 v60, |v40|, v60
        v_maximum_f32 v60, |v41|, v60
        v_cvt_f32_f16 v40, v29
        v_lshrrev_b32 v41, 16, v29
        v_cvt_f32_f16 v41, v41
        v_maximum_f32 v60, |v40|, v60
        v_maximum_f32 v60, |v41|, v60
.Lwritten:
        s_mov_b32 exec_lo, s20
        // the workgroup's maximum: a wave's rows, its halves, then its eight waves
        v_maximum_f32 v60, v60, v60 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v60, v60, v60 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v60, v60, v60 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v60, v60, v60 row_xmask:8 row_mask:0xf bank_mask:0xf
        s_mov_b32 s22, 0x76543210
        s_mov_b32 s23, 0xfedcba98
        v_permlanex16_b32 v63, v60, s22, s23
        v_maximum_f32 v60, v63, v60
        v_lshrrev_b32 v7, 5, v0
        v_and_b32 v8, 31, v0
        v_lshlrev_b32 v9, 2, v7
        v_cmp_eq_u32 vcc_lo, 0, v8
        s_and_saveexec_b32 s17, vcc_lo
        ds_store_b32 v9, v60
        s_mov_b32 exec_lo, s17
        // every wave's stores land before the workgroup announces itself
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // thread zero: the maximum, then the counter; the answer goes through local memory
        v_cmp_eq_u32 vcc_lo, 0, v0
        s_and_saveexec_b32 s17, vcc_lo
        v_mov_b32 v11, 0
        v_mov_b32 v60, 0
        ds_load_b32 v13, v11 offset:0
        s_wait_dscnt 0x0
        v_maximum_f32 v60, v13, v60
        ds_load_b32 v13, v11 offset:4
        s_wait_dscnt 0x0
        v_maximum_f32 v60, v13, v60
        ds_load_b32 v13, v11 offset:8
        s_wait_dscnt 0x0
        v_maximum_f32 v60, v13, v60
        ds_load_b32 v13, v11 offset:12
        s_wait_dscnt 0x0
        v_maximum_f32 v60, v13, v60
        ds_load_b32 v13, v11 offset:16
        s_wait_dscnt 0x0
        v_maximum_f32 v60, v13, v60
        ds_load_b32 v13, v11 offset:20
        s_wait_dscnt 0x0
        v_maximum_f32 v60, v13, v60
        ds_load_b32 v13, v11 offset:24
        s_wait_dscnt 0x0
        v_maximum_f32 v60, v13, v60
        ds_load_b32 v13, v11 offset:28
        s_wait_dscnt 0x0
        v_maximum_f32 v60, v13, v60
        global_atomic_max_u32 v11, v60, s[14:15] scope:SCOPE_DEV
        s_wait_storecnt 0x0
        v_mov_b32 v12, 1
        global_atomic_add_u32 v13, v11, v12, s[14:15] offset:4 th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_u32 v13, 1, v13
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s16, v13
        v_cndmask_b32 v12, 0, 1, vcc_lo
        ds_store_b32 v11, v12 offset:32
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, s17
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v11, 0
        ds_load_b32 v12, v11 offset:32
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s18, v12
        s_cmp_eq_u32 s18, 0
        s_cbranch_scc1 .Ldone
        // the workgroup that closed the row: what the others wrote, from the level-two cache
        global_inv scope:SCOPE_DEV
        global_load_dword v61, v11, s[14:15] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        // both words back to zero for the next row, once every wave has read the maximum
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_eq_u32 vcc_lo, 0, v0
        s_and_saveexec_b32 s17, vcc_lo
        v_mov_b32 v12, 0
        global_store_dwordx2 v11, v[11:12], s[14:15]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s17
        // the scale, kept from zero, and its reciprocal: write_fp8's three instructions
        v_maximum_f32 v61, 0x0da24260, v61
        v_mul_f32 v61, 0x3b124925, v61
        v_rcp_f32 v62, v61
        s_mov_b32 s24, 0x43e00000
        s_mov_b32 s25, 0xc3e00000
        // the codes form: thread zero writes the token's scale
        s_cmp_eq_u64 s[28:29], 0
        s_cbranch_scc1 .Lnoscale
        v_cmp_eq_u32 vcc_lo, 0, v0
        s_and_saveexec_b32 s17, vcc_lo
        global_store_dword v11, v61, s[30:31]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s17
.Lnoscale:
        // the row, eight halves a thread a turn, rounded in place (or to codes)
        v_lshlrev_b32 v2, 3, v0
        s_mov_b32 s19, exec_lo
.Lround:
        v_cmp_gt_u32 vcc_lo, s12, v2
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Lrounded
        v_lshlrev_b32 v4, 1, v2
        global_load_dwordx4 v[26:29], v4, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_f16 v10, v26
        v_lshrrev_b32 v11, 16, v26
        v_cvt_f32_f16 v11, v11
        v_cvt_f32_f16 v12, v27
        v_lshrrev_b32 v13, 16, v27
        v_cvt_f32_f16 v13, v13
        v_cvt_f32_f16 v14, v28
        v_lshrrev_b32 v15, 16, v28
        v_cvt_f32_f16 v15, v15
        v_cvt_f32_f16 v16, v29
        v_lshrrev_b32 v17, 16, v29
        v_cvt_f32_f16 v17, v17
        v_mul_f32 v10, v62, v10
        v_maximum_f32 v10, s25, v10
        v_minimum_f32 v10, s24, v10
        v_mul_f32 v11, v62, v11
        v_maximum_f32 v11, s25, v11
        v_minimum_f32 v11, s24, v11
        v_mul_f32 v12, v62, v12
        v_maximum_f32 v12, s25, v12
        v_minimum_f32 v12, s24, v12
        v_mul_f32 v13, v62, v13
        v_maximum_f32 v13, s25, v13
        v_minimum_f32 v13, s24, v13
        v_mul_f32 v14, v62, v14
        v_maximum_f32 v14, s25, v14
        v_minimum_f32 v14, s24, v14
        v_mul_f32 v15, v62, v15
        v_maximum_f32 v15, s25, v15
        v_minimum_f32 v15, s24, v15
        v_mul_f32 v16, v62, v16
        v_maximum_f32 v16, s25, v16
        v_minimum_f32 v16, s24, v16
        v_mul_f32 v17, v62, v17
        v_maximum_f32 v17, s25, v17
        v_minimum_f32 v17, s24, v17
        // the codes form: the eight codes in contraction order (the halves stand 0 2 1 3 4 6 5 7)
        // at (c / 8) * 128 of the tile, token zero's lane
        s_cmp_eq_u64 s[28:29], 0
        s_cbranch_scc1 .Lhalves
        v_cvt_pk_fp8_f32 v66, v10, v12
        v_cvt_pk_fp8_f32 v66, v11, v13 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v67, v14, v16
        v_cvt_pk_fp8_f32 v67, v15, v17 op_sel:[0,0,1]
        v_lshlrev_b32 v5, 4, v2
        global_store_dwordx2 v5, v[66:67], s[28:29]
        v_add_u32 v2, 2048, v2
        s_branch .Lround
.Lhalves:
        v_cvt_pk_fp8_f32 v66, v10, v11
        v_cvt_pk_fp8_f32 v66, v12, v13 op_sel:[0,0,1]
        v_cvt_pk_f32_fp8 v[64:65], v66 op_sel:[0,0]
        v_mul_f32 v10, v61, v64
        v_mul_f32 v11, v61, v65
        v_cvt_pk_f32_fp8 v[64:65], v66 op_sel:[1,0]
        v_mul_f32 v12, v61, v64
        v_mul_f32 v13, v61, v65
        v_cvt_pk_fp8_f32 v66, v14, v15
        v_cvt_pk_fp8_f32 v66, v16, v17 op_sel:[0,0,1]
        v_cvt_pk_f32_fp8 v[64:65], v66 op_sel:[0,0]
        v_mul_f32 v14, v61, v64
        v_mul_f32 v15, v61, v65
        v_cvt_pk_f32_fp8 v[64:65], v66 op_sel:[1,0]
        v_mul_f32 v16, v61, v64
        v_mul_f32 v17, v61, v65
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v11, v11
        v_cvt_f16_f32 v12, v12
        v_cvt_f16_f32 v13, v13
        v_cvt_f16_f32 v14, v14
        v_cvt_f16_f32 v15, v15
        v_cvt_f16_f32 v16, v16
        v_cvt_f16_f32 v17, v17
        v_pack_b32_f16 v26, v10, v11
        v_pack_b32_f16 v27, v12, v13
        v_pack_b32_f16 v28, v14, v15
        v_pack_b32_f16 v29, v16, v17
        global_store_dwordx4 v4, v[26:29], s[4:5]
        v_add_u32 v2, 2048, v2
        s_branch .Lround
.Lrounded:
        s_mov_b32 exec_lo, s19
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
