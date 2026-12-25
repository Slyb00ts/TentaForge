// =============================================================================
// File: qsa_index_prep_gfx1201_v1.s
// Description: Project-owned gfx1201 QSA indexer prep of the qwen4exp family (ADR-0068): one workgroup a row, its four index query heads of 128 normed against their gain and the first 64 elements of each turned to the row's position, and where the row closes a block of four positions the block's key (the four raw keys added from +0, a quarter, normed, turned to the block's first position, in half precision) into the pool's index layer; the seat's open block's raw keys kept in its ring.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj qsa_index_prep_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] queries, s[6:7] raw keys, s[8:9] turned queries, s[10:11] query gain, s[12:13] key gain,
        // s[14:15] index layer, s[16:17] the table row, s[18:19] the ring, s20 first position, s21 seated,
        // s22 eps, s23 the layer's offset, s[24:25] the turn table, s26 the mode, s27 a block's bytes
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_load_dwordx8 s[20:27], s[0:1], 0x40
        s_load_dwordx4 s[60:63], s[0:1], 0x60
        s_mov_b32 s29, 0
        s_wait_kmcnt 0x0
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s28, ttmp9
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s96, 1, s62
        s_sub_u32 s96, s96, 1
        s_and_b32 s97, ttmp9, s96
        s_lshr_b32 s28, ttmp9, s62
        s_cmp_lt_u32 s97, s63
        s_cbranch_scc1 .Lrow
        s_endpgm
.Lrow:
        s_lshl_b32 s97, s97, 7
        s_add_u32 s60, s60, s97
        s_addc_u32 s61, s61, 0
        s_load_dwordx16 s[64:79], s[60:61], 0x0
        s_load_dwordx16 s[80:95], s[60:61], 0x40
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s16, s16, s66
        s_addc_u32 s17, s17, s67
        s_add_u32 s18, s18, s68
        s_addc_u32 s19, s19, s69
        s_add_u32 s20, s20, s64
        s_add_u32 s29, s29, s70
.Lunfolded:
        // s28 the row, s30 its index in its seat's rows, s31 its position
        s_add_u32 s28, s28, s29
        s_cmp_gt_u32 s21, 1
        s_cselect_b32 s30, s28, 0
        s_add_u32 s31, s20, s30
        v_lshlrev_b32 v1, 2, v0
        v_lshrrev_b32 v2, 5, v0
        v_lshlrev_b32 v2, 2, v2
        v_and_b32 v3, 31, v0
        v_lshlrev_b32 v3, 3, v3
        s_lshl_b32 s33, s28, 11
        s_lshl_b32 s34, s28, 9
        s_and_b32 s35, s26, 1
        s_cmp_eq_u32 s35, 0
        s_cbranch_scc1 .Lring
        // the four heads' elements of this thread, the gains and the turn table's pair
        v_add_u32 v10, s33, v1
        global_load_dword v11, v10, s[4:5] offset:0
        global_load_dword v12, v10, s[4:5] offset:512
        global_load_dword v13, v10, s[4:5] offset:1024
        global_load_dword v14, v10, s[4:5] offset:1536
        global_load_dword v15, v1, s[10:11]
        global_load_dword v16, v1, s[12:13]
        global_load_dwordx2 v[30:31], v3, s[24:25]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v20, v11, v11
        s_nop 1
        v_add_f32 v20, v20, v20 row_shr:1 bound_ctrl:0
        v_add_f32 v20, v20, v20 row_shr:2 bound_ctrl:0
        v_add_f32 v20, v20, v20 row_shr:4 bound_ctrl:0
        v_add_f32 v20, v20, v20 row_shr:8 bound_ctrl:0
        s_nop 1
        v_readlane_b32 s38, v20, 15
        v_mov_b32 v5, s38
        v_add_f32 v20, v20, v5
        s_nop 1
        v_readlane_b32 s38, v20, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v20, s38
        ds_store_b32 v2, v20 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[6:9], v5 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v20, 0, v6
        v_add_f32 v20, v20, v7
        v_add_f32 v20, v20, v8
        v_add_f32 v20, v20, v9
        v_mul_f32 v20, 0x3c000000, v20
        v_add_f32 v20, s22, v20
        v_sqrt_f32 v20, v20
        s_nop 1
        v_rcp_f32 v20, v20
        s_nop 1
        v_mul_f32 v20, v11, v20
        v_mul_f32 v20, v20, v15
        v_mul_f32 v21, v12, v12
        s_nop 1
        v_add_f32 v21, v21, v21 row_shr:1 bound_ctrl:0
        v_add_f32 v21, v21, v21 row_shr:2 bound_ctrl:0
        v_add_f32 v21, v21, v21 row_shr:4 bound_ctrl:0
        v_add_f32 v21, v21, v21 row_shr:8 bound_ctrl:0
        s_nop 1
        v_readlane_b32 s38, v21, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v5, s38
        v_add_f32 v21, v21, v5
        s_nop 1
        v_readlane_b32 s38, v21, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v21, s38
        ds_store_b32 v2, v21 offset:16
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[6:9], v5 offset:16
        s_wait_dscnt 0x0
        v_add_f32 v21, 0, v6
        v_add_f32 v21, v21, v7
        v_add_f32 v21, v21, v8
        v_add_f32 v21, v21, v9
        v_mul_f32 v21, 0x3c000000, v21
        v_add_f32 v21, s22, v21
        v_sqrt_f32 v21, v21
        s_nop 1
        v_rcp_f32 v21, v21
        s_nop 1
        v_mul_f32 v21, v12, v21
        v_mul_f32 v21, v21, v15
        v_mul_f32 v22, v13, v13
        s_nop 1
        v_add_f32 v22, v22, v22 row_shr:1 bound_ctrl:0
        v_add_f32 v22, v22, v22 row_shr:2 bound_ctrl:0
        v_add_f32 v22, v22, v22 row_shr:4 bound_ctrl:0
        v_add_f32 v22, v22, v22 row_shr:8 bound_ctrl:0
        s_nop 1
        v_readlane_b32 s38, v22, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v5, s38
        v_add_f32 v22, v22, v5
        s_nop 1
        v_readlane_b32 s38, v22, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v22, s38
        ds_store_b32 v2, v22 offset:32
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[6:9], v5 offset:32
        s_wait_dscnt 0x0
        v_add_f32 v22, 0, v6
        v_add_f32 v22, v22, v7
        v_add_f32 v22, v22, v8
        v_add_f32 v22, v22, v9
        v_mul_f32 v22, 0x3c000000, v22
        v_add_f32 v22, s22, v22
        v_sqrt_f32 v22, v22
        s_nop 1
        v_rcp_f32 v22, v22
        s_nop 1
        v_mul_f32 v22, v13, v22
        v_mul_f32 v22, v22, v15
        v_mul_f32 v23, v14, v14
        s_nop 1
        v_add_f32 v23, v23, v23 row_shr:1 bound_ctrl:0
        v_add_f32 v23, v23, v23 row_shr:2 bound_ctrl:0
        v_add_f32 v23, v23, v23 row_shr:4 bound_ctrl:0
        v_add_f32 v23, v23, v23 row_shr:8 bound_ctrl:0
        s_nop 1
        v_readlane_b32 s38, v23, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v5, s38
        v_add_f32 v23, v23, v5
        s_nop 1
        v_readlane_b32 s38, v23, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v23, s38
        ds_store_b32 v2, v23 offset:48
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[6:9], v5 offset:48
        s_wait_dscnt 0x0
        v_add_f32 v23, 0, v6
        v_add_f32 v23, v23, v7
        v_add_f32 v23, v23, v8
        v_add_f32 v23, v23, v9
        v_mul_f32 v23, 0x3c000000, v23
        v_add_f32 v23, s22, v23
        v_sqrt_f32 v23, v23
        s_nop 1
        v_rcp_f32 v23, v23
        s_nop 1
        v_mul_f32 v23, v14, v23
        v_mul_f32 v23, v23, v15
        v_cvt_f32_u32 v32, s31
        v_mul_f32 v33, v32, v30
        v_xor_b32 v34, 0x80000000, v33
        v_fma_f32 v34, v32, v30, v34
        v_fma_f32 v34, v32, v31, v34
        v_fract_f32 v33, v33
        v_add_f32 v33, v33, v34
        v_fract_f32 v33, v33
        v_sin_f32 v26, v33
        v_cos_f32 v27, v33
        s_nop 1
        ds_store_b32 v1, v20 offset:128
        ds_store_b32 v1, v21 offset:640
        ds_store_b32 v1, v22 offset:1152
        ds_store_b32 v1, v23 offset:1664
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // the partner element: e xor 32
        v_xor_b32 v4, 32, v0
        v_lshlrev_b32 v4, 2, v4
        ds_load_b32 v40, v4 offset:128
        ds_load_b32 v41, v4 offset:640
        ds_load_b32 v42, v4 offset:1152
        ds_load_b32 v43, v4 offset:1664
        s_wait_dscnt 0x0
        // vcc: e < 32 (the low element of a pair); s36: e < 64 (a turned element)
        v_cmp_gt_u32 vcc_lo, 32, v0
        v_cmp_gt_u32_e64 s36, 64, v0
        v_mul_f32 v44, v20, v27
        v_mul_f32 v45, v40, v26
        v_sub_f32 v46, v44, v45
        v_add_f32 v47, v44, v45
        v_cndmask_b32 v46, v47, v46, vcc_lo
        v_cndmask_b32_e64 v20, v20, v46, s36
        v_mul_f32 v44, v21, v27
        v_mul_f32 v45, v41, v26
        v_sub_f32 v46, v44, v45
        v_add_f32 v47, v44, v45
        v_cndmask_b32 v46, v47, v46, vcc_lo
        v_cndmask_b32_e64 v21, v21, v46, s36
        v_mul_f32 v44, v22, v27
        v_mul_f32 v45, v42, v26
        v_sub_f32 v46, v44, v45
        v_add_f32 v47, v44, v45
        v_cndmask_b32 v46, v47, v46, vcc_lo
        v_cndmask_b32_e64 v22, v22, v46, s36
        v_mul_f32 v44, v23, v27
        v_mul_f32 v45, v43, v26
        v_sub_f32 v46, v44, v45
        v_add_f32 v47, v44, v45
        v_cndmask_b32 v46, v47, v46, vcc_lo
        v_cndmask_b32_e64 v23, v23, v46, s36
        v_add_u32 v10, s33, v1
        global_store_dword v10, v20, s[8:9] offset:0
        global_store_dword v10, v21, s[8:9] offset:512
        global_store_dword v10, v22, s[8:9] offset:1024
        global_store_dword v10, v23, s[8:9] offset:1536
        // a row at 4b + 3 closes block b
        s_add_u32 s36, s31, 1
        s_wait_alu 0xfffe
        s_and_b32 s36, s36, 3
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s36, 0
        s_cbranch_scc1 .Lring
        s_lshr_b32 s37, s31, 2
        // position 4b + 0: the pass's row 3 back where the seat has it, else the ring's slot 0
        s_cmp_ge_u32 s30, 3
        s_cbranch_scc0 .Lfromring0
        s_sub_u32 s38, s28, 3
        s_wait_alu 0xfffe
        s_lshl_b32 s38, s38, 9
        s_wait_alu 0xfffe
        v_add_u32 v10, s38, v1
        global_load_dword v50, v10, s[6:7]
        s_branch .Lgot0
.Lfromring0:
        global_load_dword v50, v1, s[18:19] offset:0
.Lgot0:
        // position 4b + 1: the pass's row 2 back where the seat has it, else the ring's slot 1
        s_cmp_ge_u32 s30, 2
        s_cbranch_scc0 .Lfromring1
        s_sub_u32 s38, s28, 2
        s_wait_alu 0xfffe
        s_lshl_b32 s38, s38, 9
        s_wait_alu 0xfffe
        v_add_u32 v10, s38, v1
        global_load_dword v51, v10, s[6:7]
        s_branch .Lgot1
.Lfromring1:
        global_load_dword v51, v1, s[18:19] offset:512
.Lgot1:
        // position 4b + 2: the pass's row 1 back where the seat has it, else the ring's slot 2
        s_cmp_ge_u32 s30, 1
        s_cbranch_scc0 .Lfromring2
        s_sub_u32 s38, s28, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s38, s38, 9
        s_wait_alu 0xfffe
        v_add_u32 v10, s38, v1
        global_load_dword v52, v10, s[6:7]
        s_branch .Lgot2
.Lfromring2:
        global_load_dword v52, v1, s[18:19] offset:1024
.Lgot2:
        // position 4b + 3: the pass's row 0 back where the seat has it, else the ring's slot 3
        s_cmp_ge_u32 s30, 0
        s_cbranch_scc0 .Lfromring3
        s_sub_u32 s38, s28, 0
        s_wait_alu 0xfffe
        s_lshl_b32 s38, s38, 9
        s_wait_alu 0xfffe
        v_add_u32 v10, s38, v1
        global_load_dword v53, v10, s[6:7]
        s_branch .Lgot3
.Lfromring3:
        global_load_dword v53, v1, s[18:19] offset:1536
.Lgot3:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v54, 0, v50
        v_add_f32 v54, v54, v51
        v_add_f32 v54, v54, v52
        v_add_f32 v54, v54, v53
        v_mul_f32 v54, 0.25, v54
        v_mul_f32 v24, v54, v54
        s_nop 1
        v_add_f32 v24, v24, v24 row_shr:1 bound_ctrl:0
        v_add_f32 v24, v24, v24 row_shr:2 bound_ctrl:0
        v_add_f32 v24, v24, v24 row_shr:4 bound_ctrl:0
        v_add_f32 v24, v24, v24 row_shr:8 bound_ctrl:0
        s_nop 1
        v_readlane_b32 s38, v24, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v5, s38
        v_add_f32 v24, v24, v5
        s_nop 1
        v_readlane_b32 s38, v24, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v24, s38
        ds_store_b32 v2, v24 offset:64
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[6:9], v5 offset:64
        s_wait_dscnt 0x0
        v_add_f32 v24, 0, v6
        v_add_f32 v24, v24, v7
        v_add_f32 v24, v24, v8
        v_add_f32 v24, v24, v9
        v_mul_f32 v24, 0x3c000000, v24
        v_add_f32 v24, s22, v24
        v_sqrt_f32 v24, v24
        s_nop 1
        v_rcp_f32 v24, v24
        s_nop 1
        v_mul_f32 v24, v54, v24
        v_mul_f32 v24, v24, v16
        s_wait_alu 0xfffe
        s_lshl_b32 s39, s37, 2
        s_wait_alu 0xfffe
        v_cvt_f32_u32 v32, s39
        v_mul_f32 v33, v32, v30
        v_xor_b32 v34, 0x80000000, v33
        v_fma_f32 v34, v32, v30, v34
        v_fma_f32 v34, v32, v31, v34
        v_fract_f32 v33, v33
        v_add_f32 v33, v33, v34
        v_fract_f32 v33, v33
        v_sin_f32 v26, v33
        v_cos_f32 v27, v33
        s_nop 1
        ds_store_b32 v1, v24 offset:2176
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // the partner element: e xor 32
        v_xor_b32 v4, 32, v0
        v_lshlrev_b32 v4, 2, v4
        ds_load_b32 v40, v4 offset:2176
        s_wait_dscnt 0x0
        // vcc: e < 32 (the low element of a pair); s36: e < 64 (a turned element)
        v_cmp_gt_u32 vcc_lo, 32, v0
        v_cmp_gt_u32_e64 s36, 64, v0
        v_mul_f32 v44, v24, v27
        v_mul_f32 v45, v40, v26
        v_sub_f32 v46, v44, v45
        v_add_f32 v47, v44, v45
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v47, v46, vcc_lo
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v24, v24, v46, s36
        v_cvt_f16_f32 v24, v24
        // the pool block of position 4b and the block's slot in it
        s_lshr_b32 s38, s37, 2
        s_wait_alu 0xfffe
        s_lshl_b32 s38, s38, 2
        s_load_dword s40, s[16:17], s38
        s_mov_b32 s41, 0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s41, s40, s27
        s_mul_i32 s40, s40, s27
        s_add_u32 s40, s40, s14
        s_addc_u32 s41, s41, s15
        s_and_b32 s38, s37, 3
        s_wait_alu 0xfffe
        s_lshl_b32 s38, s38, 8
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s23
        v_lshlrev_b32 v10, 1, v0
        s_wait_alu 0xfffe
        v_add_u32 v10, s38, v10
        global_store_short v10, v24, s[40:41]
.Lring:
        s_and_b32 s35, s26, 2
        s_cmp_eq_u32 s35, 0
        s_cbranch_scc1 .Ldone
        // the open block's first position: four times the blocks complete at the seat's last row
        s_and_b32 s36, s31, 3
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, 3
        s_cbranch_scc1 .Ldone
        s_add_u32 s38, s20, s21
        s_wait_alu 0xfffe
        s_lshr_b32 s38, s38, 2
        s_wait_alu 0xfffe
        s_lshl_b32 s38, s38, 2
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s31, s38
        s_cbranch_scc1 .Ldone
        v_add_u32 v10, s34, v1
        global_load_dword v50, v10, s[6:7]
        s_lshl_b32 s39, s36, 9
        s_wait_alu 0xfffe
        v_add_u32 v11, s39, v1
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        global_store_dword v11, v50, s[18:19]
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
