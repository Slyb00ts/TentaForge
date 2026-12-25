// =============================================================================
// File: vox_ops_gfx1201_v1.s
// Description: Project-owned gfx1201 VoxCPM2 operations around the products (ADR-0071), chosen by an operation word: add and RMS norm, the rotation by a table and the paged cache append, row gathers and scatters, bias and activation (SiLU, the scalar quantizer), the gated SiLU, CFG-Zero* with its Euler step, the 64-wide in-projection, and the AudioVAE's depthwise convolution, context keeping, transposed convolution's gather, last convolution and the encoder's gather. Half outputs go to the products' lane-major tile; a row's values are a function of its own inputs, every sum in one order.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj vox_ops_gfx1201_v1.s
// =============================================================================

        .text
        // 0x90 kernarg bytes, 256 threads, 1024 bytes of local memory, at most v79; a norm's row at most 2048
        // s4 operation, s5 rows, s6 width, s7 tiles a row (shift); s[8:23] a0..a7; s[72:87] w0..w15
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx16 s[8:23], s[0:1], 0x10
        s_load_dwordx16 s[72:87], s[0:1], 0x50
        s_wait_kmcnt 0x0
        // s25 the row, s26 the tile, v1 the element
        s_mov_b32 s24, ttmp9
        s_lshr_b32 s25, s24, s7
        s_lshl_b32 s26, 1, s7
        s_sub_u32 s26, s26, 1
        s_and_b32 s26, s24, s26
        s_cmp_ge_u32 s25, s5
        s_cbranch_scc1 .Lend
        s_lshl_b32 s27, s26, 8
        v_add_nc_u32 v1, s27, v0
        s_cmp_eq_u32 s4, 0
        s_cbranch_scc1 .Ladd_norm
        s_cmp_eq_u32 s4, 1
        s_cbranch_scc1 .Lrope_kv
        s_cmp_eq_u32 s4, 2
        s_cbranch_scc1 .Ltokens
        s_cmp_eq_u32 s4, 3
        s_cbranch_scc1 .Lscatter
        s_cmp_eq_u32 s4, 4
        s_cbranch_scc1 .Lbias_act
        s_cmp_eq_u32 s4, 5
        s_cbranch_scc1 .Lsilu_mul
        s_cmp_eq_u32 s4, 6
        s_cbranch_scc1 .Lcfg_euler
        s_cmp_eq_u32 s4, 7
        s_cbranch_scc1 .Lsmall
        s_cmp_eq_u32 s4, 8
        s_cbranch_scc1 .Ldepthwise
        s_cmp_eq_u32 s4, 9
        s_cbranch_scc1 .Lkeep
        s_cmp_eq_u32 s4, 10
        s_cbranch_scc1 .Lup_gather
        s_cmp_eq_u32 s4, 11
        s_cbranch_scc1 .Llast
        s_cmp_eq_u32 s4, 12
        s_cbranch_scc1 .Lim2col
        s_cmp_eq_u32 s4, 13
        s_cbranch_scc1 .Ldense
        s_branch .Lend
.Ladd_norm:
        s_mul_i32 s29, s25, s6
        s_lshl_b32 s29, s29, 2
        v_mov_b32 v20, 0
        v_add_nc_u32 v2, 0, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        v_add_nc_u32 v3, s29, v3
        global_load_dword v10, v3, s[8:9]
        s_bitcmp1_b32 s73, 0
        s_cbranch_scc0 .Lan_plain0
        global_load_dword v4, v3, s[10:11]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v10, v10, v4
        global_store_dword v3, v10, s[8:9]
.Lan_plain0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v20, v10, v10
        s_mov_b32 exec_lo, s37
        v_add_nc_u32 v2, 256, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        v_add_nc_u32 v3, s29, v3
        global_load_dword v11, v3, s[8:9]
        s_bitcmp1_b32 s73, 0
        s_cbranch_scc0 .Lan_plain1
        global_load_dword v4, v3, s[10:11]
        s_wait_loadcnt 0x0
        v_add_f32 v11, v11, v4
        global_store_dword v3, v11, s[8:9]
.Lan_plain1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v20, v11, v11
        s_mov_b32 exec_lo, s37
        v_add_nc_u32 v2, 512, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        v_add_nc_u32 v3, s29, v3
        global_load_dword v12, v3, s[8:9]
        s_bitcmp1_b32 s73, 0
        s_cbranch_scc0 .Lan_plain2
        global_load_dword v4, v3, s[10:11]
        s_wait_loadcnt 0x0
        v_add_f32 v12, v12, v4
        global_store_dword v3, v12, s[8:9]
.Lan_plain2:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v20, v12, v12
        s_mov_b32 exec_lo, s37
        v_add_nc_u32 v2, 768, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        v_add_nc_u32 v3, s29, v3
        global_load_dword v13, v3, s[8:9]
        s_bitcmp1_b32 s73, 0
        s_cbranch_scc0 .Lan_plain3
        global_load_dword v4, v3, s[10:11]
        s_wait_loadcnt 0x0
        v_add_f32 v13, v13, v4
        global_store_dword v3, v13, s[8:9]
.Lan_plain3:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v20, v13, v13
        s_mov_b32 exec_lo, s37
        v_add_nc_u32 v2, 1024, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        v_add_nc_u32 v3, s29, v3
        global_load_dword v14, v3, s[8:9]
        s_bitcmp1_b32 s73, 0
        s_cbranch_scc0 .Lan_plain4
        global_load_dword v4, v3, s[10:11]
        s_wait_loadcnt 0x0
        v_add_f32 v14, v14, v4
        global_store_dword v3, v14, s[8:9]
.Lan_plain4:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v20, v14, v14
        s_mov_b32 exec_lo, s37
        v_add_nc_u32 v2, 1280, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        v_add_nc_u32 v3, s29, v3
        global_load_dword v15, v3, s[8:9]
        s_bitcmp1_b32 s73, 0
        s_cbranch_scc0 .Lan_plain5
        global_load_dword v4, v3, s[10:11]
        s_wait_loadcnt 0x0
        v_add_f32 v15, v15, v4
        global_store_dword v3, v15, s[8:9]
.Lan_plain5:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v20, v15, v15
        s_mov_b32 exec_lo, s37
        v_add_nc_u32 v2, 1536, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        v_add_nc_u32 v3, s29, v3
        global_load_dword v16, v3, s[8:9]
        s_bitcmp1_b32 s73, 0
        s_cbranch_scc0 .Lan_plain6
        global_load_dword v4, v3, s[10:11]
        s_wait_loadcnt 0x0
        v_add_f32 v16, v16, v4
        global_store_dword v3, v16, s[8:9]
.Lan_plain6:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v20, v16, v16
        s_mov_b32 exec_lo, s37
        v_add_nc_u32 v2, 1792, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        v_add_nc_u32 v3, s29, v3
        global_load_dword v17, v3, s[8:9]
        s_bitcmp1_b32 s73, 0
        s_cbranch_scc0 .Lan_plain7
        global_load_dword v4, v3, s[10:11]
        s_wait_loadcnt 0x0
        v_add_f32 v17, v17, v4
        global_store_dword v3, v17, s[8:9]
.Lan_plain7:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v20, v17, v17
        s_mov_b32 exec_lo, s37
        v_lshlrev_b32 v30, 2, v0
        ds_store_b32 v30, v20
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_and_b32 v30, 31, v0
        v_lshlrev_b32 v30, 5, v30
        ds_load_b128 v[31:34], v30
        ds_load_b128 v[35:38], v30 offset:16
        s_wait_dscnt 0x0
        v_mov_b32 v39, v31
        v_add_f32 v39, v39, v32
        v_add_f32 v39, v39, v33
        v_add_f32 v39, v39, v34
        v_add_f32 v39, v39, v35
        v_add_f32 v39, v39, v36
        v_add_f32 v39, v39, v37
        v_add_f32 v39, v39, v38
        v_mov_b32 v21, 0
        v_readlane_b32 s28, v39, 0
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 1
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 2
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 3
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 4
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 5
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 6
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 7
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 8
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 9
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 10
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 11
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 12
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 13
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 14
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 15
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 16
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 17
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 18
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 19
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 20
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 21
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 22
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 23
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 25
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 26
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 27
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 28
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 29
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 30
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        v_readlane_b32 s28, v39, 31
        s_wait_alu 0xf1ff
        v_add_f32_e64 v21, v21, s28
        // every wave has read local memory before it is written again
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mul_f32 v21, s75, v21
        v_add_f32 v21, s72, v21
        v_sqrt_f32 v21, v21
        v_rcp_f32 v21, v21
        s_mul_i32 s38, s25, s74
        s_lshl_b32 s39, s6, 5
        v_mov_b32 v22, s25
        v_add_nc_u32 v2, 0, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v4, v3, s[12:13]
        s_wait_loadcnt 0x0
        v_mul_f32 v5, v10, v21
        v_mul_f32 v5, v5, v4
        s_bitcmp1_b32 s73, 1
        s_cbranch_scc0 .Lan_nof320
        v_add_nc_u32 v6, s38, v2
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v5, s[14:15]
.Lan_nof320:
        s_bitcmp1_b32 s73, 2
        s_cbranch_scc0 .Lan_notile0
        v_lshrrev_b32 v7, 4, v22
        v_mul_lo_u32 v7, s39, v7
        v_and_b32 v8, 15, v22
        v_lshl_add_u32 v7, v8, 4, v7
        v_lshrrev_b32 v8, 7, v2
        v_lshl_add_u32 v7, v8, 12, v7
        v_bfe_u32 v8, v2, 4, 3
        v_lshl_add_u32 v7, v8, 9, v7
        v_bfe_u32 v8, v2, 3, 1
        v_lshl_add_u32 v7, v8, 8, v7
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v8, v2, 2, 1
        v_lshl_add_u32 v7, v8, 3, v7
        v_and_b32 v8, 1, v2
        v_lshl_add_u32 v7, v8, 2, v7
        v_bfe_u32 v8, v2, 1, 1
        v_lshl_add_u32 v7, v8, 1, v7
        v_cvt_f16_f32 v5, v5
        global_store_short v7, v5, s[16:17]
.Lan_notile0:
        s_mov_b32 exec_lo, s37
        v_add_nc_u32 v2, 256, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v4, v3, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v5, v11, v21
        v_mul_f32 v5, v5, v4
        s_bitcmp1_b32 s73, 1
        s_cbranch_scc0 .Lan_nof321
        v_add_nc_u32 v6, s38, v2
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v5, s[14:15]
.Lan_nof321:
        s_bitcmp1_b32 s73, 2
        s_cbranch_scc0 .Lan_notile1
        v_lshrrev_b32 v7, 4, v22
        v_mul_lo_u32 v7, s39, v7
        v_and_b32 v8, 15, v22
        v_lshl_add_u32 v7, v8, 4, v7
        v_lshrrev_b32 v8, 7, v2
        v_lshl_add_u32 v7, v8, 12, v7
        v_bfe_u32 v8, v2, 4, 3
        v_lshl_add_u32 v7, v8, 9, v7
        v_bfe_u32 v8, v2, 3, 1
        v_lshl_add_u32 v7, v8, 8, v7
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v8, v2, 2, 1
        v_lshl_add_u32 v7, v8, 3, v7
        v_and_b32 v8, 1, v2
        v_lshl_add_u32 v7, v8, 2, v7
        v_bfe_u32 v8, v2, 1, 1
        v_lshl_add_u32 v7, v8, 1, v7
        v_cvt_f16_f32 v5, v5
        global_store_short v7, v5, s[16:17]
.Lan_notile1:
        s_mov_b32 exec_lo, s37
        v_add_nc_u32 v2, 512, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v4, v3, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v5, v12, v21
        v_mul_f32 v5, v5, v4
        s_bitcmp1_b32 s73, 1
        s_cbranch_scc0 .Lan_nof322
        v_add_nc_u32 v6, s38, v2
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v5, s[14:15]
.Lan_nof322:
        s_bitcmp1_b32 s73, 2
        s_cbranch_scc0 .Lan_notile2
        v_lshrrev_b32 v7, 4, v22
        v_mul_lo_u32 v7, s39, v7
        v_and_b32 v8, 15, v22
        v_lshl_add_u32 v7, v8, 4, v7
        v_lshrrev_b32 v8, 7, v2
        v_lshl_add_u32 v7, v8, 12, v7
        v_bfe_u32 v8, v2, 4, 3
        v_lshl_add_u32 v7, v8, 9, v7
        v_bfe_u32 v8, v2, 3, 1
        v_lshl_add_u32 v7, v8, 8, v7
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v8, v2, 2, 1
        v_lshl_add_u32 v7, v8, 3, v7
        v_and_b32 v8, 1, v2
        v_lshl_add_u32 v7, v8, 2, v7
        v_bfe_u32 v8, v2, 1, 1
        v_lshl_add_u32 v7, v8, 1, v7
        v_cvt_f16_f32 v5, v5
        global_store_short v7, v5, s[16:17]
.Lan_notile2:
        s_mov_b32 exec_lo, s37
        v_add_nc_u32 v2, 768, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v4, v3, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v5, v13, v21
        v_mul_f32 v5, v5, v4
        s_bitcmp1_b32 s73, 1
        s_cbranch_scc0 .Lan_nof323
        v_add_nc_u32 v6, s38, v2
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v5, s[14:15]
.Lan_nof323:
        s_bitcmp1_b32 s73, 2
        s_cbranch_scc0 .Lan_notile3
        v_lshrrev_b32 v7, 4, v22
        v_mul_lo_u32 v7, s39, v7
        v_and_b32 v8, 15, v22
        v_lshl_add_u32 v7, v8, 4, v7
        v_lshrrev_b32 v8, 7, v2
        v_lshl_add_u32 v7, v8, 12, v7
        v_bfe_u32 v8, v2, 4, 3
        v_lshl_add_u32 v7, v8, 9, v7
        v_bfe_u32 v8, v2, 3, 1
        v_lshl_add_u32 v7, v8, 8, v7
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v8, v2, 2, 1
        v_lshl_add_u32 v7, v8, 3, v7
        v_and_b32 v8, 1, v2
        v_lshl_add_u32 v7, v8, 2, v7
        v_bfe_u32 v8, v2, 1, 1
        v_lshl_add_u32 v7, v8, 1, v7
        v_cvt_f16_f32 v5, v5
        global_store_short v7, v5, s[16:17]
.Lan_notile3:
        s_mov_b32 exec_lo, s37
        v_add_nc_u32 v2, 1024, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v4, v3, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v5, v14, v21
        v_mul_f32 v5, v5, v4
        s_bitcmp1_b32 s73, 1
        s_cbranch_scc0 .Lan_nof324
        v_add_nc_u32 v6, s38, v2
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v5, s[14:15]
.Lan_nof324:
        s_bitcmp1_b32 s73, 2
        s_cbranch_scc0 .Lan_notile4
        v_lshrrev_b32 v7, 4, v22
        v_mul_lo_u32 v7, s39, v7
        v_and_b32 v8, 15, v22
        v_lshl_add_u32 v7, v8, 4, v7
        v_lshrrev_b32 v8, 7, v2
        v_lshl_add_u32 v7, v8, 12, v7
        v_bfe_u32 v8, v2, 4, 3
        v_lshl_add_u32 v7, v8, 9, v7
        v_bfe_u32 v8, v2, 3, 1
        v_lshl_add_u32 v7, v8, 8, v7
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v8, v2, 2, 1
        v_lshl_add_u32 v7, v8, 3, v7
        v_and_b32 v8, 1, v2
        v_lshl_add_u32 v7, v8, 2, v7
        v_bfe_u32 v8, v2, 1, 1
        v_lshl_add_u32 v7, v8, 1, v7
        v_cvt_f16_f32 v5, v5
        global_store_short v7, v5, s[16:17]
.Lan_notile4:
        s_mov_b32 exec_lo, s37
        v_add_nc_u32 v2, 1280, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v4, v3, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v5, v15, v21
        v_mul_f32 v5, v5, v4
        s_bitcmp1_b32 s73, 1
        s_cbranch_scc0 .Lan_nof325
        v_add_nc_u32 v6, s38, v2
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v5, s[14:15]
.Lan_nof325:
        s_bitcmp1_b32 s73, 2
        s_cbranch_scc0 .Lan_notile5
        v_lshrrev_b32 v7, 4, v22
        v_mul_lo_u32 v7, s39, v7
        v_and_b32 v8, 15, v22
        v_lshl_add_u32 v7, v8, 4, v7
        v_lshrrev_b32 v8, 7, v2
        v_lshl_add_u32 v7, v8, 12, v7
        v_bfe_u32 v8, v2, 4, 3
        v_lshl_add_u32 v7, v8, 9, v7
        v_bfe_u32 v8, v2, 3, 1
        v_lshl_add_u32 v7, v8, 8, v7
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v8, v2, 2, 1
        v_lshl_add_u32 v7, v8, 3, v7
        v_and_b32 v8, 1, v2
        v_lshl_add_u32 v7, v8, 2, v7
        v_bfe_u32 v8, v2, 1, 1
        v_lshl_add_u32 v7, v8, 1, v7
        v_cvt_f16_f32 v5, v5
        global_store_short v7, v5, s[16:17]
.Lan_notile5:
        s_mov_b32 exec_lo, s37
        v_add_nc_u32 v2, 1536, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v4, v3, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v5, v16, v21
        v_mul_f32 v5, v5, v4
        s_bitcmp1_b32 s73, 1
        s_cbranch_scc0 .Lan_nof326
        v_add_nc_u32 v6, s38, v2
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v5, s[14:15]
.Lan_nof326:
        s_bitcmp1_b32 s73, 2
        s_cbranch_scc0 .Lan_notile6
        v_lshrrev_b32 v7, 4, v22
        v_mul_lo_u32 v7, s39, v7
        v_and_b32 v8, 15, v22
        v_lshl_add_u32 v7, v8, 4, v7
        v_lshrrev_b32 v8, 7, v2
        v_lshl_add_u32 v7, v8, 12, v7
        v_bfe_u32 v8, v2, 4, 3
        v_lshl_add_u32 v7, v8, 9, v7
        v_bfe_u32 v8, v2, 3, 1
        v_lshl_add_u32 v7, v8, 8, v7
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v8, v2, 2, 1
        v_lshl_add_u32 v7, v8, 3, v7
        v_and_b32 v8, 1, v2
        v_lshl_add_u32 v7, v8, 2, v7
        v_bfe_u32 v8, v2, 1, 1
        v_lshl_add_u32 v7, v8, 1, v7
        v_cvt_f16_f32 v5, v5
        global_store_short v7, v5, s[16:17]
.Lan_notile6:
        s_mov_b32 exec_lo, s37
        v_add_nc_u32 v2, 1792, v0
        v_cmp_gt_u32 vcc_lo, s6, v2
        s_and_saveexec_b32 s37, vcc_lo
        v_lshlrev_b32 v3, 2, v2
        global_load_dword v4, v3, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v5, v17, v21
        v_mul_f32 v5, v5, v4
        s_bitcmp1_b32 s73, 1
        s_cbranch_scc0 .Lan_nof327
        v_add_nc_u32 v6, s38, v2
        v_lshlrev_b32 v6, 2, v6
        global_store_dword v6, v5, s[14:15]
.Lan_nof327:
        s_bitcmp1_b32 s73, 2
        s_cbranch_scc0 .Lan_notile7
        v_lshrrev_b32 v7, 4, v22
        v_mul_lo_u32 v7, s39, v7
        v_and_b32 v8, 15, v22
        v_lshl_add_u32 v7, v8, 4, v7
        v_lshrrev_b32 v8, 7, v2
        v_lshl_add_u32 v7, v8, 12, v7
        v_bfe_u32 v8, v2, 4, 3
        v_lshl_add_u32 v7, v8, 9, v7
        v_bfe_u32 v8, v2, 3, 1
        v_lshl_add_u32 v7, v8, 8, v7
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v8, v2, 2, 1
        v_lshl_add_u32 v7, v8, 3, v7
        v_and_b32 v8, 1, v2
        v_lshl_add_u32 v7, v8, 2, v7
        v_bfe_u32 v8, v2, 1, 1
        v_lshl_add_u32 v7, v8, 1, v7
        v_cvt_f16_f32 v5, v5
        global_store_short v7, v5, s[16:17]
.Lan_notile7:
        s_mov_b32 exec_lo, s37
        s_branch .Lend
.Lrope_kv:
        s_lshl_b32 s27, s25, 4
        s_wait_alu 0xfffe
        s_add_u32 s28, s10, s27
        s_addc_u32 s29, s11, 0
        s_load_dwordx4 s[88:91], s[28:29], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        // s92 the block the written position lies in, s93 its row's byte offset in a cache
        s_lshr_b32 s27, s91, 4
        s_wait_alu 0xfffe
        s_add_u32 s27, s27, s89
        s_wait_alu 0xfffe
        s_lshl_b32 s27, s27, 2
        s_wait_alu 0xfffe
        s_add_u32 s28, s18, s27
        s_addc_u32 s29, s19, 0
        s_load_dword s92, s[28:29], 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s93, s92, 4
        s_and_b32 s27, s91, 15
        s_wait_alu 0xfffe
        s_add_u32 s93, s93, s27
        s_lshl_b32 s93, s93, 9
        s_mul_i32 s94, s25, 10240
        s_lshl_b32 s95, s88, 9
        s_lshl_b32 s96, s25, 13
        v_add_nc_u32 v2, 0, v0
        // a rotation pair of a query or key head
        v_cmp_gt_u32 vcc_lo, 1152, v2
        s_and_saveexec_b32 s97, vcc_lo
        s_cbranch_execz .Lrk_values0
        v_lshrrev_b32 v3, 6, v2
        v_and_b32 v4, 63, v2
        v_lshlrev_b32 v5, 7, v3
        v_add_nc_u32 v5, v5, v4
        v_lshlrev_b32 v5, 2, v5
        v_add_nc_u32 v5, s94, v5
        global_load_dword v6, v5, s[8:9]
        global_load_dword v7, v5, s[8:9] offset:256
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v11, v6
        v_mov_b32 v12, v7
        s_bitcmp1_b32 s72, 0
        s_cbranch_scc0 .Lrk_still0
        v_lshlrev_b32 v8, 2, v4
        v_add_nc_u32 v8, s95, v8
        global_load_dword v9, v8, s[12:13]
        global_load_dword v10, v8, s[12:13] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v11, v6, v9
        v_fma_f32 v11, -v7, v10, v11
        v_mul_f32 v12, v7, v9
        v_fma_f32 v12, v6, v10, v12
.Lrk_still0:
        v_cmp_gt_u32 vcc_lo, 16, v3
        s_and_saveexec_b32 s98, vcc_lo
        // a query head: its rotated halves to the queries' row
        v_lshlrev_b32 v13, 7, v3
        v_add_nc_u32 v13, v13, v4
        v_lshlrev_b32 v13, 2, v13
        v_add_nc_u32 v13, s96, v13
        global_store_dword v13, v11, s[20:21]
        global_store_dword v13, v12, s[20:21] offset:256
        // a key head: its rotated halves, half, to the cache row
        s_xor_b32 exec_lo, s98, exec_lo
        v_subrev_nc_u32 v13, 16, v3
        v_lshlrev_b32 v13, 7, v13
        v_add_nc_u32 v13, v13, v4
        v_lshlrev_b32 v13, 1, v13
        v_add_nc_u32 v13, s93, v13
        v_cvt_f16_f32 v11, v11
        v_cvt_f16_f32 v12, v12
        global_store_short v13, v11, s[14:15]
        global_store_short v13, v12, s[14:15] offset:128
        s_mov_b32 exec_lo, s98
.Lrk_values0:
        s_mov_b32 exec_lo, s97
        // a value element, half, to the cache row
        v_subrev_nc_u32 v13, 1152, v2
        v_cmp_gt_u32 vcc_lo, 256, v13
        s_and_saveexec_b32 s97, vcc_lo
        s_cbranch_execz .Lrk_next0
        v_add_nc_u32 v14, 2304, v13
        v_lshlrev_b32 v14, 2, v14
        v_add_nc_u32 v14, s94, v14
        global_load_dword v15, v14, s[8:9]
        v_lshlrev_b32 v13, 1, v13
        v_add_nc_u32 v13, s93, v13
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f16_f32 v15, v15
        global_store_short v13, v15, s[16:17]
.Lrk_next0:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s97
        v_add_nc_u32 v2, 256, v0
        // a rotation pair of a query or key head
        v_cmp_gt_u32 vcc_lo, 1152, v2
        s_and_saveexec_b32 s97, vcc_lo
        s_cbranch_execz .Lrk_values1
        v_lshrrev_b32 v3, 6, v2
        v_and_b32 v4, 63, v2
        v_lshlrev_b32 v5, 7, v3
        v_add_nc_u32 v5, v5, v4
        v_lshlrev_b32 v5, 2, v5
        v_add_nc_u32 v5, s94, v5
        global_load_dword v6, v5, s[8:9]
        global_load_dword v7, v5, s[8:9] offset:256
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v11, v6
        v_mov_b32 v12, v7
        s_bitcmp1_b32 s72, 0
        s_cbranch_scc0 .Lrk_still1
        v_lshlrev_b32 v8, 2, v4
        v_add_nc_u32 v8, s95, v8
        global_load_dword v9, v8, s[12:13]
        global_load_dword v10, v8, s[12:13] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v11, v6, v9
        v_fma_f32 v11, -v7, v10, v11
        v_mul_f32 v12, v7, v9
        v_fma_f32 v12, v6, v10, v12
.Lrk_still1:
        v_cmp_gt_u32 vcc_lo, 16, v3
        s_and_saveexec_b32 s98, vcc_lo
        // a query head: its rotated halves to the queries' row
        v_lshlrev_b32 v13, 7, v3
        v_add_nc_u32 v13, v13, v4
        v_lshlrev_b32 v13, 2, v13
        v_add_nc_u32 v13, s96, v13
        global_store_dword v13, v11, s[20:21]
        global_store_dword v13, v12, s[20:21] offset:256
        // a key head: its rotated halves, half, to the cache row
        s_xor_b32 exec_lo, s98, exec_lo
        v_subrev_nc_u32 v13, 16, v3
        v_lshlrev_b32 v13, 7, v13
        v_add_nc_u32 v13, v13, v4
        v_lshlrev_b32 v13, 1, v13
        v_add_nc_u32 v13, s93, v13
        v_cvt_f16_f32 v11, v11
        v_cvt_f16_f32 v12, v12
        global_store_short v13, v11, s[14:15]
        global_store_short v13, v12, s[14:15] offset:128
        s_mov_b32 exec_lo, s98
.Lrk_values1:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s97
        // a value element, half, to the cache row
        v_subrev_nc_u32 v13, 1152, v2
        v_cmp_gt_u32 vcc_lo, 256, v13
        s_and_saveexec_b32 s97, vcc_lo
        s_cbranch_execz .Lrk_next1
        v_add_nc_u32 v14, 2304, v13
        v_lshlrev_b32 v14, 2, v14
        v_add_nc_u32 v14, s94, v14
        global_load_dword v15, v14, s[8:9]
        v_lshlrev_b32 v13, 1, v13
        v_add_nc_u32 v13, s93, v13
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f16_f32 v15, v15
        global_store_short v13, v15, s[16:17]
.Lrk_next1:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s97
        v_add_nc_u32 v2, 512, v0
        // a rotation pair of a query or key head
        v_cmp_gt_u32 vcc_lo, 1152, v2
        s_and_saveexec_b32 s97, vcc_lo
        s_cbranch_execz .Lrk_values2
        v_lshrrev_b32 v3, 6, v2
        v_and_b32 v4, 63, v2
        v_lshlrev_b32 v5, 7, v3
        v_add_nc_u32 v5, v5, v4
        v_lshlrev_b32 v5, 2, v5
        v_add_nc_u32 v5, s94, v5
        global_load_dword v6, v5, s[8:9]
        global_load_dword v7, v5, s[8:9] offset:256
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v11, v6
        v_mov_b32 v12, v7
        s_bitcmp1_b32 s72, 0
        s_cbranch_scc0 .Lrk_still2
        v_lshlrev_b32 v8, 2, v4
        v_add_nc_u32 v8, s95, v8
        global_load_dword v9, v8, s[12:13]
        global_load_dword v10, v8, s[12:13] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v11, v6, v9
        v_fma_f32 v11, -v7, v10, v11
        v_mul_f32 v12, v7, v9
        v_fma_f32 v12, v6, v10, v12
.Lrk_still2:
        v_cmp_gt_u32 vcc_lo, 16, v3
        s_and_saveexec_b32 s98, vcc_lo
        // a query head: its rotated halves to the queries' row
        v_lshlrev_b32 v13, 7, v3
        v_add_nc_u32 v13, v13, v4
        v_lshlrev_b32 v13, 2, v13
        v_add_nc_u32 v13, s96, v13
        global_store_dword v13, v11, s[20:21]
        global_store_dword v13, v12, s[20:21] offset:256
        // a key head: its rotated halves, half, to the cache row
        s_xor_b32 exec_lo, s98, exec_lo
        v_subrev_nc_u32 v13, 16, v3
        v_lshlrev_b32 v13, 7, v13
        v_add_nc_u32 v13, v13, v4
        v_lshlrev_b32 v13, 1, v13
        v_add_nc_u32 v13, s93, v13
        v_cvt_f16_f32 v11, v11
        v_cvt_f16_f32 v12, v12
        global_store_short v13, v11, s[14:15]
        global_store_short v13, v12, s[14:15] offset:128
        s_mov_b32 exec_lo, s98
.Lrk_values2:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s97
        // a value element, half, to the cache row
        v_subrev_nc_u32 v13, 1152, v2
        v_cmp_gt_u32 vcc_lo, 256, v13
        s_and_saveexec_b32 s97, vcc_lo
        s_cbranch_execz .Lrk_next2
        v_add_nc_u32 v14, 2304, v13
        v_lshlrev_b32 v14, 2, v14
        v_add_nc_u32 v14, s94, v14
        global_load_dword v15, v14, s[8:9]
        v_lshlrev_b32 v13, 1, v13
        v_add_nc_u32 v13, s93, v13
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f16_f32 v15, v15
        global_store_short v13, v15, s[16:17]
.Lrk_next2:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s97
        v_add_nc_u32 v2, 768, v0
        // a rotation pair of a query or key head
        v_cmp_gt_u32 vcc_lo, 1152, v2
        s_and_saveexec_b32 s97, vcc_lo
        s_cbranch_execz .Lrk_values3
        v_lshrrev_b32 v3, 6, v2
        v_and_b32 v4, 63, v2
        v_lshlrev_b32 v5, 7, v3
        v_add_nc_u32 v5, v5, v4
        v_lshlrev_b32 v5, 2, v5
        v_add_nc_u32 v5, s94, v5
        global_load_dword v6, v5, s[8:9]
        global_load_dword v7, v5, s[8:9] offset:256
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v11, v6
        v_mov_b32 v12, v7
        s_bitcmp1_b32 s72, 0
        s_cbranch_scc0 .Lrk_still3
        v_lshlrev_b32 v8, 2, v4
        v_add_nc_u32 v8, s95, v8
        global_load_dword v9, v8, s[12:13]
        global_load_dword v10, v8, s[12:13] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v11, v6, v9
        v_fma_f32 v11, -v7, v10, v11
        v_mul_f32 v12, v7, v9
        v_fma_f32 v12, v6, v10, v12
.Lrk_still3:
        v_cmp_gt_u32 vcc_lo, 16, v3
        s_and_saveexec_b32 s98, vcc_lo
        // a query head: its rotated halves to the queries' row
        v_lshlrev_b32 v13, 7, v3
        v_add_nc_u32 v13, v13, v4
        v_lshlrev_b32 v13, 2, v13
        v_add_nc_u32 v13, s96, v13
        global_store_dword v13, v11, s[20:21]
        global_store_dword v13, v12, s[20:21] offset:256
        // a key head: its rotated halves, half, to the cache row
        s_xor_b32 exec_lo, s98, exec_lo
        v_subrev_nc_u32 v13, 16, v3
        v_lshlrev_b32 v13, 7, v13
        v_add_nc_u32 v13, v13, v4
        v_lshlrev_b32 v13, 1, v13
        v_add_nc_u32 v13, s93, v13
        v_cvt_f16_f32 v11, v11
        v_cvt_f16_f32 v12, v12
        global_store_short v13, v11, s[14:15]
        global_store_short v13, v12, s[14:15] offset:128
        s_mov_b32 exec_lo, s98
.Lrk_values3:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s97
        // a value element, half, to the cache row
        v_subrev_nc_u32 v13, 1152, v2
        v_cmp_gt_u32 vcc_lo, 256, v13
        s_and_saveexec_b32 s97, vcc_lo
        s_cbranch_execz .Lrk_next3
        v_add_nc_u32 v14, 2304, v13
        v_lshlrev_b32 v14, 2, v14
        v_add_nc_u32 v14, s94, v14
        global_load_dword v15, v14, s[8:9]
        v_lshlrev_b32 v13, 1, v13
        v_add_nc_u32 v13, s93, v13
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f16_f32 v15, v15
        global_store_short v13, v15, s[16:17]
.Lrk_next3:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s97
        v_add_nc_u32 v2, 1024, v0
        // a rotation pair of a query or key head
        v_cmp_gt_u32 vcc_lo, 1152, v2
        s_and_saveexec_b32 s97, vcc_lo
        s_cbranch_execz .Lrk_values4
        v_lshrrev_b32 v3, 6, v2
        v_and_b32 v4, 63, v2
        v_lshlrev_b32 v5, 7, v3
        v_add_nc_u32 v5, v5, v4
        v_lshlrev_b32 v5, 2, v5
        v_add_nc_u32 v5, s94, v5
        global_load_dword v6, v5, s[8:9]
        global_load_dword v7, v5, s[8:9] offset:256
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v11, v6
        v_mov_b32 v12, v7
        s_bitcmp1_b32 s72, 0
        s_cbranch_scc0 .Lrk_still4
        v_lshlrev_b32 v8, 2, v4
        v_add_nc_u32 v8, s95, v8
        global_load_dword v9, v8, s[12:13]
        global_load_dword v10, v8, s[12:13] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v11, v6, v9
        v_fma_f32 v11, -v7, v10, v11
        v_mul_f32 v12, v7, v9
        v_fma_f32 v12, v6, v10, v12
.Lrk_still4:
        v_cmp_gt_u32 vcc_lo, 16, v3
        s_and_saveexec_b32 s98, vcc_lo
        // a query head: its rotated halves to the queries' row
        v_lshlrev_b32 v13, 7, v3
        v_add_nc_u32 v13, v13, v4
        v_lshlrev_b32 v13, 2, v13
        v_add_nc_u32 v13, s96, v13
        global_store_dword v13, v11, s[20:21]
        global_store_dword v13, v12, s[20:21] offset:256
        // a key head: its rotated halves, half, to the cache row
        s_xor_b32 exec_lo, s98, exec_lo
        v_subrev_nc_u32 v13, 16, v3
        v_lshlrev_b32 v13, 7, v13
        v_add_nc_u32 v13, v13, v4
        v_lshlrev_b32 v13, 1, v13
        v_add_nc_u32 v13, s93, v13
        v_cvt_f16_f32 v11, v11
        v_cvt_f16_f32 v12, v12
        global_store_short v13, v11, s[14:15]
        global_store_short v13, v12, s[14:15] offset:128
        s_mov_b32 exec_lo, s98
.Lrk_values4:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s97
        // a value element, half, to the cache row
        v_subrev_nc_u32 v13, 1152, v2
        v_cmp_gt_u32 vcc_lo, 256, v13
        s_and_saveexec_b32 s97, vcc_lo
        s_cbranch_execz .Lrk_next4
        v_add_nc_u32 v14, 2304, v13
        v_lshlrev_b32 v14, 2, v14
        v_add_nc_u32 v14, s94, v14
        global_load_dword v15, v14, s[8:9]
        v_lshlrev_b32 v13, 1, v13
        v_add_nc_u32 v13, s93, v13
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f16_f32 v15, v15
        global_store_short v13, v15, s[16:17]
.Lrk_next4:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s97
        v_add_nc_u32 v2, 1280, v0
        // a rotation pair of a query or key head
        v_cmp_gt_u32 vcc_lo, 1152, v2
        s_and_saveexec_b32 s97, vcc_lo
        s_cbranch_execz .Lrk_values5
        v_lshrrev_b32 v3, 6, v2
        v_and_b32 v4, 63, v2
        v_lshlrev_b32 v5, 7, v3
        v_add_nc_u32 v5, v5, v4
        v_lshlrev_b32 v5, 2, v5
        v_add_nc_u32 v5, s94, v5
        global_load_dword v6, v5, s[8:9]
        global_load_dword v7, v5, s[8:9] offset:256
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v11, v6
        v_mov_b32 v12, v7
        s_bitcmp1_b32 s72, 0
        s_cbranch_scc0 .Lrk_still5
        v_lshlrev_b32 v8, 2, v4
        v_add_nc_u32 v8, s95, v8
        global_load_dword v9, v8, s[12:13]
        global_load_dword v10, v8, s[12:13] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v11, v6, v9
        v_fma_f32 v11, -v7, v10, v11
        v_mul_f32 v12, v7, v9
        v_fma_f32 v12, v6, v10, v12
.Lrk_still5:
        v_cmp_gt_u32 vcc_lo, 16, v3
        s_and_saveexec_b32 s98, vcc_lo
        // a query head: its rotated halves to the queries' row
        v_lshlrev_b32 v13, 7, v3
        v_add_nc_u32 v13, v13, v4
        v_lshlrev_b32 v13, 2, v13
        v_add_nc_u32 v13, s96, v13
        global_store_dword v13, v11, s[20:21]
        global_store_dword v13, v12, s[20:21] offset:256
        // a key head: its rotated halves, half, to the cache row
        s_xor_b32 exec_lo, s98, exec_lo
        v_subrev_nc_u32 v13, 16, v3
        v_lshlrev_b32 v13, 7, v13
        v_add_nc_u32 v13, v13, v4
        v_lshlrev_b32 v13, 1, v13
        v_add_nc_u32 v13, s93, v13
        v_cvt_f16_f32 v11, v11
        v_cvt_f16_f32 v12, v12
        global_store_short v13, v11, s[14:15]
        global_store_short v13, v12, s[14:15] offset:128
        s_mov_b32 exec_lo, s98
.Lrk_values5:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s97
        // a value element, half, to the cache row
        v_subrev_nc_u32 v13, 1152, v2
        v_cmp_gt_u32 vcc_lo, 256, v13
        s_and_saveexec_b32 s97, vcc_lo
        s_cbranch_execz .Lrk_next5
        v_add_nc_u32 v14, 2304, v13
        v_lshlrev_b32 v14, 2, v14
        v_add_nc_u32 v14, s94, v14
        global_load_dword v15, v14, s[8:9]
        v_lshlrev_b32 v13, 1, v13
        v_add_nc_u32 v13, s93, v13
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f16_f32 v15, v15
        global_store_short v13, v15, s[16:17]
.Lrk_next5:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s97
        s_branch .Lend
.Ltokens:
        v_cmp_gt_u32 vcc_lo, s6, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_cbranch_execz .Lend
        s_lshl_b32 s29, s25, 3
        s_add_u32 s38, s16, s29
        s_addc_u32 s39, s17, 0
        s_load_dwordx2 s[88:89], s[38:39], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mov_b32 v3, 0
        s_cmp_ge_u32 s88, 4
        s_cbranch_scc1 .Ltk_store
        s_mov_b64 s[90:91], s[14:15]
        s_cmp_eq_u32 s88, 2
        s_cselect_b64 s[90:91], s[12:13], s[90:91]
        s_cmp_eq_u32 s88, 1
        s_cselect_b64 s[90:91], s[10:11], s[90:91]
        s_cmp_eq_u32 s88, 0
        s_cselect_b64 s[90:91], s[8:9], s[90:91]
        s_mul_i32 s29, s89, s6
        v_add_nc_u32 v2, s29, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v3, v2, s[90:91]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ltk_store:
        s_bitcmp1_b32 s74, 0
        s_cbranch_scc1 .Ltk_tile
        s_mul_i32 s29, s25, s72
        s_wait_alu 0xfffe
        s_add_u32 s29, s29, s73
        s_wait_alu 0xfffe
        v_add_nc_u32 v2, s29, v1
        v_lshlrev_b32 v2, 2, v2
        global_store_dword v2, v3, s[18:19]
        s_branch .Lend
.Ltk_tile:
        v_add_nc_u32 v4, s73, v1
        v_mov_b32 v5, s25
        s_lshl_b32 s29, s72, 5
        v_lshrrev_b32 v6, 4, v5
        s_wait_alu 0xfffe
        v_mul_lo_u32 v6, s29, v6
        v_and_b32 v7, 15, v5
        v_lshl_add_u32 v6, v7, 4, v6
        v_lshrrev_b32 v7, 7, v4
        v_lshl_add_u32 v6, v7, 12, v6
        v_bfe_u32 v7, v4, 4, 3
        v_lshl_add_u32 v6, v7, 9, v6
        v_bfe_u32 v7, v4, 3, 1
        v_lshl_add_u32 v6, v7, 8, v6
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v7, v4, 2, 1
        v_lshl_add_u32 v6, v7, 3, v6
        v_and_b32 v7, 1, v4
        v_lshl_add_u32 v6, v7, 2, v6
        v_bfe_u32 v7, v4, 1, 1
        v_lshl_add_u32 v6, v7, 1, v6
        v_cvt_f16_f32 v3, v3
        global_store_short v6, v3, s[18:19]
        s_branch .Lend
.Lscatter:
        v_cmp_gt_u32 vcc_lo, s6, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_cbranch_execz .Lend
        s_lshl_b32 s29, s25, 2
        s_add_u32 s38, s10, s29
        s_addc_u32 s39, s11, 0
        s_load_dword s88, s[38:39], 0x0
        s_mul_i32 s29, s25, s6
        v_add_nc_u32 v2, s29, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v3, v2, s[8:9]
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_mul_i32 s29, s88, s72
        s_wait_alu 0xfffe
        s_add_u32 s29, s29, s73
        s_wait_alu 0xfffe
        v_add_nc_u32 v2, s29, v1
        v_lshlrev_b32 v2, 2, v2
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        global_store_dword v2, v3, s[12:13]
        s_branch .Lend
.Lbias_act:
        v_cmp_gt_u32 vcc_lo, s6, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_cbranch_execz .Lend
        v_mov_b32 v62, v1
        s_cmp_eq_u32 s80, 0
        s_cbranch_scc1 .Lba_whole
        v_mov_b32 v64, v1
        v_cvt_f32_u32 v63, s80
        v_rcp_iflag_f32 v63, v63
        s_nop 1
        v_mul_f32 v63, 0x3f7ffffc, v63
        v_cvt_f32_u32 v62, v64
        v_mul_f32 v63, v62, v63
        v_trunc_f32 v63, v63
        v_cvt_u32_f32 v63, v63
        v_mul_lo_u32 v62, s80, v63
        v_sub_u32 v62, v64, v62
        v_cmp_ge_u32 vcc_lo, v62, s80
        v_mov_b32 v64, s80
        v_cndmask_b32 v64, 0, v64, vcc_lo
        v_sub_u32 v62, v62, v64
        v_mov_b32 v64, 1
        v_cndmask_b32 v64, 0, v64, vcc_lo
        v_add_u32 v63, v63, v64
.Lba_whole:
        v_lshlrev_b32 v62, 2, v62
        global_load_dword v66, v62, s[10:11]
        s_mul_i32 s29, s25, s72
        v_add_nc_u32 v63, s29, v1
        v_lshlrev_b32 v63, 2, v63
        global_load_dword v3, v63, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v3, v3, v66
        s_cmp_eq_u32 s75, 1
        s_cbranch_scc1 .Lba_silu
        s_cmp_eq_u32 s75, 2
        s_cbranch_scc1 .Lba_fsq
        s_branch .Lba_store
.Lba_silu:
        v_mul_f32 v67, 0xbfb8aa3b, v3
        v_exp_f32 v67, v67
        v_add_f32 v67, 1.0, v67
        v_rcp_f32 v67, v67
        v_mul_f32 v3, v3, v67
        s_branch .Lba_store
.Lba_fsq:
        s_mov_b32 s88, 1
        s_cmp_eq_u32 s88, 0
        s_cbranch_scc1 .Lba_erf
        // the binary64 operators: x widened exactly
        v_cvt_f64_f32 v[4:5], v3
        s_cmp_eq_u32 s88, 1
        s_cbranch_scc1 .Lba_tanh
        s_cmp_eq_u32 s88, 2
        s_cbranch_scc1 .Lba_sin
        s_cmp_eq_u32 s88, 3
        s_cbranch_scc1 .Lba_cos
        s_cmp_eq_u32 s88, 4
        s_cbranch_scc1 .Lba_exp
        // softplus: y = tenta_exp(x)
        v_mov_b32 v8, v4
        v_mov_b32 v9, v5
        // tenta-exp: the masks of NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s34, v[8:9], v[8:9]
        s_mov_b32 s40, 0xfefa39ef
        s_mov_b32 s41, 0x40862e42
        v_cmp_lt_f64_e64 s35, s[40:41], v[8:9]
        s_mov_b32 s42, 0xd52d3052
        s_mov_b32 s43, 0xc0874910
        v_cmp_gt_f64_e64 s36, s[42:43], v[8:9]
        // k = floor(x * INV_LN2 + 0.5)
        s_mov_b32 s44, 0x652b82fe
        s_mov_b32 s45, 0x3ff71547
        v_mul_f64 v[12:13], s[44:45], v[8:9]
        v_add_f64 v[12:13], 0.5, v[12:13]
        v_floor_f64 v[12:13], v[12:13]
        v_cvt_i32_f64 v14, v[12:13]
        // r = (x - k * LN2_HI) - k * LN2_LO
        s_mov_b32 s46, 0xfee00000
        s_mov_b32 s47, 0x3fe62e42
        v_mul_f64 v[16:17], s[46:47], v[12:13]
        v_add_f64 v[16:17], v[8:9], -v[16:17]
        s_mov_b32 s48, 0x35793c76
        s_mov_b32 s49, 0x3dea39ef
        v_mul_f64 v[18:19], s[48:49], v[12:13]
        v_add_f64 v[16:17], v[16:17], -v[18:19]
        // Horner from c13 down
        v_mov_b32 v10, 0x13a86d09
        v_mov_b32 v11, 0x3de61246
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s50, 0xeff8d898
        s_mov_b32 s51, 0x3e21eed8
        v_add_f64 v[10:11], s[50:51], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s52, 0x67f544e4
        s_mov_b32 s53, 0x3e5ae645
        v_add_f64 v[10:11], s[52:53], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s54, 0xb7789f5c
        s_mov_b32 s55, 0x3e927e4f
        v_add_f64 v[10:11], s[54:55], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s56, 0xa556c734
        s_mov_b32 s57, 0x3ec71de3
        v_add_f64 v[10:11], s[56:57], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s58, 0x1a01a01a
        s_mov_b32 s59, 0x3efa01a0
        v_add_f64 v[10:11], s[58:59], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s60, 0x1a01a01a
        s_mov_b32 s61, 0x3f2a01a0
        v_add_f64 v[10:11], s[60:61], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s62, 0x16c16c17
        s_mov_b32 s63, 0x3f56c16c
        v_add_f64 v[10:11], s[62:63], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s64, 0x11111111
        s_mov_b32 s65, 0x3f811111
        v_add_f64 v[10:11], s[64:65], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s66, 0x55555555
        s_mov_b32 s67, 0x3fa55555
        v_add_f64 v[10:11], s[66:67], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0x3fc55555
        v_add_f64 v[10:11], s[68:69], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s70, 0x00000000
        s_mov_b32 s71, 0x3fe00000
        v_add_f64 v[10:11], s[70:71], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s40, 0x00000000
        s_mov_b32 s41, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[40:41], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s42, 0x00000000
        s_mov_b32 s43, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[42:43], v[10:11]
        // the scaling: a and b, then p = (p * 2^a) * 2^b
        v_mov_b32 v20, v14
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0x3ff
        v_add_nc_u32 v23, 0xfffffc01, v14
        v_cmp_lt_i32 vcc_lo, 0x3ff, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v22, vcc_lo
        v_cndmask_b32 v21, v21, v23, vcc_lo
        v_mov_b32 v22, 0xfffffc18
        v_add_nc_u32 v23, 0x3e8, v14
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v23, vcc_lo
        v_cndmask_b32 v21, v21, v22, vcc_lo
        v_add_nc_u32 v20, 0x3ff, v20
        v_lshlrev_b32 v25, 20, v20
        v_mov_b32 v24, 0
        v_add_nc_u32 v21, 0x3ff, v21
        v_lshlrev_b32 v27, 20, v21
        v_mov_b32 v26, 0
        v_mul_f64 v[10:11], v[10:11], v[24:25]
        v_mul_f64 v[10:11], v[10:11], v[26:27]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v10, v10, 0, s36
        v_cndmask_b32_e64 v11, v11, 0, s36
        v_cndmask_b32_e64 v10, v10, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v11, v11, v22, s35
        v_cndmask_b32_e64 v10, v10, v8, s34
        v_cndmask_b32_e64 v11, v11, v9, s34
        v_cmp_u_f64_e64 s30, v[4:5], v[4:5]
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0x40430000
        s_wait_alu 0xfffe
        v_cmp_le_f64_e64 s31, s[44:45], v[4:5]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0xc0440000
        s_wait_alu 0xfffe
        v_cmp_ge_f64_e64 s32, s[46:47], v[4:5]
        s_mov_b32 s48, 0x00000000
        s_mov_b32 s49, 0x3fb00000
        s_wait_alu 0xfffe
        v_cmp_gt_f64_e64 s33, s[48:49], v[10:11]
        // y < 0.0625: y * P(y)
        v_mov_b32 v28, 0x00000000
        v_mov_b32 v29, 0xbfb00000
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s50, 0x11111111
        s_mov_b32 s51, 0x3fb11111
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[50:51], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s52, 0x92492492
        s_mov_b32 s53, 0xbfb24924
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[52:53], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s54, 0x13b13b14
        s_mov_b32 s55, 0x3fb3b13b
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[54:55], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0xbfb55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[56:57], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s58, 0x745d1746
        s_mov_b32 s59, 0x3fb745d1
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[58:59], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s60, 0x9999999a
        s_mov_b32 s61, 0xbfb99999
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[60:61], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s62, 0x1c71c71c
        s_mov_b32 s63, 0x3fbc71c7
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[62:63], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s64, 0x00000000
        s_mov_b32 s65, 0xbfc00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[64:65], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s66, 0x92492492
        s_mov_b32 s67, 0x3fc24924
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[66:67], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0xbfc55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[68:69], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s70, 0x9999999a
        s_mov_b32 s71, 0x3fc99999
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[70:71], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s40, 0x00000000
        s_mov_b32 s41, 0xbfd00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[40:41], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s42, 0x55555555
        s_mov_b32 s43, 0x3fd55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[42:43], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0xbfe00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[44:45], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[46:47], v[28:29]
        v_mul_f64 v[28:29], v[10:11], v[28:29]
        // otherwise ln(u), u = 1 + y = m * 2^e with m in [sqrt(2)/2, sqrt(2))
        v_add_f64 v[30:31], 1.0, v[10:11]
        v_bfe_u32 v36, v31, 20, 11
        v_add_nc_u32 v36, 0xfffffc01, v36
        v_mov_b32 v32, v30
        v_and_b32 v33, 0x000fffff, v31
        v_or_b32 v33, 0x3ff00000, v33
        s_mov_b32 s48, 0x667f3bcd
        s_mov_b32 s49, 0x3ff6a09e
        s_wait_alu 0xfffe
        v_cmp_lt_f64_e32 vcc_lo, s[48:49], v[32:33]
        v_mul_f64 v[34:35], 0.5, v[32:33]
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v34, vcc_lo
        v_cndmask_b32 v33, v33, v35, vcc_lo
        v_add_nc_u32 v37, 1, v36
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[38:39], -1.0, v[32:33]
        v_add_f64 v[40:41], 1.0, v[32:33]
        v_div_scale_f64 v[50:51], null, v[40:41], v[40:41], v[38:39]
        v_rcp_f64 v[52:53], v[50:51]
        s_nop 3
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_div_scale_f64 v[56:57], vcc_lo, v[38:39], v[40:41], v[38:39]
        v_mul_f64 v[58:59], v[56:57], v[52:53]
        v_fma_f64 v[60:61], -v[50:51], v[58:59], v[56:57]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[60:61], v[60:61], v[52:53], v[58:59]
        v_div_fixup_f64 v[42:43], v[60:61], v[40:41], v[38:39]
        v_mul_f64 v[44:45], v[42:43], v[42:43]
        v_mov_b32 v46, 0x590b2164
        v_mov_b32 v47, 0x3fa642c8
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s50, 0x18618618
        s_mov_b32 s51, 0x3fa86186
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[50:51], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s52, 0xbca1af28
        s_mov_b32 s53, 0x3faaf286
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[52:53], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s54, 0x1e1e1e1e
        s_mov_b32 s55, 0x3fae1e1e
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[54:55], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s56, 0x11111111
        s_mov_b32 s57, 0x3fb11111
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[56:57], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s58, 0x13b13b14
        s_mov_b32 s59, 0x3fb3b13b
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[58:59], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s60, 0x745d1746
        s_mov_b32 s61, 0x3fb745d1
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[60:61], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s62, 0x1c71c71c
        s_mov_b32 s63, 0x3fbc71c7
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[62:63], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s64, 0x92492492
        s_mov_b32 s65, 0x3fc24924
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[64:65], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s66, 0x9999999a
        s_mov_b32 s67, 0x3fc99999
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[66:67], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0x3fd55555
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[68:69], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s70, 0x00000000
        s_mov_b32 s71, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[70:71], v[46:47]
        v_mul_f64 v[42:43], 2.0, v[42:43]
        v_mul_f64 v[30:31], v[42:43], v[46:47]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[48:49], v36
        s_mov_b32 s40, 0x35793c76
        s_mov_b32 s41, 0x3dea39ef
        s_wait_alu 0xfffe
        v_mul_f64 v[44:45], s[40:41], v[48:49]
        v_add_f64 v[30:31], v[44:45], v[30:31]
        s_mov_b32 s42, 0xfee00000
        s_mov_b32 s43, 0x3fe62e42
        s_wait_alu 0xfffe
        v_mul_f64 v[44:45], s[42:43], v[48:49]
        v_add_f64 v[6:7], v[44:45], v[30:31]
        // the series below 0.0625, e^x from -40 down, x from 38 up, NaN itself
        v_cndmask_b32_e64 v6, v6, v28, s33
        v_cndmask_b32_e64 v7, v7, v29, s33
        v_cndmask_b32_e64 v6, v6, v10, s32
        v_cndmask_b32_e64 v7, v7, v11, s32
        v_cndmask_b32_e64 v6, v6, v4, s31
        v_cndmask_b32_e64 v7, v7, v5, s31
        v_cndmask_b32_e64 v6, v6, v4, s30
        v_cndmask_b32_e64 v7, v7, v5, s30
        s_branch .Lba_round
.Lba_tanh:
        // tanh: the masks of NaN and x < 0; a = x < 0 ? -x : x
        v_cmp_u_f64_e64 s30, v[4:5], v[4:5]
        v_cmp_gt_f64_e64 s31, 0, v[4:5]
        v_mov_b32 v28, v4
        v_mov_b32 v29, v5
        v_xor_b32 v34, 0x80000000, v29
        v_cndmask_b32_e64 v29, v29, v34, s31
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0x40340000
        v_cmp_le_f64_e64 s32, s[44:45], v[28:29]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0x3fb00000
        v_cmp_gt_f64_e64 s33, s[46:47], v[28:29]
        // a < 0.0625: y = x * P(x * x)
        v_mul_f64 v[30:31], v[4:5], v[4:5]
        v_mov_b32 v32, 0x452b75e3
        v_mov_b32 v33, 0xbf57da36
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s48, 0x0e157de0
        s_mov_b32 s49, 0x3f6d6d3d
        v_add_f64 v[32:33], s[48:49], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s50, 0x55e6c23d
        s_mov_b32 s51, 0xbf8226e3
        v_add_f64 v[32:33], s[50:51], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s52, 0x882c10fa
        s_mov_b32 s53, 0x3f9664f4
        v_add_f64 v[32:33], s[52:53], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s54, 0x1ba1ba1c
        s_mov_b32 s55, 0xbfaba1ba
        v_add_f64 v[32:33], s[54:55], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s56, 0x11111111
        s_mov_b32 s57, 0x3fc11111
        v_add_f64 v[32:33], s[56:57], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0xbfd55555
        v_add_f64 v[32:33], s[58:59], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3ff00000
        v_add_f64 v[32:33], s[60:61], v[32:33]
        v_mul_f64 v[32:33], v[4:5], v[32:33]
        // otherwise: e = tenta_exp(2 * a), y = 1 - 2 / (e + 1), the sign of x
        v_mul_f64 v[8:9], 2.0, v[28:29]
        // tenta-exp: the masks of NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s34, v[8:9], v[8:9]
        s_mov_b32 s62, 0xfefa39ef
        s_mov_b32 s63, 0x40862e42
        v_cmp_lt_f64_e64 s35, s[62:63], v[8:9]
        s_mov_b32 s64, 0xd52d3052
        s_mov_b32 s65, 0xc0874910
        v_cmp_gt_f64_e64 s36, s[64:65], v[8:9]
        // k = floor(x * INV_LN2 + 0.5)
        s_mov_b32 s66, 0x652b82fe
        s_mov_b32 s67, 0x3ff71547
        v_mul_f64 v[12:13], s[66:67], v[8:9]
        v_add_f64 v[12:13], 0.5, v[12:13]
        v_floor_f64 v[12:13], v[12:13]
        v_cvt_i32_f64 v14, v[12:13]
        // r = (x - k * LN2_HI) - k * LN2_LO
        s_mov_b32 s68, 0xfee00000
        s_mov_b32 s69, 0x3fe62e42
        v_mul_f64 v[16:17], s[68:69], v[12:13]
        v_add_f64 v[16:17], v[8:9], -v[16:17]
        s_mov_b32 s70, 0x35793c76
        s_mov_b32 s71, 0x3dea39ef
        v_mul_f64 v[18:19], s[70:71], v[12:13]
        v_add_f64 v[16:17], v[16:17], -v[18:19]
        // Horner from c13 down
        v_mov_b32 v10, 0x13a86d09
        v_mov_b32 v11, 0x3de61246
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s40, 0xeff8d898
        s_mov_b32 s41, 0x3e21eed8
        v_add_f64 v[10:11], s[40:41], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s42, 0x67f544e4
        s_mov_b32 s43, 0x3e5ae645
        v_add_f64 v[10:11], s[42:43], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s44, 0xb7789f5c
        s_mov_b32 s45, 0x3e927e4f
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[44:45], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s46, 0xa556c734
        s_mov_b32 s47, 0x3ec71de3
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[46:47], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s48, 0x1a01a01a
        s_mov_b32 s49, 0x3efa01a0
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[48:49], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s50, 0x1a01a01a
        s_mov_b32 s51, 0x3f2a01a0
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[50:51], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s52, 0x16c16c17
        s_mov_b32 s53, 0x3f56c16c
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[52:53], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s54, 0x11111111
        s_mov_b32 s55, 0x3f811111
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[54:55], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0x3fa55555
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[56:57], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0x3fc55555
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[58:59], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3fe00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[60:61], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s62, 0x00000000
        s_mov_b32 s63, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[62:63], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s64, 0x00000000
        s_mov_b32 s65, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[64:65], v[10:11]
        // the scaling: a and b, then p = (p * 2^a) * 2^b
        v_mov_b32 v20, v14
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0x3ff
        v_add_nc_u32 v23, 0xfffffc01, v14
        v_cmp_lt_i32 vcc_lo, 0x3ff, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v22, vcc_lo
        v_cndmask_b32 v21, v21, v23, vcc_lo
        v_mov_b32 v22, 0xfffffc18
        v_add_nc_u32 v23, 0x3e8, v14
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v23, vcc_lo
        v_cndmask_b32 v21, v21, v22, vcc_lo
        v_add_nc_u32 v20, 0x3ff, v20
        v_lshlrev_b32 v25, 20, v20
        v_mov_b32 v24, 0
        v_add_nc_u32 v21, 0x3ff, v21
        v_lshlrev_b32 v27, 20, v21
        v_mov_b32 v26, 0
        v_mul_f64 v[10:11], v[10:11], v[24:25]
        v_mul_f64 v[10:11], v[10:11], v[26:27]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v10, v10, 0, s36
        v_cndmask_b32_e64 v11, v11, 0, s36
        v_cndmask_b32_e64 v10, v10, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v11, v11, v22, s35
        v_cndmask_b32_e64 v10, v10, v8, s34
        v_cndmask_b32_e64 v11, v11, v9, s34
        v_add_f64 v[38:39], 1.0, v[10:11]
        v_mov_b32 v36, 0x00000000
        v_mov_b32 v37, 0x40000000
        v_div_scale_f64 v[50:51], null, v[38:39], v[38:39], v[36:37]
        v_rcp_f64 v[52:53], v[50:51]
        s_nop 3
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_div_scale_f64 v[56:57], vcc_lo, v[36:37], v[38:39], v[36:37]
        v_mul_f64 v[58:59], v[56:57], v[52:53]
        v_fma_f64 v[60:61], -v[50:51], v[58:59], v[56:57]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[60:61], v[60:61], v[52:53], v[58:59]
        v_div_fixup_f64 v[40:41], v[60:61], v[38:39], v[36:37]
        v_add_f64 v[6:7], 1.0, -v[40:41]
        v_xor_b32 v34, 0x80000000, v7
        v_cndmask_b32_e64 v7, v7, v34, s31
        // the series below 0.0625, +-1 from 20, NaN itself
        v_cndmask_b32_e64 v6, v6, v32, s33
        v_cndmask_b32_e64 v7, v7, v33, s33
        v_mov_b32 v36, 0x00000000
        v_mov_b32 v37, 0x3ff00000
        v_xor_b32 v34, 0x80000000, v37
        v_cndmask_b32_e64 v37, v37, v34, s31
        v_cndmask_b32_e64 v6, v6, v36, s32
        v_cndmask_b32_e64 v7, v7, v37, s32
        v_cndmask_b32_e64 v6, v6, v4, s30
        v_cndmask_b32_e64 v7, v7, v5, s30
        s_branch .Lba_round
.Lba_sin:
        // the masks: outside the definition (NaN, an infinity, |x| >= 2^40)
        v_mov_b32 v28, v4
        v_and_b32 v29, 0x7fffffff, v5
        s_mov_b32 s66, 0x00000000
        s_mov_b32 s67, 0x42700000
        v_cmp_nlt_f64_e64 s30, v[28:29], s[66:67]
        // k = floor(x * 2/pi + 0.5); r = ((x - k * pio2_1) - k * pio2_2) - k * pio2_3
        s_mov_b32 s68, 0x6dc9c883
        s_mov_b32 s69, 0x3fe45f30
        v_mul_f64 v[30:31], s[68:69], v[4:5]
        v_add_f64 v[30:31], 0.5, v[30:31]
        v_floor_f64 v[30:31], v[30:31]
        s_mov_b32 s70, 0x54400000
        s_mov_b32 s71, 0x3ff921fb
        v_mul_f64 v[34:35], s[70:71], v[30:31]
        v_add_f64 v[32:33], v[4:5], -v[34:35]
        s_mov_b32 s40, 0x1a600000
        s_mov_b32 s41, 0x3dd0b461
        v_mul_f64 v[34:35], s[40:41], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        s_mov_b32 s42, 0x2e000000
        s_mov_b32 s43, 0x3ba3198a
        v_mul_f64 v[34:35], s[42:43], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        // the quadrant k mod 4 (exact: k - 4 * floor(k / 4)), as an integer
        v_mul_f64 v[34:35], 0.25, v[30:31]
        v_floor_f64 v[34:35], v[34:35]
        v_mul_f64 v[34:35], 4.0, v[34:35]
        v_add_f64 v[34:35], v[30:31], -v[34:35]
        v_cvt_i32_f64 v42, v[34:35]
        // sin(r) = r * S(r * r), cos(r) = C(r * r)
        v_mul_f64 v[36:37], v[32:33], v[32:33]
        v_mov_b32 v38, 0x46814157
        v_mov_b32 v39, 0xbc62f49b
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s44, 0x7030ad4a
        s_mov_b32 s45, 0x3ce952c7
        v_add_f64 v[38:39], s[44:45], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s46, 0xe733b81f
        s_mov_b32 s47, 0xbd6ae7f3
        v_add_f64 v[38:39], s[46:47], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s48, 0x13a86d09
        s_mov_b32 s49, 0x3de61246
        v_add_f64 v[38:39], s[48:49], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s50, 0x67f544e4
        s_mov_b32 s51, 0xbe5ae645
        v_add_f64 v[38:39], s[50:51], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s52, 0xa556c734
        s_mov_b32 s53, 0x3ec71de3
        v_add_f64 v[38:39], s[52:53], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s54, 0x1a01a01a
        s_mov_b32 s55, 0xbf2a01a0
        v_add_f64 v[38:39], s[54:55], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s56, 0x11111111
        s_mov_b32 s57, 0x3f811111
        v_add_f64 v[38:39], s[56:57], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0xbfc55555
        v_add_f64 v[38:39], s[58:59], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3ff00000
        v_add_f64 v[38:39], s[60:61], v[38:39]
        v_mul_f64 v[38:39], v[32:33], v[38:39]
        v_mov_b32 v40, 0x63b97d97
        v_mov_b32 v41, 0xbca68278
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s62, 0xe733b81f
        s_mov_b32 s63, 0x3d2ae7f3
        v_add_f64 v[40:41], s[62:63], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s64, 0xa8c07c9d
        s_mov_b32 s65, 0xbda93974
        v_add_f64 v[40:41], s[64:65], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s66, 0xeff8d898
        s_mov_b32 s67, 0x3e21eed8
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[66:67], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s68, 0xb7789f5c
        s_mov_b32 s69, 0xbe927e4f
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[68:69], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s70, 0x1a01a01a
        s_mov_b32 s71, 0x3efa01a0
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[70:71], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s40, 0x16c16c17
        s_mov_b32 s41, 0xbf56c16c
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[40:41], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s42, 0x55555555
        s_mov_b32 s43, 0x3fa55555
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0xbfe00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[44:45], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[46:47], v[40:41]
        // odd quadrants take the other polynomial
        v_and_b32 v43, 1, v42
        v_cmp_ne_u32_e64 s31, 0, v43
        v_mov_b32 v6, v38
        v_mov_b32 v7, v39
        v_cndmask_b32_e64 v6, v6, v40, s31
        v_cndmask_b32_e64 v7, v7, v41, s31
        // sin negates in quadrants 2 and 3
        v_and_b32 v43, 2, v42
        v_cmp_ne_u32_e64 s32, 0, v43
        v_xor_b32 v43, 0x80000000, v7
        v_cndmask_b32_e64 v7, v7, v43, s32
        // sin(+-0) = +-0
        v_cmp_eq_f64_e64 s33, 0, v[4:5]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v6, v6, v4, s33
        v_cndmask_b32_e64 v7, v7, v5, s33
        // outside the definition: NaN
        v_mov_b32 v34, 0x00000000
        v_mov_b32 v35, 0x7ff80000
        v_cndmask_b32_e64 v6, v6, v34, s30
        v_cndmask_b32_e64 v7, v7, v35, s30
        s_branch .Lba_round
.Lba_cos:
        // the masks: outside the definition (NaN, an infinity, |x| >= 2^40)
        v_mov_b32 v28, v4
        v_and_b32 v29, 0x7fffffff, v5
        s_mov_b32 s48, 0x00000000
        s_mov_b32 s49, 0x42700000
        v_cmp_nlt_f64_e64 s30, v[28:29], s[48:49]
        // k = floor(x * 2/pi + 0.5); r = ((x - k * pio2_1) - k * pio2_2) - k * pio2_3
        s_mov_b32 s50, 0x6dc9c883
        s_mov_b32 s51, 0x3fe45f30
        v_mul_f64 v[30:31], s[50:51], v[4:5]
        v_add_f64 v[30:31], 0.5, v[30:31]
        v_floor_f64 v[30:31], v[30:31]
        s_mov_b32 s52, 0x54400000
        s_mov_b32 s53, 0x3ff921fb
        v_mul_f64 v[34:35], s[52:53], v[30:31]
        v_add_f64 v[32:33], v[4:5], -v[34:35]
        s_mov_b32 s54, 0x1a600000
        s_mov_b32 s55, 0x3dd0b461
        v_mul_f64 v[34:35], s[54:55], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        s_mov_b32 s56, 0x2e000000
        s_mov_b32 s57, 0x3ba3198a
        v_mul_f64 v[34:35], s[56:57], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        // the quadrant k mod 4 (exact: k - 4 * floor(k / 4)), as an integer
        v_mul_f64 v[34:35], 0.25, v[30:31]
        v_floor_f64 v[34:35], v[34:35]
        v_mul_f64 v[34:35], 4.0, v[34:35]
        v_add_f64 v[34:35], v[30:31], -v[34:35]
        v_cvt_i32_f64 v42, v[34:35]
        // sin(r) = r * S(r * r), cos(r) = C(r * r)
        v_mul_f64 v[36:37], v[32:33], v[32:33]
        v_mov_b32 v38, 0x46814157
        v_mov_b32 v39, 0xbc62f49b
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s58, 0x7030ad4a
        s_mov_b32 s59, 0x3ce952c7
        v_add_f64 v[38:39], s[58:59], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s60, 0xe733b81f
        s_mov_b32 s61, 0xbd6ae7f3
        v_add_f64 v[38:39], s[60:61], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s62, 0x13a86d09
        s_mov_b32 s63, 0x3de61246
        v_add_f64 v[38:39], s[62:63], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s64, 0x67f544e4
        s_mov_b32 s65, 0xbe5ae645
        v_add_f64 v[38:39], s[64:65], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s66, 0xa556c734
        s_mov_b32 s67, 0x3ec71de3
        v_add_f64 v[38:39], s[66:67], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s68, 0x1a01a01a
        s_mov_b32 s69, 0xbf2a01a0
        v_add_f64 v[38:39], s[68:69], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s70, 0x11111111
        s_mov_b32 s71, 0x3f811111
        v_add_f64 v[38:39], s[70:71], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s40, 0x55555555
        s_mov_b32 s41, 0xbfc55555
        v_add_f64 v[38:39], s[40:41], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s42, 0x00000000
        s_mov_b32 s43, 0x3ff00000
        v_add_f64 v[38:39], s[42:43], v[38:39]
        v_mul_f64 v[38:39], v[32:33], v[38:39]
        v_mov_b32 v40, 0x63b97d97
        v_mov_b32 v41, 0xbca68278
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s44, 0xe733b81f
        s_mov_b32 s45, 0x3d2ae7f3
        v_add_f64 v[40:41], s[44:45], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s46, 0xa8c07c9d
        s_mov_b32 s47, 0xbda93974
        v_add_f64 v[40:41], s[46:47], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s48, 0xeff8d898
        s_mov_b32 s49, 0x3e21eed8
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[48:49], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s50, 0xb7789f5c
        s_mov_b32 s51, 0xbe927e4f
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[50:51], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s52, 0x1a01a01a
        s_mov_b32 s53, 0x3efa01a0
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[52:53], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s54, 0x16c16c17
        s_mov_b32 s55, 0xbf56c16c
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[54:55], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0x3fa55555
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[56:57], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s58, 0x00000000
        s_mov_b32 s59, 0xbfe00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[58:59], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[60:61], v[40:41]
        // odd quadrants take the other polynomial
        v_and_b32 v43, 1, v42
        v_cmp_ne_u32_e64 s31, 0, v43
        v_mov_b32 v6, v40
        v_mov_b32 v7, v41
        v_cndmask_b32_e64 v6, v6, v38, s31
        v_cndmask_b32_e64 v7, v7, v39, s31
        // cos negates in quadrants 1 and 2: bit 0 xor bit 1
        v_lshrrev_b32 v43, 1, v42
        v_xor_b32 v43, v43, v42
        v_and_b32 v43, 1, v43
        v_cmp_ne_u32_e64 s32, 0, v43
        v_xor_b32 v43, 0x80000000, v7
        v_cndmask_b32_e64 v7, v7, v43, s32
        // outside the definition: NaN
        v_mov_b32 v34, 0x00000000
        v_mov_b32 v35, 0x7ff80000
        v_cndmask_b32_e64 v6, v6, v34, s30
        v_cndmask_b32_e64 v7, v7, v35, s30
        s_branch .Lba_round
.Lba_exp:
        v_mov_b32 v8, v4
        v_mov_b32 v9, v5
        // tenta-exp: the masks of NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s34, v[8:9], v[8:9]
        s_mov_b32 s62, 0xfefa39ef
        s_mov_b32 s63, 0x40862e42
        v_cmp_lt_f64_e64 s35, s[62:63], v[8:9]
        s_mov_b32 s64, 0xd52d3052
        s_mov_b32 s65, 0xc0874910
        v_cmp_gt_f64_e64 s36, s[64:65], v[8:9]
        // k = floor(x * INV_LN2 + 0.5)
        s_mov_b32 s66, 0x652b82fe
        s_mov_b32 s67, 0x3ff71547
        v_mul_f64 v[12:13], s[66:67], v[8:9]
        v_add_f64 v[12:13], 0.5, v[12:13]
        v_floor_f64 v[12:13], v[12:13]
        v_cvt_i32_f64 v14, v[12:13]
        // r = (x - k * LN2_HI) - k * LN2_LO
        s_mov_b32 s68, 0xfee00000
        s_mov_b32 s69, 0x3fe62e42
        v_mul_f64 v[16:17], s[68:69], v[12:13]
        v_add_f64 v[16:17], v[8:9], -v[16:17]
        s_mov_b32 s70, 0x35793c76
        s_mov_b32 s71, 0x3dea39ef
        v_mul_f64 v[18:19], s[70:71], v[12:13]
        v_add_f64 v[16:17], v[16:17], -v[18:19]
        // Horner from c13 down
        v_mov_b32 v10, 0x13a86d09
        v_mov_b32 v11, 0x3de61246
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s40, 0xeff8d898
        s_mov_b32 s41, 0x3e21eed8
        v_add_f64 v[10:11], s[40:41], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s42, 0x67f544e4
        s_mov_b32 s43, 0x3e5ae645
        v_add_f64 v[10:11], s[42:43], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s44, 0xb7789f5c
        s_mov_b32 s45, 0x3e927e4f
        v_add_f64 v[10:11], s[44:45], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s46, 0xa556c734
        s_mov_b32 s47, 0x3ec71de3
        v_add_f64 v[10:11], s[46:47], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s48, 0x1a01a01a
        s_mov_b32 s49, 0x3efa01a0
        v_add_f64 v[10:11], s[48:49], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s50, 0x1a01a01a
        s_mov_b32 s51, 0x3f2a01a0
        v_add_f64 v[10:11], s[50:51], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s52, 0x16c16c17
        s_mov_b32 s53, 0x3f56c16c
        v_add_f64 v[10:11], s[52:53], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s54, 0x11111111
        s_mov_b32 s55, 0x3f811111
        v_add_f64 v[10:11], s[54:55], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0x3fa55555
        v_add_f64 v[10:11], s[56:57], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0x3fc55555
        v_add_f64 v[10:11], s[58:59], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3fe00000
        v_add_f64 v[10:11], s[60:61], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s62, 0x00000000
        s_mov_b32 s63, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[62:63], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s64, 0x00000000
        s_mov_b32 s65, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[64:65], v[10:11]
        // the scaling: a and b, then p = (p * 2^a) * 2^b
        v_mov_b32 v20, v14
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0x3ff
        v_add_nc_u32 v23, 0xfffffc01, v14
        v_cmp_lt_i32 vcc_lo, 0x3ff, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v22, vcc_lo
        v_cndmask_b32 v21, v21, v23, vcc_lo
        v_mov_b32 v22, 0xfffffc18
        v_add_nc_u32 v23, 0x3e8, v14
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v23, vcc_lo
        v_cndmask_b32 v21, v21, v22, vcc_lo
        v_add_nc_u32 v20, 0x3ff, v20
        v_lshlrev_b32 v25, 20, v20
        v_mov_b32 v24, 0
        v_add_nc_u32 v21, 0x3ff, v21
        v_lshlrev_b32 v27, 20, v21
        v_mov_b32 v26, 0
        v_mul_f64 v[10:11], v[10:11], v[24:25]
        v_mul_f64 v[10:11], v[10:11], v[26:27]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v10, v10, 0, s36
        v_cndmask_b32_e64 v11, v11, 0, s36
        v_cndmask_b32_e64 v10, v10, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v11, v11, v22, s35
        v_cndmask_b32_e64 v10, v10, v8, s34
        v_cndmask_b32_e64 v11, v11, v9, s34
        v_mov_b32 v6, v10
        v_mov_b32 v7, v11
.Lba_round:
        // rounded once to binary32
        v_cvt_f32_f64 v3, v[6:7]
        s_branch .Lba_end
.Lba_erf:
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s30, v3, v3
        v_and_b32 v28, 0x80000000, v3
        v_and_b32 v29, 0x7fffffff, v3
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v30, v29, v29
        v_mul_f32 v30, 2.0, v30
        v_add_f32 v30, -1.0, v30
        v_mov_b32 v31, 0xaf6050a4
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x318e34b9, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xb3a14f68, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x35a4326c, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xb7931cc9, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x39641552, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xbb15c816, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x3ca2a1b4, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xbe0fe8b1, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x3f7728f6, v31
        v_mul_f32 v31, v29, v31
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v30, 0x3f2f57ac, v29
        v_add_f32 v30, 0xbfd7abd6, v30
        v_mov_b32 v32, 0x3964b69f
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x37747a27, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbad4cbbe, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3acf644c, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3b5a7ffc, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbc13dc7b, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3bf0d391, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3bd4b623, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbce90c2b, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3d38c34d, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbd388367, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3cfaac72, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbc643668, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3b7e27e8, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3f7fdf03, v32
        v_mov_b32 v33, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v32
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v33, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v29
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v31, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v29
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v33, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v32, v32, v28
        v_cndmask_b32_e64 v3, v32, v3, s30
.Lba_end:
        v_mul_f32 v3, s76, v3
        v_rndne_f32 v3, v3
        v_mov_b32 v67, s76
        v_div_scale_f32 v68, null, v67, v67, v3
        v_rcp_f32 v69, v68
        v_xor_b32 v68, 0x80000000, v68
        v_fma_f32 v70, v68, v69, 1.0
        v_fmac_f32 v69, v70, v69
        v_div_scale_f32 v70, vcc_lo, v3, v67, v3
        v_mul_f32 v71, v70, v69
        v_fma_f32 v72, v68, v71, v70
        v_fmac_f32 v71, v72, v69
        v_fmac_f32 v70, v68, v71
        s_wait_alu 0xfffd
        v_div_fmas_f32 v68, v70, v69, v71
        v_div_fixup_f32 v3, v68, v67, v3
.Lba_store:
        s_bitcmp1_b32 s77, 0
        s_cbranch_scc0 .Lba_tile
        s_mul_i32 s29, s25, s73
        s_wait_alu 0xfffe
        s_add_u32 s29, s29, s74
        s_wait_alu 0xfffe
        v_add_nc_u32 v63, s29, v1
        v_lshlrev_b32 v63, 2, v63
        v_mov_b32 v66, v3
        s_bitcmp1_b32 s77, 2
        s_cbranch_scc0 .Lba_written
        global_load_dword v66, v63, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v66, v66, v3
.Lba_written:
        global_store_dword v63, v66, s[12:13]
.Lba_tile:
        s_bitcmp1_b32 s77, 1
        s_cbranch_scc0 .Lend
        v_add_nc_u32 v64, s79, v1
        v_mov_b32 v65, s25
        s_lshl_b32 s29, s78, 5
        v_lshrrev_b32 v66, 4, v65
        s_wait_alu 0xfffe
        v_mul_lo_u32 v66, s29, v66
        v_and_b32 v67, 15, v65
        v_lshl_add_u32 v66, v67, 4, v66
        v_lshrrev_b32 v67, 7, v64
        v_lshl_add_u32 v66, v67, 12, v66
        v_bfe_u32 v67, v64, 4, 3
        v_lshl_add_u32 v66, v67, 9, v66
        v_bfe_u32 v67, v64, 3, 1
        v_lshl_add_u32 v66, v67, 8, v66
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v67, v64, 2, 1
        v_lshl_add_u32 v66, v67, 3, v66
        v_and_b32 v67, 1, v64
        v_lshl_add_u32 v66, v67, 2, v66
        v_bfe_u32 v67, v64, 1, 1
        v_lshl_add_u32 v66, v67, 1, v66
        v_cvt_f16_f32 v3, v3
        global_store_short v66, v3, s[14:15]
        s_branch .Lend
.Lsilu_mul:
        v_cmp_gt_u32 vcc_lo, s6, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_cbranch_execz .Lend
        s_lshl_b32 s29, s6, 1
        s_mul_i32 s29, s25, s29
        v_add_nc_u32 v2, s29, v1
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v3, v2, s[8:9]
        s_lshl_b32 s29, s6, 2
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s29, v2
        global_load_dword v5, v4, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v6, v6
        v_mul_f32 v3, v3, v6
        v_mul_f32 v3, v3, v5
        v_mov_b32 v7, s25
        s_lshl_b32 s29, s6, 5
        v_lshrrev_b32 v8, 4, v7
        s_wait_alu 0xfffe
        v_mul_lo_u32 v8, s29, v8
        v_and_b32 v9, 15, v7
        v_lshl_add_u32 v8, v9, 4, v8
        v_lshrrev_b32 v9, 7, v1
        v_lshl_add_u32 v8, v9, 12, v8
        v_bfe_u32 v9, v1, 4, 3
        v_lshl_add_u32 v8, v9, 9, v8
        v_bfe_u32 v9, v1, 3, 1
        v_lshl_add_u32 v8, v9, 8, v8
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v9, v1, 2, 1
        v_lshl_add_u32 v8, v9, 3, v8
        v_and_b32 v9, 1, v1
        v_lshl_add_u32 v8, v9, 2, v8
        v_bfe_u32 v9, v1, 1, 1
        v_lshl_add_u32 v8, v9, 1, v8
        v_cvt_f16_f32 v3, v3
        global_store_short v8, v3, s[10:11]
        s_branch .Lend
.Lcfg_euler:
        s_lshl_b32 s29, s25, 11
        v_lshlrev_b32 v2, 2, v0
        v_add_nc_u32 v3, s29, v2
        global_load_dword v4, v3, s[8:9]
        global_load_dword v5, v3, s[8:9] offset:1024
        v_and_b32 v6, s72, v0
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v7, v6, s[10:11]
        s_lshl_b32 s29, s25, 4
        s_wait_alu 0xfffe
        s_add_u32 s38, s12, s29
        s_addc_u32 s39, s13, 0
        s_load_dwordx4 s[88:91], s[38:39], 0x0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_add_f32 v4, v4, v7
        v_add_f32 v5, v5, v7
        v_mul_f32 v8, v4, v5
        v_mul_f32 v9, v5, v5
        v_lshlrev_b32 v30, 2, v0
        ds_store_b32 v30, v8
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_and_b32 v30, 31, v0
        v_lshlrev_b32 v30, 5, v30
        ds_load_b128 v[31:34], v30
        ds_load_b128 v[35:38], v30 offset:16
        s_wait_dscnt 0x0
        v_mov_b32 v39, v31
        v_add_f32 v39, v39, v32
        v_add_f32 v39, v39, v33
        v_add_f32 v39, v39, v34
        v_add_f32 v39, v39, v35
        v_add_f32 v39, v39, v36
        v_add_f32 v39, v39, v37
        v_add_f32 v39, v39, v38
        v_mov_b32 v10, 0
        v_readlane_b32 s28, v39, 0
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 1
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 2
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 3
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 4
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 5
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 6
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 7
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 8
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 9
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 10
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 11
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 12
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 13
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 14
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 15
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 16
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 17
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 18
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 19
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 20
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 21
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 22
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 23
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 25
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 26
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 27
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 28
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 29
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 30
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        v_readlane_b32 s28, v39, 31
        s_wait_alu 0xf1ff
        v_add_f32_e64 v10, v10, s28
        // every wave has read local memory before it is written again
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_lshlrev_b32 v30, 2, v0
        ds_store_b32 v30, v9
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_and_b32 v30, 31, v0
        v_lshlrev_b32 v30, 5, v30
        ds_load_b128 v[31:34], v30
        ds_load_b128 v[35:38], v30 offset:16
        s_wait_dscnt 0x0
        v_mov_b32 v39, v31
        v_add_f32 v39, v39, v32
        v_add_f32 v39, v39, v33
        v_add_f32 v39, v39, v34
        v_add_f32 v39, v39, v35
        v_add_f32 v39, v39, v36
        v_add_f32 v39, v39, v37
        v_add_f32 v39, v39, v38
        v_mov_b32 v11, 0
        v_readlane_b32 s28, v39, 0
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 1
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 2
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 3
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 4
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 5
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 6
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 7
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 8
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 9
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 10
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 11
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 12
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 13
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 14
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 15
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 16
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 17
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 18
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 19
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 20
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 21
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 22
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 23
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 24
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 25
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 26
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 27
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 28
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 29
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 30
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        v_readlane_b32 s28, v39, 31
        s_wait_alu 0xf1ff
        v_add_f32_e64 v11, v11, s28
        // every wave has read local memory before it is written again
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_add_f32 v11, 0x322bcc77, v11
        v_div_scale_f32 v13, null, v11, v11, v10
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v10, v11, v10
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v12, v13, v11, v10
        v_mul_f32 v13, v5, v12
        v_sub_f32 v14, v4, v13
        v_mul_f32 v14, s90, v14
        v_add_f32 v14, v13, v14
        s_lshl_b32 s29, s88, 10
        s_wait_alu 0xfffe
        v_add_nc_u32 v15, s29, v2
        global_load_dword v16, v15, s[14:15]
        s_wait_loadcnt 0x0
        v_mul_f32 v14, s89, v14
        v_sub_f32 v16, v16, v14
        global_store_dword v15, v16, s[14:15]
        s_branch .Lend
.Lsmall:
        v_cmp_gt_u32 vcc_lo, s6, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_cbranch_execz .Lend
        v_lshlrev_b32 v2, 8, v1
        s_lshl_b32 s29, s25, 8
        v_mov_b32 v3, s29
        v_mov_b32 v40, 0
        global_load_dwordx4 v[4:7], v2, s[10:11] offset:0
        global_load_dwordx4 v[20:23], v3, s[8:9] offset:0
        global_load_dwordx4 v[8:11], v2, s[10:11] offset:16
        global_load_dwordx4 v[24:27], v3, s[8:9] offset:16
        global_load_dwordx4 v[12:15], v2, s[10:11] offset:32
        global_load_dwordx4 v[28:31], v3, s[8:9] offset:32
        global_load_dwordx4 v[16:19], v2, s[10:11] offset:48
        global_load_dwordx4 v[32:35], v3, s[8:9] offset:48
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v40, v20, v4
        v_fmac_f32 v40, v21, v5
        v_fmac_f32 v40, v22, v6
        v_fmac_f32 v40, v23, v7
        v_fmac_f32 v40, v24, v8
        v_fmac_f32 v40, v25, v9
        v_fmac_f32 v40, v26, v10
        v_fmac_f32 v40, v27, v11
        v_fmac_f32 v40, v28, v12
        v_fmac_f32 v40, v29, v13
        v_fmac_f32 v40, v30, v14
        v_fmac_f32 v40, v31, v15
        v_fmac_f32 v40, v32, v16
        v_fmac_f32 v40, v33, v17
        v_fmac_f32 v40, v34, v18
        v_fmac_f32 v40, v35, v19
        global_load_dwordx4 v[4:7], v2, s[10:11] offset:64
        global_load_dwordx4 v[20:23], v3, s[8:9] offset:64
        global_load_dwordx4 v[8:11], v2, s[10:11] offset:80
        global_load_dwordx4 v[24:27], v3, s[8:9] offset:80
        global_load_dwordx4 v[12:15], v2, s[10:11] offset:96
        global_load_dwordx4 v[28:31], v3, s[8:9] offset:96
        global_load_dwordx4 v[16:19], v2, s[10:11] offset:112
        global_load_dwordx4 v[32:35], v3, s[8:9] offset:112
        s_wait_loadcnt 0x0
        v_fmac_f32 v40, v20, v4
        v_fmac_f32 v40, v21, v5
        v_fmac_f32 v40, v22, v6
        v_fmac_f32 v40, v23, v7
        v_fmac_f32 v40, v24, v8
        v_fmac_f32 v40, v25, v9
        v_fmac_f32 v40, v26, v10
        v_fmac_f32 v40, v27, v11
        v_fmac_f32 v40, v28, v12
        v_fmac_f32 v40, v29, v13
        v_fmac_f32 v40, v30, v14
        v_fmac_f32 v40, v31, v15
        v_fmac_f32 v40, v32, v16
        v_fmac_f32 v40, v33, v17
        v_fmac_f32 v40, v34, v18
        v_fmac_f32 v40, v35, v19
        global_load_dwordx4 v[4:7], v2, s[10:11] offset:128
        global_load_dwordx4 v[20:23], v3, s[8:9] offset:128
        global_load_dwordx4 v[8:11], v2, s[10:11] offset:144
        global_load_dwordx4 v[24:27], v3, s[8:9] offset:144
        global_load_dwordx4 v[12:15], v2, s[10:11] offset:160
        global_load_dwordx4 v[28:31], v3, s[8:9] offset:160
        global_load_dwordx4 v[16:19], v2, s[10:11] offset:176
        global_load_dwordx4 v[32:35], v3, s[8:9] offset:176
        s_wait_loadcnt 0x0
        v_fmac_f32 v40, v20, v4
        v_fmac_f32 v40, v21, v5
        v_fmac_f32 v40, v22, v6
        v_fmac_f32 v40, v23, v7
        v_fmac_f32 v40, v24, v8
        v_fmac_f32 v40, v25, v9
        v_fmac_f32 v40, v26, v10
        v_fmac_f32 v40, v27, v11
        v_fmac_f32 v40, v28, v12
        v_fmac_f32 v40, v29, v13
        v_fmac_f32 v40, v30, v14
        v_fmac_f32 v40, v31, v15
        v_fmac_f32 v40, v32, v16
        v_fmac_f32 v40, v33, v17
        v_fmac_f32 v40, v34, v18
        v_fmac_f32 v40, v35, v19
        global_load_dwordx4 v[4:7], v2, s[10:11] offset:192
        global_load_dwordx4 v[20:23], v3, s[8:9] offset:192
        global_load_dwordx4 v[8:11], v2, s[10:11] offset:208
        global_load_dwordx4 v[24:27], v3, s[8:9] offset:208
        global_load_dwordx4 v[12:15], v2, s[10:11] offset:224
        global_load_dwordx4 v[28:31], v3, s[8:9] offset:224
        global_load_dwordx4 v[16:19], v2, s[10:11] offset:240
        global_load_dwordx4 v[32:35], v3, s[8:9] offset:240
        s_wait_loadcnt 0x0
        v_fmac_f32 v40, v20, v4
        v_fmac_f32 v40, v21, v5
        v_fmac_f32 v40, v22, v6
        v_fmac_f32 v40, v23, v7
        v_fmac_f32 v40, v24, v8
        v_fmac_f32 v40, v25, v9
        v_fmac_f32 v40, v26, v10
        v_fmac_f32 v40, v27, v11
        v_fmac_f32 v40, v28, v12
        v_fmac_f32 v40, v29, v13
        v_fmac_f32 v40, v30, v14
        v_fmac_f32 v40, v31, v15
        v_fmac_f32 v40, v32, v16
        v_fmac_f32 v40, v33, v17
        v_fmac_f32 v40, v34, v18
        v_fmac_f32 v40, v35, v19
        v_lshlrev_b32 v41, 2, v1
        global_load_dword v42, v41, s[12:13]
        s_mul_i32 s29, s25, s72
        s_wait_alu 0xfffe
        s_add_u32 s29, s29, s73
        s_wait_alu 0xfffe
        v_add_nc_u32 v43, s29, v1
        v_lshlrev_b32 v43, 2, v43
        s_wait_loadcnt 0x0
        v_add_f32 v40, v40, v42
        global_store_dword v43, v40, s[14:15]
        s_branch .Lend
.Ldepthwise:
        v_cmp_gt_u32 vcc_lo, s6, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_cbranch_execz .Lend
        v_mov_b32 v52, s25
        v_cvt_f32_u32 v50, s72
        v_rcp_iflag_f32 v50, v50
        s_nop 1
        v_mul_f32 v50, 0x3f7ffffc, v50
        v_cvt_f32_u32 v51, v52
        v_mul_f32 v50, v51, v50
        v_trunc_f32 v50, v50
        v_cvt_u32_f32 v50, v50
        v_mul_lo_u32 v51, s72, v50
        v_sub_u32 v51, v52, v51
        v_cmp_ge_u32 vcc_lo, v51, s72
        v_mov_b32 v52, s72
        v_cndmask_b32 v52, 0, v52, vcc_lo
        v_sub_u32 v51, v51, v52
        v_mov_b32 v52, 1
        v_cndmask_b32 v52, 0, v52, vcc_lo
        v_add_u32 v50, v50, v52
        v_readfirstlane_b32 s88, v50
        v_readfirstlane_b32 s89, v51
        s_lshl_b32 s29, s88, 2
        s_add_u32 s38, s10, s29
        s_addc_u32 s39, s11, 0
        s_load_dword s90, s[38:39], 0x0
        s_mul_i32 s91, s73, 6
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[18:19]
        global_load_dword v4, v2, s[20:21]
        global_load_dword v5, v2, s[16:17]
        v_mul_u32_u24 v6, 28, v1
        global_load_dword v30, v6, s[14:15] offset:0
        global_load_dword v31, v6, s[14:15] offset:4
        global_load_dword v32, v6, s[14:15] offset:8
        global_load_dword v33, v6, s[14:15] offset:12
        global_load_dword v34, v6, s[14:15] offset:16
        global_load_dword v35, v6, s[14:15] offset:20
        global_load_dword v36, v6, s[14:15] offset:24
        s_mul_i32 s92, s88, s72
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s90, s90, s74
        v_mov_b32 v10, 0
        // tap 0: frame t + 0 d of the extended rows
        s_mul_i32 s93, s73, 0
        s_add_u32 s93, s93, s89
        s_cmp_lt_u32 s93, s91
        s_cbranch_scc0 .Ldw_input0
        s_mul_i32 s94, s93, s6
        s_add_u32 s94, s94, s90
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[12:13]
        s_wait_loadcnt 0x0
        s_branch .Ldw_tap0
.Ldw_input0:
        s_sub_u32 s94, s93, s91
        s_add_u32 s94, s94, s92
        s_mul_i32 s94, s94, s6
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_bitcmp1_b32 s75, 0
        s_cbranch_scc0 .Ldw_tap0
        v_mul_f32 v11, v3, v8
        v_mul_f32 v14, 0x3f22f983, v11
        v_rndne_f32 v14, v14
        v_fma_f32 v15, -v14, 0x3fc90000, v11
        v_fma_f32 v15, -v14, 0x39fda000, v15
        v_fma_f32 v15, -v14, 0x33a22169, v15
        v_cvt_i32_f32 v18, v14
        v_mul_f32 v16, v15, v15
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v17, 0xb94ca1f9
        v_fma_f32 v17, v16, v17, 0x3c08839e
        v_fma_f32 v17, v16, v17, 0xbe2aaaa3
        v_mul_f32 v17, v17, v16
        v_fma_f32 v12, v15, v17, v15
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v17, 0x37ccf5ce
        v_fma_f32 v17, v16, v17, 0xbab6061a
        v_fma_f32 v17, v16, v17, 0x3d2aaaa5
        v_mul_f32 v17, v17, v16
        v_mul_f32 v17, v17, v16
        v_fma_f32 v19, -0.5, v16, 1.0
        v_add_f32 v19, v19, v17
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v17, 1, v18
        v_cmp_ne_u32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, v12, v19, vcc_lo
        v_and_b32 v17, 2, v18
        v_lshlrev_b32 v17, 30, v17
        v_xor_b32 v12, v12, v17
        v_add_f32 v13, 0x3089705f, v3
        v_rcp_f32 v13, v13
        v_mul_f32 v12, v12, v12
        v_mul_f32 v12, v13, v12
        v_add_f32 v8, v8, v12
.Ldw_tap0:
        v_fmac_f32 v10, v30, v8
        // tap 1: frame t + 1 d of the extended rows
        s_mul_i32 s93, s73, 1
        s_add_u32 s93, s93, s89
        s_cmp_lt_u32 s93, s91
        s_cbranch_scc0 .Ldw_input1
        s_mul_i32 s94, s93, s6
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s90
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Ldw_tap1
.Ldw_input1:
        s_sub_u32 s94, s93, s91
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s92
        s_wait_alu 0xfffe
        s_mul_i32 s94, s94, s6
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_bitcmp1_b32 s75, 0
        s_cbranch_scc0 .Ldw_tap1
        v_mul_f32 v11, v3, v8
        v_mul_f32 v14, 0x3f22f983, v11
        v_rndne_f32 v14, v14
        v_fma_f32 v15, -v14, 0x3fc90000, v11
        v_fma_f32 v15, -v14, 0x39fda000, v15
        v_fma_f32 v15, -v14, 0x33a22169, v15
        v_cvt_i32_f32 v18, v14
        v_mul_f32 v16, v15, v15
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v17, 0xb94ca1f9
        v_fma_f32 v17, v16, v17, 0x3c08839e
        v_fma_f32 v17, v16, v17, 0xbe2aaaa3
        v_mul_f32 v17, v17, v16
        v_fma_f32 v12, v15, v17, v15
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v17, 0x37ccf5ce
        v_fma_f32 v17, v16, v17, 0xbab6061a
        v_fma_f32 v17, v16, v17, 0x3d2aaaa5
        v_mul_f32 v17, v17, v16
        v_mul_f32 v17, v17, v16
        v_fma_f32 v19, -0.5, v16, 1.0
        v_add_f32 v19, v19, v17
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v17, 1, v18
        v_cmp_ne_u32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, v12, v19, vcc_lo
        v_and_b32 v17, 2, v18
        v_lshlrev_b32 v17, 30, v17
        v_xor_b32 v12, v12, v17
        v_add_f32 v13, 0x3089705f, v3
        v_rcp_f32 v13, v13
        v_mul_f32 v12, v12, v12
        v_mul_f32 v12, v13, v12
        v_add_f32 v8, v8, v12
.Ldw_tap1:
        v_fmac_f32 v10, v31, v8
        // tap 2: frame t + 2 d of the extended rows
        s_mul_i32 s93, s73, 2
        s_add_u32 s93, s93, s89
        s_cmp_lt_u32 s93, s91
        s_cbranch_scc0 .Ldw_input2
        s_mul_i32 s94, s93, s6
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s90
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Ldw_tap2
.Ldw_input2:
        s_sub_u32 s94, s93, s91
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s92
        s_wait_alu 0xfffe
        s_mul_i32 s94, s94, s6
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_bitcmp1_b32 s75, 0
        s_cbranch_scc0 .Ldw_tap2
        v_mul_f32 v11, v3, v8
        v_mul_f32 v14, 0x3f22f983, v11
        v_rndne_f32 v14, v14
        v_fma_f32 v15, -v14, 0x3fc90000, v11
        v_fma_f32 v15, -v14, 0x39fda000, v15
        v_fma_f32 v15, -v14, 0x33a22169, v15
        v_cvt_i32_f32 v18, v14
        v_mul_f32 v16, v15, v15
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v17, 0xb94ca1f9
        v_fma_f32 v17, v16, v17, 0x3c08839e
        v_fma_f32 v17, v16, v17, 0xbe2aaaa3
        v_mul_f32 v17, v17, v16
        v_fma_f32 v12, v15, v17, v15
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v17, 0x37ccf5ce
        v_fma_f32 v17, v16, v17, 0xbab6061a
        v_fma_f32 v17, v16, v17, 0x3d2aaaa5
        v_mul_f32 v17, v17, v16
        v_mul_f32 v17, v17, v16
        v_fma_f32 v19, -0.5, v16, 1.0
        v_add_f32 v19, v19, v17
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v17, 1, v18
        v_cmp_ne_u32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, v12, v19, vcc_lo
        v_and_b32 v17, 2, v18
        v_lshlrev_b32 v17, 30, v17
        v_xor_b32 v12, v12, v17
        v_add_f32 v13, 0x3089705f, v3
        v_rcp_f32 v13, v13
        v_mul_f32 v12, v12, v12
        v_mul_f32 v12, v13, v12
        v_add_f32 v8, v8, v12
.Ldw_tap2:
        v_fmac_f32 v10, v32, v8
        // tap 3: frame t + 3 d of the extended rows
        s_mul_i32 s93, s73, 3
        s_add_u32 s93, s93, s89
        s_cmp_lt_u32 s93, s91
        s_cbranch_scc0 .Ldw_input3
        s_mul_i32 s94, s93, s6
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s90
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Ldw_tap3
.Ldw_input3:
        s_sub_u32 s94, s93, s91
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s92
        s_wait_alu 0xfffe
        s_mul_i32 s94, s94, s6
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_bitcmp1_b32 s75, 0
        s_cbranch_scc0 .Ldw_tap3
        v_mul_f32 v11, v3, v8
        v_mul_f32 v14, 0x3f22f983, v11
        v_rndne_f32 v14, v14
        v_fma_f32 v15, -v14, 0x3fc90000, v11
        v_fma_f32 v15, -v14, 0x39fda000, v15
        v_fma_f32 v15, -v14, 0x33a22169, v15
        v_cvt_i32_f32 v18, v14
        v_mul_f32 v16, v15, v15
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v17, 0xb94ca1f9
        v_fma_f32 v17, v16, v17, 0x3c08839e
        v_fma_f32 v17, v16, v17, 0xbe2aaaa3
        v_mul_f32 v17, v17, v16
        v_fma_f32 v12, v15, v17, v15
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v17, 0x37ccf5ce
        v_fma_f32 v17, v16, v17, 0xbab6061a
        v_fma_f32 v17, v16, v17, 0x3d2aaaa5
        v_mul_f32 v17, v17, v16
        v_mul_f32 v17, v17, v16
        v_fma_f32 v19, -0.5, v16, 1.0
        v_add_f32 v19, v19, v17
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v17, 1, v18
        v_cmp_ne_u32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, v12, v19, vcc_lo
        v_and_b32 v17, 2, v18
        v_lshlrev_b32 v17, 30, v17
        v_xor_b32 v12, v12, v17
        v_add_f32 v13, 0x3089705f, v3
        v_rcp_f32 v13, v13
        v_mul_f32 v12, v12, v12
        v_mul_f32 v12, v13, v12
        v_add_f32 v8, v8, v12
.Ldw_tap3:
        v_fmac_f32 v10, v33, v8
        // tap 4: frame t + 4 d of the extended rows
        s_mul_i32 s93, s73, 4
        s_add_u32 s93, s93, s89
        s_cmp_lt_u32 s93, s91
        s_cbranch_scc0 .Ldw_input4
        s_mul_i32 s94, s93, s6
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s90
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Ldw_tap4
.Ldw_input4:
        s_sub_u32 s94, s93, s91
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s92
        s_wait_alu 0xfffe
        s_mul_i32 s94, s94, s6
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_bitcmp1_b32 s75, 0
        s_cbranch_scc0 .Ldw_tap4
        v_mul_f32 v11, v3, v8
        v_mul_f32 v14, 0x3f22f983, v11
        v_rndne_f32 v14, v14
        v_fma_f32 v15, -v14, 0x3fc90000, v11
        v_fma_f32 v15, -v14, 0x39fda000, v15
        v_fma_f32 v15, -v14, 0x33a22169, v15
        v_cvt_i32_f32 v18, v14
        v_mul_f32 v16, v15, v15
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v17, 0xb94ca1f9
        v_fma_f32 v17, v16, v17, 0x3c08839e
        v_fma_f32 v17, v16, v17, 0xbe2aaaa3
        v_mul_f32 v17, v17, v16
        v_fma_f32 v12, v15, v17, v15
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v17, 0x37ccf5ce
        v_fma_f32 v17, v16, v17, 0xbab6061a
        v_fma_f32 v17, v16, v17, 0x3d2aaaa5
        v_mul_f32 v17, v17, v16
        v_mul_f32 v17, v17, v16
        v_fma_f32 v19, -0.5, v16, 1.0
        v_add_f32 v19, v19, v17
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v17, 1, v18
        v_cmp_ne_u32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, v12, v19, vcc_lo
        v_and_b32 v17, 2, v18
        v_lshlrev_b32 v17, 30, v17
        v_xor_b32 v12, v12, v17
        v_add_f32 v13, 0x3089705f, v3
        v_rcp_f32 v13, v13
        v_mul_f32 v12, v12, v12
        v_mul_f32 v12, v13, v12
        v_add_f32 v8, v8, v12
.Ldw_tap4:
        v_fmac_f32 v10, v34, v8
        // tap 5: frame t + 5 d of the extended rows
        s_mul_i32 s93, s73, 5
        s_add_u32 s93, s93, s89
        s_cmp_lt_u32 s93, s91
        s_cbranch_scc0 .Ldw_input5
        s_mul_i32 s94, s93, s6
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s90
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Ldw_tap5
.Ldw_input5:
        s_sub_u32 s94, s93, s91
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s92
        s_wait_alu 0xfffe
        s_mul_i32 s94, s94, s6
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_bitcmp1_b32 s75, 0
        s_cbranch_scc0 .Ldw_tap5
        v_mul_f32 v11, v3, v8
        v_mul_f32 v14, 0x3f22f983, v11
        v_rndne_f32 v14, v14
        v_fma_f32 v15, -v14, 0x3fc90000, v11
        v_fma_f32 v15, -v14, 0x39fda000, v15
        v_fma_f32 v15, -v14, 0x33a22169, v15
        v_cvt_i32_f32 v18, v14
        v_mul_f32 v16, v15, v15
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v17, 0xb94ca1f9
        v_fma_f32 v17, v16, v17, 0x3c08839e
        v_fma_f32 v17, v16, v17, 0xbe2aaaa3
        v_mul_f32 v17, v17, v16
        v_fma_f32 v12, v15, v17, v15
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v17, 0x37ccf5ce
        v_fma_f32 v17, v16, v17, 0xbab6061a
        v_fma_f32 v17, v16, v17, 0x3d2aaaa5
        v_mul_f32 v17, v17, v16
        v_mul_f32 v17, v17, v16
        v_fma_f32 v19, -0.5, v16, 1.0
        v_add_f32 v19, v19, v17
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v17, 1, v18
        v_cmp_ne_u32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, v12, v19, vcc_lo
        v_and_b32 v17, 2, v18
        v_lshlrev_b32 v17, 30, v17
        v_xor_b32 v12, v12, v17
        v_add_f32 v13, 0x3089705f, v3
        v_rcp_f32 v13, v13
        v_mul_f32 v12, v12, v12
        v_mul_f32 v12, v13, v12
        v_add_f32 v8, v8, v12
.Ldw_tap5:
        v_fmac_f32 v10, v35, v8
        // tap 6: frame t + 6 d of the extended rows
        s_mul_i32 s93, s73, 6
        s_add_u32 s93, s93, s89
        s_cmp_lt_u32 s93, s91
        s_cbranch_scc0 .Ldw_input6
        s_mul_i32 s94, s93, s6
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s90
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Ldw_tap6
.Ldw_input6:
        s_sub_u32 s94, s93, s91
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s92
        s_wait_alu 0xfffe
        s_mul_i32 s94, s94, s6
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_bitcmp1_b32 s75, 0
        s_cbranch_scc0 .Ldw_tap6
        v_mul_f32 v11, v3, v8
        v_mul_f32 v14, 0x3f22f983, v11
        v_rndne_f32 v14, v14
        v_fma_f32 v15, -v14, 0x3fc90000, v11
        v_fma_f32 v15, -v14, 0x39fda000, v15
        v_fma_f32 v15, -v14, 0x33a22169, v15
        v_cvt_i32_f32 v18, v14
        v_mul_f32 v16, v15, v15
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v17, 0xb94ca1f9
        v_fma_f32 v17, v16, v17, 0x3c08839e
        v_fma_f32 v17, v16, v17, 0xbe2aaaa3
        v_mul_f32 v17, v17, v16
        v_fma_f32 v12, v15, v17, v15
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v17, 0x37ccf5ce
        v_fma_f32 v17, v16, v17, 0xbab6061a
        v_fma_f32 v17, v16, v17, 0x3d2aaaa5
        v_mul_f32 v17, v17, v16
        v_mul_f32 v17, v17, v16
        v_fma_f32 v19, -0.5, v16, 1.0
        v_add_f32 v19, v19, v17
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v17, 1, v18
        v_cmp_ne_u32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, v12, v19, vcc_lo
        v_and_b32 v17, 2, v18
        v_lshlrev_b32 v17, 30, v17
        v_xor_b32 v12, v12, v17
        v_add_f32 v13, 0x3089705f, v3
        v_rcp_f32 v13, v13
        v_mul_f32 v12, v12, v12
        v_mul_f32 v12, v13, v12
        v_add_f32 v8, v8, v12
.Ldw_tap6:
        v_fmac_f32 v10, v36, v8
        v_add_f32 v10, v10, v5
        s_bitcmp1_b32 s75, 1
        s_cbranch_scc0 .Ldw_store
        v_mul_f32 v11, v4, v10
        v_mul_f32 v14, 0x3f22f983, v11
        v_rndne_f32 v14, v14
        v_fma_f32 v15, -v14, 0x3fc90000, v11
        v_fma_f32 v15, -v14, 0x39fda000, v15
        v_fma_f32 v15, -v14, 0x33a22169, v15
        v_cvt_i32_f32 v18, v14
        v_mul_f32 v16, v15, v15
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v17, 0xb94ca1f9
        v_fma_f32 v17, v16, v17, 0x3c08839e
        v_fma_f32 v17, v16, v17, 0xbe2aaaa3
        v_mul_f32 v17, v17, v16
        v_fma_f32 v12, v15, v17, v15
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v17, 0x37ccf5ce
        v_fma_f32 v17, v16, v17, 0xbab6061a
        v_fma_f32 v17, v16, v17, 0x3d2aaaa5
        v_mul_f32 v17, v17, v16
        v_mul_f32 v17, v17, v16
        v_fma_f32 v19, -0.5, v16, 1.0
        v_add_f32 v19, v19, v17
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v17, 1, v18
        v_cmp_ne_u32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, v12, v19, vcc_lo
        v_and_b32 v17, 2, v18
        v_lshlrev_b32 v17, 30, v17
        v_xor_b32 v12, v12, v17
        v_add_f32 v13, 0x3089705f, v4
        v_rcp_f32 v13, v13
        v_mul_f32 v12, v12, v12
        v_mul_f32 v12, v13, v12
        v_add_f32 v10, v10, v12
.Ldw_store:
        s_bitcmp1_b32 s75, 2
        s_cbranch_scc1 .Ldw_tile
        s_mul_i32 s29, s25, s6
        v_add_nc_u32 v7, s29, v1
        v_lshlrev_b32 v7, 2, v7
        global_store_dword v7, v10, s[22:23]
        s_branch .Lend
.Ldw_tile:
        v_mov_b32 v7, s25
        s_lshl_b32 s29, s6, 5
        v_lshrrev_b32 v8, 4, v7
        v_mul_lo_u32 v8, s29, v8
        v_and_b32 v9, 15, v7
        v_lshl_add_u32 v8, v9, 4, v8
        v_lshrrev_b32 v9, 7, v1
        v_lshl_add_u32 v8, v9, 12, v8
        v_bfe_u32 v9, v1, 4, 3
        v_lshl_add_u32 v8, v9, 9, v8
        v_bfe_u32 v9, v1, 3, 1
        v_lshl_add_u32 v8, v9, 8, v8
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v9, v1, 2, 1
        v_lshl_add_u32 v8, v9, 3, v8
        v_and_b32 v9, 1, v1
        v_lshl_add_u32 v8, v9, 2, v8
        v_bfe_u32 v9, v1, 1, 1
        v_lshl_add_u32 v8, v9, 1, v8
        v_cvt_f16_f32 v10, v10
        global_store_short v8, v10, s[22:23]
        s_branch .Lend
.Lkeep:
        v_cmp_gt_u32 vcc_lo, s6, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_cbranch_execz .Lend
        s_lshl_b32 s29, s25, 2
        s_add_u32 s38, s10, s29
        s_addc_u32 s39, s11, 0
        s_load_dword s90, s[38:39], 0x0
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[14:15]
        global_load_dword v4, v2, s[16:17]
        global_load_dword v5, v2, s[18:19]
        s_mul_i32 s92, s25, s72
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s90, s90, s74
        s_mov_b32 s91, 0
        s_cmp_eq_u32 s73, 0
        s_cbranch_scc1 .Lend
.Lkp_frame:
        s_add_u32 s93, s91, s72
        s_cmp_lt_u32 s93, s73
        s_cbranch_scc0 .Lkp_input
        s_mul_i32 s94, s93, s6
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s90
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lkp_write
.Lkp_input:
        s_sub_u32 s94, s93, s73
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s92
        s_wait_alu 0xfffe
        s_mul_i32 s94, s94, s6
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v8, v7, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_bitcmp1_b32 s75, 0
        s_cbranch_scc0 .Lkp_plain
        v_mul_f32 v8, v8, v3
        v_add_f32 v8, v8, v4
.Lkp_plain:
        s_bitcmp1_b32 s75, 1
        s_cbranch_scc0 .Lkp_write
        v_mul_f32 v11, v5, v8
        v_mul_f32 v14, 0x3f22f983, v11
        v_rndne_f32 v14, v14
        v_fma_f32 v15, -v14, 0x3fc90000, v11
        v_fma_f32 v15, -v14, 0x39fda000, v15
        v_fma_f32 v15, -v14, 0x33a22169, v15
        v_cvt_i32_f32 v18, v14
        v_mul_f32 v16, v15, v15
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v17, 0xb94ca1f9
        v_fma_f32 v17, v16, v17, 0x3c08839e
        v_fma_f32 v17, v16, v17, 0xbe2aaaa3
        v_mul_f32 v17, v17, v16
        v_fma_f32 v12, v15, v17, v15
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v17, 0x37ccf5ce
        v_fma_f32 v17, v16, v17, 0xbab6061a
        v_fma_f32 v17, v16, v17, 0x3d2aaaa5
        v_mul_f32 v17, v17, v16
        v_mul_f32 v17, v17, v16
        v_fma_f32 v19, -0.5, v16, 1.0
        v_add_f32 v19, v19, v17
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v17, 1, v18
        v_cmp_ne_u32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, v12, v19, vcc_lo
        v_and_b32 v17, 2, v18
        v_lshlrev_b32 v17, 30, v17
        v_xor_b32 v12, v12, v17
        v_add_f32 v13, 0x3089705f, v5
        v_rcp_f32 v13, v13
        v_mul_f32 v12, v12, v12
        v_mul_f32 v12, v13, v12
        v_add_f32 v8, v8, v12
.Lkp_write:
        s_mul_i32 s94, s91, s6
        s_wait_alu 0xfffe
        s_add_u32 s94, s94, s90
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s94, v1
        v_lshlrev_b32 v7, 2, v7
        global_store_dword v7, v8, s[12:13]
        s_add_u32 s91, s91, 1
        s_cmp_lt_u32 s91, s73
        s_cbranch_scc1 .Lkp_frame
        s_branch .Lend
.Lup_gather:
        v_cmp_gt_u32 vcc_lo, s6, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_cbranch_execz .Lend
        v_mov_b32 v52, s25
        v_cvt_f32_u32 v50, s72
        v_rcp_iflag_f32 v50, v50
        s_nop 1
        v_mul_f32 v50, 0x3f7ffffc, v50
        v_cvt_f32_u32 v51, v52
        v_mul_f32 v50, v51, v50
        v_trunc_f32 v50, v50
        v_cvt_u32_f32 v50, v50
        v_mul_lo_u32 v51, s72, v50
        v_sub_u32 v51, v52, v51
        v_cmp_ge_u32 vcc_lo, v51, s72
        v_mov_b32 v52, s72
        v_cndmask_b32 v52, 0, v52, vcc_lo
        v_sub_u32 v51, v51, v52
        v_mov_b32 v52, 1
        v_cndmask_b32 v52, 0, v52, vcc_lo
        v_add_u32 v50, v50, v52
        v_readfirstlane_b32 s88, v50
        v_readfirstlane_b32 s89, v51
        s_lshl_b32 s29, s88, 2
        s_add_u32 s38, s10, s29
        s_addc_u32 s39, s11, 0
        s_load_dword s90, s[38:39], 0x0
        // v2 the channel, vcc the lanes of y[t - 1]
        v_cmp_le_u32 vcc_lo, s74, v1
        v_subrev_nc_u32 v2, s74, v1
        s_wait_alu 0xfffd
        v_cndmask_b32 v2, v1, v2, vcc_lo
        v_cndmask_b32 v3, 0, 1, vcc_lo
        s_mov_b32 s91, vcc_lo
        // v4 the input row: this frame's, or the one before (this one on the seat's first frame)
        v_sub_nc_u32 v4, s25, v3
        s_cmp_eq_u32 s89, 0
        s_cselect_b32 s92, s91, 0
        v_cndmask_b32_e64 v4, v4, s25, s92
        v_mul_lo_u32 v4, s74, v4
        v_add_nc_u32 v4, v4, v2
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v5, v4, s[8:9]
        v_lshlrev_b32 v6, 2, v2
        global_load_dword v7, v6, s[14:15]
        global_load_dword v8, v6, s[16:17]
        global_load_dword v9, v6, s[18:19]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v5, v5, v7
        v_add_f32 v5, v5, v8
        v_mul_f32 v11, v9, v5
        v_mul_f32 v14, 0x3f22f983, v11
        v_rndne_f32 v14, v14
        v_fma_f32 v15, -v14, 0x3fc90000, v11
        v_fma_f32 v15, -v14, 0x39fda000, v15
        v_fma_f32 v15, -v14, 0x33a22169, v15
        v_cvt_i32_f32 v18, v14
        v_mul_f32 v16, v15, v15
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v17, 0xb94ca1f9
        v_fma_f32 v17, v16, v17, 0x3c08839e
        v_fma_f32 v17, v16, v17, 0xbe2aaaa3
        v_mul_f32 v17, v17, v16
        v_fma_f32 v12, v15, v17, v15
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v17, 0x37ccf5ce
        v_fma_f32 v17, v16, v17, 0xbab6061a
        v_fma_f32 v17, v16, v17, 0x3d2aaaa5
        v_mul_f32 v17, v17, v16
        v_mul_f32 v17, v17, v16
        v_fma_f32 v19, -0.5, v16, 1.0
        v_add_f32 v19, v19, v17
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v17, 1, v18
        v_cmp_ne_u32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, v12, v19, vcc_lo
        v_and_b32 v17, 2, v18
        v_lshlrev_b32 v17, 30, v17
        v_xor_b32 v12, v12, v17
        v_add_f32 v13, 0x3089705f, v9
        v_rcp_f32 v13, v13
        v_mul_f32 v12, v12, v12
        v_mul_f32 v12, v13, v12
        v_add_f32 v5, v5, v12
        // the seat's first frame's y[t - 1] is its kept frame
        s_cmp_eq_u32 s92, 0
        s_cbranch_scc1 .Lug_store
        s_add_u32 s93, s90, s73
        s_wait_alu 0xfffe
        v_add_nc_u32 v10, s93, v2
        v_lshlrev_b32 v10, 2, v10
        s_mov_b32 s94, exec_lo
        s_and_b32 exec_lo, exec_lo, s92
        global_load_dword v5, v10, s[12:13]
        s_wait_loadcnt 0x0
        s_mov_b32 exec_lo, s94
.Lug_store:
        s_bitcmp1_b32 s75, 0
        s_cbranch_scc1 .Lug_tile
        s_mul_i32 s29, s25, s6
        v_add_nc_u32 v10, s29, v1
        v_lshlrev_b32 v10, 2, v10
        global_store_dword v10, v5, s[20:21]
        s_branch .Lend
.Lug_tile:
        v_mov_b32 v10, s25
        s_lshl_b32 s29, s6, 5
        v_lshrrev_b32 v20, 4, v10
        v_mul_lo_u32 v20, s29, v20
        v_and_b32 v21, 15, v10
        v_lshl_add_u32 v20, v21, 4, v20
        v_lshrrev_b32 v21, 7, v1
        v_lshl_add_u32 v20, v21, 12, v20
        v_bfe_u32 v21, v1, 4, 3
        v_lshl_add_u32 v20, v21, 9, v20
        v_bfe_u32 v21, v1, 3, 1
        v_lshl_add_u32 v20, v21, 8, v20
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v21, v1, 2, 1
        v_lshl_add_u32 v20, v21, 3, v20
        v_and_b32 v21, 1, v1
        v_lshl_add_u32 v20, v21, 2, v20
        v_bfe_u32 v21, v1, 1, 1
        v_lshl_add_u32 v20, v21, 1, v20
        v_cvt_f16_f32 v5, v5
        global_store_short v20, v5, s[20:21]
        s_branch .Lend
.Llast:
        v_cmp_gt_u32 vcc_lo, s6, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_cbranch_execz .Lend
        // v1 the sample (the tanh below clobbers v4 to v61), v62 its seat, v63 its frame, v64 the seat's context base
        v_mov_b32 v65, v1
        v_cvt_f32_u32 v62, s73
        v_rcp_iflag_f32 v62, v62
        s_nop 1
        v_mul_f32 v62, 0x3f7ffffc, v62
        v_cvt_f32_u32 v63, v65
        v_mul_f32 v62, v63, v62
        v_trunc_f32 v62, v62
        v_cvt_u32_f32 v62, v62
        v_mul_lo_u32 v63, s73, v62
        v_sub_u32 v63, v65, v63
        v_cmp_ge_u32 vcc_lo, v63, s73
        v_mov_b32 v65, s73
        v_cndmask_b32 v65, 0, v65, vcc_lo
        v_sub_u32 v63, v63, v65
        v_mov_b32 v65, 1
        v_cndmask_b32 v65, 0, v65, vcc_lo
        v_add_u32 v62, v62, v65
        v_lshlrev_b32 v64, 2, v62
        global_load_dword v64, v64, s[10:11]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_nc_u32 v64, s74, v64
        // v66 the seat's first row
        v_mul_lo_u32 v66, s73, v62
        v_mov_b32 v67, 0
        s_mov_b32 s90, 0
.Lls_channel:
        s_lshl_b32 s29, s90, 2
        s_add_u32 s38, s16, s29
        s_addc_u32 s39, s17, 0
        s_load_dword s91, s[38:39], 0x0
        s_mul_i32 s29, s90, 28
        s_add_u32 s38, s14, s29
        s_addc_u32 s39, s15, 0
        s_load_dwordx8 s[92:99], s[38:39], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mov_b32 v68, s91
        v_add_nc_u32 v69, 0, v63
        v_cmp_gt_u32 vcc_lo, 6, v69
        s_mov_b32 s100, exec_lo
        s_and_saveexec_b32 s101, vcc_lo
        // a kept frame
        v_mul_lo_u32 v70, s72, v69
        v_add_nc_u32 v70, v70, v64
        v_add_nc_u32 v70, s90, v70
        v_lshlrev_b32 v70, 2, v70
        global_load_dword v71, v70, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_xor_b32 exec_lo, s101, exec_lo
        // a frame of the chunk, through Snake
        v_subrev_nc_u32 v70, 6, v69
        v_add_nc_u32 v70, v70, v66
        v_mul_lo_u32 v70, s72, v70
        v_add_nc_u32 v70, s90, v70
        v_lshlrev_b32 v70, 2, v70
        global_load_dword v71, v70, s[8:9]
        s_wait_loadcnt 0x0
        v_mul_f32 v4, v68, v71
        v_mul_f32 v7, 0x3f22f983, v4
        v_rndne_f32 v7, v7
        v_fma_f32 v8, -v7, 0x3fc90000, v4
        v_fma_f32 v8, -v7, 0x39fda000, v8
        v_fma_f32 v8, -v7, 0x33a22169, v8
        v_cvt_i32_f32 v11, v7
        v_mul_f32 v9, v8, v8
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v10, 0xb94ca1f9
        v_fma_f32 v10, v9, v10, 0x3c08839e
        v_fma_f32 v10, v9, v10, 0xbe2aaaa3
        v_mul_f32 v10, v10, v9
        v_fma_f32 v5, v8, v10, v8
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v10, 0x37ccf5ce
        v_fma_f32 v10, v9, v10, 0xbab6061a
        v_fma_f32 v10, v9, v10, 0x3d2aaaa5
        v_mul_f32 v10, v10, v9
        v_mul_f32 v10, v10, v9
        v_fma_f32 v12, -0.5, v9, 1.0
        v_add_f32 v12, v12, v10
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v10, 1, v11
        v_cmp_ne_u32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v5, v5, v12, vcc_lo
        v_and_b32 v10, 2, v11
        v_lshlrev_b32 v10, 30, v10
        v_xor_b32 v5, v5, v10
        v_add_f32 v6, 0x3089705f, v68
        v_rcp_f32 v6, v6
        v_mul_f32 v5, v5, v5
        v_mul_f32 v5, v6, v5
        v_add_f32 v71, v71, v5
        s_mov_b32 exec_lo, s100
        v_fmac_f32 v67, s92, v71
        v_add_nc_u32 v69, 1, v63
        v_cmp_gt_u32 vcc_lo, 6, v69
        s_mov_b32 s100, exec_lo
        s_and_saveexec_b32 s101, vcc_lo
        // a kept frame
        v_mul_lo_u32 v70, s72, v69
        v_add_nc_u32 v70, v70, v64
        v_add_nc_u32 v70, s90, v70
        v_lshlrev_b32 v70, 2, v70
        global_load_dword v71, v70, s[12:13]
        s_wait_loadcnt 0x0
        s_xor_b32 exec_lo, s101, exec_lo
        // a frame of the chunk, through Snake
        v_subrev_nc_u32 v70, 6, v69
        v_add_nc_u32 v70, v70, v66
        v_mul_lo_u32 v70, s72, v70
        v_add_nc_u32 v70, s90, v70
        v_lshlrev_b32 v70, 2, v70
        global_load_dword v71, v70, s[8:9]
        s_wait_loadcnt 0x0
        v_mul_f32 v4, v68, v71
        v_mul_f32 v7, 0x3f22f983, v4
        v_rndne_f32 v7, v7
        v_fma_f32 v8, -v7, 0x3fc90000, v4
        v_fma_f32 v8, -v7, 0x39fda000, v8
        v_fma_f32 v8, -v7, 0x33a22169, v8
        v_cvt_i32_f32 v11, v7
        v_mul_f32 v9, v8, v8
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v10, 0xb94ca1f9
        v_fma_f32 v10, v9, v10, 0x3c08839e
        v_fma_f32 v10, v9, v10, 0xbe2aaaa3
        v_mul_f32 v10, v10, v9
        v_fma_f32 v5, v8, v10, v8
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v10, 0x37ccf5ce
        v_fma_f32 v10, v9, v10, 0xbab6061a
        v_fma_f32 v10, v9, v10, 0x3d2aaaa5
        v_mul_f32 v10, v10, v9
        v_mul_f32 v10, v10, v9
        v_fma_f32 v12, -0.5, v9, 1.0
        v_add_f32 v12, v12, v10
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v10, 1, v11
        v_cmp_ne_u32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v5, v5, v12, vcc_lo
        v_and_b32 v10, 2, v11
        v_lshlrev_b32 v10, 30, v10
        v_xor_b32 v5, v5, v10
        v_add_f32 v6, 0x3089705f, v68
        v_rcp_f32 v6, v6
        v_mul_f32 v5, v5, v5
        v_mul_f32 v5, v6, v5
        v_add_f32 v71, v71, v5
        s_mov_b32 exec_lo, s100
        v_fmac_f32 v67, s93, v71
        v_add_nc_u32 v69, 2, v63
        v_cmp_gt_u32 vcc_lo, 6, v69
        s_mov_b32 s100, exec_lo
        s_and_saveexec_b32 s101, vcc_lo
        // a kept frame
        v_mul_lo_u32 v70, s72, v69
        v_add_nc_u32 v70, v70, v64
        v_add_nc_u32 v70, s90, v70
        v_lshlrev_b32 v70, 2, v70
        global_load_dword v71, v70, s[12:13]
        s_wait_loadcnt 0x0
        s_xor_b32 exec_lo, s101, exec_lo
        // a frame of the chunk, through Snake
        v_subrev_nc_u32 v70, 6, v69
        v_add_nc_u32 v70, v70, v66
        v_mul_lo_u32 v70, s72, v70
        v_add_nc_u32 v70, s90, v70
        v_lshlrev_b32 v70, 2, v70
        global_load_dword v71, v70, s[8:9]
        s_wait_loadcnt 0x0
        v_mul_f32 v4, v68, v71
        v_mul_f32 v7, 0x3f22f983, v4
        v_rndne_f32 v7, v7
        v_fma_f32 v8, -v7, 0x3fc90000, v4
        v_fma_f32 v8, -v7, 0x39fda000, v8
        v_fma_f32 v8, -v7, 0x33a22169, v8
        v_cvt_i32_f32 v11, v7
        v_mul_f32 v9, v8, v8
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v10, 0xb94ca1f9
        v_fma_f32 v10, v9, v10, 0x3c08839e
        v_fma_f32 v10, v9, v10, 0xbe2aaaa3
        v_mul_f32 v10, v10, v9
        v_fma_f32 v5, v8, v10, v8
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v10, 0x37ccf5ce
        v_fma_f32 v10, v9, v10, 0xbab6061a
        v_fma_f32 v10, v9, v10, 0x3d2aaaa5
        v_mul_f32 v10, v10, v9
        v_mul_f32 v10, v10, v9
        v_fma_f32 v12, -0.5, v9, 1.0
        v_add_f32 v12, v12, v10
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v10, 1, v11
        v_cmp_ne_u32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v5, v5, v12, vcc_lo
        v_and_b32 v10, 2, v11
        v_lshlrev_b32 v10, 30, v10
        v_xor_b32 v5, v5, v10
        v_add_f32 v6, 0x3089705f, v68
        v_rcp_f32 v6, v6
        v_mul_f32 v5, v5, v5
        v_mul_f32 v5, v6, v5
        v_add_f32 v71, v71, v5
        s_mov_b32 exec_lo, s100
        v_fmac_f32 v67, s94, v71
        v_add_nc_u32 v69, 3, v63
        v_cmp_gt_u32 vcc_lo, 6, v69
        s_mov_b32 s100, exec_lo
        s_and_saveexec_b32 s101, vcc_lo
        // a kept frame
        v_mul_lo_u32 v70, s72, v69
        v_add_nc_u32 v70, v70, v64
        v_add_nc_u32 v70, s90, v70
        v_lshlrev_b32 v70, 2, v70
        global_load_dword v71, v70, s[12:13]
        s_wait_loadcnt 0x0
        s_xor_b32 exec_lo, s101, exec_lo
        // a frame of the chunk, through Snake
        v_subrev_nc_u32 v70, 6, v69
        v_add_nc_u32 v70, v70, v66
        v_mul_lo_u32 v70, s72, v70
        v_add_nc_u32 v70, s90, v70
        v_lshlrev_b32 v70, 2, v70
        global_load_dword v71, v70, s[8:9]
        s_wait_loadcnt 0x0
        v_mul_f32 v4, v68, v71
        v_mul_f32 v7, 0x3f22f983, v4
        v_rndne_f32 v7, v7
        v_fma_f32 v8, -v7, 0x3fc90000, v4
        v_fma_f32 v8, -v7, 0x39fda000, v8
        v_fma_f32 v8, -v7, 0x33a22169, v8
        v_cvt_i32_f32 v11, v7
        v_mul_f32 v9, v8, v8
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v10, 0xb94ca1f9
        v_fma_f32 v10, v9, v10, 0x3c08839e
        v_fma_f32 v10, v9, v10, 0xbe2aaaa3
        v_mul_f32 v10, v10, v9
        v_fma_f32 v5, v8, v10, v8
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v10, 0x37ccf5ce
        v_fma_f32 v10, v9, v10, 0xbab6061a
        v_fma_f32 v10, v9, v10, 0x3d2aaaa5
        v_mul_f32 v10, v10, v9
        v_mul_f32 v10, v10, v9
        v_fma_f32 v12, -0.5, v9, 1.0
        v_add_f32 v12, v12, v10
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v10, 1, v11
        v_cmp_ne_u32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v5, v5, v12, vcc_lo
        v_and_b32 v10, 2, v11
        v_lshlrev_b32 v10, 30, v10
        v_xor_b32 v5, v5, v10
        v_add_f32 v6, 0x3089705f, v68
        v_rcp_f32 v6, v6
        v_mul_f32 v5, v5, v5
        v_mul_f32 v5, v6, v5
        v_add_f32 v71, v71, v5
        s_mov_b32 exec_lo, s100
        v_fmac_f32 v67, s95, v71
        v_add_nc_u32 v69, 4, v63
        v_cmp_gt_u32 vcc_lo, 6, v69
        s_mov_b32 s100, exec_lo
        s_and_saveexec_b32 s101, vcc_lo
        // a kept frame
        v_mul_lo_u32 v70, s72, v69
        v_add_nc_u32 v70, v70, v64
        v_add_nc_u32 v70, s90, v70
        v_lshlrev_b32 v70, 2, v70
        global_load_dword v71, v70, s[12:13]
        s_wait_loadcnt 0x0
        s_xor_b32 exec_lo, s101, exec_lo
        // a frame of the chunk, through Snake
        v_subrev_nc_u32 v70, 6, v69
        v_add_nc_u32 v70, v70, v66
        v_mul_lo_u32 v70, s72, v70
        v_add_nc_u32 v70, s90, v70
        v_lshlrev_b32 v70, 2, v70
        global_load_dword v71, v70, s[8:9]
        s_wait_loadcnt 0x0
        v_mul_f32 v4, v68, v71
        v_mul_f32 v7, 0x3f22f983, v4
        v_rndne_f32 v7, v7
        v_fma_f32 v8, -v7, 0x3fc90000, v4
        v_fma_f32 v8, -v7, 0x39fda000, v8
        v_fma_f32 v8, -v7, 0x33a22169, v8
        v_cvt_i32_f32 v11, v7
        v_mul_f32 v9, v8, v8
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v10, 0xb94ca1f9
        v_fma_f32 v10, v9, v10, 0x3c08839e
        v_fma_f32 v10, v9, v10, 0xbe2aaaa3
        v_mul_f32 v10, v10, v9
        v_fma_f32 v5, v8, v10, v8
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v10, 0x37ccf5ce
        v_fma_f32 v10, v9, v10, 0xbab6061a
        v_fma_f32 v10, v9, v10, 0x3d2aaaa5
        v_mul_f32 v10, v10, v9
        v_mul_f32 v10, v10, v9
        v_fma_f32 v12, -0.5, v9, 1.0
        v_add_f32 v12, v12, v10
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v10, 1, v11
        v_cmp_ne_u32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v5, v5, v12, vcc_lo
        v_and_b32 v10, 2, v11
        v_lshlrev_b32 v10, 30, v10
        v_xor_b32 v5, v5, v10
        v_add_f32 v6, 0x3089705f, v68
        v_rcp_f32 v6, v6
        v_mul_f32 v5, v5, v5
        v_mul_f32 v5, v6, v5
        v_add_f32 v71, v71, v5
        s_mov_b32 exec_lo, s100
        v_fmac_f32 v67, s96, v71
        v_add_nc_u32 v69, 5, v63
        v_cmp_gt_u32 vcc_lo, 6, v69
        s_mov_b32 s100, exec_lo
        s_and_saveexec_b32 s101, vcc_lo
        // a kept frame
        v_mul_lo_u32 v70, s72, v69
        v_add_nc_u32 v70, v70, v64
        v_add_nc_u32 v70, s90, v70
        v_lshlrev_b32 v70, 2, v70
        global_load_dword v71, v70, s[12:13]
        s_wait_loadcnt 0x0
        s_xor_b32 exec_lo, s101, exec_lo
        // a frame of the chunk, through Snake
        v_subrev_nc_u32 v70, 6, v69
        v_add_nc_u32 v70, v70, v66
        v_mul_lo_u32 v70, s72, v70
        v_add_nc_u32 v70, s90, v70
        v_lshlrev_b32 v70, 2, v70
        global_load_dword v71, v70, s[8:9]
        s_wait_loadcnt 0x0
        v_mul_f32 v4, v68, v71
        v_mul_f32 v7, 0x3f22f983, v4
        v_rndne_f32 v7, v7
        v_fma_f32 v8, -v7, 0x3fc90000, v4
        v_fma_f32 v8, -v7, 0x39fda000, v8
        v_fma_f32 v8, -v7, 0x33a22169, v8
        v_cvt_i32_f32 v11, v7
        v_mul_f32 v9, v8, v8
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v10, 0xb94ca1f9
        v_fma_f32 v10, v9, v10, 0x3c08839e
        v_fma_f32 v10, v9, v10, 0xbe2aaaa3
        v_mul_f32 v10, v10, v9
        v_fma_f32 v5, v8, v10, v8
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v10, 0x37ccf5ce
        v_fma_f32 v10, v9, v10, 0xbab6061a
        v_fma_f32 v10, v9, v10, 0x3d2aaaa5
        v_mul_f32 v10, v10, v9
        v_mul_f32 v10, v10, v9
        v_fma_f32 v12, -0.5, v9, 1.0
        v_add_f32 v12, v12, v10
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v10, 1, v11
        v_cmp_ne_u32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v5, v5, v12, vcc_lo
        v_and_b32 v10, 2, v11
        v_lshlrev_b32 v10, 30, v10
        v_xor_b32 v5, v5, v10
        v_add_f32 v6, 0x3089705f, v68
        v_rcp_f32 v6, v6
        v_mul_f32 v5, v5, v5
        v_mul_f32 v5, v6, v5
        v_add_f32 v71, v71, v5
        s_mov_b32 exec_lo, s100
        v_fmac_f32 v67, s97, v71
        v_add_nc_u32 v69, 6, v63
        v_cmp_gt_u32 vcc_lo, 6, v69
        s_mov_b32 s100, exec_lo
        s_and_saveexec_b32 s101, vcc_lo
        // a kept frame
        v_mul_lo_u32 v70, s72, v69
        v_add_nc_u32 v70, v70, v64
        v_add_nc_u32 v70, s90, v70
        v_lshlrev_b32 v70, 2, v70
        global_load_dword v71, v70, s[12:13]
        s_wait_loadcnt 0x0
        s_xor_b32 exec_lo, s101, exec_lo
        // a frame of the chunk, through Snake
        v_subrev_nc_u32 v70, 6, v69
        v_add_nc_u32 v70, v70, v66
        v_mul_lo_u32 v70, s72, v70
        v_add_nc_u32 v70, s90, v70
        v_lshlrev_b32 v70, 2, v70
        global_load_dword v71, v70, s[8:9]
        s_wait_loadcnt 0x0
        v_mul_f32 v4, v68, v71
        v_mul_f32 v7, 0x3f22f983, v4
        v_rndne_f32 v7, v7
        v_fma_f32 v8, -v7, 0x3fc90000, v4
        v_fma_f32 v8, -v7, 0x39fda000, v8
        v_fma_f32 v8, -v7, 0x33a22169, v8
        v_cvt_i32_f32 v11, v7
        v_mul_f32 v9, v8, v8
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v10, 0xb94ca1f9
        v_fma_f32 v10, v9, v10, 0x3c08839e
        v_fma_f32 v10, v9, v10, 0xbe2aaaa3
        v_mul_f32 v10, v10, v9
        v_fma_f32 v5, v8, v10, v8
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v10, 0x37ccf5ce
        v_fma_f32 v10, v9, v10, 0xbab6061a
        v_fma_f32 v10, v9, v10, 0x3d2aaaa5
        v_mul_f32 v10, v10, v9
        v_mul_f32 v10, v10, v9
        v_fma_f32 v12, -0.5, v9, 1.0
        v_add_f32 v12, v12, v10
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v10, 1, v11
        v_cmp_ne_u32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v5, v5, v12, vcc_lo
        v_and_b32 v10, 2, v11
        v_lshlrev_b32 v10, 30, v10
        v_xor_b32 v5, v5, v10
        v_add_f32 v6, 0x3089705f, v68
        v_rcp_f32 v6, v6
        v_mul_f32 v5, v5, v5
        v_mul_f32 v5, v6, v5
        v_add_f32 v71, v71, v5
        s_mov_b32 exec_lo, s100
        v_fmac_f32 v67, s98, v71
        s_add_u32 s90, s90, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s90, s72
        s_cbranch_scc1 .Lls_channel
        v_add_f32 v3, s75, v67
        s_mov_b32 s88, 1
        s_cmp_eq_u32 s88, 0
        s_cbranch_scc1 .Lls_erf
        // the binary64 operators: x widened exactly
        v_cvt_f64_f32 v[4:5], v3
        s_cmp_eq_u32 s88, 1
        s_cbranch_scc1 .Lls_tanh
        s_cmp_eq_u32 s88, 2
        s_cbranch_scc1 .Lls_sin
        s_cmp_eq_u32 s88, 3
        s_cbranch_scc1 .Lls_cos
        s_cmp_eq_u32 s88, 4
        s_cbranch_scc1 .Lls_exp
        // softplus: y = tenta_exp(x)
        v_mov_b32 v8, v4
        v_mov_b32 v9, v5
        // tenta-exp: the masks of NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s34, v[8:9], v[8:9]
        s_mov_b32 s40, 0xfefa39ef
        s_mov_b32 s41, 0x40862e42
        v_cmp_lt_f64_e64 s35, s[40:41], v[8:9]
        s_mov_b32 s42, 0xd52d3052
        s_mov_b32 s43, 0xc0874910
        v_cmp_gt_f64_e64 s36, s[42:43], v[8:9]
        // k = floor(x * INV_LN2 + 0.5)
        s_mov_b32 s44, 0x652b82fe
        s_mov_b32 s45, 0x3ff71547
        v_mul_f64 v[12:13], s[44:45], v[8:9]
        v_add_f64 v[12:13], 0.5, v[12:13]
        v_floor_f64 v[12:13], v[12:13]
        v_cvt_i32_f64 v14, v[12:13]
        // r = (x - k * LN2_HI) - k * LN2_LO
        s_mov_b32 s46, 0xfee00000
        s_mov_b32 s47, 0x3fe62e42
        v_mul_f64 v[16:17], s[46:47], v[12:13]
        v_add_f64 v[16:17], v[8:9], -v[16:17]
        s_mov_b32 s48, 0x35793c76
        s_mov_b32 s49, 0x3dea39ef
        v_mul_f64 v[18:19], s[48:49], v[12:13]
        v_add_f64 v[16:17], v[16:17], -v[18:19]
        // Horner from c13 down
        v_mov_b32 v10, 0x13a86d09
        v_mov_b32 v11, 0x3de61246
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s50, 0xeff8d898
        s_mov_b32 s51, 0x3e21eed8
        v_add_f64 v[10:11], s[50:51], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s52, 0x67f544e4
        s_mov_b32 s53, 0x3e5ae645
        v_add_f64 v[10:11], s[52:53], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s54, 0xb7789f5c
        s_mov_b32 s55, 0x3e927e4f
        v_add_f64 v[10:11], s[54:55], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s56, 0xa556c734
        s_mov_b32 s57, 0x3ec71de3
        v_add_f64 v[10:11], s[56:57], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s58, 0x1a01a01a
        s_mov_b32 s59, 0x3efa01a0
        v_add_f64 v[10:11], s[58:59], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s60, 0x1a01a01a
        s_mov_b32 s61, 0x3f2a01a0
        v_add_f64 v[10:11], s[60:61], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s62, 0x16c16c17
        s_mov_b32 s63, 0x3f56c16c
        v_add_f64 v[10:11], s[62:63], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s64, 0x11111111
        s_mov_b32 s65, 0x3f811111
        v_add_f64 v[10:11], s[64:65], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s66, 0x55555555
        s_mov_b32 s67, 0x3fa55555
        v_add_f64 v[10:11], s[66:67], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0x3fc55555
        v_add_f64 v[10:11], s[68:69], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s70, 0x00000000
        s_mov_b32 s71, 0x3fe00000
        v_add_f64 v[10:11], s[70:71], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s40, 0x00000000
        s_mov_b32 s41, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[40:41], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s42, 0x00000000
        s_mov_b32 s43, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[42:43], v[10:11]
        // the scaling: a and b, then p = (p * 2^a) * 2^b
        v_mov_b32 v20, v14
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0x3ff
        v_add_nc_u32 v23, 0xfffffc01, v14
        v_cmp_lt_i32 vcc_lo, 0x3ff, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v22, vcc_lo
        v_cndmask_b32 v21, v21, v23, vcc_lo
        v_mov_b32 v22, 0xfffffc18
        v_add_nc_u32 v23, 0x3e8, v14
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v23, vcc_lo
        v_cndmask_b32 v21, v21, v22, vcc_lo
        v_add_nc_u32 v20, 0x3ff, v20
        v_lshlrev_b32 v25, 20, v20
        v_mov_b32 v24, 0
        v_add_nc_u32 v21, 0x3ff, v21
        v_lshlrev_b32 v27, 20, v21
        v_mov_b32 v26, 0
        v_mul_f64 v[10:11], v[10:11], v[24:25]
        v_mul_f64 v[10:11], v[10:11], v[26:27]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v10, v10, 0, s36
        v_cndmask_b32_e64 v11, v11, 0, s36
        v_cndmask_b32_e64 v10, v10, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v11, v11, v22, s35
        v_cndmask_b32_e64 v10, v10, v8, s34
        v_cndmask_b32_e64 v11, v11, v9, s34
        v_cmp_u_f64_e64 s30, v[4:5], v[4:5]
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0x40430000
        s_wait_alu 0xfffe
        v_cmp_le_f64_e64 s31, s[44:45], v[4:5]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0xc0440000
        s_wait_alu 0xfffe
        v_cmp_ge_f64_e64 s32, s[46:47], v[4:5]
        s_mov_b32 s48, 0x00000000
        s_mov_b32 s49, 0x3fb00000
        s_wait_alu 0xfffe
        v_cmp_gt_f64_e64 s33, s[48:49], v[10:11]
        // y < 0.0625: y * P(y)
        v_mov_b32 v28, 0x00000000
        v_mov_b32 v29, 0xbfb00000
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s50, 0x11111111
        s_mov_b32 s51, 0x3fb11111
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[50:51], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s52, 0x92492492
        s_mov_b32 s53, 0xbfb24924
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[52:53], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s54, 0x13b13b14
        s_mov_b32 s55, 0x3fb3b13b
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[54:55], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0xbfb55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[56:57], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s58, 0x745d1746
        s_mov_b32 s59, 0x3fb745d1
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[58:59], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s60, 0x9999999a
        s_mov_b32 s61, 0xbfb99999
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[60:61], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s62, 0x1c71c71c
        s_mov_b32 s63, 0x3fbc71c7
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[62:63], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s64, 0x00000000
        s_mov_b32 s65, 0xbfc00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[64:65], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s66, 0x92492492
        s_mov_b32 s67, 0x3fc24924
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[66:67], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0xbfc55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[68:69], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s70, 0x9999999a
        s_mov_b32 s71, 0x3fc99999
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[70:71], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s40, 0x00000000
        s_mov_b32 s41, 0xbfd00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[40:41], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s42, 0x55555555
        s_mov_b32 s43, 0x3fd55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[42:43], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0xbfe00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[44:45], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[46:47], v[28:29]
        v_mul_f64 v[28:29], v[10:11], v[28:29]
        // otherwise ln(u), u = 1 + y = m * 2^e with m in [sqrt(2)/2, sqrt(2))
        v_add_f64 v[30:31], 1.0, v[10:11]
        v_bfe_u32 v36, v31, 20, 11
        v_add_nc_u32 v36, 0xfffffc01, v36
        v_mov_b32 v32, v30
        v_and_b32 v33, 0x000fffff, v31
        v_or_b32 v33, 0x3ff00000, v33
        s_mov_b32 s48, 0x667f3bcd
        s_mov_b32 s49, 0x3ff6a09e
        s_wait_alu 0xfffe
        v_cmp_lt_f64_e32 vcc_lo, s[48:49], v[32:33]
        v_mul_f64 v[34:35], 0.5, v[32:33]
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v34, vcc_lo
        v_cndmask_b32 v33, v33, v35, vcc_lo
        v_add_nc_u32 v37, 1, v36
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[38:39], -1.0, v[32:33]
        v_add_f64 v[40:41], 1.0, v[32:33]
        v_div_scale_f64 v[50:51], null, v[40:41], v[40:41], v[38:39]
        v_rcp_f64 v[52:53], v[50:51]
        s_nop 3
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_div_scale_f64 v[56:57], vcc_lo, v[38:39], v[40:41], v[38:39]
        v_mul_f64 v[58:59], v[56:57], v[52:53]
        v_fma_f64 v[60:61], -v[50:51], v[58:59], v[56:57]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[60:61], v[60:61], v[52:53], v[58:59]
        v_div_fixup_f64 v[42:43], v[60:61], v[40:41], v[38:39]
        v_mul_f64 v[44:45], v[42:43], v[42:43]
        v_mov_b32 v46, 0x590b2164
        v_mov_b32 v47, 0x3fa642c8
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s50, 0x18618618
        s_mov_b32 s51, 0x3fa86186
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[50:51], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s52, 0xbca1af28
        s_mov_b32 s53, 0x3faaf286
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[52:53], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s54, 0x1e1e1e1e
        s_mov_b32 s55, 0x3fae1e1e
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[54:55], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s56, 0x11111111
        s_mov_b32 s57, 0x3fb11111
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[56:57], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s58, 0x13b13b14
        s_mov_b32 s59, 0x3fb3b13b
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[58:59], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s60, 0x745d1746
        s_mov_b32 s61, 0x3fb745d1
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[60:61], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s62, 0x1c71c71c
        s_mov_b32 s63, 0x3fbc71c7
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[62:63], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s64, 0x92492492
        s_mov_b32 s65, 0x3fc24924
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[64:65], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s66, 0x9999999a
        s_mov_b32 s67, 0x3fc99999
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[66:67], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0x3fd55555
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[68:69], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s70, 0x00000000
        s_mov_b32 s71, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[70:71], v[46:47]
        v_mul_f64 v[42:43], 2.0, v[42:43]
        v_mul_f64 v[30:31], v[42:43], v[46:47]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[48:49], v36
        s_mov_b32 s40, 0x35793c76
        s_mov_b32 s41, 0x3dea39ef
        s_wait_alu 0xfffe
        v_mul_f64 v[44:45], s[40:41], v[48:49]
        v_add_f64 v[30:31], v[44:45], v[30:31]
        s_mov_b32 s42, 0xfee00000
        s_mov_b32 s43, 0x3fe62e42
        s_wait_alu 0xfffe
        v_mul_f64 v[44:45], s[42:43], v[48:49]
        v_add_f64 v[6:7], v[44:45], v[30:31]
        // the series below 0.0625, e^x from -40 down, x from 38 up, NaN itself
        v_cndmask_b32_e64 v6, v6, v28, s33
        v_cndmask_b32_e64 v7, v7, v29, s33
        v_cndmask_b32_e64 v6, v6, v10, s32
        v_cndmask_b32_e64 v7, v7, v11, s32
        v_cndmask_b32_e64 v6, v6, v4, s31
        v_cndmask_b32_e64 v7, v7, v5, s31
        v_cndmask_b32_e64 v6, v6, v4, s30
        v_cndmask_b32_e64 v7, v7, v5, s30
        s_branch .Lls_round
.Lls_tanh:
        // tanh: the masks of NaN and x < 0; a = x < 0 ? -x : x
        v_cmp_u_f64_e64 s30, v[4:5], v[4:5]
        v_cmp_gt_f64_e64 s31, 0, v[4:5]
        v_mov_b32 v28, v4
        v_mov_b32 v29, v5
        v_xor_b32 v34, 0x80000000, v29
        v_cndmask_b32_e64 v29, v29, v34, s31
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0x40340000
        v_cmp_le_f64_e64 s32, s[44:45], v[28:29]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0x3fb00000
        v_cmp_gt_f64_e64 s33, s[46:47], v[28:29]
        // a < 0.0625: y = x * P(x * x)
        v_mul_f64 v[30:31], v[4:5], v[4:5]
        v_mov_b32 v32, 0x452b75e3
        v_mov_b32 v33, 0xbf57da36
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s48, 0x0e157de0
        s_mov_b32 s49, 0x3f6d6d3d
        v_add_f64 v[32:33], s[48:49], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s50, 0x55e6c23d
        s_mov_b32 s51, 0xbf8226e3
        v_add_f64 v[32:33], s[50:51], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s52, 0x882c10fa
        s_mov_b32 s53, 0x3f9664f4
        v_add_f64 v[32:33], s[52:53], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s54, 0x1ba1ba1c
        s_mov_b32 s55, 0xbfaba1ba
        v_add_f64 v[32:33], s[54:55], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s56, 0x11111111
        s_mov_b32 s57, 0x3fc11111
        v_add_f64 v[32:33], s[56:57], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0xbfd55555
        v_add_f64 v[32:33], s[58:59], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3ff00000
        v_add_f64 v[32:33], s[60:61], v[32:33]
        v_mul_f64 v[32:33], v[4:5], v[32:33]
        // otherwise: e = tenta_exp(2 * a), y = 1 - 2 / (e + 1), the sign of x
        v_mul_f64 v[8:9], 2.0, v[28:29]
        // tenta-exp: the masks of NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s34, v[8:9], v[8:9]
        s_mov_b32 s62, 0xfefa39ef
        s_mov_b32 s63, 0x40862e42
        v_cmp_lt_f64_e64 s35, s[62:63], v[8:9]
        s_mov_b32 s64, 0xd52d3052
        s_mov_b32 s65, 0xc0874910
        v_cmp_gt_f64_e64 s36, s[64:65], v[8:9]
        // k = floor(x * INV_LN2 + 0.5)
        s_mov_b32 s66, 0x652b82fe
        s_mov_b32 s67, 0x3ff71547
        v_mul_f64 v[12:13], s[66:67], v[8:9]
        v_add_f64 v[12:13], 0.5, v[12:13]
        v_floor_f64 v[12:13], v[12:13]
        v_cvt_i32_f64 v14, v[12:13]
        // r = (x - k * LN2_HI) - k * LN2_LO
        s_mov_b32 s68, 0xfee00000
        s_mov_b32 s69, 0x3fe62e42
        v_mul_f64 v[16:17], s[68:69], v[12:13]
        v_add_f64 v[16:17], v[8:9], -v[16:17]
        s_mov_b32 s70, 0x35793c76
        s_mov_b32 s71, 0x3dea39ef
        v_mul_f64 v[18:19], s[70:71], v[12:13]
        v_add_f64 v[16:17], v[16:17], -v[18:19]
        // Horner from c13 down
        v_mov_b32 v10, 0x13a86d09
        v_mov_b32 v11, 0x3de61246
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s40, 0xeff8d898
        s_mov_b32 s41, 0x3e21eed8
        v_add_f64 v[10:11], s[40:41], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s42, 0x67f544e4
        s_mov_b32 s43, 0x3e5ae645
        v_add_f64 v[10:11], s[42:43], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s44, 0xb7789f5c
        s_mov_b32 s45, 0x3e927e4f
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[44:45], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s46, 0xa556c734
        s_mov_b32 s47, 0x3ec71de3
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[46:47], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s48, 0x1a01a01a
        s_mov_b32 s49, 0x3efa01a0
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[48:49], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s50, 0x1a01a01a
        s_mov_b32 s51, 0x3f2a01a0
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[50:51], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s52, 0x16c16c17
        s_mov_b32 s53, 0x3f56c16c
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[52:53], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s54, 0x11111111
        s_mov_b32 s55, 0x3f811111
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[54:55], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0x3fa55555
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[56:57], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0x3fc55555
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[58:59], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3fe00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[60:61], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s62, 0x00000000
        s_mov_b32 s63, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[62:63], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s64, 0x00000000
        s_mov_b32 s65, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[64:65], v[10:11]
        // the scaling: a and b, then p = (p * 2^a) * 2^b
        v_mov_b32 v20, v14
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0x3ff
        v_add_nc_u32 v23, 0xfffffc01, v14
        v_cmp_lt_i32 vcc_lo, 0x3ff, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v22, vcc_lo
        v_cndmask_b32 v21, v21, v23, vcc_lo
        v_mov_b32 v22, 0xfffffc18
        v_add_nc_u32 v23, 0x3e8, v14
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v23, vcc_lo
        v_cndmask_b32 v21, v21, v22, vcc_lo
        v_add_nc_u32 v20, 0x3ff, v20
        v_lshlrev_b32 v25, 20, v20
        v_mov_b32 v24, 0
        v_add_nc_u32 v21, 0x3ff, v21
        v_lshlrev_b32 v27, 20, v21
        v_mov_b32 v26, 0
        v_mul_f64 v[10:11], v[10:11], v[24:25]
        v_mul_f64 v[10:11], v[10:11], v[26:27]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v10, v10, 0, s36
        v_cndmask_b32_e64 v11, v11, 0, s36
        v_cndmask_b32_e64 v10, v10, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v11, v11, v22, s35
        v_cndmask_b32_e64 v10, v10, v8, s34
        v_cndmask_b32_e64 v11, v11, v9, s34
        v_add_f64 v[38:39], 1.0, v[10:11]
        v_mov_b32 v36, 0x00000000
        v_mov_b32 v37, 0x40000000
        v_div_scale_f64 v[50:51], null, v[38:39], v[38:39], v[36:37]
        v_rcp_f64 v[52:53], v[50:51]
        s_nop 3
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_div_scale_f64 v[56:57], vcc_lo, v[36:37], v[38:39], v[36:37]
        v_mul_f64 v[58:59], v[56:57], v[52:53]
        v_fma_f64 v[60:61], -v[50:51], v[58:59], v[56:57]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[60:61], v[60:61], v[52:53], v[58:59]
        v_div_fixup_f64 v[40:41], v[60:61], v[38:39], v[36:37]
        v_add_f64 v[6:7], 1.0, -v[40:41]
        v_xor_b32 v34, 0x80000000, v7
        v_cndmask_b32_e64 v7, v7, v34, s31
        // the series below 0.0625, +-1 from 20, NaN itself
        v_cndmask_b32_e64 v6, v6, v32, s33
        v_cndmask_b32_e64 v7, v7, v33, s33
        v_mov_b32 v36, 0x00000000
        v_mov_b32 v37, 0x3ff00000
        v_xor_b32 v34, 0x80000000, v37
        v_cndmask_b32_e64 v37, v37, v34, s31
        v_cndmask_b32_e64 v6, v6, v36, s32
        v_cndmask_b32_e64 v7, v7, v37, s32
        v_cndmask_b32_e64 v6, v6, v4, s30
        v_cndmask_b32_e64 v7, v7, v5, s30
        s_branch .Lls_round
.Lls_sin:
        // the masks: outside the definition (NaN, an infinity, |x| >= 2^40)
        v_mov_b32 v28, v4
        v_and_b32 v29, 0x7fffffff, v5
        s_mov_b32 s66, 0x00000000
        s_mov_b32 s67, 0x42700000
        v_cmp_nlt_f64_e64 s30, v[28:29], s[66:67]
        // k = floor(x * 2/pi + 0.5); r = ((x - k * pio2_1) - k * pio2_2) - k * pio2_3
        s_mov_b32 s68, 0x6dc9c883
        s_mov_b32 s69, 0x3fe45f30
        v_mul_f64 v[30:31], s[68:69], v[4:5]
        v_add_f64 v[30:31], 0.5, v[30:31]
        v_floor_f64 v[30:31], v[30:31]
        s_mov_b32 s70, 0x54400000
        s_mov_b32 s71, 0x3ff921fb
        v_mul_f64 v[34:35], s[70:71], v[30:31]
        v_add_f64 v[32:33], v[4:5], -v[34:35]
        s_mov_b32 s40, 0x1a600000
        s_mov_b32 s41, 0x3dd0b461
        v_mul_f64 v[34:35], s[40:41], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        s_mov_b32 s42, 0x2e000000
        s_mov_b32 s43, 0x3ba3198a
        v_mul_f64 v[34:35], s[42:43], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        // the quadrant k mod 4 (exact: k - 4 * floor(k / 4)), as an integer
        v_mul_f64 v[34:35], 0.25, v[30:31]
        v_floor_f64 v[34:35], v[34:35]
        v_mul_f64 v[34:35], 4.0, v[34:35]
        v_add_f64 v[34:35], v[30:31], -v[34:35]
        v_cvt_i32_f64 v42, v[34:35]
        // sin(r) = r * S(r * r), cos(r) = C(r * r)
        v_mul_f64 v[36:37], v[32:33], v[32:33]
        v_mov_b32 v38, 0x46814157
        v_mov_b32 v39, 0xbc62f49b
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s44, 0x7030ad4a
        s_mov_b32 s45, 0x3ce952c7
        v_add_f64 v[38:39], s[44:45], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s46, 0xe733b81f
        s_mov_b32 s47, 0xbd6ae7f3
        v_add_f64 v[38:39], s[46:47], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s48, 0x13a86d09
        s_mov_b32 s49, 0x3de61246
        v_add_f64 v[38:39], s[48:49], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s50, 0x67f544e4
        s_mov_b32 s51, 0xbe5ae645
        v_add_f64 v[38:39], s[50:51], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s52, 0xa556c734
        s_mov_b32 s53, 0x3ec71de3
        v_add_f64 v[38:39], s[52:53], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s54, 0x1a01a01a
        s_mov_b32 s55, 0xbf2a01a0
        v_add_f64 v[38:39], s[54:55], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s56, 0x11111111
        s_mov_b32 s57, 0x3f811111
        v_add_f64 v[38:39], s[56:57], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0xbfc55555
        v_add_f64 v[38:39], s[58:59], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3ff00000
        v_add_f64 v[38:39], s[60:61], v[38:39]
        v_mul_f64 v[38:39], v[32:33], v[38:39]
        v_mov_b32 v40, 0x63b97d97
        v_mov_b32 v41, 0xbca68278
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s62, 0xe733b81f
        s_mov_b32 s63, 0x3d2ae7f3
        v_add_f64 v[40:41], s[62:63], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s64, 0xa8c07c9d
        s_mov_b32 s65, 0xbda93974
        v_add_f64 v[40:41], s[64:65], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s66, 0xeff8d898
        s_mov_b32 s67, 0x3e21eed8
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[66:67], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s68, 0xb7789f5c
        s_mov_b32 s69, 0xbe927e4f
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[68:69], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s70, 0x1a01a01a
        s_mov_b32 s71, 0x3efa01a0
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[70:71], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s40, 0x16c16c17
        s_mov_b32 s41, 0xbf56c16c
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[40:41], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s42, 0x55555555
        s_mov_b32 s43, 0x3fa55555
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0xbfe00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[44:45], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[46:47], v[40:41]
        // odd quadrants take the other polynomial
        v_and_b32 v43, 1, v42
        v_cmp_ne_u32_e64 s31, 0, v43
        v_mov_b32 v6, v38
        v_mov_b32 v7, v39
        v_cndmask_b32_e64 v6, v6, v40, s31
        v_cndmask_b32_e64 v7, v7, v41, s31
        // sin negates in quadrants 2 and 3
        v_and_b32 v43, 2, v42
        v_cmp_ne_u32_e64 s32, 0, v43
        v_xor_b32 v43, 0x80000000, v7
        v_cndmask_b32_e64 v7, v7, v43, s32
        // sin(+-0) = +-0
        v_cmp_eq_f64_e64 s33, 0, v[4:5]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v6, v6, v4, s33
        v_cndmask_b32_e64 v7, v7, v5, s33
        // outside the definition: NaN
        v_mov_b32 v34, 0x00000000
        v_mov_b32 v35, 0x7ff80000
        v_cndmask_b32_e64 v6, v6, v34, s30
        v_cndmask_b32_e64 v7, v7, v35, s30
        s_branch .Lls_round
.Lls_cos:
        // the masks: outside the definition (NaN, an infinity, |x| >= 2^40)
        v_mov_b32 v28, v4
        v_and_b32 v29, 0x7fffffff, v5
        s_mov_b32 s48, 0x00000000
        s_mov_b32 s49, 0x42700000
        v_cmp_nlt_f64_e64 s30, v[28:29], s[48:49]
        // k = floor(x * 2/pi + 0.5); r = ((x - k * pio2_1) - k * pio2_2) - k * pio2_3
        s_mov_b32 s50, 0x6dc9c883
        s_mov_b32 s51, 0x3fe45f30
        v_mul_f64 v[30:31], s[50:51], v[4:5]
        v_add_f64 v[30:31], 0.5, v[30:31]
        v_floor_f64 v[30:31], v[30:31]
        s_mov_b32 s52, 0x54400000
        s_mov_b32 s53, 0x3ff921fb
        v_mul_f64 v[34:35], s[52:53], v[30:31]
        v_add_f64 v[32:33], v[4:5], -v[34:35]
        s_mov_b32 s54, 0x1a600000
        s_mov_b32 s55, 0x3dd0b461
        v_mul_f64 v[34:35], s[54:55], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        s_mov_b32 s56, 0x2e000000
        s_mov_b32 s57, 0x3ba3198a
        v_mul_f64 v[34:35], s[56:57], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        // the quadrant k mod 4 (exact: k - 4 * floor(k / 4)), as an integer
        v_mul_f64 v[34:35], 0.25, v[30:31]
        v_floor_f64 v[34:35], v[34:35]
        v_mul_f64 v[34:35], 4.0, v[34:35]
        v_add_f64 v[34:35], v[30:31], -v[34:35]
        v_cvt_i32_f64 v42, v[34:35]
        // sin(r) = r * S(r * r), cos(r) = C(r * r)
        v_mul_f64 v[36:37], v[32:33], v[32:33]
        v_mov_b32 v38, 0x46814157
        v_mov_b32 v39, 0xbc62f49b
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s58, 0x7030ad4a
        s_mov_b32 s59, 0x3ce952c7
        v_add_f64 v[38:39], s[58:59], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s60, 0xe733b81f
        s_mov_b32 s61, 0xbd6ae7f3
        v_add_f64 v[38:39], s[60:61], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s62, 0x13a86d09
        s_mov_b32 s63, 0x3de61246
        v_add_f64 v[38:39], s[62:63], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s64, 0x67f544e4
        s_mov_b32 s65, 0xbe5ae645
        v_add_f64 v[38:39], s[64:65], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s66, 0xa556c734
        s_mov_b32 s67, 0x3ec71de3
        v_add_f64 v[38:39], s[66:67], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s68, 0x1a01a01a
        s_mov_b32 s69, 0xbf2a01a0
        v_add_f64 v[38:39], s[68:69], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s70, 0x11111111
        s_mov_b32 s71, 0x3f811111
        v_add_f64 v[38:39], s[70:71], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s40, 0x55555555
        s_mov_b32 s41, 0xbfc55555
        v_add_f64 v[38:39], s[40:41], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s42, 0x00000000
        s_mov_b32 s43, 0x3ff00000
        v_add_f64 v[38:39], s[42:43], v[38:39]
        v_mul_f64 v[38:39], v[32:33], v[38:39]
        v_mov_b32 v40, 0x63b97d97
        v_mov_b32 v41, 0xbca68278
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s44, 0xe733b81f
        s_mov_b32 s45, 0x3d2ae7f3
        v_add_f64 v[40:41], s[44:45], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s46, 0xa8c07c9d
        s_mov_b32 s47, 0xbda93974
        v_add_f64 v[40:41], s[46:47], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s48, 0xeff8d898
        s_mov_b32 s49, 0x3e21eed8
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[48:49], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s50, 0xb7789f5c
        s_mov_b32 s51, 0xbe927e4f
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[50:51], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s52, 0x1a01a01a
        s_mov_b32 s53, 0x3efa01a0
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[52:53], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s54, 0x16c16c17
        s_mov_b32 s55, 0xbf56c16c
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[54:55], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0x3fa55555
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[56:57], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s58, 0x00000000
        s_mov_b32 s59, 0xbfe00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[58:59], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[60:61], v[40:41]
        // odd quadrants take the other polynomial
        v_and_b32 v43, 1, v42
        v_cmp_ne_u32_e64 s31, 0, v43
        v_mov_b32 v6, v40
        v_mov_b32 v7, v41
        v_cndmask_b32_e64 v6, v6, v38, s31
        v_cndmask_b32_e64 v7, v7, v39, s31
        // cos negates in quadrants 1 and 2: bit 0 xor bit 1
        v_lshrrev_b32 v43, 1, v42
        v_xor_b32 v43, v43, v42
        v_and_b32 v43, 1, v43
        v_cmp_ne_u32_e64 s32, 0, v43
        v_xor_b32 v43, 0x80000000, v7
        v_cndmask_b32_e64 v7, v7, v43, s32
        // outside the definition: NaN
        v_mov_b32 v34, 0x00000000
        v_mov_b32 v35, 0x7ff80000
        v_cndmask_b32_e64 v6, v6, v34, s30
        v_cndmask_b32_e64 v7, v7, v35, s30
        s_branch .Lls_round
.Lls_exp:
        v_mov_b32 v8, v4
        v_mov_b32 v9, v5
        // tenta-exp: the masks of NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s34, v[8:9], v[8:9]
        s_mov_b32 s62, 0xfefa39ef
        s_mov_b32 s63, 0x40862e42
        v_cmp_lt_f64_e64 s35, s[62:63], v[8:9]
        s_mov_b32 s64, 0xd52d3052
        s_mov_b32 s65, 0xc0874910
        v_cmp_gt_f64_e64 s36, s[64:65], v[8:9]
        // k = floor(x * INV_LN2 + 0.5)
        s_mov_b32 s66, 0x652b82fe
        s_mov_b32 s67, 0x3ff71547
        v_mul_f64 v[12:13], s[66:67], v[8:9]
        v_add_f64 v[12:13], 0.5, v[12:13]
        v_floor_f64 v[12:13], v[12:13]
        v_cvt_i32_f64 v14, v[12:13]
        // r = (x - k * LN2_HI) - k * LN2_LO
        s_mov_b32 s68, 0xfee00000
        s_mov_b32 s69, 0x3fe62e42
        v_mul_f64 v[16:17], s[68:69], v[12:13]
        v_add_f64 v[16:17], v[8:9], -v[16:17]
        s_mov_b32 s70, 0x35793c76
        s_mov_b32 s71, 0x3dea39ef
        v_mul_f64 v[18:19], s[70:71], v[12:13]
        v_add_f64 v[16:17], v[16:17], -v[18:19]
        // Horner from c13 down
        v_mov_b32 v10, 0x13a86d09
        v_mov_b32 v11, 0x3de61246
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s40, 0xeff8d898
        s_mov_b32 s41, 0x3e21eed8
        v_add_f64 v[10:11], s[40:41], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s42, 0x67f544e4
        s_mov_b32 s43, 0x3e5ae645
        v_add_f64 v[10:11], s[42:43], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s44, 0xb7789f5c
        s_mov_b32 s45, 0x3e927e4f
        v_add_f64 v[10:11], s[44:45], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s46, 0xa556c734
        s_mov_b32 s47, 0x3ec71de3
        v_add_f64 v[10:11], s[46:47], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s48, 0x1a01a01a
        s_mov_b32 s49, 0x3efa01a0
        v_add_f64 v[10:11], s[48:49], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s50, 0x1a01a01a
        s_mov_b32 s51, 0x3f2a01a0
        v_add_f64 v[10:11], s[50:51], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s52, 0x16c16c17
        s_mov_b32 s53, 0x3f56c16c
        v_add_f64 v[10:11], s[52:53], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s54, 0x11111111
        s_mov_b32 s55, 0x3f811111
        v_add_f64 v[10:11], s[54:55], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0x3fa55555
        v_add_f64 v[10:11], s[56:57], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0x3fc55555
        v_add_f64 v[10:11], s[58:59], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3fe00000
        v_add_f64 v[10:11], s[60:61], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s62, 0x00000000
        s_mov_b32 s63, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[62:63], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s64, 0x00000000
        s_mov_b32 s65, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[64:65], v[10:11]
        // the scaling: a and b, then p = (p * 2^a) * 2^b
        v_mov_b32 v20, v14
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0x3ff
        v_add_nc_u32 v23, 0xfffffc01, v14
        v_cmp_lt_i32 vcc_lo, 0x3ff, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v22, vcc_lo
        v_cndmask_b32 v21, v21, v23, vcc_lo
        v_mov_b32 v22, 0xfffffc18
        v_add_nc_u32 v23, 0x3e8, v14
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v23, vcc_lo
        v_cndmask_b32 v21, v21, v22, vcc_lo
        v_add_nc_u32 v20, 0x3ff, v20
        v_lshlrev_b32 v25, 20, v20
        v_mov_b32 v24, 0
        v_add_nc_u32 v21, 0x3ff, v21
        v_lshlrev_b32 v27, 20, v21
        v_mov_b32 v26, 0
        v_mul_f64 v[10:11], v[10:11], v[24:25]
        v_mul_f64 v[10:11], v[10:11], v[26:27]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v10, v10, 0, s36
        v_cndmask_b32_e64 v11, v11, 0, s36
        v_cndmask_b32_e64 v10, v10, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v11, v11, v22, s35
        v_cndmask_b32_e64 v10, v10, v8, s34
        v_cndmask_b32_e64 v11, v11, v9, s34
        v_mov_b32 v6, v10
        v_mov_b32 v7, v11
.Lls_round:
        // rounded once to binary32
        v_cvt_f32_f64 v3, v[6:7]
        s_branch .Lls_end
.Lls_erf:
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s30, v3, v3
        v_and_b32 v28, 0x80000000, v3
        v_and_b32 v29, 0x7fffffff, v3
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v30, v29, v29
        v_mul_f32 v30, 2.0, v30
        v_add_f32 v30, -1.0, v30
        v_mov_b32 v31, 0xaf6050a4
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x318e34b9, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xb3a14f68, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x35a4326c, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xb7931cc9, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x39641552, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xbb15c816, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x3ca2a1b4, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xbe0fe8b1, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x3f7728f6, v31
        v_mul_f32 v31, v29, v31
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v30, 0x3f2f57ac, v29
        v_add_f32 v30, 0xbfd7abd6, v30
        v_mov_b32 v32, 0x3964b69f
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x37747a27, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbad4cbbe, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3acf644c, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3b5a7ffc, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbc13dc7b, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3bf0d391, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3bd4b623, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbce90c2b, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3d38c34d, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbd388367, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3cfaac72, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbc643668, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3b7e27e8, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3f7fdf03, v32
        v_mov_b32 v33, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v32
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v33, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v29
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v31, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v29
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v33, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v32, v32, v28
        v_cndmask_b32_e64 v3, v32, v3, s30
.Lls_end:
        v_lshlrev_b32 v2, 2, v1
        global_store_dword v2, v3, s[18:19]
        s_branch .Lend
.Lim2col:
        v_cmp_gt_u32 vcc_lo, s6, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_cbranch_execz .Lend
        s_mov_b32 s102, exec_lo
        v_mov_b32 v5, 0
        s_mul_i32 s29, s72, s73
        v_cmp_gt_u32 vcc_lo, s29, v1
        s_and_saveexec_b32 s100, vcc_lo
        s_cbranch_execz .Lic_store
        v_mov_b32 v12, v1
        v_cvt_f32_u32 v2, s73
        v_rcp_iflag_f32 v2, v2
        s_nop 1
        v_mul_f32 v2, 0x3f7ffffc, v2
        v_cvt_f32_u32 v3, v12
        v_mul_f32 v2, v3, v2
        v_trunc_f32 v2, v2
        v_cvt_u32_f32 v2, v2
        v_mul_lo_u32 v3, s73, v2
        v_sub_u32 v3, v12, v3
        v_cmp_ge_u32 vcc_lo, v3, s73
        v_mov_b32 v12, s73
        v_cndmask_b32 v12, 0, v12, vcc_lo
        v_sub_u32 v3, v3, v12
        v_mov_b32 v12, 1
        v_cndmask_b32 v12, 0, v12, vcc_lo
        v_add_u32 v2, v2, v12
        // v4 the input frame: t stride + tap - pad, where it lies past the padding
        s_mul_i32 s29, s25, s74
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s29, v3
        v_cmp_le_u32 vcc_lo, s75, v4
        s_and_saveexec_b32 s101, vcc_lo
        s_cbranch_execz .Lic_padding
        v_subrev_nc_u32 v4, s75, v4
        v_mul_lo_u32 v4, s72, v4
        v_add_nc_u32 v4, v4, v2
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v5, v4, s[8:9]
        v_lshlrev_b32 v6, 2, v2
        global_load_dword v7, v6, s[10:11]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_bitcmp1_b32 s76, 0
        s_cbranch_scc0 .Lic_padding
        v_mul_f32 v11, v7, v5
        v_mul_f32 v14, 0x3f22f983, v11
        v_rndne_f32 v14, v14
        v_fma_f32 v15, -v14, 0x3fc90000, v11
        v_fma_f32 v15, -v14, 0x39fda000, v15
        v_fma_f32 v15, -v14, 0x33a22169, v15
        v_cvt_i32_f32 v18, v14
        v_mul_f32 v16, v15, v15
        // the sine's polynomial: r + r z (s1 + z (s2 + z s3))
        v_mov_b32 v17, 0xb94ca1f9
        v_fma_f32 v17, v16, v17, 0x3c08839e
        v_fma_f32 v17, v16, v17, 0xbe2aaaa3
        v_mul_f32 v17, v17, v16
        v_fma_f32 v12, v15, v17, v15
        // the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))
        v_mov_b32 v17, 0x37ccf5ce
        v_fma_f32 v17, v16, v17, 0xbab6061a
        v_fma_f32 v17, v16, v17, 0x3d2aaaa5
        v_mul_f32 v17, v17, v16
        v_mul_f32 v17, v17, v16
        v_fma_f32 v19, -0.5, v16, 1.0
        v_add_f32 v19, v19, v17
        // odd quarter turns take the cosine, the lower half turn the negation
        v_and_b32 v17, 1, v18
        v_cmp_ne_u32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, v12, v19, vcc_lo
        v_and_b32 v17, 2, v18
        v_lshlrev_b32 v17, 30, v17
        v_xor_b32 v12, v12, v17
        v_add_f32 v13, 0x3089705f, v7
        v_rcp_f32 v13, v13
        v_mul_f32 v12, v12, v12
        v_mul_f32 v12, v13, v12
        v_add_f32 v5, v5, v12
.Lic_padding:
        s_mov_b32 exec_lo, s100
.Lic_store:
        s_mov_b32 exec_lo, s102
        s_bitcmp1_b32 s76, 1
        s_cbranch_scc1 .Lic_tile
        s_mul_i32 s29, s25, s6
        s_wait_alu 0xfffe
        v_add_nc_u32 v8, s29, v1
        v_lshlrev_b32 v8, 2, v8
        global_store_dword v8, v5, s[12:13]
        s_branch .Lend
.Lic_tile:
        v_mov_b32 v8, s25
        s_lshl_b32 s29, s6, 5
        v_lshrrev_b32 v9, 4, v8
        s_wait_alu 0xfffe
        v_mul_lo_u32 v9, s29, v9
        v_and_b32 v10, 15, v8
        v_lshl_add_u32 v9, v10, 4, v9
        v_lshrrev_b32 v10, 7, v1
        v_lshl_add_u32 v9, v10, 12, v9
        v_bfe_u32 v10, v1, 4, 3
        v_lshl_add_u32 v9, v10, 9, v9
        v_bfe_u32 v10, v1, 3, 1
        v_lshl_add_u32 v9, v10, 8, v9
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v10, v1, 2, 1
        v_lshl_add_u32 v9, v10, 3, v9
        v_and_b32 v10, 1, v1
        v_lshl_add_u32 v9, v10, 2, v9
        v_bfe_u32 v10, v1, 1, 1
        v_lshl_add_u32 v9, v10, 1, v9
        v_cvt_f16_f32 v5, v5
        global_store_short v9, v5, s[12:13]
        s_branch .Lend
.Ldense:
        v_cmp_gt_u32 vcc_lo, s6, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_cbranch_execz .Lend
        // the bias's index: n mod period
        v_mov_b32 v62, v1
        s_cmp_eq_u32 s75, 0
        s_cbranch_scc1 .Lde_whole
        v_mov_b32 v64, v1
        v_cvt_f32_u32 v63, s75
        v_rcp_iflag_f32 v63, v63
        s_nop 1
        v_mul_f32 v63, 0x3f7ffffc, v63
        v_cvt_f32_u32 v62, v64
        v_mul_f32 v63, v62, v63
        v_trunc_f32 v63, v63
        v_cvt_u32_f32 v63, v63
        v_mul_lo_u32 v62, s75, v63
        v_sub_u32 v62, v64, v62
        v_cmp_ge_u32 vcc_lo, v62, s75
        v_mov_b32 v64, s75
        v_cndmask_b32 v64, 0, v64, vcc_lo
        v_sub_u32 v62, v62, v64
        v_mov_b32 v64, 1
        v_cndmask_b32 v64, 0, v64, vcc_lo
        v_add_u32 v63, v63, v64
.Lde_whole:
        v_lshlrev_b32 v62, 2, v62
        global_load_dword v66, v62, s[12:13]
        // s[30:31] the input row, v2 the weights' row (bytes), s32 the columns taken
        s_mul_i32 s29, s25, s73
        s_lshl_b32 s29, s29, 2
        s_add_u32 s30, s8, s29
        s_addc_u32 s31, s9, 0
        v_mul_lo_u32 v2, v1, s72
        v_lshlrev_b32 v2, 2, v2
        v_mov_b32 v40, 0
        s_mov_b32 s32, 0
.Lde_loop:
        s_load_dwordx8 s[36:43], s[30:31], 0x0
        global_load_dwordx4 v[4:7], v2, s[10:11]
        global_load_dwordx4 v[8:11], v2, s[10:11] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_fmac_f32 v40, s36, v4
        v_fmac_f32 v40, s37, v5
        v_fmac_f32 v40, s38, v6
        v_fmac_f32 v40, s39, v7
        v_fmac_f32 v40, s40, v8
        v_fmac_f32 v40, s41, v9
        v_fmac_f32 v40, s42, v10
        v_fmac_f32 v40, s43, v11
        s_add_u32 s30, s30, 32
        s_addc_u32 s31, s31, 0
        v_add_nc_u32 v2, 32, v2
        s_add_u32 s32, s32, 8
        s_cmp_lt_u32 s32, s72
        s_cbranch_scc1 .Lde_loop
        s_wait_loadcnt 0x0
        v_add_f32 v40, v40, v66
        s_mul_i32 s29, s25, s74
        v_add_nc_u32 v63, s29, v1
        v_lshlrev_b32 v63, 2, v63
        s_bitcmp1_b32 s76, 0
        s_cbranch_scc0 .Lde_store
        global_load_dword v66, v63, s[14:15]
        s_wait_loadcnt 0x0
        v_add_f32 v40, v66, v40
.Lde_store:
        global_store_dword v63, v40, s[14:15]
        s_branch .Lend
.Lend:
        s_endpgm
