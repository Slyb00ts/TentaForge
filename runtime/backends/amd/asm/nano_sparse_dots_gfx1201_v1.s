// =============================================================================
// File: nano_sparse_dots_gfx1201_v1.s
// Description: The dots of sixteen Nano query heads with 64 listed positions a wave.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sparse_dots_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_lshr_b32 s16, ttmp9, s15
        s_lshl_b32 s17, s16, 2
        s_load_dword s18, s[10:11], s17
        s_lshl_b32 s17, s16, s15
        s_sub_u32 s17, ttmp9, s17
        s_lshl_b32 s17, s17, 6
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 s17, s18
        s_cbranch_scc1 .Ldone
        s_mul_i32 s19, s16, s14
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_lshl_b32 s19, s16, 14
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_lshl_b32 s19, s16, 17
        s_add_u32 s12, s12, s19
        s_addc_u32 s13, s13, 0
        v_or_b32 v1, s17, v0
        v_add_nc_u32 v2, 0, v1
        v_cmp_gt_u32 s20, s18, v2
        v_cndmask_b32 v2, 0, v2, s20
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v2, v2, s[8:9]
        v_add_nc_u32 v3, 32, v1
        v_cmp_gt_u32 s21, s18, v3
        s_wait_alu 0xf1ff
        v_cndmask_b32 v3, 0, v3, s21
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v3, v3, s[8:9]
        s_wait_loadcnt 0x0
        v_mad_co_u64_u32 v[44:45], null, v2, 0x100, s[6:7]
        v_mad_co_u64_u32 v[46:47], null, v3, 0x100, s[6:7]
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        global_load_dwordx4 v[64:67], v[44:45], off offset:0
        global_load_dwordx4 v[68:71], v[44:45], off offset:16
        global_load_dwordx4 v[72:75], v[46:47], off offset:0
        global_load_dwordx4 v[76:79], v[46:47], off offset:16
        s_load_dwordx16 s[24:39], s[4:5], 0x0
        s_load_dwordx16 s[40:55], s[4:5], 0x40
        s_mov_b32 s22, 4
.Lcolumns:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        global_load_dwordx4 v[80:83], v[44:45], off offset:32
        global_load_dwordx4 v[84:87], v[44:45], off offset:48
        global_load_dwordx4 v[88:91], v[46:47], off offset:32
        global_load_dwordx4 v[92:95], v[46:47], off offset:48
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0x80
        s_load_dwordx16 s[72:87], s[4:5], 0xc0
        v_cvt_pk_f32_fp8 v[40:41], v64 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v72 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0x100
        s_load_dwordx16 s[40:55], s[4:5], 0x140
        v_cvt_pk_f32_fp8 v[40:41], v64 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v72 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0x180
        s_load_dwordx16 s[72:87], s[4:5], 0x1c0
        v_cvt_pk_f32_fp8 v[40:41], v65 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v73 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0x200
        s_load_dwordx16 s[40:55], s[4:5], 0x240
        v_cvt_pk_f32_fp8 v[40:41], v65 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v73 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0x280
        s_load_dwordx16 s[72:87], s[4:5], 0x2c0
        v_cvt_pk_f32_fp8 v[40:41], v66 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v74 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0x300
        s_load_dwordx16 s[40:55], s[4:5], 0x340
        v_cvt_pk_f32_fp8 v[40:41], v66 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v74 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0x380
        s_load_dwordx16 s[72:87], s[4:5], 0x3c0
        v_cvt_pk_f32_fp8 v[40:41], v67 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v75 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0x400
        s_load_dwordx16 s[40:55], s[4:5], 0x440
        v_cvt_pk_f32_fp8 v[40:41], v67 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v75 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0x480
        s_load_dwordx16 s[72:87], s[4:5], 0x4c0
        v_cvt_pk_f32_fp8 v[40:41], v68 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v76 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0x500
        s_load_dwordx16 s[40:55], s[4:5], 0x540
        v_cvt_pk_f32_fp8 v[40:41], v68 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v76 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0x580
        s_load_dwordx16 s[72:87], s[4:5], 0x5c0
        v_cvt_pk_f32_fp8 v[40:41], v69 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v77 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0x600
        s_load_dwordx16 s[40:55], s[4:5], 0x640
        v_cvt_pk_f32_fp8 v[40:41], v69 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v77 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0x680
        s_load_dwordx16 s[72:87], s[4:5], 0x6c0
        v_cvt_pk_f32_fp8 v[40:41], v70 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v78 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0x700
        s_load_dwordx16 s[40:55], s[4:5], 0x740
        v_cvt_pk_f32_fp8 v[40:41], v70 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v78 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0x780
        s_load_dwordx16 s[72:87], s[4:5], 0x7c0
        v_cvt_pk_f32_fp8 v[40:41], v71 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v79 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0x800
        s_load_dwordx16 s[40:55], s[4:5], 0x840
        v_cvt_pk_f32_fp8 v[40:41], v71 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v79 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_loadcnt 0x0
        s_cmp_eq_u32 s22, 1
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[64:67], v[44:45], off offset:64
        global_load_dwordx4 v[68:71], v[44:45], off offset:80
        global_load_dwordx4 v[72:75], v[46:47], off offset:64
        global_load_dwordx4 v[76:79], v[46:47], off offset:80
.Lissued:
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0x880
        s_load_dwordx16 s[72:87], s[4:5], 0x8c0
        v_cvt_pk_f32_fp8 v[40:41], v80 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v88 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0x900
        s_load_dwordx16 s[40:55], s[4:5], 0x940
        v_cvt_pk_f32_fp8 v[40:41], v80 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v88 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0x980
        s_load_dwordx16 s[72:87], s[4:5], 0x9c0
        v_cvt_pk_f32_fp8 v[40:41], v81 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v89 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0xa00
        s_load_dwordx16 s[40:55], s[4:5], 0xa40
        v_cvt_pk_f32_fp8 v[40:41], v81 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v89 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0xa80
        s_load_dwordx16 s[72:87], s[4:5], 0xac0
        v_cvt_pk_f32_fp8 v[40:41], v82 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v90 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0xb00
        s_load_dwordx16 s[40:55], s[4:5], 0xb40
        v_cvt_pk_f32_fp8 v[40:41], v82 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v90 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0xb80
        s_load_dwordx16 s[72:87], s[4:5], 0xbc0
        v_cvt_pk_f32_fp8 v[40:41], v83 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v91 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0xc00
        s_load_dwordx16 s[40:55], s[4:5], 0xc40
        v_cvt_pk_f32_fp8 v[40:41], v83 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v91 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0xc80
        s_load_dwordx16 s[72:87], s[4:5], 0xcc0
        v_cvt_pk_f32_fp8 v[40:41], v84 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v92 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0xd00
        s_load_dwordx16 s[40:55], s[4:5], 0xd40
        v_cvt_pk_f32_fp8 v[40:41], v84 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v92 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0xd80
        s_load_dwordx16 s[72:87], s[4:5], 0xdc0
        v_cvt_pk_f32_fp8 v[40:41], v85 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v93 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0xe00
        s_load_dwordx16 s[40:55], s[4:5], 0xe40
        v_cvt_pk_f32_fp8 v[40:41], v85 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v93 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0xe80
        s_load_dwordx16 s[72:87], s[4:5], 0xec0
        v_cvt_pk_f32_fp8 v[40:41], v86 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v94 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0xf00
        s_load_dwordx16 s[40:55], s[4:5], 0xf40
        v_cvt_pk_f32_fp8 v[40:41], v86 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v94 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[4:5], 0xf80
        s_load_dwordx16 s[72:87], s[4:5], 0xfc0
        v_cvt_pk_f32_fp8 v[40:41], v87 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v95 op_sel:[0,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v24, s24, v42 :: v_dual_fmac_f32 v25, s25, v42
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v26, s26, v42 :: v_dual_fmac_f32 v27, s27, v42
        v_dual_fmac_f32 v12, s28, v40 :: v_dual_fmac_f32 v13, s29, v40
        v_dual_fmac_f32 v28, s28, v42 :: v_dual_fmac_f32 v29, s29, v42
        v_dual_fmac_f32 v14, s30, v40 :: v_dual_fmac_f32 v15, s31, v40
        v_dual_fmac_f32 v30, s30, v42 :: v_dual_fmac_f32 v31, s31, v42
        v_dual_fmac_f32 v16, s32, v40 :: v_dual_fmac_f32 v17, s33, v40
        v_dual_fmac_f32 v32, s32, v42 :: v_dual_fmac_f32 v33, s33, v42
        v_dual_fmac_f32 v18, s34, v40 :: v_dual_fmac_f32 v19, s35, v40
        v_dual_fmac_f32 v34, s34, v42 :: v_dual_fmac_f32 v35, s35, v42
        v_dual_fmac_f32 v20, s36, v40 :: v_dual_fmac_f32 v21, s37, v40
        v_dual_fmac_f32 v36, s36, v42 :: v_dual_fmac_f32 v37, s37, v42
        v_dual_fmac_f32 v22, s38, v40 :: v_dual_fmac_f32 v23, s39, v40
        v_dual_fmac_f32 v38, s38, v42 :: v_dual_fmac_f32 v39, s39, v42
        v_dual_fmac_f32 v8, s40, v41 :: v_dual_fmac_f32 v9, s41, v41
        v_dual_fmac_f32 v24, s40, v43 :: v_dual_fmac_f32 v25, s41, v43
        v_dual_fmac_f32 v10, s42, v41 :: v_dual_fmac_f32 v11, s43, v41
        v_dual_fmac_f32 v26, s42, v43 :: v_dual_fmac_f32 v27, s43, v43
        v_dual_fmac_f32 v12, s44, v41 :: v_dual_fmac_f32 v13, s45, v41
        v_dual_fmac_f32 v28, s44, v43 :: v_dual_fmac_f32 v29, s45, v43
        v_dual_fmac_f32 v14, s46, v41 :: v_dual_fmac_f32 v15, s47, v41
        v_dual_fmac_f32 v30, s46, v43 :: v_dual_fmac_f32 v31, s47, v43
        v_dual_fmac_f32 v16, s48, v41 :: v_dual_fmac_f32 v17, s49, v41
        v_dual_fmac_f32 v32, s48, v43 :: v_dual_fmac_f32 v33, s49, v43
        v_dual_fmac_f32 v18, s50, v41 :: v_dual_fmac_f32 v19, s51, v41
        v_dual_fmac_f32 v34, s50, v43 :: v_dual_fmac_f32 v35, s51, v43
        v_dual_fmac_f32 v20, s52, v41 :: v_dual_fmac_f32 v21, s53, v41
        v_dual_fmac_f32 v36, s52, v43 :: v_dual_fmac_f32 v37, s53, v43
        v_dual_fmac_f32 v22, s54, v41 :: v_dual_fmac_f32 v23, s55, v41
        v_dual_fmac_f32 v38, s54, v43 :: v_dual_fmac_f32 v39, s55, v43
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[4:5], 0x1000
        s_load_dwordx16 s[40:55], s[4:5], 0x1040
        v_cvt_pk_f32_fp8 v[40:41], v87 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[42:43], v95 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v24, s56, v42 :: v_dual_fmac_f32 v25, s57, v42
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v26, s58, v42 :: v_dual_fmac_f32 v27, s59, v42
        v_dual_fmac_f32 v12, s60, v40 :: v_dual_fmac_f32 v13, s61, v40
        v_dual_fmac_f32 v28, s60, v42 :: v_dual_fmac_f32 v29, s61, v42
        v_dual_fmac_f32 v14, s62, v40 :: v_dual_fmac_f32 v15, s63, v40
        v_dual_fmac_f32 v30, s62, v42 :: v_dual_fmac_f32 v31, s63, v42
        v_dual_fmac_f32 v16, s64, v40 :: v_dual_fmac_f32 v17, s65, v40
        v_dual_fmac_f32 v32, s64, v42 :: v_dual_fmac_f32 v33, s65, v42
        v_dual_fmac_f32 v18, s66, v40 :: v_dual_fmac_f32 v19, s67, v40
        v_dual_fmac_f32 v34, s66, v42 :: v_dual_fmac_f32 v35, s67, v42
        v_dual_fmac_f32 v20, s68, v40 :: v_dual_fmac_f32 v21, s69, v40
        v_dual_fmac_f32 v36, s68, v42 :: v_dual_fmac_f32 v37, s69, v42
        v_dual_fmac_f32 v22, s70, v40 :: v_dual_fmac_f32 v23, s71, v40
        v_dual_fmac_f32 v38, s70, v42 :: v_dual_fmac_f32 v39, s71, v42
        v_dual_fmac_f32 v8, s72, v41 :: v_dual_fmac_f32 v9, s73, v41
        v_dual_fmac_f32 v24, s72, v43 :: v_dual_fmac_f32 v25, s73, v43
        v_dual_fmac_f32 v10, s74, v41 :: v_dual_fmac_f32 v11, s75, v41
        v_dual_fmac_f32 v26, s74, v43 :: v_dual_fmac_f32 v27, s75, v43
        v_dual_fmac_f32 v12, s76, v41 :: v_dual_fmac_f32 v13, s77, v41
        v_dual_fmac_f32 v28, s76, v43 :: v_dual_fmac_f32 v29, s77, v43
        v_dual_fmac_f32 v14, s78, v41 :: v_dual_fmac_f32 v15, s79, v41
        v_dual_fmac_f32 v30, s78, v43 :: v_dual_fmac_f32 v31, s79, v43
        v_dual_fmac_f32 v16, s80, v41 :: v_dual_fmac_f32 v17, s81, v41
        v_dual_fmac_f32 v32, s80, v43 :: v_dual_fmac_f32 v33, s81, v43
        v_dual_fmac_f32 v18, s82, v41 :: v_dual_fmac_f32 v19, s83, v41
        v_dual_fmac_f32 v34, s82, v43 :: v_dual_fmac_f32 v35, s83, v43
        v_dual_fmac_f32 v20, s84, v41 :: v_dual_fmac_f32 v21, s85, v41
        v_dual_fmac_f32 v36, s84, v43 :: v_dual_fmac_f32 v37, s85, v43
        v_dual_fmac_f32 v22, s86, v41 :: v_dual_fmac_f32 v23, s87, v41
        v_dual_fmac_f32 v38, s86, v43 :: v_dual_fmac_f32 v39, s87, v43
        s_add_u32 s4, s4, 4096
        s_addc_u32 s5, s5, 0
        v_add_co_u32 v44, vcc_lo, 64, v44
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v45, vcc_lo, 0, v45, vcc_lo
        v_add_co_u32 v46, vcc_lo, 64, v46
        s_wait_alu 0xfffd
        v_add_co_ci_u32 v47, vcc_lo, 0, v47, vcc_lo
        s_sub_u32 s22, s22, 1
        s_cmp_lg_u32 s22, 0
        s_cbranch_scc1 .Lcolumns
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v8, 0x3d800000, v8
        v_mul_f32 v9, 0x3d800000, v9
        v_mul_f32 v10, 0x3d800000, v10
        v_mul_f32 v11, 0x3d800000, v11
        v_mul_f32 v12, 0x3d800000, v12
        v_mul_f32 v13, 0x3d800000, v13
        v_mul_f32 v14, 0x3d800000, v14
        v_mul_f32 v15, 0x3d800000, v15
        v_mul_f32 v16, 0x3d800000, v16
        v_mul_f32 v17, 0x3d800000, v17
        v_mul_f32 v18, 0x3d800000, v18
        v_mul_f32 v19, 0x3d800000, v19
        v_mul_f32 v20, 0x3d800000, v20
        v_mul_f32 v21, 0x3d800000, v21
        v_mul_f32 v22, 0x3d800000, v22
        v_mul_f32 v23, 0x3d800000, v23
        v_mul_f32 v24, 0x3d800000, v24
        v_mul_f32 v25, 0x3d800000, v25
        v_mul_f32 v26, 0x3d800000, v26
        v_mul_f32 v27, 0x3d800000, v27
        v_mul_f32 v28, 0x3d800000, v28
        v_mul_f32 v29, 0x3d800000, v29
        v_mul_f32 v30, 0x3d800000, v30
        v_mul_f32 v31, 0x3d800000, v31
        v_mul_f32 v32, 0x3d800000, v32
        v_mul_f32 v33, 0x3d800000, v33
        v_mul_f32 v34, 0x3d800000, v34
        v_mul_f32 v35, 0x3d800000, v35
        v_mul_f32 v36, 0x3d800000, v36
        v_mul_f32 v37, 0x3d800000, v37
        v_mul_f32 v38, 0x3d800000, v38
        v_mul_f32 v39, 0x3d800000, v39
        v_lshlrev_b32 v1, 6, v1
        s_mov_b32 exec_lo, s20
        global_store_dwordx4 v1, v[8:11], s[12:13] offset:0
        global_store_dwordx4 v1, v[12:15], s[12:13] offset:16
        global_store_dwordx4 v1, v[16:19], s[12:13] offset:32
        global_store_dwordx4 v1, v[20:23], s[12:13] offset:48
        s_mov_b32 exec_lo, s21
        global_store_dwordx4 v1, v[24:27], s[12:13] offset:2048
        global_store_dwordx4 v1, v[28:31], s[12:13] offset:2064
        global_store_dwordx4 v1, v[32:35], s[12:13] offset:2080
        global_store_dwordx4 v1, v[36:39], s[12:13] offset:2096
.Ldone:
        s_endpgm
