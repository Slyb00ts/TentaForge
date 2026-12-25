// =============================================================================
// File: nano_sparse_scores_gfx1201_v1.s
// Description: The scores of 128 positions of the Nano index for two rows a wave, and the largest of every sixteen.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sparse_scores_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_load_dwordx2 s[24:25], s[16:17], 0x8
        s_mov_b32 s26, s18
        s_mul_hi_u32 s16, ttmp9, s15
        s_cmp_eq_u32 s14, 1
        s_cselect_b32 s16, ttmp9, s16
        s_mul_i32 s17, s16, s14
        s_sub_u32 s17, ttmp9, s17
        s_lshl_b32 s17, s17, 1
        s_lshl_b32 s18, s16, 7
        v_or_b32 v1, s18, v0
        v_lshlrev_b32 v2, 7, v0
        s_lshl_b32 s19, s16, 4
        s_wait_kmcnt 0x0
        s_load_dwordx4 s[28:31], s[24:25], s19
        s_lshl_b32 s19, s17, 4
        s_wait_alu 0xfffe
        s_add_u32 s20, s8, s19
        s_addc_u32 s21, s9, 0
        s_load_dwordx8 s[88:95], s[20:21], 0x0
        s_lshl_b32 s19, s17, 11
        s_wait_alu 0xfffe
        s_add_u32 s20, s6, s19
        s_addc_u32 s21, s7, 0
        s_add_u32 s22, s20, 2048
        s_addc_u32 s23, s21, 0
        s_wait_kmcnt 0x0
        s_mul_i32 s96, s28, s26
        s_mul_hi_u32 s97, s28, s26
        s_add_u32 s96, s96, s4
        s_addc_u32 s97, s97, s5
        global_load_dwordx4 v[64:67], v2, s[96:97] offset:0
        global_load_dwordx4 v[68:71], v2, s[96:97] offset:16
        global_load_dwordx4 v[72:75], v2, s[96:97] offset:32
        global_load_dwordx4 v[76:79], v2, s[96:97] offset:48
        global_load_dwordx4 v[80:83], v2, s[96:97] offset:64
        global_load_dwordx4 v[84:87], v2, s[96:97] offset:80
        global_load_dwordx4 v[88:91], v2, s[96:97] offset:96
        global_load_dwordx4 v[92:95], v2, s[96:97] offset:112
        s_mul_i32 s98, s29, s26
        s_mul_hi_u32 s99, s29, s26
        s_add_u32 s98, s98, s4
        s_addc_u32 s99, s99, s5
        global_load_dwordx4 v[96:99], v2, s[98:99] offset:0
        global_load_dwordx4 v[100:103], v2, s[98:99] offset:16
        global_load_dwordx4 v[104:107], v2, s[98:99] offset:32
        global_load_dwordx4 v[108:111], v2, s[98:99] offset:48
        global_load_dwordx4 v[112:115], v2, s[98:99] offset:64
        global_load_dwordx4 v[116:119], v2, s[98:99] offset:80
        global_load_dwordx4 v[120:123], v2, s[98:99] offset:96
        global_load_dwordx4 v[124:127], v2, s[98:99] offset:112
        s_mul_i32 s100, s30, s26
        s_mul_hi_u32 s101, s30, s26
        s_add_u32 s100, s100, s4
        s_addc_u32 s101, s101, s5
        global_load_dwordx4 v[128:131], v2, s[100:101] offset:0
        global_load_dwordx4 v[132:135], v2, s[100:101] offset:16
        global_load_dwordx4 v[136:139], v2, s[100:101] offset:32
        global_load_dwordx4 v[140:143], v2, s[100:101] offset:48
        global_load_dwordx4 v[144:147], v2, s[100:101] offset:64
        global_load_dwordx4 v[148:151], v2, s[100:101] offset:80
        global_load_dwordx4 v[152:155], v2, s[100:101] offset:96
        global_load_dwordx4 v[156:159], v2, s[100:101] offset:112
        s_mul_i32 s102, s31, s26
        s_mul_hi_u32 s103, s31, s26
        s_add_u32 s102, s102, s4
        s_addc_u32 s103, s103, s5
        global_load_dwordx4 v[160:163], v2, s[102:103] offset:0
        global_load_dwordx4 v[164:167], v2, s[102:103] offset:16
        global_load_dwordx4 v[168:171], v2, s[102:103] offset:32
        global_load_dwordx4 v[172:175], v2, s[102:103] offset:48
        global_load_dwordx4 v[176:179], v2, s[102:103] offset:64
        global_load_dwordx4 v[180:183], v2, s[102:103] offset:80
        global_load_dwordx4 v[184:187], v2, s[102:103] offset:96
        global_load_dwordx4 v[188:191], v2, s[102:103] offset:112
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
        s_load_dwordx16 s[24:39], s[20:21], 0x0
        s_load_dwordx16 s[40:55], s[22:23], 0x0
        s_wait_loadcnt 0x0
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x40
        s_load_dwordx16 s[72:87], s[22:23], 0x40
        v_cvt_pk_f32_fp8 v[40:41], v64 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v64 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v96 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v96 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v128 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v128 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v160 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v160 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x80
        s_load_dwordx16 s[40:55], s[22:23], 0x80
        v_cvt_pk_f32_fp8 v[40:41], v65 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v65 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v97 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v97 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v129 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v129 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v161 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v161 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0xc0
        s_load_dwordx16 s[72:87], s[22:23], 0xc0
        v_cvt_pk_f32_fp8 v[40:41], v66 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v66 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v98 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v98 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v130 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v130 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v162 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v162 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x100
        s_load_dwordx16 s[40:55], s[22:23], 0x100
        v_cvt_pk_f32_fp8 v[40:41], v67 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v67 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v99 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v99 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v131 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v131 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v163 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v163 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x140
        s_load_dwordx16 s[72:87], s[22:23], 0x140
        v_cvt_pk_f32_fp8 v[40:41], v68 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v68 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v100 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v100 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v132 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v132 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v164 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v164 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x180
        s_load_dwordx16 s[40:55], s[22:23], 0x180
        v_cvt_pk_f32_fp8 v[40:41], v69 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v69 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v101 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v101 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v133 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v133 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v165 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v165 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x1c0
        s_load_dwordx16 s[72:87], s[22:23], 0x1c0
        v_cvt_pk_f32_fp8 v[40:41], v70 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v70 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v102 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v102 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v134 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v134 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v166 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v166 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x200
        s_load_dwordx16 s[40:55], s[22:23], 0x200
        v_cvt_pk_f32_fp8 v[40:41], v71 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v71 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v103 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v103 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v135 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v135 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v167 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v167 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x240
        s_load_dwordx16 s[72:87], s[22:23], 0x240
        v_cvt_pk_f32_fp8 v[40:41], v72 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v72 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v104 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v104 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v136 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v136 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v168 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v168 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x280
        s_load_dwordx16 s[40:55], s[22:23], 0x280
        v_cvt_pk_f32_fp8 v[40:41], v73 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v73 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v105 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v105 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v137 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v137 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v169 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v169 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x2c0
        s_load_dwordx16 s[72:87], s[22:23], 0x2c0
        v_cvt_pk_f32_fp8 v[40:41], v74 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v74 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v106 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v106 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v138 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v138 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v170 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v170 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x300
        s_load_dwordx16 s[40:55], s[22:23], 0x300
        v_cvt_pk_f32_fp8 v[40:41], v75 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v75 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v107 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v107 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v139 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v139 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v171 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v171 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x340
        s_load_dwordx16 s[72:87], s[22:23], 0x340
        v_cvt_pk_f32_fp8 v[40:41], v76 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v76 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v108 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v108 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v140 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v140 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v172 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v172 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x380
        s_load_dwordx16 s[40:55], s[22:23], 0x380
        v_cvt_pk_f32_fp8 v[40:41], v77 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v77 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v109 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v109 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v141 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v141 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v173 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v173 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x3c0
        s_load_dwordx16 s[72:87], s[22:23], 0x3c0
        v_cvt_pk_f32_fp8 v[40:41], v78 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v78 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v110 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v110 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v142 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v142 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v174 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v174 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x400
        s_load_dwordx16 s[40:55], s[22:23], 0x400
        v_cvt_pk_f32_fp8 v[40:41], v79 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v79 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v111 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v111 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v143 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v143 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v175 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v175 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x440
        s_load_dwordx16 s[72:87], s[22:23], 0x440
        v_cvt_pk_f32_fp8 v[40:41], v80 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v80 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v112 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v112 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v144 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v144 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v176 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v176 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x480
        s_load_dwordx16 s[40:55], s[22:23], 0x480
        v_cvt_pk_f32_fp8 v[40:41], v81 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v81 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v113 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v113 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v145 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v145 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v177 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v177 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x4c0
        s_load_dwordx16 s[72:87], s[22:23], 0x4c0
        v_cvt_pk_f32_fp8 v[40:41], v82 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v82 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v114 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v114 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v146 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v146 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v178 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v178 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x500
        s_load_dwordx16 s[40:55], s[22:23], 0x500
        v_cvt_pk_f32_fp8 v[40:41], v83 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v83 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v115 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v115 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v147 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v147 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v179 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v179 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x540
        s_load_dwordx16 s[72:87], s[22:23], 0x540
        v_cvt_pk_f32_fp8 v[40:41], v84 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v84 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v116 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v116 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v148 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v148 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v180 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v180 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x580
        s_load_dwordx16 s[40:55], s[22:23], 0x580
        v_cvt_pk_f32_fp8 v[40:41], v85 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v85 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v117 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v117 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v149 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v149 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v181 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v181 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x5c0
        s_load_dwordx16 s[72:87], s[22:23], 0x5c0
        v_cvt_pk_f32_fp8 v[40:41], v86 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v86 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v118 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v118 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v150 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v150 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v182 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v182 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x600
        s_load_dwordx16 s[40:55], s[22:23], 0x600
        v_cvt_pk_f32_fp8 v[40:41], v87 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v87 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v119 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v119 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v151 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v151 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v183 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v183 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x640
        s_load_dwordx16 s[72:87], s[22:23], 0x640
        v_cvt_pk_f32_fp8 v[40:41], v88 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v88 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v120 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v120 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v152 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v152 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v184 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v184 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x680
        s_load_dwordx16 s[40:55], s[22:23], 0x680
        v_cvt_pk_f32_fp8 v[40:41], v89 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v89 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v121 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v121 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v153 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v153 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v185 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v185 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x6c0
        s_load_dwordx16 s[72:87], s[22:23], 0x6c0
        v_cvt_pk_f32_fp8 v[40:41], v90 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v90 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v122 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v122 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v154 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v154 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v186 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v186 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x700
        s_load_dwordx16 s[40:55], s[22:23], 0x700
        v_cvt_pk_f32_fp8 v[40:41], v91 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v91 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v123 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v123 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v155 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v155 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v187 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v187 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x740
        s_load_dwordx16 s[72:87], s[22:23], 0x740
        v_cvt_pk_f32_fp8 v[40:41], v92 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v92 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v124 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v124 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v156 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v156 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v188 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v188 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[20:21], 0x780
        s_load_dwordx16 s[40:55], s[22:23], 0x780
        v_cvt_pk_f32_fp8 v[40:41], v93 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v93 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v125 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v125 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v157 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v157 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v189 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v189 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[20:21], 0x7c0
        s_load_dwordx16 s[72:87], s[22:23], 0x7c0
        v_cvt_pk_f32_fp8 v[40:41], v94 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v94 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v126 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v126 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v158 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v158 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v190 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v190 op_sel:[1,0]
        v_dual_fmac_f32 v8, s24, v40 :: v_dual_fmac_f32 v9, s25, v40
        v_dual_fmac_f32 v10, s26, v40 :: v_dual_fmac_f32 v11, s27, v40
        v_dual_fmac_f32 v12, s24, v44 :: v_dual_fmac_f32 v13, s25, v44
        v_dual_fmac_f32 v14, s26, v44 :: v_dual_fmac_f32 v15, s27, v44
        v_dual_fmac_f32 v16, s24, v48 :: v_dual_fmac_f32 v17, s25, v48
        v_dual_fmac_f32 v18, s26, v48 :: v_dual_fmac_f32 v19, s27, v48
        v_dual_fmac_f32 v20, s24, v52 :: v_dual_fmac_f32 v21, s25, v52
        v_dual_fmac_f32 v22, s26, v52 :: v_dual_fmac_f32 v23, s27, v52
        v_dual_fmac_f32 v24, s40, v40 :: v_dual_fmac_f32 v25, s41, v40
        v_dual_fmac_f32 v26, s42, v40 :: v_dual_fmac_f32 v27, s43, v40
        v_dual_fmac_f32 v28, s40, v44 :: v_dual_fmac_f32 v29, s41, v44
        v_dual_fmac_f32 v30, s42, v44 :: v_dual_fmac_f32 v31, s43, v44
        v_dual_fmac_f32 v32, s40, v48 :: v_dual_fmac_f32 v33, s41, v48
        v_dual_fmac_f32 v34, s42, v48 :: v_dual_fmac_f32 v35, s43, v48
        v_dual_fmac_f32 v36, s40, v52 :: v_dual_fmac_f32 v37, s41, v52
        v_dual_fmac_f32 v38, s42, v52 :: v_dual_fmac_f32 v39, s43, v52
        v_dual_fmac_f32 v8, s28, v41 :: v_dual_fmac_f32 v9, s29, v41
        v_dual_fmac_f32 v10, s30, v41 :: v_dual_fmac_f32 v11, s31, v41
        v_dual_fmac_f32 v12, s28, v45 :: v_dual_fmac_f32 v13, s29, v45
        v_dual_fmac_f32 v14, s30, v45 :: v_dual_fmac_f32 v15, s31, v45
        v_dual_fmac_f32 v16, s28, v49 :: v_dual_fmac_f32 v17, s29, v49
        v_dual_fmac_f32 v18, s30, v49 :: v_dual_fmac_f32 v19, s31, v49
        v_dual_fmac_f32 v20, s28, v53 :: v_dual_fmac_f32 v21, s29, v53
        v_dual_fmac_f32 v22, s30, v53 :: v_dual_fmac_f32 v23, s31, v53
        v_dual_fmac_f32 v24, s44, v41 :: v_dual_fmac_f32 v25, s45, v41
        v_dual_fmac_f32 v26, s46, v41 :: v_dual_fmac_f32 v27, s47, v41
        v_dual_fmac_f32 v28, s44, v45 :: v_dual_fmac_f32 v29, s45, v45
        v_dual_fmac_f32 v30, s46, v45 :: v_dual_fmac_f32 v31, s47, v45
        v_dual_fmac_f32 v32, s44, v49 :: v_dual_fmac_f32 v33, s45, v49
        v_dual_fmac_f32 v34, s46, v49 :: v_dual_fmac_f32 v35, s47, v49
        v_dual_fmac_f32 v36, s44, v53 :: v_dual_fmac_f32 v37, s45, v53
        v_dual_fmac_f32 v38, s46, v53 :: v_dual_fmac_f32 v39, s47, v53
        v_dual_fmac_f32 v8, s32, v42 :: v_dual_fmac_f32 v9, s33, v42
        v_dual_fmac_f32 v10, s34, v42 :: v_dual_fmac_f32 v11, s35, v42
        v_dual_fmac_f32 v12, s32, v46 :: v_dual_fmac_f32 v13, s33, v46
        v_dual_fmac_f32 v14, s34, v46 :: v_dual_fmac_f32 v15, s35, v46
        v_dual_fmac_f32 v16, s32, v50 :: v_dual_fmac_f32 v17, s33, v50
        v_dual_fmac_f32 v18, s34, v50 :: v_dual_fmac_f32 v19, s35, v50
        v_dual_fmac_f32 v20, s32, v54 :: v_dual_fmac_f32 v21, s33, v54
        v_dual_fmac_f32 v22, s34, v54 :: v_dual_fmac_f32 v23, s35, v54
        v_dual_fmac_f32 v24, s48, v42 :: v_dual_fmac_f32 v25, s49, v42
        v_dual_fmac_f32 v26, s50, v42 :: v_dual_fmac_f32 v27, s51, v42
        v_dual_fmac_f32 v28, s48, v46 :: v_dual_fmac_f32 v29, s49, v46
        v_dual_fmac_f32 v30, s50, v46 :: v_dual_fmac_f32 v31, s51, v46
        v_dual_fmac_f32 v32, s48, v50 :: v_dual_fmac_f32 v33, s49, v50
        v_dual_fmac_f32 v34, s50, v50 :: v_dual_fmac_f32 v35, s51, v50
        v_dual_fmac_f32 v36, s48, v54 :: v_dual_fmac_f32 v37, s49, v54
        v_dual_fmac_f32 v38, s50, v54 :: v_dual_fmac_f32 v39, s51, v54
        v_dual_fmac_f32 v8, s36, v43 :: v_dual_fmac_f32 v9, s37, v43
        v_dual_fmac_f32 v10, s38, v43 :: v_dual_fmac_f32 v11, s39, v43
        v_dual_fmac_f32 v12, s36, v47 :: v_dual_fmac_f32 v13, s37, v47
        v_dual_fmac_f32 v14, s38, v47 :: v_dual_fmac_f32 v15, s39, v47
        v_dual_fmac_f32 v16, s36, v51 :: v_dual_fmac_f32 v17, s37, v51
        v_dual_fmac_f32 v18, s38, v51 :: v_dual_fmac_f32 v19, s39, v51
        v_dual_fmac_f32 v20, s36, v55 :: v_dual_fmac_f32 v21, s37, v55
        v_dual_fmac_f32 v22, s38, v55 :: v_dual_fmac_f32 v23, s39, v55
        v_dual_fmac_f32 v24, s52, v43 :: v_dual_fmac_f32 v25, s53, v43
        v_dual_fmac_f32 v26, s54, v43 :: v_dual_fmac_f32 v27, s55, v43
        v_dual_fmac_f32 v28, s52, v47 :: v_dual_fmac_f32 v29, s53, v47
        v_dual_fmac_f32 v30, s54, v47 :: v_dual_fmac_f32 v31, s55, v47
        v_dual_fmac_f32 v32, s52, v51 :: v_dual_fmac_f32 v33, s53, v51
        v_dual_fmac_f32 v34, s54, v51 :: v_dual_fmac_f32 v35, s55, v51
        v_dual_fmac_f32 v36, s52, v55 :: v_dual_fmac_f32 v37, s53, v55
        v_dual_fmac_f32 v38, s54, v55 :: v_dual_fmac_f32 v39, s55, v55
        s_wait_kmcnt 0x0
        v_cvt_pk_f32_fp8 v[40:41], v95 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v95 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v127 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v127 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v159 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v159 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[52:53], v191 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[54:55], v191 op_sel:[1,0]
        v_dual_fmac_f32 v8, s56, v40 :: v_dual_fmac_f32 v9, s57, v40
        v_dual_fmac_f32 v10, s58, v40 :: v_dual_fmac_f32 v11, s59, v40
        v_dual_fmac_f32 v12, s56, v44 :: v_dual_fmac_f32 v13, s57, v44
        v_dual_fmac_f32 v14, s58, v44 :: v_dual_fmac_f32 v15, s59, v44
        v_dual_fmac_f32 v16, s56, v48 :: v_dual_fmac_f32 v17, s57, v48
        v_dual_fmac_f32 v18, s58, v48 :: v_dual_fmac_f32 v19, s59, v48
        v_dual_fmac_f32 v20, s56, v52 :: v_dual_fmac_f32 v21, s57, v52
        v_dual_fmac_f32 v22, s58, v52 :: v_dual_fmac_f32 v23, s59, v52
        v_dual_fmac_f32 v24, s72, v40 :: v_dual_fmac_f32 v25, s73, v40
        v_dual_fmac_f32 v26, s74, v40 :: v_dual_fmac_f32 v27, s75, v40
        v_dual_fmac_f32 v28, s72, v44 :: v_dual_fmac_f32 v29, s73, v44
        v_dual_fmac_f32 v30, s74, v44 :: v_dual_fmac_f32 v31, s75, v44
        v_dual_fmac_f32 v32, s72, v48 :: v_dual_fmac_f32 v33, s73, v48
        v_dual_fmac_f32 v34, s74, v48 :: v_dual_fmac_f32 v35, s75, v48
        v_dual_fmac_f32 v36, s72, v52 :: v_dual_fmac_f32 v37, s73, v52
        v_dual_fmac_f32 v38, s74, v52 :: v_dual_fmac_f32 v39, s75, v52
        v_dual_fmac_f32 v8, s60, v41 :: v_dual_fmac_f32 v9, s61, v41
        v_dual_fmac_f32 v10, s62, v41 :: v_dual_fmac_f32 v11, s63, v41
        v_dual_fmac_f32 v12, s60, v45 :: v_dual_fmac_f32 v13, s61, v45
        v_dual_fmac_f32 v14, s62, v45 :: v_dual_fmac_f32 v15, s63, v45
        v_dual_fmac_f32 v16, s60, v49 :: v_dual_fmac_f32 v17, s61, v49
        v_dual_fmac_f32 v18, s62, v49 :: v_dual_fmac_f32 v19, s63, v49
        v_dual_fmac_f32 v20, s60, v53 :: v_dual_fmac_f32 v21, s61, v53
        v_dual_fmac_f32 v22, s62, v53 :: v_dual_fmac_f32 v23, s63, v53
        v_dual_fmac_f32 v24, s76, v41 :: v_dual_fmac_f32 v25, s77, v41
        v_dual_fmac_f32 v26, s78, v41 :: v_dual_fmac_f32 v27, s79, v41
        v_dual_fmac_f32 v28, s76, v45 :: v_dual_fmac_f32 v29, s77, v45
        v_dual_fmac_f32 v30, s78, v45 :: v_dual_fmac_f32 v31, s79, v45
        v_dual_fmac_f32 v32, s76, v49 :: v_dual_fmac_f32 v33, s77, v49
        v_dual_fmac_f32 v34, s78, v49 :: v_dual_fmac_f32 v35, s79, v49
        v_dual_fmac_f32 v36, s76, v53 :: v_dual_fmac_f32 v37, s77, v53
        v_dual_fmac_f32 v38, s78, v53 :: v_dual_fmac_f32 v39, s79, v53
        v_dual_fmac_f32 v8, s64, v42 :: v_dual_fmac_f32 v9, s65, v42
        v_dual_fmac_f32 v10, s66, v42 :: v_dual_fmac_f32 v11, s67, v42
        v_dual_fmac_f32 v12, s64, v46 :: v_dual_fmac_f32 v13, s65, v46
        v_dual_fmac_f32 v14, s66, v46 :: v_dual_fmac_f32 v15, s67, v46
        v_dual_fmac_f32 v16, s64, v50 :: v_dual_fmac_f32 v17, s65, v50
        v_dual_fmac_f32 v18, s66, v50 :: v_dual_fmac_f32 v19, s67, v50
        v_dual_fmac_f32 v20, s64, v54 :: v_dual_fmac_f32 v21, s65, v54
        v_dual_fmac_f32 v22, s66, v54 :: v_dual_fmac_f32 v23, s67, v54
        v_dual_fmac_f32 v24, s80, v42 :: v_dual_fmac_f32 v25, s81, v42
        v_dual_fmac_f32 v26, s82, v42 :: v_dual_fmac_f32 v27, s83, v42
        v_dual_fmac_f32 v28, s80, v46 :: v_dual_fmac_f32 v29, s81, v46
        v_dual_fmac_f32 v30, s82, v46 :: v_dual_fmac_f32 v31, s83, v46
        v_dual_fmac_f32 v32, s80, v50 :: v_dual_fmac_f32 v33, s81, v50
        v_dual_fmac_f32 v34, s82, v50 :: v_dual_fmac_f32 v35, s83, v50
        v_dual_fmac_f32 v36, s80, v54 :: v_dual_fmac_f32 v37, s81, v54
        v_dual_fmac_f32 v38, s82, v54 :: v_dual_fmac_f32 v39, s83, v54
        v_dual_fmac_f32 v8, s68, v43 :: v_dual_fmac_f32 v9, s69, v43
        v_dual_fmac_f32 v10, s70, v43 :: v_dual_fmac_f32 v11, s71, v43
        v_dual_fmac_f32 v12, s68, v47 :: v_dual_fmac_f32 v13, s69, v47
        v_dual_fmac_f32 v14, s70, v47 :: v_dual_fmac_f32 v15, s71, v47
        v_dual_fmac_f32 v16, s68, v51 :: v_dual_fmac_f32 v17, s69, v51
        v_dual_fmac_f32 v18, s70, v51 :: v_dual_fmac_f32 v19, s71, v51
        v_dual_fmac_f32 v20, s68, v55 :: v_dual_fmac_f32 v21, s69, v55
        v_dual_fmac_f32 v22, s70, v55 :: v_dual_fmac_f32 v23, s71, v55
        v_dual_fmac_f32 v24, s84, v43 :: v_dual_fmac_f32 v25, s85, v43
        v_dual_fmac_f32 v26, s86, v43 :: v_dual_fmac_f32 v27, s87, v43
        v_dual_fmac_f32 v28, s84, v47 :: v_dual_fmac_f32 v29, s85, v47
        v_dual_fmac_f32 v30, s86, v47 :: v_dual_fmac_f32 v31, s87, v47
        v_dual_fmac_f32 v32, s84, v51 :: v_dual_fmac_f32 v33, s85, v51
        v_dual_fmac_f32 v34, s86, v51 :: v_dual_fmac_f32 v35, s87, v51
        v_dual_fmac_f32 v36, s84, v55 :: v_dual_fmac_f32 v37, s85, v55
        v_dual_fmac_f32 v38, s86, v55 :: v_dual_fmac_f32 v39, s87, v55
        v_mul_f32 v40, 0x3d3504f3, s88
        v_mul_f32 v41, 0x3d3504f3, s89
        v_mul_f32 v42, 0x3d3504f3, s90
        v_mul_f32 v43, 0x3d3504f3, s91
        v_mul_f32 v44, 0x3d3504f3, s92
        v_mul_f32 v45, 0x3d3504f3, s93
        v_mul_f32 v46, 0x3d3504f3, s94
        v_mul_f32 v47, 0x3d3504f3, s95
        v_lshlrev_b32 v1, 2, v1
        v_lshrrev_b32 v7, 4, v1
        s_lshr_b32 s20, s13, 4
        s_add_u32 s20, s20, s13
        s_add_u32 s16, s17, 0
        s_cmp_ge_u32 s16, s12
        s_cbranch_scc1 .Ldone
        s_mul_i32 s16, s16, s20
        s_lshl_b32 s16, s16, 2
        v_add_nc_u32 v2, s16, v1
        s_lshl_b32 s18, s13, 2
        s_wait_alu 0xfffe
        s_add_u32 s18, s18, s16
        s_wait_alu 0xfffe
        v_add_nc_u32 v6, s18, v7
        v_mov_b32 v3, 0
        v_mov_b32 v4, 0
        v_fma_f32 v4, v8, 0, v4
        v_max_num_f32 v5, 0, v8
        v_fma_f32 v3, v5, v40, v3
        v_fma_f32 v4, v9, 0, v4
        v_max_num_f32 v5, 0, v9
        v_fma_f32 v3, v5, v41, v3
        v_fma_f32 v4, v10, 0, v4
        v_max_num_f32 v5, 0, v10
        v_fma_f32 v3, v5, v42, v3
        v_fma_f32 v4, v11, 0, v4
        v_max_num_f32 v5, 0, v11
        v_fma_f32 v3, v5, v43, v3
        v_add_f32 v3, v3, v4
        v_cmp_class_f32 vcc_lo, v3, 0x207
        v_mov_b32 v4, 0x7fc00000
        v_cndmask_b32 v3, v3, v4, vcc_lo
        global_store_dword v2, v3, s[10:11] offset:0
        v_max_num_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, 0x10001
        global_store_dword v6, v3, s[10:11] offset:0
        s_mov_b32 exec_lo, -1
        v_mov_b32 v3, 0
        v_mov_b32 v4, 0
        v_fma_f32 v4, v12, 0, v4
        v_max_num_f32 v5, 0, v12
        v_fma_f32 v3, v5, v40, v3
        v_fma_f32 v4, v13, 0, v4
        v_max_num_f32 v5, 0, v13
        v_fma_f32 v3, v5, v41, v3
        v_fma_f32 v4, v14, 0, v4
        v_max_num_f32 v5, 0, v14
        v_fma_f32 v3, v5, v42, v3
        v_fma_f32 v4, v15, 0, v4
        v_max_num_f32 v5, 0, v15
        v_fma_f32 v3, v5, v43, v3
        v_add_f32 v3, v3, v4
        v_cmp_class_f32 vcc_lo, v3, 0x207
        v_mov_b32 v4, 0x7fc00000
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v4, vcc_lo
        global_store_dword v2, v3, s[10:11] offset:128
        v_max_num_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, 0x10001
        global_store_dword v6, v3, s[10:11] offset:8
        s_mov_b32 exec_lo, -1
        v_mov_b32 v3, 0
        v_mov_b32 v4, 0
        v_fma_f32 v4, v16, 0, v4
        v_max_num_f32 v5, 0, v16
        v_fma_f32 v3, v5, v40, v3
        v_fma_f32 v4, v17, 0, v4
        v_max_num_f32 v5, 0, v17
        v_fma_f32 v3, v5, v41, v3
        v_fma_f32 v4, v18, 0, v4
        v_max_num_f32 v5, 0, v18
        v_fma_f32 v3, v5, v42, v3
        v_fma_f32 v4, v19, 0, v4
        v_max_num_f32 v5, 0, v19
        v_fma_f32 v3, v5, v43, v3
        v_add_f32 v3, v3, v4
        v_cmp_class_f32 vcc_lo, v3, 0x207
        v_mov_b32 v4, 0x7fc00000
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v4, vcc_lo
        global_store_dword v2, v3, s[10:11] offset:256
        v_max_num_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, 0x10001
        global_store_dword v6, v3, s[10:11] offset:16
        s_mov_b32 exec_lo, -1
        v_mov_b32 v3, 0
        v_mov_b32 v4, 0
        v_fma_f32 v4, v20, 0, v4
        v_max_num_f32 v5, 0, v20
        v_fma_f32 v3, v5, v40, v3
        v_fma_f32 v4, v21, 0, v4
        v_max_num_f32 v5, 0, v21
        v_fma_f32 v3, v5, v41, v3
        v_fma_f32 v4, v22, 0, v4
        v_max_num_f32 v5, 0, v22
        v_fma_f32 v3, v5, v42, v3
        v_fma_f32 v4, v23, 0, v4
        v_max_num_f32 v5, 0, v23
        v_fma_f32 v3, v5, v43, v3
        v_add_f32 v3, v3, v4
        v_cmp_class_f32 vcc_lo, v3, 0x207
        v_mov_b32 v4, 0x7fc00000
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v4, vcc_lo
        global_store_dword v2, v3, s[10:11] offset:384
        v_max_num_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, 0x10001
        global_store_dword v6, v3, s[10:11] offset:24
        s_mov_b32 exec_lo, -1
        s_add_u32 s16, s17, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s16, s12
        s_cbranch_scc1 .Ldone
        s_mul_i32 s16, s16, s20
        s_wait_alu 0xfffe
        s_lshl_b32 s16, s16, 2
        s_wait_alu 0xfffe
        v_add_nc_u32 v2, s16, v1
        s_lshl_b32 s18, s13, 2
        s_wait_alu 0xfffe
        s_add_u32 s18, s18, s16
        s_wait_alu 0xfffe
        v_add_nc_u32 v6, s18, v7
        v_mov_b32 v3, 0
        v_mov_b32 v4, 0
        v_fma_f32 v4, v24, 0, v4
        v_max_num_f32 v5, 0, v24
        v_fma_f32 v3, v5, v44, v3
        v_fma_f32 v4, v25, 0, v4
        v_max_num_f32 v5, 0, v25
        v_fma_f32 v3, v5, v45, v3
        v_fma_f32 v4, v26, 0, v4
        v_max_num_f32 v5, 0, v26
        v_fma_f32 v3, v5, v46, v3
        v_fma_f32 v4, v27, 0, v4
        v_max_num_f32 v5, 0, v27
        v_fma_f32 v3, v5, v47, v3
        v_add_f32 v3, v3, v4
        v_cmp_class_f32 vcc_lo, v3, 0x207
        v_mov_b32 v4, 0x7fc00000
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v4, vcc_lo
        global_store_dword v2, v3, s[10:11] offset:0
        v_max_num_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, 0x10001
        global_store_dword v6, v3, s[10:11] offset:0
        s_mov_b32 exec_lo, -1
        v_mov_b32 v3, 0
        v_mov_b32 v4, 0
        v_fma_f32 v4, v28, 0, v4
        v_max_num_f32 v5, 0, v28
        v_fma_f32 v3, v5, v44, v3
        v_fma_f32 v4, v29, 0, v4
        v_max_num_f32 v5, 0, v29
        v_fma_f32 v3, v5, v45, v3
        v_fma_f32 v4, v30, 0, v4
        v_max_num_f32 v5, 0, v30
        v_fma_f32 v3, v5, v46, v3
        v_fma_f32 v4, v31, 0, v4
        v_max_num_f32 v5, 0, v31
        v_fma_f32 v3, v5, v47, v3
        v_add_f32 v3, v3, v4
        v_cmp_class_f32 vcc_lo, v3, 0x207
        v_mov_b32 v4, 0x7fc00000
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v4, vcc_lo
        global_store_dword v2, v3, s[10:11] offset:128
        v_max_num_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, 0x10001
        global_store_dword v6, v3, s[10:11] offset:8
        s_mov_b32 exec_lo, -1
        v_mov_b32 v3, 0
        v_mov_b32 v4, 0
        v_fma_f32 v4, v32, 0, v4
        v_max_num_f32 v5, 0, v32
        v_fma_f32 v3, v5, v44, v3
        v_fma_f32 v4, v33, 0, v4
        v_max_num_f32 v5, 0, v33
        v_fma_f32 v3, v5, v45, v3
        v_fma_f32 v4, v34, 0, v4
        v_max_num_f32 v5, 0, v34
        v_fma_f32 v3, v5, v46, v3
        v_fma_f32 v4, v35, 0, v4
        v_max_num_f32 v5, 0, v35
        v_fma_f32 v3, v5, v47, v3
        v_add_f32 v3, v3, v4
        v_cmp_class_f32 vcc_lo, v3, 0x207
        v_mov_b32 v4, 0x7fc00000
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v4, vcc_lo
        global_store_dword v2, v3, s[10:11] offset:256
        v_max_num_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, 0x10001
        global_store_dword v6, v3, s[10:11] offset:16
        s_mov_b32 exec_lo, -1
        v_mov_b32 v3, 0
        v_mov_b32 v4, 0
        v_fma_f32 v4, v36, 0, v4
        v_max_num_f32 v5, 0, v36
        v_fma_f32 v3, v5, v44, v3
        v_fma_f32 v4, v37, 0, v4
        v_max_num_f32 v5, 0, v37
        v_fma_f32 v3, v5, v45, v3
        v_fma_f32 v4, v38, 0, v4
        v_max_num_f32 v5, 0, v38
        v_fma_f32 v3, v5, v46, v3
        v_fma_f32 v4, v39, 0, v4
        v_max_num_f32 v5, 0, v39
        v_fma_f32 v3, v5, v47, v3
        v_add_f32 v3, v3, v4
        v_cmp_class_f32 vcc_lo, v3, 0x207
        v_mov_b32 v4, 0x7fc00000
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v4, vcc_lo
        global_store_dword v2, v3, s[10:11] offset:384
        v_max_num_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, 0x10001
        global_store_dword v6, v3, s[10:11] offset:24
        s_mov_b32 exec_lo, -1
.Ldone:
        s_endpgm
