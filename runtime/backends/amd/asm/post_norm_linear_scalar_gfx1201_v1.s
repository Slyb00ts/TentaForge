// =============================================================================
// File: post_norm_linear_scalar_gfx1201_v1.s
// Description: gfx1201 post-norm f32 product of token-major rows by a row-major weight, a tile of 128 tokens by 64 outputs in eight waves, a lane four tokens by its wave's eight outputs: an output one fma a column ascending from +0, then the bias, then the optional residual or GELU, each rounded once; the tokens 32 k a stage in local memory, double-buffered, the weights read by scalar loads as the scalar operand of dual-issue fmac pairs.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj post_norm_linear_scalar_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] c, s[6:7] x, s[8:9] w, s[10:11] bias, s[12:13] residual (0: none)
        // s16 rows, s17 K, s18 O, s19 the shift of the output tiles a grid row, s14 the row stride of c and the residual, s15 the GELU (0: none)
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x28
        s_load_dwordx2 s[14:15], s[0:1], 0x38
        s_wait_kmcnt 0x0
        s_mov_b32 s104, exec_lo
        // s36 = the tile's first token, s37 = the wave's first output
        s_lshl_b32 s2, 1, s19
        s_sub_u32 s2, s2, 1
        s_and_b32 s37, ttmp9, s2
        s_mul_i32 s37, s37, 64
        s_lshr_b32 s36, ttmp9, s19
        s_mul_i32 s36, s36, 128
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s3, v1
        s_lshl_b32 s3, s3, 3
        s_add_u32 s37, s37, s3
        // s[20:35] = the wave's eight weight rows: w + (o0 + j) K 4
        s_lshl_b32 s3, s17, 2
        s_mul_i32 s2, s37, s3
        s_add_u32 s20, s8, s2
        s_addc_u32 s21, s9, 0
        s_add_u32 s22, s20, s3
        s_addc_u32 s23, s21, 0
        s_add_u32 s24, s22, s3
        s_addc_u32 s25, s23, 0
        s_add_u32 s26, s24, s3
        s_addc_u32 s27, s25, 0
        s_add_u32 s28, s26, s3
        s_addc_u32 s29, s27, 0
        s_add_u32 s30, s28, s3
        s_addc_u32 s31, s29, 0
        s_add_u32 s32, s30, s3
        s_addc_u32 s33, s31, 0
        s_add_u32 s34, s32, s3
        s_addc_u32 s35, s33, 0
        s_mov_b32 s38, 0
        // v1 = the lane's first token (t0 + lane in the wave); v2 = its local reads
        v_and_b32 v8, 31, v0
        v_add_nc_u32 v1, s36, v8
        v_mul_u32_u24 v2, 144, v8
        // staging: row r = lane >> 3 (+ 32 a pass), quad q = lane & 7; v3 = its local store
        v_lshrrev_b32 v9, 3, v0
        v_and_b32 v10, 7, v0
        v_mul_u32_u24 v3, 144, v9
        v_lshlrev_b32 v11, 4, v10
        v_add_nc_u32 v3, v3, v11
        // v4..v7 = ((row, clamped below the rows) K + 4 q) 4 for each pass
        s_sub_u32 s2, s16, 1
        v_lshlrev_b32 v10, 2, v10
        v_add_nc_u32 v12, 0, v9
        v_add_nc_u32 v12, s36, v12
        v_min_u32 v12, s2, v12
        v_mul_lo_u32 v4, v12, s17
        v_add_nc_u32 v4, v4, v10
        v_lshlrev_b32 v4, 2, v4
        v_add_nc_u32 v12, 32, v9
        v_add_nc_u32 v12, s36, v12
        v_min_u32 v12, s2, v12
        v_mul_lo_u32 v5, v12, s17
        v_add_nc_u32 v5, v5, v10
        v_lshlrev_b32 v5, 2, v5
        v_add_nc_u32 v12, 64, v9
        v_add_nc_u32 v12, s36, v12
        v_min_u32 v12, s2, v12
        v_mul_lo_u32 v6, v12, s17
        v_add_nc_u32 v6, v6, v10
        v_lshlrev_b32 v6, 2, v6
        v_add_nc_u32 v12, 96, v9
        v_add_nc_u32 v12, s36, v12
        v_min_u32 v12, s2, v12
        v_mul_lo_u32 v7, v12, s17
        v_add_nc_u32 v7, v7, v10
        v_lshlrev_b32 v7, 2, v7
        // every sum from +0
        v_dual_mov_b32 v80, 0 :: v_dual_mov_b32 v81, 0
        v_dual_mov_b32 v82, 0 :: v_dual_mov_b32 v83, 0
        v_dual_mov_b32 v84, 0 :: v_dual_mov_b32 v85, 0
        v_dual_mov_b32 v86, 0 :: v_dual_mov_b32 v87, 0
        v_dual_mov_b32 v88, 0 :: v_dual_mov_b32 v89, 0
        v_dual_mov_b32 v90, 0 :: v_dual_mov_b32 v91, 0
        v_dual_mov_b32 v92, 0 :: v_dual_mov_b32 v93, 0
        v_dual_mov_b32 v94, 0 :: v_dual_mov_b32 v95, 0
        v_dual_mov_b32 v96, 0 :: v_dual_mov_b32 v97, 0
        v_dual_mov_b32 v98, 0 :: v_dual_mov_b32 v99, 0
        v_dual_mov_b32 v100, 0 :: v_dual_mov_b32 v101, 0
        v_dual_mov_b32 v102, 0 :: v_dual_mov_b32 v103, 0
        v_dual_mov_b32 v104, 0 :: v_dual_mov_b32 v105, 0
        v_dual_mov_b32 v106, 0 :: v_dual_mov_b32 v107, 0
        v_dual_mov_b32 v108, 0 :: v_dual_mov_b32 v109, 0
        v_dual_mov_b32 v110, 0 :: v_dual_mov_b32 v111, 0
        // chunk 0 into buffer 0
        global_load_b128 v[64:67], v4, s[6:7]
        global_load_b128 v[68:71], v5, s[6:7]
        global_load_b128 v[72:75], v6, s[6:7]
        global_load_b128 v[76:79], v7, s[6:7]
        v_add_nc_u32 v4, 128, v4
        v_add_nc_u32 v5, 128, v5
        v_add_nc_u32 v6, 128, v6
        v_add_nc_u32 v7, 128, v7
        s_wait_loadcnt 0x0
        ds_store_b128 v3, v[64:67] offset:0
        ds_store_b128 v3, v[68:71] offset:4608
        ds_store_b128 v3, v[72:75] offset:9216
        ds_store_b128 v3, v[76:79] offset:13824
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // s39 = the chunks K / 32 (even), s2 = the chunk in hand
        s_lshr_b32 s39, s17, 5
        s_mov_b32 s2, 0
.Lpair:
        global_load_b128 v[64:67], v4, s[6:7]
        global_load_b128 v[68:71], v5, s[6:7]
        global_load_b128 v[72:75], v6, s[6:7]
        global_load_b128 v[76:79], v7, s[6:7]
        v_add_nc_u32 v4, 128, v4
        v_add_nc_u32 v5, 128, v5
        v_add_nc_u32 v6, 128, v6
        v_add_nc_u32 v7, 128, v7
        ds_load_b128 v[32:35], v2 offset:0
        ds_load_b128 v[36:39], v2 offset:4608
        ds_load_b128 v[40:43], v2 offset:9216
        ds_load_b128 v[44:47], v2 offset:13824
        s_load_b128 s[40:43], s[20:21], s38
        s_load_b128 s[44:47], s[22:23], s38
        s_load_b128 s[48:51], s[24:25], s38
        s_load_b128 s[52:55], s[26:27], s38
        s_load_b128 s[56:59], s[28:29], s38
        s_load_b128 s[60:63], s[30:31], s38
        s_load_b128 s[64:67], s[32:33], s38
        s_load_b128 s[68:71], s[34:35], s38
        s_add_u32 s38, s38, 16
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[48:51], v2 offset:16
        ds_load_b128 v[52:55], v2 offset:4624
        ds_load_b128 v[56:59], v2 offset:9232
        ds_load_b128 v[60:63], v2 offset:13840
        s_load_b128 s[72:75], s[20:21], s38
        s_load_b128 s[76:79], s[22:23], s38
        s_load_b128 s[80:83], s[24:25], s38
        s_load_b128 s[84:87], s[26:27], s38
        s_load_b128 s[88:91], s[28:29], s38
        s_load_b128 s[92:95], s[30:31], s38
        s_load_b128 s[96:99], s[32:33], s38
        s_load_b128 s[100:103], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s40, v32 :: v_dual_fmac_f32 v81, s44, v32
        v_dual_fmac_f32 v82, s48, v32 :: v_dual_fmac_f32 v83, s52, v32
        v_dual_fmac_f32 v84, s56, v32 :: v_dual_fmac_f32 v85, s60, v32
        v_dual_fmac_f32 v86, s64, v32 :: v_dual_fmac_f32 v87, s68, v32
        v_dual_fmac_f32 v88, s40, v36 :: v_dual_fmac_f32 v89, s44, v36
        v_dual_fmac_f32 v90, s48, v36 :: v_dual_fmac_f32 v91, s52, v36
        v_dual_fmac_f32 v92, s56, v36 :: v_dual_fmac_f32 v93, s60, v36
        v_dual_fmac_f32 v94, s64, v36 :: v_dual_fmac_f32 v95, s68, v36
        v_dual_fmac_f32 v96, s40, v40 :: v_dual_fmac_f32 v97, s44, v40
        v_dual_fmac_f32 v98, s48, v40 :: v_dual_fmac_f32 v99, s52, v40
        v_dual_fmac_f32 v100, s56, v40 :: v_dual_fmac_f32 v101, s60, v40
        v_dual_fmac_f32 v102, s64, v40 :: v_dual_fmac_f32 v103, s68, v40
        v_dual_fmac_f32 v104, s40, v44 :: v_dual_fmac_f32 v105, s44, v44
        v_dual_fmac_f32 v106, s48, v44 :: v_dual_fmac_f32 v107, s52, v44
        v_dual_fmac_f32 v108, s56, v44 :: v_dual_fmac_f32 v109, s60, v44
        v_dual_fmac_f32 v110, s64, v44 :: v_dual_fmac_f32 v111, s68, v44
        v_dual_fmac_f32 v80, s41, v33 :: v_dual_fmac_f32 v81, s45, v33
        v_dual_fmac_f32 v82, s49, v33 :: v_dual_fmac_f32 v83, s53, v33
        v_dual_fmac_f32 v84, s57, v33 :: v_dual_fmac_f32 v85, s61, v33
        v_dual_fmac_f32 v86, s65, v33 :: v_dual_fmac_f32 v87, s69, v33
        v_dual_fmac_f32 v88, s41, v37 :: v_dual_fmac_f32 v89, s45, v37
        v_dual_fmac_f32 v90, s49, v37 :: v_dual_fmac_f32 v91, s53, v37
        v_dual_fmac_f32 v92, s57, v37 :: v_dual_fmac_f32 v93, s61, v37
        v_dual_fmac_f32 v94, s65, v37 :: v_dual_fmac_f32 v95, s69, v37
        v_dual_fmac_f32 v96, s41, v41 :: v_dual_fmac_f32 v97, s45, v41
        v_dual_fmac_f32 v98, s49, v41 :: v_dual_fmac_f32 v99, s53, v41
        v_dual_fmac_f32 v100, s57, v41 :: v_dual_fmac_f32 v101, s61, v41
        v_dual_fmac_f32 v102, s65, v41 :: v_dual_fmac_f32 v103, s69, v41
        v_dual_fmac_f32 v104, s41, v45 :: v_dual_fmac_f32 v105, s45, v45
        v_dual_fmac_f32 v106, s49, v45 :: v_dual_fmac_f32 v107, s53, v45
        v_dual_fmac_f32 v108, s57, v45 :: v_dual_fmac_f32 v109, s61, v45
        v_dual_fmac_f32 v110, s65, v45 :: v_dual_fmac_f32 v111, s69, v45
        v_dual_fmac_f32 v80, s42, v34 :: v_dual_fmac_f32 v81, s46, v34
        v_dual_fmac_f32 v82, s50, v34 :: v_dual_fmac_f32 v83, s54, v34
        v_dual_fmac_f32 v84, s58, v34 :: v_dual_fmac_f32 v85, s62, v34
        v_dual_fmac_f32 v86, s66, v34 :: v_dual_fmac_f32 v87, s70, v34
        v_dual_fmac_f32 v88, s42, v38 :: v_dual_fmac_f32 v89, s46, v38
        v_dual_fmac_f32 v90, s50, v38 :: v_dual_fmac_f32 v91, s54, v38
        v_dual_fmac_f32 v92, s58, v38 :: v_dual_fmac_f32 v93, s62, v38
        v_dual_fmac_f32 v94, s66, v38 :: v_dual_fmac_f32 v95, s70, v38
        v_dual_fmac_f32 v96, s42, v42 :: v_dual_fmac_f32 v97, s46, v42
        v_dual_fmac_f32 v98, s50, v42 :: v_dual_fmac_f32 v99, s54, v42
        v_dual_fmac_f32 v100, s58, v42 :: v_dual_fmac_f32 v101, s62, v42
        v_dual_fmac_f32 v102, s66, v42 :: v_dual_fmac_f32 v103, s70, v42
        v_dual_fmac_f32 v104, s42, v46 :: v_dual_fmac_f32 v105, s46, v46
        v_dual_fmac_f32 v106, s50, v46 :: v_dual_fmac_f32 v107, s54, v46
        v_dual_fmac_f32 v108, s58, v46 :: v_dual_fmac_f32 v109, s62, v46
        v_dual_fmac_f32 v110, s66, v46 :: v_dual_fmac_f32 v111, s70, v46
        v_dual_fmac_f32 v80, s43, v35 :: v_dual_fmac_f32 v81, s47, v35
        v_dual_fmac_f32 v82, s51, v35 :: v_dual_fmac_f32 v83, s55, v35
        v_dual_fmac_f32 v84, s59, v35 :: v_dual_fmac_f32 v85, s63, v35
        v_dual_fmac_f32 v86, s67, v35 :: v_dual_fmac_f32 v87, s71, v35
        v_dual_fmac_f32 v88, s43, v39 :: v_dual_fmac_f32 v89, s47, v39
        v_dual_fmac_f32 v90, s51, v39 :: v_dual_fmac_f32 v91, s55, v39
        v_dual_fmac_f32 v92, s59, v39 :: v_dual_fmac_f32 v93, s63, v39
        v_dual_fmac_f32 v94, s67, v39 :: v_dual_fmac_f32 v95, s71, v39
        v_dual_fmac_f32 v96, s43, v43 :: v_dual_fmac_f32 v97, s47, v43
        v_dual_fmac_f32 v98, s51, v43 :: v_dual_fmac_f32 v99, s55, v43
        v_dual_fmac_f32 v100, s59, v43 :: v_dual_fmac_f32 v101, s63, v43
        v_dual_fmac_f32 v102, s67, v43 :: v_dual_fmac_f32 v103, s71, v43
        v_dual_fmac_f32 v104, s43, v47 :: v_dual_fmac_f32 v105, s47, v47
        v_dual_fmac_f32 v106, s51, v47 :: v_dual_fmac_f32 v107, s55, v47
        v_dual_fmac_f32 v108, s59, v47 :: v_dual_fmac_f32 v109, s63, v47
        v_dual_fmac_f32 v110, s67, v47 :: v_dual_fmac_f32 v111, s71, v47
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[32:35], v2 offset:32
        ds_load_b128 v[36:39], v2 offset:4640
        ds_load_b128 v[40:43], v2 offset:9248
        ds_load_b128 v[44:47], v2 offset:13856
        s_load_b128 s[40:43], s[20:21], s38
        s_load_b128 s[44:47], s[22:23], s38
        s_load_b128 s[48:51], s[24:25], s38
        s_load_b128 s[52:55], s[26:27], s38
        s_load_b128 s[56:59], s[28:29], s38
        s_load_b128 s[60:63], s[30:31], s38
        s_load_b128 s[64:67], s[32:33], s38
        s_load_b128 s[68:71], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s72, v48 :: v_dual_fmac_f32 v81, s76, v48
        v_dual_fmac_f32 v82, s80, v48 :: v_dual_fmac_f32 v83, s84, v48
        v_dual_fmac_f32 v84, s88, v48 :: v_dual_fmac_f32 v85, s92, v48
        v_dual_fmac_f32 v86, s96, v48 :: v_dual_fmac_f32 v87, s100, v48
        v_dual_fmac_f32 v88, s72, v52 :: v_dual_fmac_f32 v89, s76, v52
        v_dual_fmac_f32 v90, s80, v52 :: v_dual_fmac_f32 v91, s84, v52
        v_dual_fmac_f32 v92, s88, v52 :: v_dual_fmac_f32 v93, s92, v52
        v_dual_fmac_f32 v94, s96, v52 :: v_dual_fmac_f32 v95, s100, v52
        v_dual_fmac_f32 v96, s72, v56 :: v_dual_fmac_f32 v97, s76, v56
        v_dual_fmac_f32 v98, s80, v56 :: v_dual_fmac_f32 v99, s84, v56
        v_dual_fmac_f32 v100, s88, v56 :: v_dual_fmac_f32 v101, s92, v56
        v_dual_fmac_f32 v102, s96, v56 :: v_dual_fmac_f32 v103, s100, v56
        v_dual_fmac_f32 v104, s72, v60 :: v_dual_fmac_f32 v105, s76, v60
        v_dual_fmac_f32 v106, s80, v60 :: v_dual_fmac_f32 v107, s84, v60
        v_dual_fmac_f32 v108, s88, v60 :: v_dual_fmac_f32 v109, s92, v60
        v_dual_fmac_f32 v110, s96, v60 :: v_dual_fmac_f32 v111, s100, v60
        v_dual_fmac_f32 v80, s73, v49 :: v_dual_fmac_f32 v81, s77, v49
        v_dual_fmac_f32 v82, s81, v49 :: v_dual_fmac_f32 v83, s85, v49
        v_dual_fmac_f32 v84, s89, v49 :: v_dual_fmac_f32 v85, s93, v49
        v_dual_fmac_f32 v86, s97, v49 :: v_dual_fmac_f32 v87, s101, v49
        v_dual_fmac_f32 v88, s73, v53 :: v_dual_fmac_f32 v89, s77, v53
        v_dual_fmac_f32 v90, s81, v53 :: v_dual_fmac_f32 v91, s85, v53
        v_dual_fmac_f32 v92, s89, v53 :: v_dual_fmac_f32 v93, s93, v53
        v_dual_fmac_f32 v94, s97, v53 :: v_dual_fmac_f32 v95, s101, v53
        v_dual_fmac_f32 v96, s73, v57 :: v_dual_fmac_f32 v97, s77, v57
        v_dual_fmac_f32 v98, s81, v57 :: v_dual_fmac_f32 v99, s85, v57
        v_dual_fmac_f32 v100, s89, v57 :: v_dual_fmac_f32 v101, s93, v57
        v_dual_fmac_f32 v102, s97, v57 :: v_dual_fmac_f32 v103, s101, v57
        v_dual_fmac_f32 v104, s73, v61 :: v_dual_fmac_f32 v105, s77, v61
        v_dual_fmac_f32 v106, s81, v61 :: v_dual_fmac_f32 v107, s85, v61
        v_dual_fmac_f32 v108, s89, v61 :: v_dual_fmac_f32 v109, s93, v61
        v_dual_fmac_f32 v110, s97, v61 :: v_dual_fmac_f32 v111, s101, v61
        v_dual_fmac_f32 v80, s74, v50 :: v_dual_fmac_f32 v81, s78, v50
        v_dual_fmac_f32 v82, s82, v50 :: v_dual_fmac_f32 v83, s86, v50
        v_dual_fmac_f32 v84, s90, v50 :: v_dual_fmac_f32 v85, s94, v50
        v_dual_fmac_f32 v86, s98, v50 :: v_dual_fmac_f32 v87, s102, v50
        v_dual_fmac_f32 v88, s74, v54 :: v_dual_fmac_f32 v89, s78, v54
        v_dual_fmac_f32 v90, s82, v54 :: v_dual_fmac_f32 v91, s86, v54
        v_dual_fmac_f32 v92, s90, v54 :: v_dual_fmac_f32 v93, s94, v54
        v_dual_fmac_f32 v94, s98, v54 :: v_dual_fmac_f32 v95, s102, v54
        v_dual_fmac_f32 v96, s74, v58 :: v_dual_fmac_f32 v97, s78, v58
        v_dual_fmac_f32 v98, s82, v58 :: v_dual_fmac_f32 v99, s86, v58
        v_dual_fmac_f32 v100, s90, v58 :: v_dual_fmac_f32 v101, s94, v58
        v_dual_fmac_f32 v102, s98, v58 :: v_dual_fmac_f32 v103, s102, v58
        v_dual_fmac_f32 v104, s74, v62 :: v_dual_fmac_f32 v105, s78, v62
        v_dual_fmac_f32 v106, s82, v62 :: v_dual_fmac_f32 v107, s86, v62
        v_dual_fmac_f32 v108, s90, v62 :: v_dual_fmac_f32 v109, s94, v62
        v_dual_fmac_f32 v110, s98, v62 :: v_dual_fmac_f32 v111, s102, v62
        v_dual_fmac_f32 v80, s75, v51 :: v_dual_fmac_f32 v81, s79, v51
        v_dual_fmac_f32 v82, s83, v51 :: v_dual_fmac_f32 v83, s87, v51
        v_dual_fmac_f32 v84, s91, v51 :: v_dual_fmac_f32 v85, s95, v51
        v_dual_fmac_f32 v86, s99, v51 :: v_dual_fmac_f32 v87, s103, v51
        v_dual_fmac_f32 v88, s75, v55 :: v_dual_fmac_f32 v89, s79, v55
        v_dual_fmac_f32 v90, s83, v55 :: v_dual_fmac_f32 v91, s87, v55
        v_dual_fmac_f32 v92, s91, v55 :: v_dual_fmac_f32 v93, s95, v55
        v_dual_fmac_f32 v94, s99, v55 :: v_dual_fmac_f32 v95, s103, v55
        v_dual_fmac_f32 v96, s75, v59 :: v_dual_fmac_f32 v97, s79, v59
        v_dual_fmac_f32 v98, s83, v59 :: v_dual_fmac_f32 v99, s87, v59
        v_dual_fmac_f32 v100, s91, v59 :: v_dual_fmac_f32 v101, s95, v59
        v_dual_fmac_f32 v102, s99, v59 :: v_dual_fmac_f32 v103, s103, v59
        v_dual_fmac_f32 v104, s75, v63 :: v_dual_fmac_f32 v105, s79, v63
        v_dual_fmac_f32 v106, s83, v63 :: v_dual_fmac_f32 v107, s87, v63
        v_dual_fmac_f32 v108, s91, v63 :: v_dual_fmac_f32 v109, s95, v63
        v_dual_fmac_f32 v110, s99, v63 :: v_dual_fmac_f32 v111, s103, v63
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[48:51], v2 offset:48
        ds_load_b128 v[52:55], v2 offset:4656
        ds_load_b128 v[56:59], v2 offset:9264
        ds_load_b128 v[60:63], v2 offset:13872
        s_load_b128 s[72:75], s[20:21], s38
        s_load_b128 s[76:79], s[22:23], s38
        s_load_b128 s[80:83], s[24:25], s38
        s_load_b128 s[84:87], s[26:27], s38
        s_load_b128 s[88:91], s[28:29], s38
        s_load_b128 s[92:95], s[30:31], s38
        s_load_b128 s[96:99], s[32:33], s38
        s_load_b128 s[100:103], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s40, v32 :: v_dual_fmac_f32 v81, s44, v32
        v_dual_fmac_f32 v82, s48, v32 :: v_dual_fmac_f32 v83, s52, v32
        v_dual_fmac_f32 v84, s56, v32 :: v_dual_fmac_f32 v85, s60, v32
        v_dual_fmac_f32 v86, s64, v32 :: v_dual_fmac_f32 v87, s68, v32
        v_dual_fmac_f32 v88, s40, v36 :: v_dual_fmac_f32 v89, s44, v36
        v_dual_fmac_f32 v90, s48, v36 :: v_dual_fmac_f32 v91, s52, v36
        v_dual_fmac_f32 v92, s56, v36 :: v_dual_fmac_f32 v93, s60, v36
        v_dual_fmac_f32 v94, s64, v36 :: v_dual_fmac_f32 v95, s68, v36
        v_dual_fmac_f32 v96, s40, v40 :: v_dual_fmac_f32 v97, s44, v40
        v_dual_fmac_f32 v98, s48, v40 :: v_dual_fmac_f32 v99, s52, v40
        v_dual_fmac_f32 v100, s56, v40 :: v_dual_fmac_f32 v101, s60, v40
        v_dual_fmac_f32 v102, s64, v40 :: v_dual_fmac_f32 v103, s68, v40
        v_dual_fmac_f32 v104, s40, v44 :: v_dual_fmac_f32 v105, s44, v44
        v_dual_fmac_f32 v106, s48, v44 :: v_dual_fmac_f32 v107, s52, v44
        v_dual_fmac_f32 v108, s56, v44 :: v_dual_fmac_f32 v109, s60, v44
        v_dual_fmac_f32 v110, s64, v44 :: v_dual_fmac_f32 v111, s68, v44
        v_dual_fmac_f32 v80, s41, v33 :: v_dual_fmac_f32 v81, s45, v33
        v_dual_fmac_f32 v82, s49, v33 :: v_dual_fmac_f32 v83, s53, v33
        v_dual_fmac_f32 v84, s57, v33 :: v_dual_fmac_f32 v85, s61, v33
        v_dual_fmac_f32 v86, s65, v33 :: v_dual_fmac_f32 v87, s69, v33
        v_dual_fmac_f32 v88, s41, v37 :: v_dual_fmac_f32 v89, s45, v37
        v_dual_fmac_f32 v90, s49, v37 :: v_dual_fmac_f32 v91, s53, v37
        v_dual_fmac_f32 v92, s57, v37 :: v_dual_fmac_f32 v93, s61, v37
        v_dual_fmac_f32 v94, s65, v37 :: v_dual_fmac_f32 v95, s69, v37
        v_dual_fmac_f32 v96, s41, v41 :: v_dual_fmac_f32 v97, s45, v41
        v_dual_fmac_f32 v98, s49, v41 :: v_dual_fmac_f32 v99, s53, v41
        v_dual_fmac_f32 v100, s57, v41 :: v_dual_fmac_f32 v101, s61, v41
        v_dual_fmac_f32 v102, s65, v41 :: v_dual_fmac_f32 v103, s69, v41
        v_dual_fmac_f32 v104, s41, v45 :: v_dual_fmac_f32 v105, s45, v45
        v_dual_fmac_f32 v106, s49, v45 :: v_dual_fmac_f32 v107, s53, v45
        v_dual_fmac_f32 v108, s57, v45 :: v_dual_fmac_f32 v109, s61, v45
        v_dual_fmac_f32 v110, s65, v45 :: v_dual_fmac_f32 v111, s69, v45
        v_dual_fmac_f32 v80, s42, v34 :: v_dual_fmac_f32 v81, s46, v34
        v_dual_fmac_f32 v82, s50, v34 :: v_dual_fmac_f32 v83, s54, v34
        v_dual_fmac_f32 v84, s58, v34 :: v_dual_fmac_f32 v85, s62, v34
        v_dual_fmac_f32 v86, s66, v34 :: v_dual_fmac_f32 v87, s70, v34
        v_dual_fmac_f32 v88, s42, v38 :: v_dual_fmac_f32 v89, s46, v38
        v_dual_fmac_f32 v90, s50, v38 :: v_dual_fmac_f32 v91, s54, v38
        v_dual_fmac_f32 v92, s58, v38 :: v_dual_fmac_f32 v93, s62, v38
        v_dual_fmac_f32 v94, s66, v38 :: v_dual_fmac_f32 v95, s70, v38
        v_dual_fmac_f32 v96, s42, v42 :: v_dual_fmac_f32 v97, s46, v42
        v_dual_fmac_f32 v98, s50, v42 :: v_dual_fmac_f32 v99, s54, v42
        v_dual_fmac_f32 v100, s58, v42 :: v_dual_fmac_f32 v101, s62, v42
        v_dual_fmac_f32 v102, s66, v42 :: v_dual_fmac_f32 v103, s70, v42
        v_dual_fmac_f32 v104, s42, v46 :: v_dual_fmac_f32 v105, s46, v46
        v_dual_fmac_f32 v106, s50, v46 :: v_dual_fmac_f32 v107, s54, v46
        v_dual_fmac_f32 v108, s58, v46 :: v_dual_fmac_f32 v109, s62, v46
        v_dual_fmac_f32 v110, s66, v46 :: v_dual_fmac_f32 v111, s70, v46
        v_dual_fmac_f32 v80, s43, v35 :: v_dual_fmac_f32 v81, s47, v35
        v_dual_fmac_f32 v82, s51, v35 :: v_dual_fmac_f32 v83, s55, v35
        v_dual_fmac_f32 v84, s59, v35 :: v_dual_fmac_f32 v85, s63, v35
        v_dual_fmac_f32 v86, s67, v35 :: v_dual_fmac_f32 v87, s71, v35
        v_dual_fmac_f32 v88, s43, v39 :: v_dual_fmac_f32 v89, s47, v39
        v_dual_fmac_f32 v90, s51, v39 :: v_dual_fmac_f32 v91, s55, v39
        v_dual_fmac_f32 v92, s59, v39 :: v_dual_fmac_f32 v93, s63, v39
        v_dual_fmac_f32 v94, s67, v39 :: v_dual_fmac_f32 v95, s71, v39
        v_dual_fmac_f32 v96, s43, v43 :: v_dual_fmac_f32 v97, s47, v43
        v_dual_fmac_f32 v98, s51, v43 :: v_dual_fmac_f32 v99, s55, v43
        v_dual_fmac_f32 v100, s59, v43 :: v_dual_fmac_f32 v101, s63, v43
        v_dual_fmac_f32 v102, s67, v43 :: v_dual_fmac_f32 v103, s71, v43
        v_dual_fmac_f32 v104, s43, v47 :: v_dual_fmac_f32 v105, s47, v47
        v_dual_fmac_f32 v106, s51, v47 :: v_dual_fmac_f32 v107, s55, v47
        v_dual_fmac_f32 v108, s59, v47 :: v_dual_fmac_f32 v109, s63, v47
        v_dual_fmac_f32 v110, s67, v47 :: v_dual_fmac_f32 v111, s71, v47
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[32:35], v2 offset:64
        ds_load_b128 v[36:39], v2 offset:4672
        ds_load_b128 v[40:43], v2 offset:9280
        ds_load_b128 v[44:47], v2 offset:13888
        s_load_b128 s[40:43], s[20:21], s38
        s_load_b128 s[44:47], s[22:23], s38
        s_load_b128 s[48:51], s[24:25], s38
        s_load_b128 s[52:55], s[26:27], s38
        s_load_b128 s[56:59], s[28:29], s38
        s_load_b128 s[60:63], s[30:31], s38
        s_load_b128 s[64:67], s[32:33], s38
        s_load_b128 s[68:71], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s72, v48 :: v_dual_fmac_f32 v81, s76, v48
        v_dual_fmac_f32 v82, s80, v48 :: v_dual_fmac_f32 v83, s84, v48
        v_dual_fmac_f32 v84, s88, v48 :: v_dual_fmac_f32 v85, s92, v48
        v_dual_fmac_f32 v86, s96, v48 :: v_dual_fmac_f32 v87, s100, v48
        v_dual_fmac_f32 v88, s72, v52 :: v_dual_fmac_f32 v89, s76, v52
        v_dual_fmac_f32 v90, s80, v52 :: v_dual_fmac_f32 v91, s84, v52
        v_dual_fmac_f32 v92, s88, v52 :: v_dual_fmac_f32 v93, s92, v52
        v_dual_fmac_f32 v94, s96, v52 :: v_dual_fmac_f32 v95, s100, v52
        v_dual_fmac_f32 v96, s72, v56 :: v_dual_fmac_f32 v97, s76, v56
        v_dual_fmac_f32 v98, s80, v56 :: v_dual_fmac_f32 v99, s84, v56
        v_dual_fmac_f32 v100, s88, v56 :: v_dual_fmac_f32 v101, s92, v56
        v_dual_fmac_f32 v102, s96, v56 :: v_dual_fmac_f32 v103, s100, v56
        v_dual_fmac_f32 v104, s72, v60 :: v_dual_fmac_f32 v105, s76, v60
        v_dual_fmac_f32 v106, s80, v60 :: v_dual_fmac_f32 v107, s84, v60
        v_dual_fmac_f32 v108, s88, v60 :: v_dual_fmac_f32 v109, s92, v60
        v_dual_fmac_f32 v110, s96, v60 :: v_dual_fmac_f32 v111, s100, v60
        v_dual_fmac_f32 v80, s73, v49 :: v_dual_fmac_f32 v81, s77, v49
        v_dual_fmac_f32 v82, s81, v49 :: v_dual_fmac_f32 v83, s85, v49
        v_dual_fmac_f32 v84, s89, v49 :: v_dual_fmac_f32 v85, s93, v49
        v_dual_fmac_f32 v86, s97, v49 :: v_dual_fmac_f32 v87, s101, v49
        v_dual_fmac_f32 v88, s73, v53 :: v_dual_fmac_f32 v89, s77, v53
        v_dual_fmac_f32 v90, s81, v53 :: v_dual_fmac_f32 v91, s85, v53
        v_dual_fmac_f32 v92, s89, v53 :: v_dual_fmac_f32 v93, s93, v53
        v_dual_fmac_f32 v94, s97, v53 :: v_dual_fmac_f32 v95, s101, v53
        v_dual_fmac_f32 v96, s73, v57 :: v_dual_fmac_f32 v97, s77, v57
        v_dual_fmac_f32 v98, s81, v57 :: v_dual_fmac_f32 v99, s85, v57
        v_dual_fmac_f32 v100, s89, v57 :: v_dual_fmac_f32 v101, s93, v57
        v_dual_fmac_f32 v102, s97, v57 :: v_dual_fmac_f32 v103, s101, v57
        v_dual_fmac_f32 v104, s73, v61 :: v_dual_fmac_f32 v105, s77, v61
        v_dual_fmac_f32 v106, s81, v61 :: v_dual_fmac_f32 v107, s85, v61
        v_dual_fmac_f32 v108, s89, v61 :: v_dual_fmac_f32 v109, s93, v61
        v_dual_fmac_f32 v110, s97, v61 :: v_dual_fmac_f32 v111, s101, v61
        v_dual_fmac_f32 v80, s74, v50 :: v_dual_fmac_f32 v81, s78, v50
        v_dual_fmac_f32 v82, s82, v50 :: v_dual_fmac_f32 v83, s86, v50
        v_dual_fmac_f32 v84, s90, v50 :: v_dual_fmac_f32 v85, s94, v50
        v_dual_fmac_f32 v86, s98, v50 :: v_dual_fmac_f32 v87, s102, v50
        v_dual_fmac_f32 v88, s74, v54 :: v_dual_fmac_f32 v89, s78, v54
        v_dual_fmac_f32 v90, s82, v54 :: v_dual_fmac_f32 v91, s86, v54
        v_dual_fmac_f32 v92, s90, v54 :: v_dual_fmac_f32 v93, s94, v54
        v_dual_fmac_f32 v94, s98, v54 :: v_dual_fmac_f32 v95, s102, v54
        v_dual_fmac_f32 v96, s74, v58 :: v_dual_fmac_f32 v97, s78, v58
        v_dual_fmac_f32 v98, s82, v58 :: v_dual_fmac_f32 v99, s86, v58
        v_dual_fmac_f32 v100, s90, v58 :: v_dual_fmac_f32 v101, s94, v58
        v_dual_fmac_f32 v102, s98, v58 :: v_dual_fmac_f32 v103, s102, v58
        v_dual_fmac_f32 v104, s74, v62 :: v_dual_fmac_f32 v105, s78, v62
        v_dual_fmac_f32 v106, s82, v62 :: v_dual_fmac_f32 v107, s86, v62
        v_dual_fmac_f32 v108, s90, v62 :: v_dual_fmac_f32 v109, s94, v62
        v_dual_fmac_f32 v110, s98, v62 :: v_dual_fmac_f32 v111, s102, v62
        v_dual_fmac_f32 v80, s75, v51 :: v_dual_fmac_f32 v81, s79, v51
        v_dual_fmac_f32 v82, s83, v51 :: v_dual_fmac_f32 v83, s87, v51
        v_dual_fmac_f32 v84, s91, v51 :: v_dual_fmac_f32 v85, s95, v51
        v_dual_fmac_f32 v86, s99, v51 :: v_dual_fmac_f32 v87, s103, v51
        v_dual_fmac_f32 v88, s75, v55 :: v_dual_fmac_f32 v89, s79, v55
        v_dual_fmac_f32 v90, s83, v55 :: v_dual_fmac_f32 v91, s87, v55
        v_dual_fmac_f32 v92, s91, v55 :: v_dual_fmac_f32 v93, s95, v55
        v_dual_fmac_f32 v94, s99, v55 :: v_dual_fmac_f32 v95, s103, v55
        v_dual_fmac_f32 v96, s75, v59 :: v_dual_fmac_f32 v97, s79, v59
        v_dual_fmac_f32 v98, s83, v59 :: v_dual_fmac_f32 v99, s87, v59
        v_dual_fmac_f32 v100, s91, v59 :: v_dual_fmac_f32 v101, s95, v59
        v_dual_fmac_f32 v102, s99, v59 :: v_dual_fmac_f32 v103, s103, v59
        v_dual_fmac_f32 v104, s75, v63 :: v_dual_fmac_f32 v105, s79, v63
        v_dual_fmac_f32 v106, s83, v63 :: v_dual_fmac_f32 v107, s87, v63
        v_dual_fmac_f32 v108, s91, v63 :: v_dual_fmac_f32 v109, s95, v63
        v_dual_fmac_f32 v110, s99, v63 :: v_dual_fmac_f32 v111, s103, v63
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[48:51], v2 offset:80
        ds_load_b128 v[52:55], v2 offset:4688
        ds_load_b128 v[56:59], v2 offset:9296
        ds_load_b128 v[60:63], v2 offset:13904
        s_load_b128 s[72:75], s[20:21], s38
        s_load_b128 s[76:79], s[22:23], s38
        s_load_b128 s[80:83], s[24:25], s38
        s_load_b128 s[84:87], s[26:27], s38
        s_load_b128 s[88:91], s[28:29], s38
        s_load_b128 s[92:95], s[30:31], s38
        s_load_b128 s[96:99], s[32:33], s38
        s_load_b128 s[100:103], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s40, v32 :: v_dual_fmac_f32 v81, s44, v32
        v_dual_fmac_f32 v82, s48, v32 :: v_dual_fmac_f32 v83, s52, v32
        v_dual_fmac_f32 v84, s56, v32 :: v_dual_fmac_f32 v85, s60, v32
        v_dual_fmac_f32 v86, s64, v32 :: v_dual_fmac_f32 v87, s68, v32
        v_dual_fmac_f32 v88, s40, v36 :: v_dual_fmac_f32 v89, s44, v36
        v_dual_fmac_f32 v90, s48, v36 :: v_dual_fmac_f32 v91, s52, v36
        v_dual_fmac_f32 v92, s56, v36 :: v_dual_fmac_f32 v93, s60, v36
        v_dual_fmac_f32 v94, s64, v36 :: v_dual_fmac_f32 v95, s68, v36
        v_dual_fmac_f32 v96, s40, v40 :: v_dual_fmac_f32 v97, s44, v40
        v_dual_fmac_f32 v98, s48, v40 :: v_dual_fmac_f32 v99, s52, v40
        v_dual_fmac_f32 v100, s56, v40 :: v_dual_fmac_f32 v101, s60, v40
        v_dual_fmac_f32 v102, s64, v40 :: v_dual_fmac_f32 v103, s68, v40
        v_dual_fmac_f32 v104, s40, v44 :: v_dual_fmac_f32 v105, s44, v44
        v_dual_fmac_f32 v106, s48, v44 :: v_dual_fmac_f32 v107, s52, v44
        v_dual_fmac_f32 v108, s56, v44 :: v_dual_fmac_f32 v109, s60, v44
        v_dual_fmac_f32 v110, s64, v44 :: v_dual_fmac_f32 v111, s68, v44
        v_dual_fmac_f32 v80, s41, v33 :: v_dual_fmac_f32 v81, s45, v33
        v_dual_fmac_f32 v82, s49, v33 :: v_dual_fmac_f32 v83, s53, v33
        v_dual_fmac_f32 v84, s57, v33 :: v_dual_fmac_f32 v85, s61, v33
        v_dual_fmac_f32 v86, s65, v33 :: v_dual_fmac_f32 v87, s69, v33
        v_dual_fmac_f32 v88, s41, v37 :: v_dual_fmac_f32 v89, s45, v37
        v_dual_fmac_f32 v90, s49, v37 :: v_dual_fmac_f32 v91, s53, v37
        v_dual_fmac_f32 v92, s57, v37 :: v_dual_fmac_f32 v93, s61, v37
        v_dual_fmac_f32 v94, s65, v37 :: v_dual_fmac_f32 v95, s69, v37
        v_dual_fmac_f32 v96, s41, v41 :: v_dual_fmac_f32 v97, s45, v41
        v_dual_fmac_f32 v98, s49, v41 :: v_dual_fmac_f32 v99, s53, v41
        v_dual_fmac_f32 v100, s57, v41 :: v_dual_fmac_f32 v101, s61, v41
        v_dual_fmac_f32 v102, s65, v41 :: v_dual_fmac_f32 v103, s69, v41
        v_dual_fmac_f32 v104, s41, v45 :: v_dual_fmac_f32 v105, s45, v45
        v_dual_fmac_f32 v106, s49, v45 :: v_dual_fmac_f32 v107, s53, v45
        v_dual_fmac_f32 v108, s57, v45 :: v_dual_fmac_f32 v109, s61, v45
        v_dual_fmac_f32 v110, s65, v45 :: v_dual_fmac_f32 v111, s69, v45
        v_dual_fmac_f32 v80, s42, v34 :: v_dual_fmac_f32 v81, s46, v34
        v_dual_fmac_f32 v82, s50, v34 :: v_dual_fmac_f32 v83, s54, v34
        v_dual_fmac_f32 v84, s58, v34 :: v_dual_fmac_f32 v85, s62, v34
        v_dual_fmac_f32 v86, s66, v34 :: v_dual_fmac_f32 v87, s70, v34
        v_dual_fmac_f32 v88, s42, v38 :: v_dual_fmac_f32 v89, s46, v38
        v_dual_fmac_f32 v90, s50, v38 :: v_dual_fmac_f32 v91, s54, v38
        v_dual_fmac_f32 v92, s58, v38 :: v_dual_fmac_f32 v93, s62, v38
        v_dual_fmac_f32 v94, s66, v38 :: v_dual_fmac_f32 v95, s70, v38
        v_dual_fmac_f32 v96, s42, v42 :: v_dual_fmac_f32 v97, s46, v42
        v_dual_fmac_f32 v98, s50, v42 :: v_dual_fmac_f32 v99, s54, v42
        v_dual_fmac_f32 v100, s58, v42 :: v_dual_fmac_f32 v101, s62, v42
        v_dual_fmac_f32 v102, s66, v42 :: v_dual_fmac_f32 v103, s70, v42
        v_dual_fmac_f32 v104, s42, v46 :: v_dual_fmac_f32 v105, s46, v46
        v_dual_fmac_f32 v106, s50, v46 :: v_dual_fmac_f32 v107, s54, v46
        v_dual_fmac_f32 v108, s58, v46 :: v_dual_fmac_f32 v109, s62, v46
        v_dual_fmac_f32 v110, s66, v46 :: v_dual_fmac_f32 v111, s70, v46
        v_dual_fmac_f32 v80, s43, v35 :: v_dual_fmac_f32 v81, s47, v35
        v_dual_fmac_f32 v82, s51, v35 :: v_dual_fmac_f32 v83, s55, v35
        v_dual_fmac_f32 v84, s59, v35 :: v_dual_fmac_f32 v85, s63, v35
        v_dual_fmac_f32 v86, s67, v35 :: v_dual_fmac_f32 v87, s71, v35
        v_dual_fmac_f32 v88, s43, v39 :: v_dual_fmac_f32 v89, s47, v39
        v_dual_fmac_f32 v90, s51, v39 :: v_dual_fmac_f32 v91, s55, v39
        v_dual_fmac_f32 v92, s59, v39 :: v_dual_fmac_f32 v93, s63, v39
        v_dual_fmac_f32 v94, s67, v39 :: v_dual_fmac_f32 v95, s71, v39
        v_dual_fmac_f32 v96, s43, v43 :: v_dual_fmac_f32 v97, s47, v43
        v_dual_fmac_f32 v98, s51, v43 :: v_dual_fmac_f32 v99, s55, v43
        v_dual_fmac_f32 v100, s59, v43 :: v_dual_fmac_f32 v101, s63, v43
        v_dual_fmac_f32 v102, s67, v43 :: v_dual_fmac_f32 v103, s71, v43
        v_dual_fmac_f32 v104, s43, v47 :: v_dual_fmac_f32 v105, s47, v47
        v_dual_fmac_f32 v106, s51, v47 :: v_dual_fmac_f32 v107, s55, v47
        v_dual_fmac_f32 v108, s59, v47 :: v_dual_fmac_f32 v109, s63, v47
        v_dual_fmac_f32 v110, s67, v47 :: v_dual_fmac_f32 v111, s71, v47
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[32:35], v2 offset:96
        ds_load_b128 v[36:39], v2 offset:4704
        ds_load_b128 v[40:43], v2 offset:9312
        ds_load_b128 v[44:47], v2 offset:13920
        s_load_b128 s[40:43], s[20:21], s38
        s_load_b128 s[44:47], s[22:23], s38
        s_load_b128 s[48:51], s[24:25], s38
        s_load_b128 s[52:55], s[26:27], s38
        s_load_b128 s[56:59], s[28:29], s38
        s_load_b128 s[60:63], s[30:31], s38
        s_load_b128 s[64:67], s[32:33], s38
        s_load_b128 s[68:71], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s72, v48 :: v_dual_fmac_f32 v81, s76, v48
        v_dual_fmac_f32 v82, s80, v48 :: v_dual_fmac_f32 v83, s84, v48
        v_dual_fmac_f32 v84, s88, v48 :: v_dual_fmac_f32 v85, s92, v48
        v_dual_fmac_f32 v86, s96, v48 :: v_dual_fmac_f32 v87, s100, v48
        v_dual_fmac_f32 v88, s72, v52 :: v_dual_fmac_f32 v89, s76, v52
        v_dual_fmac_f32 v90, s80, v52 :: v_dual_fmac_f32 v91, s84, v52
        v_dual_fmac_f32 v92, s88, v52 :: v_dual_fmac_f32 v93, s92, v52
        v_dual_fmac_f32 v94, s96, v52 :: v_dual_fmac_f32 v95, s100, v52
        v_dual_fmac_f32 v96, s72, v56 :: v_dual_fmac_f32 v97, s76, v56
        v_dual_fmac_f32 v98, s80, v56 :: v_dual_fmac_f32 v99, s84, v56
        v_dual_fmac_f32 v100, s88, v56 :: v_dual_fmac_f32 v101, s92, v56
        v_dual_fmac_f32 v102, s96, v56 :: v_dual_fmac_f32 v103, s100, v56
        v_dual_fmac_f32 v104, s72, v60 :: v_dual_fmac_f32 v105, s76, v60
        v_dual_fmac_f32 v106, s80, v60 :: v_dual_fmac_f32 v107, s84, v60
        v_dual_fmac_f32 v108, s88, v60 :: v_dual_fmac_f32 v109, s92, v60
        v_dual_fmac_f32 v110, s96, v60 :: v_dual_fmac_f32 v111, s100, v60
        v_dual_fmac_f32 v80, s73, v49 :: v_dual_fmac_f32 v81, s77, v49
        v_dual_fmac_f32 v82, s81, v49 :: v_dual_fmac_f32 v83, s85, v49
        v_dual_fmac_f32 v84, s89, v49 :: v_dual_fmac_f32 v85, s93, v49
        v_dual_fmac_f32 v86, s97, v49 :: v_dual_fmac_f32 v87, s101, v49
        v_dual_fmac_f32 v88, s73, v53 :: v_dual_fmac_f32 v89, s77, v53
        v_dual_fmac_f32 v90, s81, v53 :: v_dual_fmac_f32 v91, s85, v53
        v_dual_fmac_f32 v92, s89, v53 :: v_dual_fmac_f32 v93, s93, v53
        v_dual_fmac_f32 v94, s97, v53 :: v_dual_fmac_f32 v95, s101, v53
        v_dual_fmac_f32 v96, s73, v57 :: v_dual_fmac_f32 v97, s77, v57
        v_dual_fmac_f32 v98, s81, v57 :: v_dual_fmac_f32 v99, s85, v57
        v_dual_fmac_f32 v100, s89, v57 :: v_dual_fmac_f32 v101, s93, v57
        v_dual_fmac_f32 v102, s97, v57 :: v_dual_fmac_f32 v103, s101, v57
        v_dual_fmac_f32 v104, s73, v61 :: v_dual_fmac_f32 v105, s77, v61
        v_dual_fmac_f32 v106, s81, v61 :: v_dual_fmac_f32 v107, s85, v61
        v_dual_fmac_f32 v108, s89, v61 :: v_dual_fmac_f32 v109, s93, v61
        v_dual_fmac_f32 v110, s97, v61 :: v_dual_fmac_f32 v111, s101, v61
        v_dual_fmac_f32 v80, s74, v50 :: v_dual_fmac_f32 v81, s78, v50
        v_dual_fmac_f32 v82, s82, v50 :: v_dual_fmac_f32 v83, s86, v50
        v_dual_fmac_f32 v84, s90, v50 :: v_dual_fmac_f32 v85, s94, v50
        v_dual_fmac_f32 v86, s98, v50 :: v_dual_fmac_f32 v87, s102, v50
        v_dual_fmac_f32 v88, s74, v54 :: v_dual_fmac_f32 v89, s78, v54
        v_dual_fmac_f32 v90, s82, v54 :: v_dual_fmac_f32 v91, s86, v54
        v_dual_fmac_f32 v92, s90, v54 :: v_dual_fmac_f32 v93, s94, v54
        v_dual_fmac_f32 v94, s98, v54 :: v_dual_fmac_f32 v95, s102, v54
        v_dual_fmac_f32 v96, s74, v58 :: v_dual_fmac_f32 v97, s78, v58
        v_dual_fmac_f32 v98, s82, v58 :: v_dual_fmac_f32 v99, s86, v58
        v_dual_fmac_f32 v100, s90, v58 :: v_dual_fmac_f32 v101, s94, v58
        v_dual_fmac_f32 v102, s98, v58 :: v_dual_fmac_f32 v103, s102, v58
        v_dual_fmac_f32 v104, s74, v62 :: v_dual_fmac_f32 v105, s78, v62
        v_dual_fmac_f32 v106, s82, v62 :: v_dual_fmac_f32 v107, s86, v62
        v_dual_fmac_f32 v108, s90, v62 :: v_dual_fmac_f32 v109, s94, v62
        v_dual_fmac_f32 v110, s98, v62 :: v_dual_fmac_f32 v111, s102, v62
        v_dual_fmac_f32 v80, s75, v51 :: v_dual_fmac_f32 v81, s79, v51
        v_dual_fmac_f32 v82, s83, v51 :: v_dual_fmac_f32 v83, s87, v51
        v_dual_fmac_f32 v84, s91, v51 :: v_dual_fmac_f32 v85, s95, v51
        v_dual_fmac_f32 v86, s99, v51 :: v_dual_fmac_f32 v87, s103, v51
        v_dual_fmac_f32 v88, s75, v55 :: v_dual_fmac_f32 v89, s79, v55
        v_dual_fmac_f32 v90, s83, v55 :: v_dual_fmac_f32 v91, s87, v55
        v_dual_fmac_f32 v92, s91, v55 :: v_dual_fmac_f32 v93, s95, v55
        v_dual_fmac_f32 v94, s99, v55 :: v_dual_fmac_f32 v95, s103, v55
        v_dual_fmac_f32 v96, s75, v59 :: v_dual_fmac_f32 v97, s79, v59
        v_dual_fmac_f32 v98, s83, v59 :: v_dual_fmac_f32 v99, s87, v59
        v_dual_fmac_f32 v100, s91, v59 :: v_dual_fmac_f32 v101, s95, v59
        v_dual_fmac_f32 v102, s99, v59 :: v_dual_fmac_f32 v103, s103, v59
        v_dual_fmac_f32 v104, s75, v63 :: v_dual_fmac_f32 v105, s79, v63
        v_dual_fmac_f32 v106, s83, v63 :: v_dual_fmac_f32 v107, s87, v63
        v_dual_fmac_f32 v108, s91, v63 :: v_dual_fmac_f32 v109, s95, v63
        v_dual_fmac_f32 v110, s99, v63 :: v_dual_fmac_f32 v111, s103, v63
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[48:51], v2 offset:112
        ds_load_b128 v[52:55], v2 offset:4720
        ds_load_b128 v[56:59], v2 offset:9328
        ds_load_b128 v[60:63], v2 offset:13936
        s_load_b128 s[72:75], s[20:21], s38
        s_load_b128 s[76:79], s[22:23], s38
        s_load_b128 s[80:83], s[24:25], s38
        s_load_b128 s[84:87], s[26:27], s38
        s_load_b128 s[88:91], s[28:29], s38
        s_load_b128 s[92:95], s[30:31], s38
        s_load_b128 s[96:99], s[32:33], s38
        s_load_b128 s[100:103], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s40, v32 :: v_dual_fmac_f32 v81, s44, v32
        v_dual_fmac_f32 v82, s48, v32 :: v_dual_fmac_f32 v83, s52, v32
        v_dual_fmac_f32 v84, s56, v32 :: v_dual_fmac_f32 v85, s60, v32
        v_dual_fmac_f32 v86, s64, v32 :: v_dual_fmac_f32 v87, s68, v32
        v_dual_fmac_f32 v88, s40, v36 :: v_dual_fmac_f32 v89, s44, v36
        v_dual_fmac_f32 v90, s48, v36 :: v_dual_fmac_f32 v91, s52, v36
        v_dual_fmac_f32 v92, s56, v36 :: v_dual_fmac_f32 v93, s60, v36
        v_dual_fmac_f32 v94, s64, v36 :: v_dual_fmac_f32 v95, s68, v36
        v_dual_fmac_f32 v96, s40, v40 :: v_dual_fmac_f32 v97, s44, v40
        v_dual_fmac_f32 v98, s48, v40 :: v_dual_fmac_f32 v99, s52, v40
        v_dual_fmac_f32 v100, s56, v40 :: v_dual_fmac_f32 v101, s60, v40
        v_dual_fmac_f32 v102, s64, v40 :: v_dual_fmac_f32 v103, s68, v40
        v_dual_fmac_f32 v104, s40, v44 :: v_dual_fmac_f32 v105, s44, v44
        v_dual_fmac_f32 v106, s48, v44 :: v_dual_fmac_f32 v107, s52, v44
        v_dual_fmac_f32 v108, s56, v44 :: v_dual_fmac_f32 v109, s60, v44
        v_dual_fmac_f32 v110, s64, v44 :: v_dual_fmac_f32 v111, s68, v44
        v_dual_fmac_f32 v80, s41, v33 :: v_dual_fmac_f32 v81, s45, v33
        v_dual_fmac_f32 v82, s49, v33 :: v_dual_fmac_f32 v83, s53, v33
        v_dual_fmac_f32 v84, s57, v33 :: v_dual_fmac_f32 v85, s61, v33
        v_dual_fmac_f32 v86, s65, v33 :: v_dual_fmac_f32 v87, s69, v33
        v_dual_fmac_f32 v88, s41, v37 :: v_dual_fmac_f32 v89, s45, v37
        v_dual_fmac_f32 v90, s49, v37 :: v_dual_fmac_f32 v91, s53, v37
        v_dual_fmac_f32 v92, s57, v37 :: v_dual_fmac_f32 v93, s61, v37
        v_dual_fmac_f32 v94, s65, v37 :: v_dual_fmac_f32 v95, s69, v37
        v_dual_fmac_f32 v96, s41, v41 :: v_dual_fmac_f32 v97, s45, v41
        v_dual_fmac_f32 v98, s49, v41 :: v_dual_fmac_f32 v99, s53, v41
        v_dual_fmac_f32 v100, s57, v41 :: v_dual_fmac_f32 v101, s61, v41
        v_dual_fmac_f32 v102, s65, v41 :: v_dual_fmac_f32 v103, s69, v41
        v_dual_fmac_f32 v104, s41, v45 :: v_dual_fmac_f32 v105, s45, v45
        v_dual_fmac_f32 v106, s49, v45 :: v_dual_fmac_f32 v107, s53, v45
        v_dual_fmac_f32 v108, s57, v45 :: v_dual_fmac_f32 v109, s61, v45
        v_dual_fmac_f32 v110, s65, v45 :: v_dual_fmac_f32 v111, s69, v45
        v_dual_fmac_f32 v80, s42, v34 :: v_dual_fmac_f32 v81, s46, v34
        v_dual_fmac_f32 v82, s50, v34 :: v_dual_fmac_f32 v83, s54, v34
        v_dual_fmac_f32 v84, s58, v34 :: v_dual_fmac_f32 v85, s62, v34
        v_dual_fmac_f32 v86, s66, v34 :: v_dual_fmac_f32 v87, s70, v34
        v_dual_fmac_f32 v88, s42, v38 :: v_dual_fmac_f32 v89, s46, v38
        v_dual_fmac_f32 v90, s50, v38 :: v_dual_fmac_f32 v91, s54, v38
        v_dual_fmac_f32 v92, s58, v38 :: v_dual_fmac_f32 v93, s62, v38
        v_dual_fmac_f32 v94, s66, v38 :: v_dual_fmac_f32 v95, s70, v38
        v_dual_fmac_f32 v96, s42, v42 :: v_dual_fmac_f32 v97, s46, v42
        v_dual_fmac_f32 v98, s50, v42 :: v_dual_fmac_f32 v99, s54, v42
        v_dual_fmac_f32 v100, s58, v42 :: v_dual_fmac_f32 v101, s62, v42
        v_dual_fmac_f32 v102, s66, v42 :: v_dual_fmac_f32 v103, s70, v42
        v_dual_fmac_f32 v104, s42, v46 :: v_dual_fmac_f32 v105, s46, v46
        v_dual_fmac_f32 v106, s50, v46 :: v_dual_fmac_f32 v107, s54, v46
        v_dual_fmac_f32 v108, s58, v46 :: v_dual_fmac_f32 v109, s62, v46
        v_dual_fmac_f32 v110, s66, v46 :: v_dual_fmac_f32 v111, s70, v46
        v_dual_fmac_f32 v80, s43, v35 :: v_dual_fmac_f32 v81, s47, v35
        v_dual_fmac_f32 v82, s51, v35 :: v_dual_fmac_f32 v83, s55, v35
        v_dual_fmac_f32 v84, s59, v35 :: v_dual_fmac_f32 v85, s63, v35
        v_dual_fmac_f32 v86, s67, v35 :: v_dual_fmac_f32 v87, s71, v35
        v_dual_fmac_f32 v88, s43, v39 :: v_dual_fmac_f32 v89, s47, v39
        v_dual_fmac_f32 v90, s51, v39 :: v_dual_fmac_f32 v91, s55, v39
        v_dual_fmac_f32 v92, s59, v39 :: v_dual_fmac_f32 v93, s63, v39
        v_dual_fmac_f32 v94, s67, v39 :: v_dual_fmac_f32 v95, s71, v39
        v_dual_fmac_f32 v96, s43, v43 :: v_dual_fmac_f32 v97, s47, v43
        v_dual_fmac_f32 v98, s51, v43 :: v_dual_fmac_f32 v99, s55, v43
        v_dual_fmac_f32 v100, s59, v43 :: v_dual_fmac_f32 v101, s63, v43
        v_dual_fmac_f32 v102, s67, v43 :: v_dual_fmac_f32 v103, s71, v43
        v_dual_fmac_f32 v104, s43, v47 :: v_dual_fmac_f32 v105, s47, v47
        v_dual_fmac_f32 v106, s51, v47 :: v_dual_fmac_f32 v107, s55, v47
        v_dual_fmac_f32 v108, s59, v47 :: v_dual_fmac_f32 v109, s63, v47
        v_dual_fmac_f32 v110, s67, v47 :: v_dual_fmac_f32 v111, s71, v47
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_dual_fmac_f32 v80, s72, v48 :: v_dual_fmac_f32 v81, s76, v48
        v_dual_fmac_f32 v82, s80, v48 :: v_dual_fmac_f32 v83, s84, v48
        v_dual_fmac_f32 v84, s88, v48 :: v_dual_fmac_f32 v85, s92, v48
        v_dual_fmac_f32 v86, s96, v48 :: v_dual_fmac_f32 v87, s100, v48
        v_dual_fmac_f32 v88, s72, v52 :: v_dual_fmac_f32 v89, s76, v52
        v_dual_fmac_f32 v90, s80, v52 :: v_dual_fmac_f32 v91, s84, v52
        v_dual_fmac_f32 v92, s88, v52 :: v_dual_fmac_f32 v93, s92, v52
        v_dual_fmac_f32 v94, s96, v52 :: v_dual_fmac_f32 v95, s100, v52
        v_dual_fmac_f32 v96, s72, v56 :: v_dual_fmac_f32 v97, s76, v56
        v_dual_fmac_f32 v98, s80, v56 :: v_dual_fmac_f32 v99, s84, v56
        v_dual_fmac_f32 v100, s88, v56 :: v_dual_fmac_f32 v101, s92, v56
        v_dual_fmac_f32 v102, s96, v56 :: v_dual_fmac_f32 v103, s100, v56
        v_dual_fmac_f32 v104, s72, v60 :: v_dual_fmac_f32 v105, s76, v60
        v_dual_fmac_f32 v106, s80, v60 :: v_dual_fmac_f32 v107, s84, v60
        v_dual_fmac_f32 v108, s88, v60 :: v_dual_fmac_f32 v109, s92, v60
        v_dual_fmac_f32 v110, s96, v60 :: v_dual_fmac_f32 v111, s100, v60
        v_dual_fmac_f32 v80, s73, v49 :: v_dual_fmac_f32 v81, s77, v49
        v_dual_fmac_f32 v82, s81, v49 :: v_dual_fmac_f32 v83, s85, v49
        v_dual_fmac_f32 v84, s89, v49 :: v_dual_fmac_f32 v85, s93, v49
        v_dual_fmac_f32 v86, s97, v49 :: v_dual_fmac_f32 v87, s101, v49
        v_dual_fmac_f32 v88, s73, v53 :: v_dual_fmac_f32 v89, s77, v53
        v_dual_fmac_f32 v90, s81, v53 :: v_dual_fmac_f32 v91, s85, v53
        v_dual_fmac_f32 v92, s89, v53 :: v_dual_fmac_f32 v93, s93, v53
        v_dual_fmac_f32 v94, s97, v53 :: v_dual_fmac_f32 v95, s101, v53
        v_dual_fmac_f32 v96, s73, v57 :: v_dual_fmac_f32 v97, s77, v57
        v_dual_fmac_f32 v98, s81, v57 :: v_dual_fmac_f32 v99, s85, v57
        v_dual_fmac_f32 v100, s89, v57 :: v_dual_fmac_f32 v101, s93, v57
        v_dual_fmac_f32 v102, s97, v57 :: v_dual_fmac_f32 v103, s101, v57
        v_dual_fmac_f32 v104, s73, v61 :: v_dual_fmac_f32 v105, s77, v61
        v_dual_fmac_f32 v106, s81, v61 :: v_dual_fmac_f32 v107, s85, v61
        v_dual_fmac_f32 v108, s89, v61 :: v_dual_fmac_f32 v109, s93, v61
        v_dual_fmac_f32 v110, s97, v61 :: v_dual_fmac_f32 v111, s101, v61
        v_dual_fmac_f32 v80, s74, v50 :: v_dual_fmac_f32 v81, s78, v50
        v_dual_fmac_f32 v82, s82, v50 :: v_dual_fmac_f32 v83, s86, v50
        v_dual_fmac_f32 v84, s90, v50 :: v_dual_fmac_f32 v85, s94, v50
        v_dual_fmac_f32 v86, s98, v50 :: v_dual_fmac_f32 v87, s102, v50
        v_dual_fmac_f32 v88, s74, v54 :: v_dual_fmac_f32 v89, s78, v54
        v_dual_fmac_f32 v90, s82, v54 :: v_dual_fmac_f32 v91, s86, v54
        v_dual_fmac_f32 v92, s90, v54 :: v_dual_fmac_f32 v93, s94, v54
        v_dual_fmac_f32 v94, s98, v54 :: v_dual_fmac_f32 v95, s102, v54
        v_dual_fmac_f32 v96, s74, v58 :: v_dual_fmac_f32 v97, s78, v58
        v_dual_fmac_f32 v98, s82, v58 :: v_dual_fmac_f32 v99, s86, v58
        v_dual_fmac_f32 v100, s90, v58 :: v_dual_fmac_f32 v101, s94, v58
        v_dual_fmac_f32 v102, s98, v58 :: v_dual_fmac_f32 v103, s102, v58
        v_dual_fmac_f32 v104, s74, v62 :: v_dual_fmac_f32 v105, s78, v62
        v_dual_fmac_f32 v106, s82, v62 :: v_dual_fmac_f32 v107, s86, v62
        v_dual_fmac_f32 v108, s90, v62 :: v_dual_fmac_f32 v109, s94, v62
        v_dual_fmac_f32 v110, s98, v62 :: v_dual_fmac_f32 v111, s102, v62
        v_dual_fmac_f32 v80, s75, v51 :: v_dual_fmac_f32 v81, s79, v51
        v_dual_fmac_f32 v82, s83, v51 :: v_dual_fmac_f32 v83, s87, v51
        v_dual_fmac_f32 v84, s91, v51 :: v_dual_fmac_f32 v85, s95, v51
        v_dual_fmac_f32 v86, s99, v51 :: v_dual_fmac_f32 v87, s103, v51
        v_dual_fmac_f32 v88, s75, v55 :: v_dual_fmac_f32 v89, s79, v55
        v_dual_fmac_f32 v90, s83, v55 :: v_dual_fmac_f32 v91, s87, v55
        v_dual_fmac_f32 v92, s91, v55 :: v_dual_fmac_f32 v93, s95, v55
        v_dual_fmac_f32 v94, s99, v55 :: v_dual_fmac_f32 v95, s103, v55
        v_dual_fmac_f32 v96, s75, v59 :: v_dual_fmac_f32 v97, s79, v59
        v_dual_fmac_f32 v98, s83, v59 :: v_dual_fmac_f32 v99, s87, v59
        v_dual_fmac_f32 v100, s91, v59 :: v_dual_fmac_f32 v101, s95, v59
        v_dual_fmac_f32 v102, s99, v59 :: v_dual_fmac_f32 v103, s103, v59
        v_dual_fmac_f32 v104, s75, v63 :: v_dual_fmac_f32 v105, s79, v63
        v_dual_fmac_f32 v106, s83, v63 :: v_dual_fmac_f32 v107, s87, v63
        v_dual_fmac_f32 v108, s91, v63 :: v_dual_fmac_f32 v109, s95, v63
        v_dual_fmac_f32 v110, s99, v63 :: v_dual_fmac_f32 v111, s103, v63
        s_wait_loadcnt 0x0
        ds_store_b128 v3, v[64:67] offset:18432
        ds_store_b128 v3, v[68:71] offset:23040
        ds_store_b128 v3, v[72:75] offset:27648
        ds_store_b128 v3, v[76:79] offset:32256
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_alu 0xfffe
        s_add_u32 s2, s2, 1
        s_wait_alu 0xfffe
        s_add_u32 s3, s2, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s3, s39
        s_cbranch_scc0 .Llast
        global_load_b128 v[64:67], v4, s[6:7]
        global_load_b128 v[68:71], v5, s[6:7]
        global_load_b128 v[72:75], v6, s[6:7]
        global_load_b128 v[76:79], v7, s[6:7]
        v_add_nc_u32 v4, 128, v4
        v_add_nc_u32 v5, 128, v5
        v_add_nc_u32 v6, 128, v6
        v_add_nc_u32 v7, 128, v7
        ds_load_b128 v[32:35], v2 offset:18432
        ds_load_b128 v[36:39], v2 offset:23040
        ds_load_b128 v[40:43], v2 offset:27648
        ds_load_b128 v[44:47], v2 offset:32256
        s_load_b128 s[40:43], s[20:21], s38
        s_load_b128 s[44:47], s[22:23], s38
        s_load_b128 s[48:51], s[24:25], s38
        s_load_b128 s[52:55], s[26:27], s38
        s_load_b128 s[56:59], s[28:29], s38
        s_load_b128 s[60:63], s[30:31], s38
        s_load_b128 s[64:67], s[32:33], s38
        s_load_b128 s[68:71], s[34:35], s38
        s_add_u32 s38, s38, 16
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[48:51], v2 offset:18448
        ds_load_b128 v[52:55], v2 offset:23056
        ds_load_b128 v[56:59], v2 offset:27664
        ds_load_b128 v[60:63], v2 offset:32272
        s_load_b128 s[72:75], s[20:21], s38
        s_load_b128 s[76:79], s[22:23], s38
        s_load_b128 s[80:83], s[24:25], s38
        s_load_b128 s[84:87], s[26:27], s38
        s_load_b128 s[88:91], s[28:29], s38
        s_load_b128 s[92:95], s[30:31], s38
        s_load_b128 s[96:99], s[32:33], s38
        s_load_b128 s[100:103], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s40, v32 :: v_dual_fmac_f32 v81, s44, v32
        v_dual_fmac_f32 v82, s48, v32 :: v_dual_fmac_f32 v83, s52, v32
        v_dual_fmac_f32 v84, s56, v32 :: v_dual_fmac_f32 v85, s60, v32
        v_dual_fmac_f32 v86, s64, v32 :: v_dual_fmac_f32 v87, s68, v32
        v_dual_fmac_f32 v88, s40, v36 :: v_dual_fmac_f32 v89, s44, v36
        v_dual_fmac_f32 v90, s48, v36 :: v_dual_fmac_f32 v91, s52, v36
        v_dual_fmac_f32 v92, s56, v36 :: v_dual_fmac_f32 v93, s60, v36
        v_dual_fmac_f32 v94, s64, v36 :: v_dual_fmac_f32 v95, s68, v36
        v_dual_fmac_f32 v96, s40, v40 :: v_dual_fmac_f32 v97, s44, v40
        v_dual_fmac_f32 v98, s48, v40 :: v_dual_fmac_f32 v99, s52, v40
        v_dual_fmac_f32 v100, s56, v40 :: v_dual_fmac_f32 v101, s60, v40
        v_dual_fmac_f32 v102, s64, v40 :: v_dual_fmac_f32 v103, s68, v40
        v_dual_fmac_f32 v104, s40, v44 :: v_dual_fmac_f32 v105, s44, v44
        v_dual_fmac_f32 v106, s48, v44 :: v_dual_fmac_f32 v107, s52, v44
        v_dual_fmac_f32 v108, s56, v44 :: v_dual_fmac_f32 v109, s60, v44
        v_dual_fmac_f32 v110, s64, v44 :: v_dual_fmac_f32 v111, s68, v44
        v_dual_fmac_f32 v80, s41, v33 :: v_dual_fmac_f32 v81, s45, v33
        v_dual_fmac_f32 v82, s49, v33 :: v_dual_fmac_f32 v83, s53, v33
        v_dual_fmac_f32 v84, s57, v33 :: v_dual_fmac_f32 v85, s61, v33
        v_dual_fmac_f32 v86, s65, v33 :: v_dual_fmac_f32 v87, s69, v33
        v_dual_fmac_f32 v88, s41, v37 :: v_dual_fmac_f32 v89, s45, v37
        v_dual_fmac_f32 v90, s49, v37 :: v_dual_fmac_f32 v91, s53, v37
        v_dual_fmac_f32 v92, s57, v37 :: v_dual_fmac_f32 v93, s61, v37
        v_dual_fmac_f32 v94, s65, v37 :: v_dual_fmac_f32 v95, s69, v37
        v_dual_fmac_f32 v96, s41, v41 :: v_dual_fmac_f32 v97, s45, v41
        v_dual_fmac_f32 v98, s49, v41 :: v_dual_fmac_f32 v99, s53, v41
        v_dual_fmac_f32 v100, s57, v41 :: v_dual_fmac_f32 v101, s61, v41
        v_dual_fmac_f32 v102, s65, v41 :: v_dual_fmac_f32 v103, s69, v41
        v_dual_fmac_f32 v104, s41, v45 :: v_dual_fmac_f32 v105, s45, v45
        v_dual_fmac_f32 v106, s49, v45 :: v_dual_fmac_f32 v107, s53, v45
        v_dual_fmac_f32 v108, s57, v45 :: v_dual_fmac_f32 v109, s61, v45
        v_dual_fmac_f32 v110, s65, v45 :: v_dual_fmac_f32 v111, s69, v45
        v_dual_fmac_f32 v80, s42, v34 :: v_dual_fmac_f32 v81, s46, v34
        v_dual_fmac_f32 v82, s50, v34 :: v_dual_fmac_f32 v83, s54, v34
        v_dual_fmac_f32 v84, s58, v34 :: v_dual_fmac_f32 v85, s62, v34
        v_dual_fmac_f32 v86, s66, v34 :: v_dual_fmac_f32 v87, s70, v34
        v_dual_fmac_f32 v88, s42, v38 :: v_dual_fmac_f32 v89, s46, v38
        v_dual_fmac_f32 v90, s50, v38 :: v_dual_fmac_f32 v91, s54, v38
        v_dual_fmac_f32 v92, s58, v38 :: v_dual_fmac_f32 v93, s62, v38
        v_dual_fmac_f32 v94, s66, v38 :: v_dual_fmac_f32 v95, s70, v38
        v_dual_fmac_f32 v96, s42, v42 :: v_dual_fmac_f32 v97, s46, v42
        v_dual_fmac_f32 v98, s50, v42 :: v_dual_fmac_f32 v99, s54, v42
        v_dual_fmac_f32 v100, s58, v42 :: v_dual_fmac_f32 v101, s62, v42
        v_dual_fmac_f32 v102, s66, v42 :: v_dual_fmac_f32 v103, s70, v42
        v_dual_fmac_f32 v104, s42, v46 :: v_dual_fmac_f32 v105, s46, v46
        v_dual_fmac_f32 v106, s50, v46 :: v_dual_fmac_f32 v107, s54, v46
        v_dual_fmac_f32 v108, s58, v46 :: v_dual_fmac_f32 v109, s62, v46
        v_dual_fmac_f32 v110, s66, v46 :: v_dual_fmac_f32 v111, s70, v46
        v_dual_fmac_f32 v80, s43, v35 :: v_dual_fmac_f32 v81, s47, v35
        v_dual_fmac_f32 v82, s51, v35 :: v_dual_fmac_f32 v83, s55, v35
        v_dual_fmac_f32 v84, s59, v35 :: v_dual_fmac_f32 v85, s63, v35
        v_dual_fmac_f32 v86, s67, v35 :: v_dual_fmac_f32 v87, s71, v35
        v_dual_fmac_f32 v88, s43, v39 :: v_dual_fmac_f32 v89, s47, v39
        v_dual_fmac_f32 v90, s51, v39 :: v_dual_fmac_f32 v91, s55, v39
        v_dual_fmac_f32 v92, s59, v39 :: v_dual_fmac_f32 v93, s63, v39
        v_dual_fmac_f32 v94, s67, v39 :: v_dual_fmac_f32 v95, s71, v39
        v_dual_fmac_f32 v96, s43, v43 :: v_dual_fmac_f32 v97, s47, v43
        v_dual_fmac_f32 v98, s51, v43 :: v_dual_fmac_f32 v99, s55, v43
        v_dual_fmac_f32 v100, s59, v43 :: v_dual_fmac_f32 v101, s63, v43
        v_dual_fmac_f32 v102, s67, v43 :: v_dual_fmac_f32 v103, s71, v43
        v_dual_fmac_f32 v104, s43, v47 :: v_dual_fmac_f32 v105, s47, v47
        v_dual_fmac_f32 v106, s51, v47 :: v_dual_fmac_f32 v107, s55, v47
        v_dual_fmac_f32 v108, s59, v47 :: v_dual_fmac_f32 v109, s63, v47
        v_dual_fmac_f32 v110, s67, v47 :: v_dual_fmac_f32 v111, s71, v47
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[32:35], v2 offset:18464
        ds_load_b128 v[36:39], v2 offset:23072
        ds_load_b128 v[40:43], v2 offset:27680
        ds_load_b128 v[44:47], v2 offset:32288
        s_load_b128 s[40:43], s[20:21], s38
        s_load_b128 s[44:47], s[22:23], s38
        s_load_b128 s[48:51], s[24:25], s38
        s_load_b128 s[52:55], s[26:27], s38
        s_load_b128 s[56:59], s[28:29], s38
        s_load_b128 s[60:63], s[30:31], s38
        s_load_b128 s[64:67], s[32:33], s38
        s_load_b128 s[68:71], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s72, v48 :: v_dual_fmac_f32 v81, s76, v48
        v_dual_fmac_f32 v82, s80, v48 :: v_dual_fmac_f32 v83, s84, v48
        v_dual_fmac_f32 v84, s88, v48 :: v_dual_fmac_f32 v85, s92, v48
        v_dual_fmac_f32 v86, s96, v48 :: v_dual_fmac_f32 v87, s100, v48
        v_dual_fmac_f32 v88, s72, v52 :: v_dual_fmac_f32 v89, s76, v52
        v_dual_fmac_f32 v90, s80, v52 :: v_dual_fmac_f32 v91, s84, v52
        v_dual_fmac_f32 v92, s88, v52 :: v_dual_fmac_f32 v93, s92, v52
        v_dual_fmac_f32 v94, s96, v52 :: v_dual_fmac_f32 v95, s100, v52
        v_dual_fmac_f32 v96, s72, v56 :: v_dual_fmac_f32 v97, s76, v56
        v_dual_fmac_f32 v98, s80, v56 :: v_dual_fmac_f32 v99, s84, v56
        v_dual_fmac_f32 v100, s88, v56 :: v_dual_fmac_f32 v101, s92, v56
        v_dual_fmac_f32 v102, s96, v56 :: v_dual_fmac_f32 v103, s100, v56
        v_dual_fmac_f32 v104, s72, v60 :: v_dual_fmac_f32 v105, s76, v60
        v_dual_fmac_f32 v106, s80, v60 :: v_dual_fmac_f32 v107, s84, v60
        v_dual_fmac_f32 v108, s88, v60 :: v_dual_fmac_f32 v109, s92, v60
        v_dual_fmac_f32 v110, s96, v60 :: v_dual_fmac_f32 v111, s100, v60
        v_dual_fmac_f32 v80, s73, v49 :: v_dual_fmac_f32 v81, s77, v49
        v_dual_fmac_f32 v82, s81, v49 :: v_dual_fmac_f32 v83, s85, v49
        v_dual_fmac_f32 v84, s89, v49 :: v_dual_fmac_f32 v85, s93, v49
        v_dual_fmac_f32 v86, s97, v49 :: v_dual_fmac_f32 v87, s101, v49
        v_dual_fmac_f32 v88, s73, v53 :: v_dual_fmac_f32 v89, s77, v53
        v_dual_fmac_f32 v90, s81, v53 :: v_dual_fmac_f32 v91, s85, v53
        v_dual_fmac_f32 v92, s89, v53 :: v_dual_fmac_f32 v93, s93, v53
        v_dual_fmac_f32 v94, s97, v53 :: v_dual_fmac_f32 v95, s101, v53
        v_dual_fmac_f32 v96, s73, v57 :: v_dual_fmac_f32 v97, s77, v57
        v_dual_fmac_f32 v98, s81, v57 :: v_dual_fmac_f32 v99, s85, v57
        v_dual_fmac_f32 v100, s89, v57 :: v_dual_fmac_f32 v101, s93, v57
        v_dual_fmac_f32 v102, s97, v57 :: v_dual_fmac_f32 v103, s101, v57
        v_dual_fmac_f32 v104, s73, v61 :: v_dual_fmac_f32 v105, s77, v61
        v_dual_fmac_f32 v106, s81, v61 :: v_dual_fmac_f32 v107, s85, v61
        v_dual_fmac_f32 v108, s89, v61 :: v_dual_fmac_f32 v109, s93, v61
        v_dual_fmac_f32 v110, s97, v61 :: v_dual_fmac_f32 v111, s101, v61
        v_dual_fmac_f32 v80, s74, v50 :: v_dual_fmac_f32 v81, s78, v50
        v_dual_fmac_f32 v82, s82, v50 :: v_dual_fmac_f32 v83, s86, v50
        v_dual_fmac_f32 v84, s90, v50 :: v_dual_fmac_f32 v85, s94, v50
        v_dual_fmac_f32 v86, s98, v50 :: v_dual_fmac_f32 v87, s102, v50
        v_dual_fmac_f32 v88, s74, v54 :: v_dual_fmac_f32 v89, s78, v54
        v_dual_fmac_f32 v90, s82, v54 :: v_dual_fmac_f32 v91, s86, v54
        v_dual_fmac_f32 v92, s90, v54 :: v_dual_fmac_f32 v93, s94, v54
        v_dual_fmac_f32 v94, s98, v54 :: v_dual_fmac_f32 v95, s102, v54
        v_dual_fmac_f32 v96, s74, v58 :: v_dual_fmac_f32 v97, s78, v58
        v_dual_fmac_f32 v98, s82, v58 :: v_dual_fmac_f32 v99, s86, v58
        v_dual_fmac_f32 v100, s90, v58 :: v_dual_fmac_f32 v101, s94, v58
        v_dual_fmac_f32 v102, s98, v58 :: v_dual_fmac_f32 v103, s102, v58
        v_dual_fmac_f32 v104, s74, v62 :: v_dual_fmac_f32 v105, s78, v62
        v_dual_fmac_f32 v106, s82, v62 :: v_dual_fmac_f32 v107, s86, v62
        v_dual_fmac_f32 v108, s90, v62 :: v_dual_fmac_f32 v109, s94, v62
        v_dual_fmac_f32 v110, s98, v62 :: v_dual_fmac_f32 v111, s102, v62
        v_dual_fmac_f32 v80, s75, v51 :: v_dual_fmac_f32 v81, s79, v51
        v_dual_fmac_f32 v82, s83, v51 :: v_dual_fmac_f32 v83, s87, v51
        v_dual_fmac_f32 v84, s91, v51 :: v_dual_fmac_f32 v85, s95, v51
        v_dual_fmac_f32 v86, s99, v51 :: v_dual_fmac_f32 v87, s103, v51
        v_dual_fmac_f32 v88, s75, v55 :: v_dual_fmac_f32 v89, s79, v55
        v_dual_fmac_f32 v90, s83, v55 :: v_dual_fmac_f32 v91, s87, v55
        v_dual_fmac_f32 v92, s91, v55 :: v_dual_fmac_f32 v93, s95, v55
        v_dual_fmac_f32 v94, s99, v55 :: v_dual_fmac_f32 v95, s103, v55
        v_dual_fmac_f32 v96, s75, v59 :: v_dual_fmac_f32 v97, s79, v59
        v_dual_fmac_f32 v98, s83, v59 :: v_dual_fmac_f32 v99, s87, v59
        v_dual_fmac_f32 v100, s91, v59 :: v_dual_fmac_f32 v101, s95, v59
        v_dual_fmac_f32 v102, s99, v59 :: v_dual_fmac_f32 v103, s103, v59
        v_dual_fmac_f32 v104, s75, v63 :: v_dual_fmac_f32 v105, s79, v63
        v_dual_fmac_f32 v106, s83, v63 :: v_dual_fmac_f32 v107, s87, v63
        v_dual_fmac_f32 v108, s91, v63 :: v_dual_fmac_f32 v109, s95, v63
        v_dual_fmac_f32 v110, s99, v63 :: v_dual_fmac_f32 v111, s103, v63
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[48:51], v2 offset:18480
        ds_load_b128 v[52:55], v2 offset:23088
        ds_load_b128 v[56:59], v2 offset:27696
        ds_load_b128 v[60:63], v2 offset:32304
        s_load_b128 s[72:75], s[20:21], s38
        s_load_b128 s[76:79], s[22:23], s38
        s_load_b128 s[80:83], s[24:25], s38
        s_load_b128 s[84:87], s[26:27], s38
        s_load_b128 s[88:91], s[28:29], s38
        s_load_b128 s[92:95], s[30:31], s38
        s_load_b128 s[96:99], s[32:33], s38
        s_load_b128 s[100:103], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s40, v32 :: v_dual_fmac_f32 v81, s44, v32
        v_dual_fmac_f32 v82, s48, v32 :: v_dual_fmac_f32 v83, s52, v32
        v_dual_fmac_f32 v84, s56, v32 :: v_dual_fmac_f32 v85, s60, v32
        v_dual_fmac_f32 v86, s64, v32 :: v_dual_fmac_f32 v87, s68, v32
        v_dual_fmac_f32 v88, s40, v36 :: v_dual_fmac_f32 v89, s44, v36
        v_dual_fmac_f32 v90, s48, v36 :: v_dual_fmac_f32 v91, s52, v36
        v_dual_fmac_f32 v92, s56, v36 :: v_dual_fmac_f32 v93, s60, v36
        v_dual_fmac_f32 v94, s64, v36 :: v_dual_fmac_f32 v95, s68, v36
        v_dual_fmac_f32 v96, s40, v40 :: v_dual_fmac_f32 v97, s44, v40
        v_dual_fmac_f32 v98, s48, v40 :: v_dual_fmac_f32 v99, s52, v40
        v_dual_fmac_f32 v100, s56, v40 :: v_dual_fmac_f32 v101, s60, v40
        v_dual_fmac_f32 v102, s64, v40 :: v_dual_fmac_f32 v103, s68, v40
        v_dual_fmac_f32 v104, s40, v44 :: v_dual_fmac_f32 v105, s44, v44
        v_dual_fmac_f32 v106, s48, v44 :: v_dual_fmac_f32 v107, s52, v44
        v_dual_fmac_f32 v108, s56, v44 :: v_dual_fmac_f32 v109, s60, v44
        v_dual_fmac_f32 v110, s64, v44 :: v_dual_fmac_f32 v111, s68, v44
        v_dual_fmac_f32 v80, s41, v33 :: v_dual_fmac_f32 v81, s45, v33
        v_dual_fmac_f32 v82, s49, v33 :: v_dual_fmac_f32 v83, s53, v33
        v_dual_fmac_f32 v84, s57, v33 :: v_dual_fmac_f32 v85, s61, v33
        v_dual_fmac_f32 v86, s65, v33 :: v_dual_fmac_f32 v87, s69, v33
        v_dual_fmac_f32 v88, s41, v37 :: v_dual_fmac_f32 v89, s45, v37
        v_dual_fmac_f32 v90, s49, v37 :: v_dual_fmac_f32 v91, s53, v37
        v_dual_fmac_f32 v92, s57, v37 :: v_dual_fmac_f32 v93, s61, v37
        v_dual_fmac_f32 v94, s65, v37 :: v_dual_fmac_f32 v95, s69, v37
        v_dual_fmac_f32 v96, s41, v41 :: v_dual_fmac_f32 v97, s45, v41
        v_dual_fmac_f32 v98, s49, v41 :: v_dual_fmac_f32 v99, s53, v41
        v_dual_fmac_f32 v100, s57, v41 :: v_dual_fmac_f32 v101, s61, v41
        v_dual_fmac_f32 v102, s65, v41 :: v_dual_fmac_f32 v103, s69, v41
        v_dual_fmac_f32 v104, s41, v45 :: v_dual_fmac_f32 v105, s45, v45
        v_dual_fmac_f32 v106, s49, v45 :: v_dual_fmac_f32 v107, s53, v45
        v_dual_fmac_f32 v108, s57, v45 :: v_dual_fmac_f32 v109, s61, v45
        v_dual_fmac_f32 v110, s65, v45 :: v_dual_fmac_f32 v111, s69, v45
        v_dual_fmac_f32 v80, s42, v34 :: v_dual_fmac_f32 v81, s46, v34
        v_dual_fmac_f32 v82, s50, v34 :: v_dual_fmac_f32 v83, s54, v34
        v_dual_fmac_f32 v84, s58, v34 :: v_dual_fmac_f32 v85, s62, v34
        v_dual_fmac_f32 v86, s66, v34 :: v_dual_fmac_f32 v87, s70, v34
        v_dual_fmac_f32 v88, s42, v38 :: v_dual_fmac_f32 v89, s46, v38
        v_dual_fmac_f32 v90, s50, v38 :: v_dual_fmac_f32 v91, s54, v38
        v_dual_fmac_f32 v92, s58, v38 :: v_dual_fmac_f32 v93, s62, v38
        v_dual_fmac_f32 v94, s66, v38 :: v_dual_fmac_f32 v95, s70, v38
        v_dual_fmac_f32 v96, s42, v42 :: v_dual_fmac_f32 v97, s46, v42
        v_dual_fmac_f32 v98, s50, v42 :: v_dual_fmac_f32 v99, s54, v42
        v_dual_fmac_f32 v100, s58, v42 :: v_dual_fmac_f32 v101, s62, v42
        v_dual_fmac_f32 v102, s66, v42 :: v_dual_fmac_f32 v103, s70, v42
        v_dual_fmac_f32 v104, s42, v46 :: v_dual_fmac_f32 v105, s46, v46
        v_dual_fmac_f32 v106, s50, v46 :: v_dual_fmac_f32 v107, s54, v46
        v_dual_fmac_f32 v108, s58, v46 :: v_dual_fmac_f32 v109, s62, v46
        v_dual_fmac_f32 v110, s66, v46 :: v_dual_fmac_f32 v111, s70, v46
        v_dual_fmac_f32 v80, s43, v35 :: v_dual_fmac_f32 v81, s47, v35
        v_dual_fmac_f32 v82, s51, v35 :: v_dual_fmac_f32 v83, s55, v35
        v_dual_fmac_f32 v84, s59, v35 :: v_dual_fmac_f32 v85, s63, v35
        v_dual_fmac_f32 v86, s67, v35 :: v_dual_fmac_f32 v87, s71, v35
        v_dual_fmac_f32 v88, s43, v39 :: v_dual_fmac_f32 v89, s47, v39
        v_dual_fmac_f32 v90, s51, v39 :: v_dual_fmac_f32 v91, s55, v39
        v_dual_fmac_f32 v92, s59, v39 :: v_dual_fmac_f32 v93, s63, v39
        v_dual_fmac_f32 v94, s67, v39 :: v_dual_fmac_f32 v95, s71, v39
        v_dual_fmac_f32 v96, s43, v43 :: v_dual_fmac_f32 v97, s47, v43
        v_dual_fmac_f32 v98, s51, v43 :: v_dual_fmac_f32 v99, s55, v43
        v_dual_fmac_f32 v100, s59, v43 :: v_dual_fmac_f32 v101, s63, v43
        v_dual_fmac_f32 v102, s67, v43 :: v_dual_fmac_f32 v103, s71, v43
        v_dual_fmac_f32 v104, s43, v47 :: v_dual_fmac_f32 v105, s47, v47
        v_dual_fmac_f32 v106, s51, v47 :: v_dual_fmac_f32 v107, s55, v47
        v_dual_fmac_f32 v108, s59, v47 :: v_dual_fmac_f32 v109, s63, v47
        v_dual_fmac_f32 v110, s67, v47 :: v_dual_fmac_f32 v111, s71, v47
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[32:35], v2 offset:18496
        ds_load_b128 v[36:39], v2 offset:23104
        ds_load_b128 v[40:43], v2 offset:27712
        ds_load_b128 v[44:47], v2 offset:32320
        s_load_b128 s[40:43], s[20:21], s38
        s_load_b128 s[44:47], s[22:23], s38
        s_load_b128 s[48:51], s[24:25], s38
        s_load_b128 s[52:55], s[26:27], s38
        s_load_b128 s[56:59], s[28:29], s38
        s_load_b128 s[60:63], s[30:31], s38
        s_load_b128 s[64:67], s[32:33], s38
        s_load_b128 s[68:71], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s72, v48 :: v_dual_fmac_f32 v81, s76, v48
        v_dual_fmac_f32 v82, s80, v48 :: v_dual_fmac_f32 v83, s84, v48
        v_dual_fmac_f32 v84, s88, v48 :: v_dual_fmac_f32 v85, s92, v48
        v_dual_fmac_f32 v86, s96, v48 :: v_dual_fmac_f32 v87, s100, v48
        v_dual_fmac_f32 v88, s72, v52 :: v_dual_fmac_f32 v89, s76, v52
        v_dual_fmac_f32 v90, s80, v52 :: v_dual_fmac_f32 v91, s84, v52
        v_dual_fmac_f32 v92, s88, v52 :: v_dual_fmac_f32 v93, s92, v52
        v_dual_fmac_f32 v94, s96, v52 :: v_dual_fmac_f32 v95, s100, v52
        v_dual_fmac_f32 v96, s72, v56 :: v_dual_fmac_f32 v97, s76, v56
        v_dual_fmac_f32 v98, s80, v56 :: v_dual_fmac_f32 v99, s84, v56
        v_dual_fmac_f32 v100, s88, v56 :: v_dual_fmac_f32 v101, s92, v56
        v_dual_fmac_f32 v102, s96, v56 :: v_dual_fmac_f32 v103, s100, v56
        v_dual_fmac_f32 v104, s72, v60 :: v_dual_fmac_f32 v105, s76, v60
        v_dual_fmac_f32 v106, s80, v60 :: v_dual_fmac_f32 v107, s84, v60
        v_dual_fmac_f32 v108, s88, v60 :: v_dual_fmac_f32 v109, s92, v60
        v_dual_fmac_f32 v110, s96, v60 :: v_dual_fmac_f32 v111, s100, v60
        v_dual_fmac_f32 v80, s73, v49 :: v_dual_fmac_f32 v81, s77, v49
        v_dual_fmac_f32 v82, s81, v49 :: v_dual_fmac_f32 v83, s85, v49
        v_dual_fmac_f32 v84, s89, v49 :: v_dual_fmac_f32 v85, s93, v49
        v_dual_fmac_f32 v86, s97, v49 :: v_dual_fmac_f32 v87, s101, v49
        v_dual_fmac_f32 v88, s73, v53 :: v_dual_fmac_f32 v89, s77, v53
        v_dual_fmac_f32 v90, s81, v53 :: v_dual_fmac_f32 v91, s85, v53
        v_dual_fmac_f32 v92, s89, v53 :: v_dual_fmac_f32 v93, s93, v53
        v_dual_fmac_f32 v94, s97, v53 :: v_dual_fmac_f32 v95, s101, v53
        v_dual_fmac_f32 v96, s73, v57 :: v_dual_fmac_f32 v97, s77, v57
        v_dual_fmac_f32 v98, s81, v57 :: v_dual_fmac_f32 v99, s85, v57
        v_dual_fmac_f32 v100, s89, v57 :: v_dual_fmac_f32 v101, s93, v57
        v_dual_fmac_f32 v102, s97, v57 :: v_dual_fmac_f32 v103, s101, v57
        v_dual_fmac_f32 v104, s73, v61 :: v_dual_fmac_f32 v105, s77, v61
        v_dual_fmac_f32 v106, s81, v61 :: v_dual_fmac_f32 v107, s85, v61
        v_dual_fmac_f32 v108, s89, v61 :: v_dual_fmac_f32 v109, s93, v61
        v_dual_fmac_f32 v110, s97, v61 :: v_dual_fmac_f32 v111, s101, v61
        v_dual_fmac_f32 v80, s74, v50 :: v_dual_fmac_f32 v81, s78, v50
        v_dual_fmac_f32 v82, s82, v50 :: v_dual_fmac_f32 v83, s86, v50
        v_dual_fmac_f32 v84, s90, v50 :: v_dual_fmac_f32 v85, s94, v50
        v_dual_fmac_f32 v86, s98, v50 :: v_dual_fmac_f32 v87, s102, v50
        v_dual_fmac_f32 v88, s74, v54 :: v_dual_fmac_f32 v89, s78, v54
        v_dual_fmac_f32 v90, s82, v54 :: v_dual_fmac_f32 v91, s86, v54
        v_dual_fmac_f32 v92, s90, v54 :: v_dual_fmac_f32 v93, s94, v54
        v_dual_fmac_f32 v94, s98, v54 :: v_dual_fmac_f32 v95, s102, v54
        v_dual_fmac_f32 v96, s74, v58 :: v_dual_fmac_f32 v97, s78, v58
        v_dual_fmac_f32 v98, s82, v58 :: v_dual_fmac_f32 v99, s86, v58
        v_dual_fmac_f32 v100, s90, v58 :: v_dual_fmac_f32 v101, s94, v58
        v_dual_fmac_f32 v102, s98, v58 :: v_dual_fmac_f32 v103, s102, v58
        v_dual_fmac_f32 v104, s74, v62 :: v_dual_fmac_f32 v105, s78, v62
        v_dual_fmac_f32 v106, s82, v62 :: v_dual_fmac_f32 v107, s86, v62
        v_dual_fmac_f32 v108, s90, v62 :: v_dual_fmac_f32 v109, s94, v62
        v_dual_fmac_f32 v110, s98, v62 :: v_dual_fmac_f32 v111, s102, v62
        v_dual_fmac_f32 v80, s75, v51 :: v_dual_fmac_f32 v81, s79, v51
        v_dual_fmac_f32 v82, s83, v51 :: v_dual_fmac_f32 v83, s87, v51
        v_dual_fmac_f32 v84, s91, v51 :: v_dual_fmac_f32 v85, s95, v51
        v_dual_fmac_f32 v86, s99, v51 :: v_dual_fmac_f32 v87, s103, v51
        v_dual_fmac_f32 v88, s75, v55 :: v_dual_fmac_f32 v89, s79, v55
        v_dual_fmac_f32 v90, s83, v55 :: v_dual_fmac_f32 v91, s87, v55
        v_dual_fmac_f32 v92, s91, v55 :: v_dual_fmac_f32 v93, s95, v55
        v_dual_fmac_f32 v94, s99, v55 :: v_dual_fmac_f32 v95, s103, v55
        v_dual_fmac_f32 v96, s75, v59 :: v_dual_fmac_f32 v97, s79, v59
        v_dual_fmac_f32 v98, s83, v59 :: v_dual_fmac_f32 v99, s87, v59
        v_dual_fmac_f32 v100, s91, v59 :: v_dual_fmac_f32 v101, s95, v59
        v_dual_fmac_f32 v102, s99, v59 :: v_dual_fmac_f32 v103, s103, v59
        v_dual_fmac_f32 v104, s75, v63 :: v_dual_fmac_f32 v105, s79, v63
        v_dual_fmac_f32 v106, s83, v63 :: v_dual_fmac_f32 v107, s87, v63
        v_dual_fmac_f32 v108, s91, v63 :: v_dual_fmac_f32 v109, s95, v63
        v_dual_fmac_f32 v110, s99, v63 :: v_dual_fmac_f32 v111, s103, v63
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[48:51], v2 offset:18512
        ds_load_b128 v[52:55], v2 offset:23120
        ds_load_b128 v[56:59], v2 offset:27728
        ds_load_b128 v[60:63], v2 offset:32336
        s_load_b128 s[72:75], s[20:21], s38
        s_load_b128 s[76:79], s[22:23], s38
        s_load_b128 s[80:83], s[24:25], s38
        s_load_b128 s[84:87], s[26:27], s38
        s_load_b128 s[88:91], s[28:29], s38
        s_load_b128 s[92:95], s[30:31], s38
        s_load_b128 s[96:99], s[32:33], s38
        s_load_b128 s[100:103], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s40, v32 :: v_dual_fmac_f32 v81, s44, v32
        v_dual_fmac_f32 v82, s48, v32 :: v_dual_fmac_f32 v83, s52, v32
        v_dual_fmac_f32 v84, s56, v32 :: v_dual_fmac_f32 v85, s60, v32
        v_dual_fmac_f32 v86, s64, v32 :: v_dual_fmac_f32 v87, s68, v32
        v_dual_fmac_f32 v88, s40, v36 :: v_dual_fmac_f32 v89, s44, v36
        v_dual_fmac_f32 v90, s48, v36 :: v_dual_fmac_f32 v91, s52, v36
        v_dual_fmac_f32 v92, s56, v36 :: v_dual_fmac_f32 v93, s60, v36
        v_dual_fmac_f32 v94, s64, v36 :: v_dual_fmac_f32 v95, s68, v36
        v_dual_fmac_f32 v96, s40, v40 :: v_dual_fmac_f32 v97, s44, v40
        v_dual_fmac_f32 v98, s48, v40 :: v_dual_fmac_f32 v99, s52, v40
        v_dual_fmac_f32 v100, s56, v40 :: v_dual_fmac_f32 v101, s60, v40
        v_dual_fmac_f32 v102, s64, v40 :: v_dual_fmac_f32 v103, s68, v40
        v_dual_fmac_f32 v104, s40, v44 :: v_dual_fmac_f32 v105, s44, v44
        v_dual_fmac_f32 v106, s48, v44 :: v_dual_fmac_f32 v107, s52, v44
        v_dual_fmac_f32 v108, s56, v44 :: v_dual_fmac_f32 v109, s60, v44
        v_dual_fmac_f32 v110, s64, v44 :: v_dual_fmac_f32 v111, s68, v44
        v_dual_fmac_f32 v80, s41, v33 :: v_dual_fmac_f32 v81, s45, v33
        v_dual_fmac_f32 v82, s49, v33 :: v_dual_fmac_f32 v83, s53, v33
        v_dual_fmac_f32 v84, s57, v33 :: v_dual_fmac_f32 v85, s61, v33
        v_dual_fmac_f32 v86, s65, v33 :: v_dual_fmac_f32 v87, s69, v33
        v_dual_fmac_f32 v88, s41, v37 :: v_dual_fmac_f32 v89, s45, v37
        v_dual_fmac_f32 v90, s49, v37 :: v_dual_fmac_f32 v91, s53, v37
        v_dual_fmac_f32 v92, s57, v37 :: v_dual_fmac_f32 v93, s61, v37
        v_dual_fmac_f32 v94, s65, v37 :: v_dual_fmac_f32 v95, s69, v37
        v_dual_fmac_f32 v96, s41, v41 :: v_dual_fmac_f32 v97, s45, v41
        v_dual_fmac_f32 v98, s49, v41 :: v_dual_fmac_f32 v99, s53, v41
        v_dual_fmac_f32 v100, s57, v41 :: v_dual_fmac_f32 v101, s61, v41
        v_dual_fmac_f32 v102, s65, v41 :: v_dual_fmac_f32 v103, s69, v41
        v_dual_fmac_f32 v104, s41, v45 :: v_dual_fmac_f32 v105, s45, v45
        v_dual_fmac_f32 v106, s49, v45 :: v_dual_fmac_f32 v107, s53, v45
        v_dual_fmac_f32 v108, s57, v45 :: v_dual_fmac_f32 v109, s61, v45
        v_dual_fmac_f32 v110, s65, v45 :: v_dual_fmac_f32 v111, s69, v45
        v_dual_fmac_f32 v80, s42, v34 :: v_dual_fmac_f32 v81, s46, v34
        v_dual_fmac_f32 v82, s50, v34 :: v_dual_fmac_f32 v83, s54, v34
        v_dual_fmac_f32 v84, s58, v34 :: v_dual_fmac_f32 v85, s62, v34
        v_dual_fmac_f32 v86, s66, v34 :: v_dual_fmac_f32 v87, s70, v34
        v_dual_fmac_f32 v88, s42, v38 :: v_dual_fmac_f32 v89, s46, v38
        v_dual_fmac_f32 v90, s50, v38 :: v_dual_fmac_f32 v91, s54, v38
        v_dual_fmac_f32 v92, s58, v38 :: v_dual_fmac_f32 v93, s62, v38
        v_dual_fmac_f32 v94, s66, v38 :: v_dual_fmac_f32 v95, s70, v38
        v_dual_fmac_f32 v96, s42, v42 :: v_dual_fmac_f32 v97, s46, v42
        v_dual_fmac_f32 v98, s50, v42 :: v_dual_fmac_f32 v99, s54, v42
        v_dual_fmac_f32 v100, s58, v42 :: v_dual_fmac_f32 v101, s62, v42
        v_dual_fmac_f32 v102, s66, v42 :: v_dual_fmac_f32 v103, s70, v42
        v_dual_fmac_f32 v104, s42, v46 :: v_dual_fmac_f32 v105, s46, v46
        v_dual_fmac_f32 v106, s50, v46 :: v_dual_fmac_f32 v107, s54, v46
        v_dual_fmac_f32 v108, s58, v46 :: v_dual_fmac_f32 v109, s62, v46
        v_dual_fmac_f32 v110, s66, v46 :: v_dual_fmac_f32 v111, s70, v46
        v_dual_fmac_f32 v80, s43, v35 :: v_dual_fmac_f32 v81, s47, v35
        v_dual_fmac_f32 v82, s51, v35 :: v_dual_fmac_f32 v83, s55, v35
        v_dual_fmac_f32 v84, s59, v35 :: v_dual_fmac_f32 v85, s63, v35
        v_dual_fmac_f32 v86, s67, v35 :: v_dual_fmac_f32 v87, s71, v35
        v_dual_fmac_f32 v88, s43, v39 :: v_dual_fmac_f32 v89, s47, v39
        v_dual_fmac_f32 v90, s51, v39 :: v_dual_fmac_f32 v91, s55, v39
        v_dual_fmac_f32 v92, s59, v39 :: v_dual_fmac_f32 v93, s63, v39
        v_dual_fmac_f32 v94, s67, v39 :: v_dual_fmac_f32 v95, s71, v39
        v_dual_fmac_f32 v96, s43, v43 :: v_dual_fmac_f32 v97, s47, v43
        v_dual_fmac_f32 v98, s51, v43 :: v_dual_fmac_f32 v99, s55, v43
        v_dual_fmac_f32 v100, s59, v43 :: v_dual_fmac_f32 v101, s63, v43
        v_dual_fmac_f32 v102, s67, v43 :: v_dual_fmac_f32 v103, s71, v43
        v_dual_fmac_f32 v104, s43, v47 :: v_dual_fmac_f32 v105, s47, v47
        v_dual_fmac_f32 v106, s51, v47 :: v_dual_fmac_f32 v107, s55, v47
        v_dual_fmac_f32 v108, s59, v47 :: v_dual_fmac_f32 v109, s63, v47
        v_dual_fmac_f32 v110, s67, v47 :: v_dual_fmac_f32 v111, s71, v47
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[32:35], v2 offset:18528
        ds_load_b128 v[36:39], v2 offset:23136
        ds_load_b128 v[40:43], v2 offset:27744
        ds_load_b128 v[44:47], v2 offset:32352
        s_load_b128 s[40:43], s[20:21], s38
        s_load_b128 s[44:47], s[22:23], s38
        s_load_b128 s[48:51], s[24:25], s38
        s_load_b128 s[52:55], s[26:27], s38
        s_load_b128 s[56:59], s[28:29], s38
        s_load_b128 s[60:63], s[30:31], s38
        s_load_b128 s[64:67], s[32:33], s38
        s_load_b128 s[68:71], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s72, v48 :: v_dual_fmac_f32 v81, s76, v48
        v_dual_fmac_f32 v82, s80, v48 :: v_dual_fmac_f32 v83, s84, v48
        v_dual_fmac_f32 v84, s88, v48 :: v_dual_fmac_f32 v85, s92, v48
        v_dual_fmac_f32 v86, s96, v48 :: v_dual_fmac_f32 v87, s100, v48
        v_dual_fmac_f32 v88, s72, v52 :: v_dual_fmac_f32 v89, s76, v52
        v_dual_fmac_f32 v90, s80, v52 :: v_dual_fmac_f32 v91, s84, v52
        v_dual_fmac_f32 v92, s88, v52 :: v_dual_fmac_f32 v93, s92, v52
        v_dual_fmac_f32 v94, s96, v52 :: v_dual_fmac_f32 v95, s100, v52
        v_dual_fmac_f32 v96, s72, v56 :: v_dual_fmac_f32 v97, s76, v56
        v_dual_fmac_f32 v98, s80, v56 :: v_dual_fmac_f32 v99, s84, v56
        v_dual_fmac_f32 v100, s88, v56 :: v_dual_fmac_f32 v101, s92, v56
        v_dual_fmac_f32 v102, s96, v56 :: v_dual_fmac_f32 v103, s100, v56
        v_dual_fmac_f32 v104, s72, v60 :: v_dual_fmac_f32 v105, s76, v60
        v_dual_fmac_f32 v106, s80, v60 :: v_dual_fmac_f32 v107, s84, v60
        v_dual_fmac_f32 v108, s88, v60 :: v_dual_fmac_f32 v109, s92, v60
        v_dual_fmac_f32 v110, s96, v60 :: v_dual_fmac_f32 v111, s100, v60
        v_dual_fmac_f32 v80, s73, v49 :: v_dual_fmac_f32 v81, s77, v49
        v_dual_fmac_f32 v82, s81, v49 :: v_dual_fmac_f32 v83, s85, v49
        v_dual_fmac_f32 v84, s89, v49 :: v_dual_fmac_f32 v85, s93, v49
        v_dual_fmac_f32 v86, s97, v49 :: v_dual_fmac_f32 v87, s101, v49
        v_dual_fmac_f32 v88, s73, v53 :: v_dual_fmac_f32 v89, s77, v53
        v_dual_fmac_f32 v90, s81, v53 :: v_dual_fmac_f32 v91, s85, v53
        v_dual_fmac_f32 v92, s89, v53 :: v_dual_fmac_f32 v93, s93, v53
        v_dual_fmac_f32 v94, s97, v53 :: v_dual_fmac_f32 v95, s101, v53
        v_dual_fmac_f32 v96, s73, v57 :: v_dual_fmac_f32 v97, s77, v57
        v_dual_fmac_f32 v98, s81, v57 :: v_dual_fmac_f32 v99, s85, v57
        v_dual_fmac_f32 v100, s89, v57 :: v_dual_fmac_f32 v101, s93, v57
        v_dual_fmac_f32 v102, s97, v57 :: v_dual_fmac_f32 v103, s101, v57
        v_dual_fmac_f32 v104, s73, v61 :: v_dual_fmac_f32 v105, s77, v61
        v_dual_fmac_f32 v106, s81, v61 :: v_dual_fmac_f32 v107, s85, v61
        v_dual_fmac_f32 v108, s89, v61 :: v_dual_fmac_f32 v109, s93, v61
        v_dual_fmac_f32 v110, s97, v61 :: v_dual_fmac_f32 v111, s101, v61
        v_dual_fmac_f32 v80, s74, v50 :: v_dual_fmac_f32 v81, s78, v50
        v_dual_fmac_f32 v82, s82, v50 :: v_dual_fmac_f32 v83, s86, v50
        v_dual_fmac_f32 v84, s90, v50 :: v_dual_fmac_f32 v85, s94, v50
        v_dual_fmac_f32 v86, s98, v50 :: v_dual_fmac_f32 v87, s102, v50
        v_dual_fmac_f32 v88, s74, v54 :: v_dual_fmac_f32 v89, s78, v54
        v_dual_fmac_f32 v90, s82, v54 :: v_dual_fmac_f32 v91, s86, v54
        v_dual_fmac_f32 v92, s90, v54 :: v_dual_fmac_f32 v93, s94, v54
        v_dual_fmac_f32 v94, s98, v54 :: v_dual_fmac_f32 v95, s102, v54
        v_dual_fmac_f32 v96, s74, v58 :: v_dual_fmac_f32 v97, s78, v58
        v_dual_fmac_f32 v98, s82, v58 :: v_dual_fmac_f32 v99, s86, v58
        v_dual_fmac_f32 v100, s90, v58 :: v_dual_fmac_f32 v101, s94, v58
        v_dual_fmac_f32 v102, s98, v58 :: v_dual_fmac_f32 v103, s102, v58
        v_dual_fmac_f32 v104, s74, v62 :: v_dual_fmac_f32 v105, s78, v62
        v_dual_fmac_f32 v106, s82, v62 :: v_dual_fmac_f32 v107, s86, v62
        v_dual_fmac_f32 v108, s90, v62 :: v_dual_fmac_f32 v109, s94, v62
        v_dual_fmac_f32 v110, s98, v62 :: v_dual_fmac_f32 v111, s102, v62
        v_dual_fmac_f32 v80, s75, v51 :: v_dual_fmac_f32 v81, s79, v51
        v_dual_fmac_f32 v82, s83, v51 :: v_dual_fmac_f32 v83, s87, v51
        v_dual_fmac_f32 v84, s91, v51 :: v_dual_fmac_f32 v85, s95, v51
        v_dual_fmac_f32 v86, s99, v51 :: v_dual_fmac_f32 v87, s103, v51
        v_dual_fmac_f32 v88, s75, v55 :: v_dual_fmac_f32 v89, s79, v55
        v_dual_fmac_f32 v90, s83, v55 :: v_dual_fmac_f32 v91, s87, v55
        v_dual_fmac_f32 v92, s91, v55 :: v_dual_fmac_f32 v93, s95, v55
        v_dual_fmac_f32 v94, s99, v55 :: v_dual_fmac_f32 v95, s103, v55
        v_dual_fmac_f32 v96, s75, v59 :: v_dual_fmac_f32 v97, s79, v59
        v_dual_fmac_f32 v98, s83, v59 :: v_dual_fmac_f32 v99, s87, v59
        v_dual_fmac_f32 v100, s91, v59 :: v_dual_fmac_f32 v101, s95, v59
        v_dual_fmac_f32 v102, s99, v59 :: v_dual_fmac_f32 v103, s103, v59
        v_dual_fmac_f32 v104, s75, v63 :: v_dual_fmac_f32 v105, s79, v63
        v_dual_fmac_f32 v106, s83, v63 :: v_dual_fmac_f32 v107, s87, v63
        v_dual_fmac_f32 v108, s91, v63 :: v_dual_fmac_f32 v109, s95, v63
        v_dual_fmac_f32 v110, s99, v63 :: v_dual_fmac_f32 v111, s103, v63
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[48:51], v2 offset:18544
        ds_load_b128 v[52:55], v2 offset:23152
        ds_load_b128 v[56:59], v2 offset:27760
        ds_load_b128 v[60:63], v2 offset:32368
        s_load_b128 s[72:75], s[20:21], s38
        s_load_b128 s[76:79], s[22:23], s38
        s_load_b128 s[80:83], s[24:25], s38
        s_load_b128 s[84:87], s[26:27], s38
        s_load_b128 s[88:91], s[28:29], s38
        s_load_b128 s[92:95], s[30:31], s38
        s_load_b128 s[96:99], s[32:33], s38
        s_load_b128 s[100:103], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s40, v32 :: v_dual_fmac_f32 v81, s44, v32
        v_dual_fmac_f32 v82, s48, v32 :: v_dual_fmac_f32 v83, s52, v32
        v_dual_fmac_f32 v84, s56, v32 :: v_dual_fmac_f32 v85, s60, v32
        v_dual_fmac_f32 v86, s64, v32 :: v_dual_fmac_f32 v87, s68, v32
        v_dual_fmac_f32 v88, s40, v36 :: v_dual_fmac_f32 v89, s44, v36
        v_dual_fmac_f32 v90, s48, v36 :: v_dual_fmac_f32 v91, s52, v36
        v_dual_fmac_f32 v92, s56, v36 :: v_dual_fmac_f32 v93, s60, v36
        v_dual_fmac_f32 v94, s64, v36 :: v_dual_fmac_f32 v95, s68, v36
        v_dual_fmac_f32 v96, s40, v40 :: v_dual_fmac_f32 v97, s44, v40
        v_dual_fmac_f32 v98, s48, v40 :: v_dual_fmac_f32 v99, s52, v40
        v_dual_fmac_f32 v100, s56, v40 :: v_dual_fmac_f32 v101, s60, v40
        v_dual_fmac_f32 v102, s64, v40 :: v_dual_fmac_f32 v103, s68, v40
        v_dual_fmac_f32 v104, s40, v44 :: v_dual_fmac_f32 v105, s44, v44
        v_dual_fmac_f32 v106, s48, v44 :: v_dual_fmac_f32 v107, s52, v44
        v_dual_fmac_f32 v108, s56, v44 :: v_dual_fmac_f32 v109, s60, v44
        v_dual_fmac_f32 v110, s64, v44 :: v_dual_fmac_f32 v111, s68, v44
        v_dual_fmac_f32 v80, s41, v33 :: v_dual_fmac_f32 v81, s45, v33
        v_dual_fmac_f32 v82, s49, v33 :: v_dual_fmac_f32 v83, s53, v33
        v_dual_fmac_f32 v84, s57, v33 :: v_dual_fmac_f32 v85, s61, v33
        v_dual_fmac_f32 v86, s65, v33 :: v_dual_fmac_f32 v87, s69, v33
        v_dual_fmac_f32 v88, s41, v37 :: v_dual_fmac_f32 v89, s45, v37
        v_dual_fmac_f32 v90, s49, v37 :: v_dual_fmac_f32 v91, s53, v37
        v_dual_fmac_f32 v92, s57, v37 :: v_dual_fmac_f32 v93, s61, v37
        v_dual_fmac_f32 v94, s65, v37 :: v_dual_fmac_f32 v95, s69, v37
        v_dual_fmac_f32 v96, s41, v41 :: v_dual_fmac_f32 v97, s45, v41
        v_dual_fmac_f32 v98, s49, v41 :: v_dual_fmac_f32 v99, s53, v41
        v_dual_fmac_f32 v100, s57, v41 :: v_dual_fmac_f32 v101, s61, v41
        v_dual_fmac_f32 v102, s65, v41 :: v_dual_fmac_f32 v103, s69, v41
        v_dual_fmac_f32 v104, s41, v45 :: v_dual_fmac_f32 v105, s45, v45
        v_dual_fmac_f32 v106, s49, v45 :: v_dual_fmac_f32 v107, s53, v45
        v_dual_fmac_f32 v108, s57, v45 :: v_dual_fmac_f32 v109, s61, v45
        v_dual_fmac_f32 v110, s65, v45 :: v_dual_fmac_f32 v111, s69, v45
        v_dual_fmac_f32 v80, s42, v34 :: v_dual_fmac_f32 v81, s46, v34
        v_dual_fmac_f32 v82, s50, v34 :: v_dual_fmac_f32 v83, s54, v34
        v_dual_fmac_f32 v84, s58, v34 :: v_dual_fmac_f32 v85, s62, v34
        v_dual_fmac_f32 v86, s66, v34 :: v_dual_fmac_f32 v87, s70, v34
        v_dual_fmac_f32 v88, s42, v38 :: v_dual_fmac_f32 v89, s46, v38
        v_dual_fmac_f32 v90, s50, v38 :: v_dual_fmac_f32 v91, s54, v38
        v_dual_fmac_f32 v92, s58, v38 :: v_dual_fmac_f32 v93, s62, v38
        v_dual_fmac_f32 v94, s66, v38 :: v_dual_fmac_f32 v95, s70, v38
        v_dual_fmac_f32 v96, s42, v42 :: v_dual_fmac_f32 v97, s46, v42
        v_dual_fmac_f32 v98, s50, v42 :: v_dual_fmac_f32 v99, s54, v42
        v_dual_fmac_f32 v100, s58, v42 :: v_dual_fmac_f32 v101, s62, v42
        v_dual_fmac_f32 v102, s66, v42 :: v_dual_fmac_f32 v103, s70, v42
        v_dual_fmac_f32 v104, s42, v46 :: v_dual_fmac_f32 v105, s46, v46
        v_dual_fmac_f32 v106, s50, v46 :: v_dual_fmac_f32 v107, s54, v46
        v_dual_fmac_f32 v108, s58, v46 :: v_dual_fmac_f32 v109, s62, v46
        v_dual_fmac_f32 v110, s66, v46 :: v_dual_fmac_f32 v111, s70, v46
        v_dual_fmac_f32 v80, s43, v35 :: v_dual_fmac_f32 v81, s47, v35
        v_dual_fmac_f32 v82, s51, v35 :: v_dual_fmac_f32 v83, s55, v35
        v_dual_fmac_f32 v84, s59, v35 :: v_dual_fmac_f32 v85, s63, v35
        v_dual_fmac_f32 v86, s67, v35 :: v_dual_fmac_f32 v87, s71, v35
        v_dual_fmac_f32 v88, s43, v39 :: v_dual_fmac_f32 v89, s47, v39
        v_dual_fmac_f32 v90, s51, v39 :: v_dual_fmac_f32 v91, s55, v39
        v_dual_fmac_f32 v92, s59, v39 :: v_dual_fmac_f32 v93, s63, v39
        v_dual_fmac_f32 v94, s67, v39 :: v_dual_fmac_f32 v95, s71, v39
        v_dual_fmac_f32 v96, s43, v43 :: v_dual_fmac_f32 v97, s47, v43
        v_dual_fmac_f32 v98, s51, v43 :: v_dual_fmac_f32 v99, s55, v43
        v_dual_fmac_f32 v100, s59, v43 :: v_dual_fmac_f32 v101, s63, v43
        v_dual_fmac_f32 v102, s67, v43 :: v_dual_fmac_f32 v103, s71, v43
        v_dual_fmac_f32 v104, s43, v47 :: v_dual_fmac_f32 v105, s47, v47
        v_dual_fmac_f32 v106, s51, v47 :: v_dual_fmac_f32 v107, s55, v47
        v_dual_fmac_f32 v108, s59, v47 :: v_dual_fmac_f32 v109, s63, v47
        v_dual_fmac_f32 v110, s67, v47 :: v_dual_fmac_f32 v111, s71, v47
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_dual_fmac_f32 v80, s72, v48 :: v_dual_fmac_f32 v81, s76, v48
        v_dual_fmac_f32 v82, s80, v48 :: v_dual_fmac_f32 v83, s84, v48
        v_dual_fmac_f32 v84, s88, v48 :: v_dual_fmac_f32 v85, s92, v48
        v_dual_fmac_f32 v86, s96, v48 :: v_dual_fmac_f32 v87, s100, v48
        v_dual_fmac_f32 v88, s72, v52 :: v_dual_fmac_f32 v89, s76, v52
        v_dual_fmac_f32 v90, s80, v52 :: v_dual_fmac_f32 v91, s84, v52
        v_dual_fmac_f32 v92, s88, v52 :: v_dual_fmac_f32 v93, s92, v52
        v_dual_fmac_f32 v94, s96, v52 :: v_dual_fmac_f32 v95, s100, v52
        v_dual_fmac_f32 v96, s72, v56 :: v_dual_fmac_f32 v97, s76, v56
        v_dual_fmac_f32 v98, s80, v56 :: v_dual_fmac_f32 v99, s84, v56
        v_dual_fmac_f32 v100, s88, v56 :: v_dual_fmac_f32 v101, s92, v56
        v_dual_fmac_f32 v102, s96, v56 :: v_dual_fmac_f32 v103, s100, v56
        v_dual_fmac_f32 v104, s72, v60 :: v_dual_fmac_f32 v105, s76, v60
        v_dual_fmac_f32 v106, s80, v60 :: v_dual_fmac_f32 v107, s84, v60
        v_dual_fmac_f32 v108, s88, v60 :: v_dual_fmac_f32 v109, s92, v60
        v_dual_fmac_f32 v110, s96, v60 :: v_dual_fmac_f32 v111, s100, v60
        v_dual_fmac_f32 v80, s73, v49 :: v_dual_fmac_f32 v81, s77, v49
        v_dual_fmac_f32 v82, s81, v49 :: v_dual_fmac_f32 v83, s85, v49
        v_dual_fmac_f32 v84, s89, v49 :: v_dual_fmac_f32 v85, s93, v49
        v_dual_fmac_f32 v86, s97, v49 :: v_dual_fmac_f32 v87, s101, v49
        v_dual_fmac_f32 v88, s73, v53 :: v_dual_fmac_f32 v89, s77, v53
        v_dual_fmac_f32 v90, s81, v53 :: v_dual_fmac_f32 v91, s85, v53
        v_dual_fmac_f32 v92, s89, v53 :: v_dual_fmac_f32 v93, s93, v53
        v_dual_fmac_f32 v94, s97, v53 :: v_dual_fmac_f32 v95, s101, v53
        v_dual_fmac_f32 v96, s73, v57 :: v_dual_fmac_f32 v97, s77, v57
        v_dual_fmac_f32 v98, s81, v57 :: v_dual_fmac_f32 v99, s85, v57
        v_dual_fmac_f32 v100, s89, v57 :: v_dual_fmac_f32 v101, s93, v57
        v_dual_fmac_f32 v102, s97, v57 :: v_dual_fmac_f32 v103, s101, v57
        v_dual_fmac_f32 v104, s73, v61 :: v_dual_fmac_f32 v105, s77, v61
        v_dual_fmac_f32 v106, s81, v61 :: v_dual_fmac_f32 v107, s85, v61
        v_dual_fmac_f32 v108, s89, v61 :: v_dual_fmac_f32 v109, s93, v61
        v_dual_fmac_f32 v110, s97, v61 :: v_dual_fmac_f32 v111, s101, v61
        v_dual_fmac_f32 v80, s74, v50 :: v_dual_fmac_f32 v81, s78, v50
        v_dual_fmac_f32 v82, s82, v50 :: v_dual_fmac_f32 v83, s86, v50
        v_dual_fmac_f32 v84, s90, v50 :: v_dual_fmac_f32 v85, s94, v50
        v_dual_fmac_f32 v86, s98, v50 :: v_dual_fmac_f32 v87, s102, v50
        v_dual_fmac_f32 v88, s74, v54 :: v_dual_fmac_f32 v89, s78, v54
        v_dual_fmac_f32 v90, s82, v54 :: v_dual_fmac_f32 v91, s86, v54
        v_dual_fmac_f32 v92, s90, v54 :: v_dual_fmac_f32 v93, s94, v54
        v_dual_fmac_f32 v94, s98, v54 :: v_dual_fmac_f32 v95, s102, v54
        v_dual_fmac_f32 v96, s74, v58 :: v_dual_fmac_f32 v97, s78, v58
        v_dual_fmac_f32 v98, s82, v58 :: v_dual_fmac_f32 v99, s86, v58
        v_dual_fmac_f32 v100, s90, v58 :: v_dual_fmac_f32 v101, s94, v58
        v_dual_fmac_f32 v102, s98, v58 :: v_dual_fmac_f32 v103, s102, v58
        v_dual_fmac_f32 v104, s74, v62 :: v_dual_fmac_f32 v105, s78, v62
        v_dual_fmac_f32 v106, s82, v62 :: v_dual_fmac_f32 v107, s86, v62
        v_dual_fmac_f32 v108, s90, v62 :: v_dual_fmac_f32 v109, s94, v62
        v_dual_fmac_f32 v110, s98, v62 :: v_dual_fmac_f32 v111, s102, v62
        v_dual_fmac_f32 v80, s75, v51 :: v_dual_fmac_f32 v81, s79, v51
        v_dual_fmac_f32 v82, s83, v51 :: v_dual_fmac_f32 v83, s87, v51
        v_dual_fmac_f32 v84, s91, v51 :: v_dual_fmac_f32 v85, s95, v51
        v_dual_fmac_f32 v86, s99, v51 :: v_dual_fmac_f32 v87, s103, v51
        v_dual_fmac_f32 v88, s75, v55 :: v_dual_fmac_f32 v89, s79, v55
        v_dual_fmac_f32 v90, s83, v55 :: v_dual_fmac_f32 v91, s87, v55
        v_dual_fmac_f32 v92, s91, v55 :: v_dual_fmac_f32 v93, s95, v55
        v_dual_fmac_f32 v94, s99, v55 :: v_dual_fmac_f32 v95, s103, v55
        v_dual_fmac_f32 v96, s75, v59 :: v_dual_fmac_f32 v97, s79, v59
        v_dual_fmac_f32 v98, s83, v59 :: v_dual_fmac_f32 v99, s87, v59
        v_dual_fmac_f32 v100, s91, v59 :: v_dual_fmac_f32 v101, s95, v59
        v_dual_fmac_f32 v102, s99, v59 :: v_dual_fmac_f32 v103, s103, v59
        v_dual_fmac_f32 v104, s75, v63 :: v_dual_fmac_f32 v105, s79, v63
        v_dual_fmac_f32 v106, s83, v63 :: v_dual_fmac_f32 v107, s87, v63
        v_dual_fmac_f32 v108, s91, v63 :: v_dual_fmac_f32 v109, s95, v63
        v_dual_fmac_f32 v110, s99, v63 :: v_dual_fmac_f32 v111, s103, v63
        s_wait_loadcnt 0x0
        ds_store_b128 v3, v[64:67] offset:0
        ds_store_b128 v3, v[68:71] offset:4608
        ds_store_b128 v3, v[72:75] offset:9216
        ds_store_b128 v3, v[76:79] offset:13824
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_add_u32 s2, s2, 1
        s_branch .Lpair
.Llast:
        ds_load_b128 v[32:35], v2 offset:18432
        ds_load_b128 v[36:39], v2 offset:23040
        ds_load_b128 v[40:43], v2 offset:27648
        ds_load_b128 v[44:47], v2 offset:32256
        s_load_b128 s[40:43], s[20:21], s38
        s_load_b128 s[44:47], s[22:23], s38
        s_load_b128 s[48:51], s[24:25], s38
        s_load_b128 s[52:55], s[26:27], s38
        s_load_b128 s[56:59], s[28:29], s38
        s_load_b128 s[60:63], s[30:31], s38
        s_load_b128 s[64:67], s[32:33], s38
        s_load_b128 s[68:71], s[34:35], s38
        s_add_u32 s38, s38, 16
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[48:51], v2 offset:18448
        ds_load_b128 v[52:55], v2 offset:23056
        ds_load_b128 v[56:59], v2 offset:27664
        ds_load_b128 v[60:63], v2 offset:32272
        s_load_b128 s[72:75], s[20:21], s38
        s_load_b128 s[76:79], s[22:23], s38
        s_load_b128 s[80:83], s[24:25], s38
        s_load_b128 s[84:87], s[26:27], s38
        s_load_b128 s[88:91], s[28:29], s38
        s_load_b128 s[92:95], s[30:31], s38
        s_load_b128 s[96:99], s[32:33], s38
        s_load_b128 s[100:103], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s40, v32 :: v_dual_fmac_f32 v81, s44, v32
        v_dual_fmac_f32 v82, s48, v32 :: v_dual_fmac_f32 v83, s52, v32
        v_dual_fmac_f32 v84, s56, v32 :: v_dual_fmac_f32 v85, s60, v32
        v_dual_fmac_f32 v86, s64, v32 :: v_dual_fmac_f32 v87, s68, v32
        v_dual_fmac_f32 v88, s40, v36 :: v_dual_fmac_f32 v89, s44, v36
        v_dual_fmac_f32 v90, s48, v36 :: v_dual_fmac_f32 v91, s52, v36
        v_dual_fmac_f32 v92, s56, v36 :: v_dual_fmac_f32 v93, s60, v36
        v_dual_fmac_f32 v94, s64, v36 :: v_dual_fmac_f32 v95, s68, v36
        v_dual_fmac_f32 v96, s40, v40 :: v_dual_fmac_f32 v97, s44, v40
        v_dual_fmac_f32 v98, s48, v40 :: v_dual_fmac_f32 v99, s52, v40
        v_dual_fmac_f32 v100, s56, v40 :: v_dual_fmac_f32 v101, s60, v40
        v_dual_fmac_f32 v102, s64, v40 :: v_dual_fmac_f32 v103, s68, v40
        v_dual_fmac_f32 v104, s40, v44 :: v_dual_fmac_f32 v105, s44, v44
        v_dual_fmac_f32 v106, s48, v44 :: v_dual_fmac_f32 v107, s52, v44
        v_dual_fmac_f32 v108, s56, v44 :: v_dual_fmac_f32 v109, s60, v44
        v_dual_fmac_f32 v110, s64, v44 :: v_dual_fmac_f32 v111, s68, v44
        v_dual_fmac_f32 v80, s41, v33 :: v_dual_fmac_f32 v81, s45, v33
        v_dual_fmac_f32 v82, s49, v33 :: v_dual_fmac_f32 v83, s53, v33
        v_dual_fmac_f32 v84, s57, v33 :: v_dual_fmac_f32 v85, s61, v33
        v_dual_fmac_f32 v86, s65, v33 :: v_dual_fmac_f32 v87, s69, v33
        v_dual_fmac_f32 v88, s41, v37 :: v_dual_fmac_f32 v89, s45, v37
        v_dual_fmac_f32 v90, s49, v37 :: v_dual_fmac_f32 v91, s53, v37
        v_dual_fmac_f32 v92, s57, v37 :: v_dual_fmac_f32 v93, s61, v37
        v_dual_fmac_f32 v94, s65, v37 :: v_dual_fmac_f32 v95, s69, v37
        v_dual_fmac_f32 v96, s41, v41 :: v_dual_fmac_f32 v97, s45, v41
        v_dual_fmac_f32 v98, s49, v41 :: v_dual_fmac_f32 v99, s53, v41
        v_dual_fmac_f32 v100, s57, v41 :: v_dual_fmac_f32 v101, s61, v41
        v_dual_fmac_f32 v102, s65, v41 :: v_dual_fmac_f32 v103, s69, v41
        v_dual_fmac_f32 v104, s41, v45 :: v_dual_fmac_f32 v105, s45, v45
        v_dual_fmac_f32 v106, s49, v45 :: v_dual_fmac_f32 v107, s53, v45
        v_dual_fmac_f32 v108, s57, v45 :: v_dual_fmac_f32 v109, s61, v45
        v_dual_fmac_f32 v110, s65, v45 :: v_dual_fmac_f32 v111, s69, v45
        v_dual_fmac_f32 v80, s42, v34 :: v_dual_fmac_f32 v81, s46, v34
        v_dual_fmac_f32 v82, s50, v34 :: v_dual_fmac_f32 v83, s54, v34
        v_dual_fmac_f32 v84, s58, v34 :: v_dual_fmac_f32 v85, s62, v34
        v_dual_fmac_f32 v86, s66, v34 :: v_dual_fmac_f32 v87, s70, v34
        v_dual_fmac_f32 v88, s42, v38 :: v_dual_fmac_f32 v89, s46, v38
        v_dual_fmac_f32 v90, s50, v38 :: v_dual_fmac_f32 v91, s54, v38
        v_dual_fmac_f32 v92, s58, v38 :: v_dual_fmac_f32 v93, s62, v38
        v_dual_fmac_f32 v94, s66, v38 :: v_dual_fmac_f32 v95, s70, v38
        v_dual_fmac_f32 v96, s42, v42 :: v_dual_fmac_f32 v97, s46, v42
        v_dual_fmac_f32 v98, s50, v42 :: v_dual_fmac_f32 v99, s54, v42
        v_dual_fmac_f32 v100, s58, v42 :: v_dual_fmac_f32 v101, s62, v42
        v_dual_fmac_f32 v102, s66, v42 :: v_dual_fmac_f32 v103, s70, v42
        v_dual_fmac_f32 v104, s42, v46 :: v_dual_fmac_f32 v105, s46, v46
        v_dual_fmac_f32 v106, s50, v46 :: v_dual_fmac_f32 v107, s54, v46
        v_dual_fmac_f32 v108, s58, v46 :: v_dual_fmac_f32 v109, s62, v46
        v_dual_fmac_f32 v110, s66, v46 :: v_dual_fmac_f32 v111, s70, v46
        v_dual_fmac_f32 v80, s43, v35 :: v_dual_fmac_f32 v81, s47, v35
        v_dual_fmac_f32 v82, s51, v35 :: v_dual_fmac_f32 v83, s55, v35
        v_dual_fmac_f32 v84, s59, v35 :: v_dual_fmac_f32 v85, s63, v35
        v_dual_fmac_f32 v86, s67, v35 :: v_dual_fmac_f32 v87, s71, v35
        v_dual_fmac_f32 v88, s43, v39 :: v_dual_fmac_f32 v89, s47, v39
        v_dual_fmac_f32 v90, s51, v39 :: v_dual_fmac_f32 v91, s55, v39
        v_dual_fmac_f32 v92, s59, v39 :: v_dual_fmac_f32 v93, s63, v39
        v_dual_fmac_f32 v94, s67, v39 :: v_dual_fmac_f32 v95, s71, v39
        v_dual_fmac_f32 v96, s43, v43 :: v_dual_fmac_f32 v97, s47, v43
        v_dual_fmac_f32 v98, s51, v43 :: v_dual_fmac_f32 v99, s55, v43
        v_dual_fmac_f32 v100, s59, v43 :: v_dual_fmac_f32 v101, s63, v43
        v_dual_fmac_f32 v102, s67, v43 :: v_dual_fmac_f32 v103, s71, v43
        v_dual_fmac_f32 v104, s43, v47 :: v_dual_fmac_f32 v105, s47, v47
        v_dual_fmac_f32 v106, s51, v47 :: v_dual_fmac_f32 v107, s55, v47
        v_dual_fmac_f32 v108, s59, v47 :: v_dual_fmac_f32 v109, s63, v47
        v_dual_fmac_f32 v110, s67, v47 :: v_dual_fmac_f32 v111, s71, v47
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[32:35], v2 offset:18464
        ds_load_b128 v[36:39], v2 offset:23072
        ds_load_b128 v[40:43], v2 offset:27680
        ds_load_b128 v[44:47], v2 offset:32288
        s_load_b128 s[40:43], s[20:21], s38
        s_load_b128 s[44:47], s[22:23], s38
        s_load_b128 s[48:51], s[24:25], s38
        s_load_b128 s[52:55], s[26:27], s38
        s_load_b128 s[56:59], s[28:29], s38
        s_load_b128 s[60:63], s[30:31], s38
        s_load_b128 s[64:67], s[32:33], s38
        s_load_b128 s[68:71], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s72, v48 :: v_dual_fmac_f32 v81, s76, v48
        v_dual_fmac_f32 v82, s80, v48 :: v_dual_fmac_f32 v83, s84, v48
        v_dual_fmac_f32 v84, s88, v48 :: v_dual_fmac_f32 v85, s92, v48
        v_dual_fmac_f32 v86, s96, v48 :: v_dual_fmac_f32 v87, s100, v48
        v_dual_fmac_f32 v88, s72, v52 :: v_dual_fmac_f32 v89, s76, v52
        v_dual_fmac_f32 v90, s80, v52 :: v_dual_fmac_f32 v91, s84, v52
        v_dual_fmac_f32 v92, s88, v52 :: v_dual_fmac_f32 v93, s92, v52
        v_dual_fmac_f32 v94, s96, v52 :: v_dual_fmac_f32 v95, s100, v52
        v_dual_fmac_f32 v96, s72, v56 :: v_dual_fmac_f32 v97, s76, v56
        v_dual_fmac_f32 v98, s80, v56 :: v_dual_fmac_f32 v99, s84, v56
        v_dual_fmac_f32 v100, s88, v56 :: v_dual_fmac_f32 v101, s92, v56
        v_dual_fmac_f32 v102, s96, v56 :: v_dual_fmac_f32 v103, s100, v56
        v_dual_fmac_f32 v104, s72, v60 :: v_dual_fmac_f32 v105, s76, v60
        v_dual_fmac_f32 v106, s80, v60 :: v_dual_fmac_f32 v107, s84, v60
        v_dual_fmac_f32 v108, s88, v60 :: v_dual_fmac_f32 v109, s92, v60
        v_dual_fmac_f32 v110, s96, v60 :: v_dual_fmac_f32 v111, s100, v60
        v_dual_fmac_f32 v80, s73, v49 :: v_dual_fmac_f32 v81, s77, v49
        v_dual_fmac_f32 v82, s81, v49 :: v_dual_fmac_f32 v83, s85, v49
        v_dual_fmac_f32 v84, s89, v49 :: v_dual_fmac_f32 v85, s93, v49
        v_dual_fmac_f32 v86, s97, v49 :: v_dual_fmac_f32 v87, s101, v49
        v_dual_fmac_f32 v88, s73, v53 :: v_dual_fmac_f32 v89, s77, v53
        v_dual_fmac_f32 v90, s81, v53 :: v_dual_fmac_f32 v91, s85, v53
        v_dual_fmac_f32 v92, s89, v53 :: v_dual_fmac_f32 v93, s93, v53
        v_dual_fmac_f32 v94, s97, v53 :: v_dual_fmac_f32 v95, s101, v53
        v_dual_fmac_f32 v96, s73, v57 :: v_dual_fmac_f32 v97, s77, v57
        v_dual_fmac_f32 v98, s81, v57 :: v_dual_fmac_f32 v99, s85, v57
        v_dual_fmac_f32 v100, s89, v57 :: v_dual_fmac_f32 v101, s93, v57
        v_dual_fmac_f32 v102, s97, v57 :: v_dual_fmac_f32 v103, s101, v57
        v_dual_fmac_f32 v104, s73, v61 :: v_dual_fmac_f32 v105, s77, v61
        v_dual_fmac_f32 v106, s81, v61 :: v_dual_fmac_f32 v107, s85, v61
        v_dual_fmac_f32 v108, s89, v61 :: v_dual_fmac_f32 v109, s93, v61
        v_dual_fmac_f32 v110, s97, v61 :: v_dual_fmac_f32 v111, s101, v61
        v_dual_fmac_f32 v80, s74, v50 :: v_dual_fmac_f32 v81, s78, v50
        v_dual_fmac_f32 v82, s82, v50 :: v_dual_fmac_f32 v83, s86, v50
        v_dual_fmac_f32 v84, s90, v50 :: v_dual_fmac_f32 v85, s94, v50
        v_dual_fmac_f32 v86, s98, v50 :: v_dual_fmac_f32 v87, s102, v50
        v_dual_fmac_f32 v88, s74, v54 :: v_dual_fmac_f32 v89, s78, v54
        v_dual_fmac_f32 v90, s82, v54 :: v_dual_fmac_f32 v91, s86, v54
        v_dual_fmac_f32 v92, s90, v54 :: v_dual_fmac_f32 v93, s94, v54
        v_dual_fmac_f32 v94, s98, v54 :: v_dual_fmac_f32 v95, s102, v54
        v_dual_fmac_f32 v96, s74, v58 :: v_dual_fmac_f32 v97, s78, v58
        v_dual_fmac_f32 v98, s82, v58 :: v_dual_fmac_f32 v99, s86, v58
        v_dual_fmac_f32 v100, s90, v58 :: v_dual_fmac_f32 v101, s94, v58
        v_dual_fmac_f32 v102, s98, v58 :: v_dual_fmac_f32 v103, s102, v58
        v_dual_fmac_f32 v104, s74, v62 :: v_dual_fmac_f32 v105, s78, v62
        v_dual_fmac_f32 v106, s82, v62 :: v_dual_fmac_f32 v107, s86, v62
        v_dual_fmac_f32 v108, s90, v62 :: v_dual_fmac_f32 v109, s94, v62
        v_dual_fmac_f32 v110, s98, v62 :: v_dual_fmac_f32 v111, s102, v62
        v_dual_fmac_f32 v80, s75, v51 :: v_dual_fmac_f32 v81, s79, v51
        v_dual_fmac_f32 v82, s83, v51 :: v_dual_fmac_f32 v83, s87, v51
        v_dual_fmac_f32 v84, s91, v51 :: v_dual_fmac_f32 v85, s95, v51
        v_dual_fmac_f32 v86, s99, v51 :: v_dual_fmac_f32 v87, s103, v51
        v_dual_fmac_f32 v88, s75, v55 :: v_dual_fmac_f32 v89, s79, v55
        v_dual_fmac_f32 v90, s83, v55 :: v_dual_fmac_f32 v91, s87, v55
        v_dual_fmac_f32 v92, s91, v55 :: v_dual_fmac_f32 v93, s95, v55
        v_dual_fmac_f32 v94, s99, v55 :: v_dual_fmac_f32 v95, s103, v55
        v_dual_fmac_f32 v96, s75, v59 :: v_dual_fmac_f32 v97, s79, v59
        v_dual_fmac_f32 v98, s83, v59 :: v_dual_fmac_f32 v99, s87, v59
        v_dual_fmac_f32 v100, s91, v59 :: v_dual_fmac_f32 v101, s95, v59
        v_dual_fmac_f32 v102, s99, v59 :: v_dual_fmac_f32 v103, s103, v59
        v_dual_fmac_f32 v104, s75, v63 :: v_dual_fmac_f32 v105, s79, v63
        v_dual_fmac_f32 v106, s83, v63 :: v_dual_fmac_f32 v107, s87, v63
        v_dual_fmac_f32 v108, s91, v63 :: v_dual_fmac_f32 v109, s95, v63
        v_dual_fmac_f32 v110, s99, v63 :: v_dual_fmac_f32 v111, s103, v63
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[48:51], v2 offset:18480
        ds_load_b128 v[52:55], v2 offset:23088
        ds_load_b128 v[56:59], v2 offset:27696
        ds_load_b128 v[60:63], v2 offset:32304
        s_load_b128 s[72:75], s[20:21], s38
        s_load_b128 s[76:79], s[22:23], s38
        s_load_b128 s[80:83], s[24:25], s38
        s_load_b128 s[84:87], s[26:27], s38
        s_load_b128 s[88:91], s[28:29], s38
        s_load_b128 s[92:95], s[30:31], s38
        s_load_b128 s[96:99], s[32:33], s38
        s_load_b128 s[100:103], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s40, v32 :: v_dual_fmac_f32 v81, s44, v32
        v_dual_fmac_f32 v82, s48, v32 :: v_dual_fmac_f32 v83, s52, v32
        v_dual_fmac_f32 v84, s56, v32 :: v_dual_fmac_f32 v85, s60, v32
        v_dual_fmac_f32 v86, s64, v32 :: v_dual_fmac_f32 v87, s68, v32
        v_dual_fmac_f32 v88, s40, v36 :: v_dual_fmac_f32 v89, s44, v36
        v_dual_fmac_f32 v90, s48, v36 :: v_dual_fmac_f32 v91, s52, v36
        v_dual_fmac_f32 v92, s56, v36 :: v_dual_fmac_f32 v93, s60, v36
        v_dual_fmac_f32 v94, s64, v36 :: v_dual_fmac_f32 v95, s68, v36
        v_dual_fmac_f32 v96, s40, v40 :: v_dual_fmac_f32 v97, s44, v40
        v_dual_fmac_f32 v98, s48, v40 :: v_dual_fmac_f32 v99, s52, v40
        v_dual_fmac_f32 v100, s56, v40 :: v_dual_fmac_f32 v101, s60, v40
        v_dual_fmac_f32 v102, s64, v40 :: v_dual_fmac_f32 v103, s68, v40
        v_dual_fmac_f32 v104, s40, v44 :: v_dual_fmac_f32 v105, s44, v44
        v_dual_fmac_f32 v106, s48, v44 :: v_dual_fmac_f32 v107, s52, v44
        v_dual_fmac_f32 v108, s56, v44 :: v_dual_fmac_f32 v109, s60, v44
        v_dual_fmac_f32 v110, s64, v44 :: v_dual_fmac_f32 v111, s68, v44
        v_dual_fmac_f32 v80, s41, v33 :: v_dual_fmac_f32 v81, s45, v33
        v_dual_fmac_f32 v82, s49, v33 :: v_dual_fmac_f32 v83, s53, v33
        v_dual_fmac_f32 v84, s57, v33 :: v_dual_fmac_f32 v85, s61, v33
        v_dual_fmac_f32 v86, s65, v33 :: v_dual_fmac_f32 v87, s69, v33
        v_dual_fmac_f32 v88, s41, v37 :: v_dual_fmac_f32 v89, s45, v37
        v_dual_fmac_f32 v90, s49, v37 :: v_dual_fmac_f32 v91, s53, v37
        v_dual_fmac_f32 v92, s57, v37 :: v_dual_fmac_f32 v93, s61, v37
        v_dual_fmac_f32 v94, s65, v37 :: v_dual_fmac_f32 v95, s69, v37
        v_dual_fmac_f32 v96, s41, v41 :: v_dual_fmac_f32 v97, s45, v41
        v_dual_fmac_f32 v98, s49, v41 :: v_dual_fmac_f32 v99, s53, v41
        v_dual_fmac_f32 v100, s57, v41 :: v_dual_fmac_f32 v101, s61, v41
        v_dual_fmac_f32 v102, s65, v41 :: v_dual_fmac_f32 v103, s69, v41
        v_dual_fmac_f32 v104, s41, v45 :: v_dual_fmac_f32 v105, s45, v45
        v_dual_fmac_f32 v106, s49, v45 :: v_dual_fmac_f32 v107, s53, v45
        v_dual_fmac_f32 v108, s57, v45 :: v_dual_fmac_f32 v109, s61, v45
        v_dual_fmac_f32 v110, s65, v45 :: v_dual_fmac_f32 v111, s69, v45
        v_dual_fmac_f32 v80, s42, v34 :: v_dual_fmac_f32 v81, s46, v34
        v_dual_fmac_f32 v82, s50, v34 :: v_dual_fmac_f32 v83, s54, v34
        v_dual_fmac_f32 v84, s58, v34 :: v_dual_fmac_f32 v85, s62, v34
        v_dual_fmac_f32 v86, s66, v34 :: v_dual_fmac_f32 v87, s70, v34
        v_dual_fmac_f32 v88, s42, v38 :: v_dual_fmac_f32 v89, s46, v38
        v_dual_fmac_f32 v90, s50, v38 :: v_dual_fmac_f32 v91, s54, v38
        v_dual_fmac_f32 v92, s58, v38 :: v_dual_fmac_f32 v93, s62, v38
        v_dual_fmac_f32 v94, s66, v38 :: v_dual_fmac_f32 v95, s70, v38
        v_dual_fmac_f32 v96, s42, v42 :: v_dual_fmac_f32 v97, s46, v42
        v_dual_fmac_f32 v98, s50, v42 :: v_dual_fmac_f32 v99, s54, v42
        v_dual_fmac_f32 v100, s58, v42 :: v_dual_fmac_f32 v101, s62, v42
        v_dual_fmac_f32 v102, s66, v42 :: v_dual_fmac_f32 v103, s70, v42
        v_dual_fmac_f32 v104, s42, v46 :: v_dual_fmac_f32 v105, s46, v46
        v_dual_fmac_f32 v106, s50, v46 :: v_dual_fmac_f32 v107, s54, v46
        v_dual_fmac_f32 v108, s58, v46 :: v_dual_fmac_f32 v109, s62, v46
        v_dual_fmac_f32 v110, s66, v46 :: v_dual_fmac_f32 v111, s70, v46
        v_dual_fmac_f32 v80, s43, v35 :: v_dual_fmac_f32 v81, s47, v35
        v_dual_fmac_f32 v82, s51, v35 :: v_dual_fmac_f32 v83, s55, v35
        v_dual_fmac_f32 v84, s59, v35 :: v_dual_fmac_f32 v85, s63, v35
        v_dual_fmac_f32 v86, s67, v35 :: v_dual_fmac_f32 v87, s71, v35
        v_dual_fmac_f32 v88, s43, v39 :: v_dual_fmac_f32 v89, s47, v39
        v_dual_fmac_f32 v90, s51, v39 :: v_dual_fmac_f32 v91, s55, v39
        v_dual_fmac_f32 v92, s59, v39 :: v_dual_fmac_f32 v93, s63, v39
        v_dual_fmac_f32 v94, s67, v39 :: v_dual_fmac_f32 v95, s71, v39
        v_dual_fmac_f32 v96, s43, v43 :: v_dual_fmac_f32 v97, s47, v43
        v_dual_fmac_f32 v98, s51, v43 :: v_dual_fmac_f32 v99, s55, v43
        v_dual_fmac_f32 v100, s59, v43 :: v_dual_fmac_f32 v101, s63, v43
        v_dual_fmac_f32 v102, s67, v43 :: v_dual_fmac_f32 v103, s71, v43
        v_dual_fmac_f32 v104, s43, v47 :: v_dual_fmac_f32 v105, s47, v47
        v_dual_fmac_f32 v106, s51, v47 :: v_dual_fmac_f32 v107, s55, v47
        v_dual_fmac_f32 v108, s59, v47 :: v_dual_fmac_f32 v109, s63, v47
        v_dual_fmac_f32 v110, s67, v47 :: v_dual_fmac_f32 v111, s71, v47
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[32:35], v2 offset:18496
        ds_load_b128 v[36:39], v2 offset:23104
        ds_load_b128 v[40:43], v2 offset:27712
        ds_load_b128 v[44:47], v2 offset:32320
        s_load_b128 s[40:43], s[20:21], s38
        s_load_b128 s[44:47], s[22:23], s38
        s_load_b128 s[48:51], s[24:25], s38
        s_load_b128 s[52:55], s[26:27], s38
        s_load_b128 s[56:59], s[28:29], s38
        s_load_b128 s[60:63], s[30:31], s38
        s_load_b128 s[64:67], s[32:33], s38
        s_load_b128 s[68:71], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s72, v48 :: v_dual_fmac_f32 v81, s76, v48
        v_dual_fmac_f32 v82, s80, v48 :: v_dual_fmac_f32 v83, s84, v48
        v_dual_fmac_f32 v84, s88, v48 :: v_dual_fmac_f32 v85, s92, v48
        v_dual_fmac_f32 v86, s96, v48 :: v_dual_fmac_f32 v87, s100, v48
        v_dual_fmac_f32 v88, s72, v52 :: v_dual_fmac_f32 v89, s76, v52
        v_dual_fmac_f32 v90, s80, v52 :: v_dual_fmac_f32 v91, s84, v52
        v_dual_fmac_f32 v92, s88, v52 :: v_dual_fmac_f32 v93, s92, v52
        v_dual_fmac_f32 v94, s96, v52 :: v_dual_fmac_f32 v95, s100, v52
        v_dual_fmac_f32 v96, s72, v56 :: v_dual_fmac_f32 v97, s76, v56
        v_dual_fmac_f32 v98, s80, v56 :: v_dual_fmac_f32 v99, s84, v56
        v_dual_fmac_f32 v100, s88, v56 :: v_dual_fmac_f32 v101, s92, v56
        v_dual_fmac_f32 v102, s96, v56 :: v_dual_fmac_f32 v103, s100, v56
        v_dual_fmac_f32 v104, s72, v60 :: v_dual_fmac_f32 v105, s76, v60
        v_dual_fmac_f32 v106, s80, v60 :: v_dual_fmac_f32 v107, s84, v60
        v_dual_fmac_f32 v108, s88, v60 :: v_dual_fmac_f32 v109, s92, v60
        v_dual_fmac_f32 v110, s96, v60 :: v_dual_fmac_f32 v111, s100, v60
        v_dual_fmac_f32 v80, s73, v49 :: v_dual_fmac_f32 v81, s77, v49
        v_dual_fmac_f32 v82, s81, v49 :: v_dual_fmac_f32 v83, s85, v49
        v_dual_fmac_f32 v84, s89, v49 :: v_dual_fmac_f32 v85, s93, v49
        v_dual_fmac_f32 v86, s97, v49 :: v_dual_fmac_f32 v87, s101, v49
        v_dual_fmac_f32 v88, s73, v53 :: v_dual_fmac_f32 v89, s77, v53
        v_dual_fmac_f32 v90, s81, v53 :: v_dual_fmac_f32 v91, s85, v53
        v_dual_fmac_f32 v92, s89, v53 :: v_dual_fmac_f32 v93, s93, v53
        v_dual_fmac_f32 v94, s97, v53 :: v_dual_fmac_f32 v95, s101, v53
        v_dual_fmac_f32 v96, s73, v57 :: v_dual_fmac_f32 v97, s77, v57
        v_dual_fmac_f32 v98, s81, v57 :: v_dual_fmac_f32 v99, s85, v57
        v_dual_fmac_f32 v100, s89, v57 :: v_dual_fmac_f32 v101, s93, v57
        v_dual_fmac_f32 v102, s97, v57 :: v_dual_fmac_f32 v103, s101, v57
        v_dual_fmac_f32 v104, s73, v61 :: v_dual_fmac_f32 v105, s77, v61
        v_dual_fmac_f32 v106, s81, v61 :: v_dual_fmac_f32 v107, s85, v61
        v_dual_fmac_f32 v108, s89, v61 :: v_dual_fmac_f32 v109, s93, v61
        v_dual_fmac_f32 v110, s97, v61 :: v_dual_fmac_f32 v111, s101, v61
        v_dual_fmac_f32 v80, s74, v50 :: v_dual_fmac_f32 v81, s78, v50
        v_dual_fmac_f32 v82, s82, v50 :: v_dual_fmac_f32 v83, s86, v50
        v_dual_fmac_f32 v84, s90, v50 :: v_dual_fmac_f32 v85, s94, v50
        v_dual_fmac_f32 v86, s98, v50 :: v_dual_fmac_f32 v87, s102, v50
        v_dual_fmac_f32 v88, s74, v54 :: v_dual_fmac_f32 v89, s78, v54
        v_dual_fmac_f32 v90, s82, v54 :: v_dual_fmac_f32 v91, s86, v54
        v_dual_fmac_f32 v92, s90, v54 :: v_dual_fmac_f32 v93, s94, v54
        v_dual_fmac_f32 v94, s98, v54 :: v_dual_fmac_f32 v95, s102, v54
        v_dual_fmac_f32 v96, s74, v58 :: v_dual_fmac_f32 v97, s78, v58
        v_dual_fmac_f32 v98, s82, v58 :: v_dual_fmac_f32 v99, s86, v58
        v_dual_fmac_f32 v100, s90, v58 :: v_dual_fmac_f32 v101, s94, v58
        v_dual_fmac_f32 v102, s98, v58 :: v_dual_fmac_f32 v103, s102, v58
        v_dual_fmac_f32 v104, s74, v62 :: v_dual_fmac_f32 v105, s78, v62
        v_dual_fmac_f32 v106, s82, v62 :: v_dual_fmac_f32 v107, s86, v62
        v_dual_fmac_f32 v108, s90, v62 :: v_dual_fmac_f32 v109, s94, v62
        v_dual_fmac_f32 v110, s98, v62 :: v_dual_fmac_f32 v111, s102, v62
        v_dual_fmac_f32 v80, s75, v51 :: v_dual_fmac_f32 v81, s79, v51
        v_dual_fmac_f32 v82, s83, v51 :: v_dual_fmac_f32 v83, s87, v51
        v_dual_fmac_f32 v84, s91, v51 :: v_dual_fmac_f32 v85, s95, v51
        v_dual_fmac_f32 v86, s99, v51 :: v_dual_fmac_f32 v87, s103, v51
        v_dual_fmac_f32 v88, s75, v55 :: v_dual_fmac_f32 v89, s79, v55
        v_dual_fmac_f32 v90, s83, v55 :: v_dual_fmac_f32 v91, s87, v55
        v_dual_fmac_f32 v92, s91, v55 :: v_dual_fmac_f32 v93, s95, v55
        v_dual_fmac_f32 v94, s99, v55 :: v_dual_fmac_f32 v95, s103, v55
        v_dual_fmac_f32 v96, s75, v59 :: v_dual_fmac_f32 v97, s79, v59
        v_dual_fmac_f32 v98, s83, v59 :: v_dual_fmac_f32 v99, s87, v59
        v_dual_fmac_f32 v100, s91, v59 :: v_dual_fmac_f32 v101, s95, v59
        v_dual_fmac_f32 v102, s99, v59 :: v_dual_fmac_f32 v103, s103, v59
        v_dual_fmac_f32 v104, s75, v63 :: v_dual_fmac_f32 v105, s79, v63
        v_dual_fmac_f32 v106, s83, v63 :: v_dual_fmac_f32 v107, s87, v63
        v_dual_fmac_f32 v108, s91, v63 :: v_dual_fmac_f32 v109, s95, v63
        v_dual_fmac_f32 v110, s99, v63 :: v_dual_fmac_f32 v111, s103, v63
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[48:51], v2 offset:18512
        ds_load_b128 v[52:55], v2 offset:23120
        ds_load_b128 v[56:59], v2 offset:27728
        ds_load_b128 v[60:63], v2 offset:32336
        s_load_b128 s[72:75], s[20:21], s38
        s_load_b128 s[76:79], s[22:23], s38
        s_load_b128 s[80:83], s[24:25], s38
        s_load_b128 s[84:87], s[26:27], s38
        s_load_b128 s[88:91], s[28:29], s38
        s_load_b128 s[92:95], s[30:31], s38
        s_load_b128 s[96:99], s[32:33], s38
        s_load_b128 s[100:103], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s40, v32 :: v_dual_fmac_f32 v81, s44, v32
        v_dual_fmac_f32 v82, s48, v32 :: v_dual_fmac_f32 v83, s52, v32
        v_dual_fmac_f32 v84, s56, v32 :: v_dual_fmac_f32 v85, s60, v32
        v_dual_fmac_f32 v86, s64, v32 :: v_dual_fmac_f32 v87, s68, v32
        v_dual_fmac_f32 v88, s40, v36 :: v_dual_fmac_f32 v89, s44, v36
        v_dual_fmac_f32 v90, s48, v36 :: v_dual_fmac_f32 v91, s52, v36
        v_dual_fmac_f32 v92, s56, v36 :: v_dual_fmac_f32 v93, s60, v36
        v_dual_fmac_f32 v94, s64, v36 :: v_dual_fmac_f32 v95, s68, v36
        v_dual_fmac_f32 v96, s40, v40 :: v_dual_fmac_f32 v97, s44, v40
        v_dual_fmac_f32 v98, s48, v40 :: v_dual_fmac_f32 v99, s52, v40
        v_dual_fmac_f32 v100, s56, v40 :: v_dual_fmac_f32 v101, s60, v40
        v_dual_fmac_f32 v102, s64, v40 :: v_dual_fmac_f32 v103, s68, v40
        v_dual_fmac_f32 v104, s40, v44 :: v_dual_fmac_f32 v105, s44, v44
        v_dual_fmac_f32 v106, s48, v44 :: v_dual_fmac_f32 v107, s52, v44
        v_dual_fmac_f32 v108, s56, v44 :: v_dual_fmac_f32 v109, s60, v44
        v_dual_fmac_f32 v110, s64, v44 :: v_dual_fmac_f32 v111, s68, v44
        v_dual_fmac_f32 v80, s41, v33 :: v_dual_fmac_f32 v81, s45, v33
        v_dual_fmac_f32 v82, s49, v33 :: v_dual_fmac_f32 v83, s53, v33
        v_dual_fmac_f32 v84, s57, v33 :: v_dual_fmac_f32 v85, s61, v33
        v_dual_fmac_f32 v86, s65, v33 :: v_dual_fmac_f32 v87, s69, v33
        v_dual_fmac_f32 v88, s41, v37 :: v_dual_fmac_f32 v89, s45, v37
        v_dual_fmac_f32 v90, s49, v37 :: v_dual_fmac_f32 v91, s53, v37
        v_dual_fmac_f32 v92, s57, v37 :: v_dual_fmac_f32 v93, s61, v37
        v_dual_fmac_f32 v94, s65, v37 :: v_dual_fmac_f32 v95, s69, v37
        v_dual_fmac_f32 v96, s41, v41 :: v_dual_fmac_f32 v97, s45, v41
        v_dual_fmac_f32 v98, s49, v41 :: v_dual_fmac_f32 v99, s53, v41
        v_dual_fmac_f32 v100, s57, v41 :: v_dual_fmac_f32 v101, s61, v41
        v_dual_fmac_f32 v102, s65, v41 :: v_dual_fmac_f32 v103, s69, v41
        v_dual_fmac_f32 v104, s41, v45 :: v_dual_fmac_f32 v105, s45, v45
        v_dual_fmac_f32 v106, s49, v45 :: v_dual_fmac_f32 v107, s53, v45
        v_dual_fmac_f32 v108, s57, v45 :: v_dual_fmac_f32 v109, s61, v45
        v_dual_fmac_f32 v110, s65, v45 :: v_dual_fmac_f32 v111, s69, v45
        v_dual_fmac_f32 v80, s42, v34 :: v_dual_fmac_f32 v81, s46, v34
        v_dual_fmac_f32 v82, s50, v34 :: v_dual_fmac_f32 v83, s54, v34
        v_dual_fmac_f32 v84, s58, v34 :: v_dual_fmac_f32 v85, s62, v34
        v_dual_fmac_f32 v86, s66, v34 :: v_dual_fmac_f32 v87, s70, v34
        v_dual_fmac_f32 v88, s42, v38 :: v_dual_fmac_f32 v89, s46, v38
        v_dual_fmac_f32 v90, s50, v38 :: v_dual_fmac_f32 v91, s54, v38
        v_dual_fmac_f32 v92, s58, v38 :: v_dual_fmac_f32 v93, s62, v38
        v_dual_fmac_f32 v94, s66, v38 :: v_dual_fmac_f32 v95, s70, v38
        v_dual_fmac_f32 v96, s42, v42 :: v_dual_fmac_f32 v97, s46, v42
        v_dual_fmac_f32 v98, s50, v42 :: v_dual_fmac_f32 v99, s54, v42
        v_dual_fmac_f32 v100, s58, v42 :: v_dual_fmac_f32 v101, s62, v42
        v_dual_fmac_f32 v102, s66, v42 :: v_dual_fmac_f32 v103, s70, v42
        v_dual_fmac_f32 v104, s42, v46 :: v_dual_fmac_f32 v105, s46, v46
        v_dual_fmac_f32 v106, s50, v46 :: v_dual_fmac_f32 v107, s54, v46
        v_dual_fmac_f32 v108, s58, v46 :: v_dual_fmac_f32 v109, s62, v46
        v_dual_fmac_f32 v110, s66, v46 :: v_dual_fmac_f32 v111, s70, v46
        v_dual_fmac_f32 v80, s43, v35 :: v_dual_fmac_f32 v81, s47, v35
        v_dual_fmac_f32 v82, s51, v35 :: v_dual_fmac_f32 v83, s55, v35
        v_dual_fmac_f32 v84, s59, v35 :: v_dual_fmac_f32 v85, s63, v35
        v_dual_fmac_f32 v86, s67, v35 :: v_dual_fmac_f32 v87, s71, v35
        v_dual_fmac_f32 v88, s43, v39 :: v_dual_fmac_f32 v89, s47, v39
        v_dual_fmac_f32 v90, s51, v39 :: v_dual_fmac_f32 v91, s55, v39
        v_dual_fmac_f32 v92, s59, v39 :: v_dual_fmac_f32 v93, s63, v39
        v_dual_fmac_f32 v94, s67, v39 :: v_dual_fmac_f32 v95, s71, v39
        v_dual_fmac_f32 v96, s43, v43 :: v_dual_fmac_f32 v97, s47, v43
        v_dual_fmac_f32 v98, s51, v43 :: v_dual_fmac_f32 v99, s55, v43
        v_dual_fmac_f32 v100, s59, v43 :: v_dual_fmac_f32 v101, s63, v43
        v_dual_fmac_f32 v102, s67, v43 :: v_dual_fmac_f32 v103, s71, v43
        v_dual_fmac_f32 v104, s43, v47 :: v_dual_fmac_f32 v105, s47, v47
        v_dual_fmac_f32 v106, s51, v47 :: v_dual_fmac_f32 v107, s55, v47
        v_dual_fmac_f32 v108, s59, v47 :: v_dual_fmac_f32 v109, s63, v47
        v_dual_fmac_f32 v110, s67, v47 :: v_dual_fmac_f32 v111, s71, v47
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[32:35], v2 offset:18528
        ds_load_b128 v[36:39], v2 offset:23136
        ds_load_b128 v[40:43], v2 offset:27744
        ds_load_b128 v[44:47], v2 offset:32352
        s_load_b128 s[40:43], s[20:21], s38
        s_load_b128 s[44:47], s[22:23], s38
        s_load_b128 s[48:51], s[24:25], s38
        s_load_b128 s[52:55], s[26:27], s38
        s_load_b128 s[56:59], s[28:29], s38
        s_load_b128 s[60:63], s[30:31], s38
        s_load_b128 s[64:67], s[32:33], s38
        s_load_b128 s[68:71], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s72, v48 :: v_dual_fmac_f32 v81, s76, v48
        v_dual_fmac_f32 v82, s80, v48 :: v_dual_fmac_f32 v83, s84, v48
        v_dual_fmac_f32 v84, s88, v48 :: v_dual_fmac_f32 v85, s92, v48
        v_dual_fmac_f32 v86, s96, v48 :: v_dual_fmac_f32 v87, s100, v48
        v_dual_fmac_f32 v88, s72, v52 :: v_dual_fmac_f32 v89, s76, v52
        v_dual_fmac_f32 v90, s80, v52 :: v_dual_fmac_f32 v91, s84, v52
        v_dual_fmac_f32 v92, s88, v52 :: v_dual_fmac_f32 v93, s92, v52
        v_dual_fmac_f32 v94, s96, v52 :: v_dual_fmac_f32 v95, s100, v52
        v_dual_fmac_f32 v96, s72, v56 :: v_dual_fmac_f32 v97, s76, v56
        v_dual_fmac_f32 v98, s80, v56 :: v_dual_fmac_f32 v99, s84, v56
        v_dual_fmac_f32 v100, s88, v56 :: v_dual_fmac_f32 v101, s92, v56
        v_dual_fmac_f32 v102, s96, v56 :: v_dual_fmac_f32 v103, s100, v56
        v_dual_fmac_f32 v104, s72, v60 :: v_dual_fmac_f32 v105, s76, v60
        v_dual_fmac_f32 v106, s80, v60 :: v_dual_fmac_f32 v107, s84, v60
        v_dual_fmac_f32 v108, s88, v60 :: v_dual_fmac_f32 v109, s92, v60
        v_dual_fmac_f32 v110, s96, v60 :: v_dual_fmac_f32 v111, s100, v60
        v_dual_fmac_f32 v80, s73, v49 :: v_dual_fmac_f32 v81, s77, v49
        v_dual_fmac_f32 v82, s81, v49 :: v_dual_fmac_f32 v83, s85, v49
        v_dual_fmac_f32 v84, s89, v49 :: v_dual_fmac_f32 v85, s93, v49
        v_dual_fmac_f32 v86, s97, v49 :: v_dual_fmac_f32 v87, s101, v49
        v_dual_fmac_f32 v88, s73, v53 :: v_dual_fmac_f32 v89, s77, v53
        v_dual_fmac_f32 v90, s81, v53 :: v_dual_fmac_f32 v91, s85, v53
        v_dual_fmac_f32 v92, s89, v53 :: v_dual_fmac_f32 v93, s93, v53
        v_dual_fmac_f32 v94, s97, v53 :: v_dual_fmac_f32 v95, s101, v53
        v_dual_fmac_f32 v96, s73, v57 :: v_dual_fmac_f32 v97, s77, v57
        v_dual_fmac_f32 v98, s81, v57 :: v_dual_fmac_f32 v99, s85, v57
        v_dual_fmac_f32 v100, s89, v57 :: v_dual_fmac_f32 v101, s93, v57
        v_dual_fmac_f32 v102, s97, v57 :: v_dual_fmac_f32 v103, s101, v57
        v_dual_fmac_f32 v104, s73, v61 :: v_dual_fmac_f32 v105, s77, v61
        v_dual_fmac_f32 v106, s81, v61 :: v_dual_fmac_f32 v107, s85, v61
        v_dual_fmac_f32 v108, s89, v61 :: v_dual_fmac_f32 v109, s93, v61
        v_dual_fmac_f32 v110, s97, v61 :: v_dual_fmac_f32 v111, s101, v61
        v_dual_fmac_f32 v80, s74, v50 :: v_dual_fmac_f32 v81, s78, v50
        v_dual_fmac_f32 v82, s82, v50 :: v_dual_fmac_f32 v83, s86, v50
        v_dual_fmac_f32 v84, s90, v50 :: v_dual_fmac_f32 v85, s94, v50
        v_dual_fmac_f32 v86, s98, v50 :: v_dual_fmac_f32 v87, s102, v50
        v_dual_fmac_f32 v88, s74, v54 :: v_dual_fmac_f32 v89, s78, v54
        v_dual_fmac_f32 v90, s82, v54 :: v_dual_fmac_f32 v91, s86, v54
        v_dual_fmac_f32 v92, s90, v54 :: v_dual_fmac_f32 v93, s94, v54
        v_dual_fmac_f32 v94, s98, v54 :: v_dual_fmac_f32 v95, s102, v54
        v_dual_fmac_f32 v96, s74, v58 :: v_dual_fmac_f32 v97, s78, v58
        v_dual_fmac_f32 v98, s82, v58 :: v_dual_fmac_f32 v99, s86, v58
        v_dual_fmac_f32 v100, s90, v58 :: v_dual_fmac_f32 v101, s94, v58
        v_dual_fmac_f32 v102, s98, v58 :: v_dual_fmac_f32 v103, s102, v58
        v_dual_fmac_f32 v104, s74, v62 :: v_dual_fmac_f32 v105, s78, v62
        v_dual_fmac_f32 v106, s82, v62 :: v_dual_fmac_f32 v107, s86, v62
        v_dual_fmac_f32 v108, s90, v62 :: v_dual_fmac_f32 v109, s94, v62
        v_dual_fmac_f32 v110, s98, v62 :: v_dual_fmac_f32 v111, s102, v62
        v_dual_fmac_f32 v80, s75, v51 :: v_dual_fmac_f32 v81, s79, v51
        v_dual_fmac_f32 v82, s83, v51 :: v_dual_fmac_f32 v83, s87, v51
        v_dual_fmac_f32 v84, s91, v51 :: v_dual_fmac_f32 v85, s95, v51
        v_dual_fmac_f32 v86, s99, v51 :: v_dual_fmac_f32 v87, s103, v51
        v_dual_fmac_f32 v88, s75, v55 :: v_dual_fmac_f32 v89, s79, v55
        v_dual_fmac_f32 v90, s83, v55 :: v_dual_fmac_f32 v91, s87, v55
        v_dual_fmac_f32 v92, s91, v55 :: v_dual_fmac_f32 v93, s95, v55
        v_dual_fmac_f32 v94, s99, v55 :: v_dual_fmac_f32 v95, s103, v55
        v_dual_fmac_f32 v96, s75, v59 :: v_dual_fmac_f32 v97, s79, v59
        v_dual_fmac_f32 v98, s83, v59 :: v_dual_fmac_f32 v99, s87, v59
        v_dual_fmac_f32 v100, s91, v59 :: v_dual_fmac_f32 v101, s95, v59
        v_dual_fmac_f32 v102, s99, v59 :: v_dual_fmac_f32 v103, s103, v59
        v_dual_fmac_f32 v104, s75, v63 :: v_dual_fmac_f32 v105, s79, v63
        v_dual_fmac_f32 v106, s83, v63 :: v_dual_fmac_f32 v107, s87, v63
        v_dual_fmac_f32 v108, s91, v63 :: v_dual_fmac_f32 v109, s95, v63
        v_dual_fmac_f32 v110, s99, v63 :: v_dual_fmac_f32 v111, s103, v63
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        ds_load_b128 v[48:51], v2 offset:18544
        ds_load_b128 v[52:55], v2 offset:23152
        ds_load_b128 v[56:59], v2 offset:27760
        ds_load_b128 v[60:63], v2 offset:32368
        s_load_b128 s[72:75], s[20:21], s38
        s_load_b128 s[76:79], s[22:23], s38
        s_load_b128 s[80:83], s[24:25], s38
        s_load_b128 s[84:87], s[26:27], s38
        s_load_b128 s[88:91], s[28:29], s38
        s_load_b128 s[92:95], s[30:31], s38
        s_load_b128 s[96:99], s[32:33], s38
        s_load_b128 s[100:103], s[34:35], s38
        s_add_u32 s38, s38, 16
        v_dual_fmac_f32 v80, s40, v32 :: v_dual_fmac_f32 v81, s44, v32
        v_dual_fmac_f32 v82, s48, v32 :: v_dual_fmac_f32 v83, s52, v32
        v_dual_fmac_f32 v84, s56, v32 :: v_dual_fmac_f32 v85, s60, v32
        v_dual_fmac_f32 v86, s64, v32 :: v_dual_fmac_f32 v87, s68, v32
        v_dual_fmac_f32 v88, s40, v36 :: v_dual_fmac_f32 v89, s44, v36
        v_dual_fmac_f32 v90, s48, v36 :: v_dual_fmac_f32 v91, s52, v36
        v_dual_fmac_f32 v92, s56, v36 :: v_dual_fmac_f32 v93, s60, v36
        v_dual_fmac_f32 v94, s64, v36 :: v_dual_fmac_f32 v95, s68, v36
        v_dual_fmac_f32 v96, s40, v40 :: v_dual_fmac_f32 v97, s44, v40
        v_dual_fmac_f32 v98, s48, v40 :: v_dual_fmac_f32 v99, s52, v40
        v_dual_fmac_f32 v100, s56, v40 :: v_dual_fmac_f32 v101, s60, v40
        v_dual_fmac_f32 v102, s64, v40 :: v_dual_fmac_f32 v103, s68, v40
        v_dual_fmac_f32 v104, s40, v44 :: v_dual_fmac_f32 v105, s44, v44
        v_dual_fmac_f32 v106, s48, v44 :: v_dual_fmac_f32 v107, s52, v44
        v_dual_fmac_f32 v108, s56, v44 :: v_dual_fmac_f32 v109, s60, v44
        v_dual_fmac_f32 v110, s64, v44 :: v_dual_fmac_f32 v111, s68, v44
        v_dual_fmac_f32 v80, s41, v33 :: v_dual_fmac_f32 v81, s45, v33
        v_dual_fmac_f32 v82, s49, v33 :: v_dual_fmac_f32 v83, s53, v33
        v_dual_fmac_f32 v84, s57, v33 :: v_dual_fmac_f32 v85, s61, v33
        v_dual_fmac_f32 v86, s65, v33 :: v_dual_fmac_f32 v87, s69, v33
        v_dual_fmac_f32 v88, s41, v37 :: v_dual_fmac_f32 v89, s45, v37
        v_dual_fmac_f32 v90, s49, v37 :: v_dual_fmac_f32 v91, s53, v37
        v_dual_fmac_f32 v92, s57, v37 :: v_dual_fmac_f32 v93, s61, v37
        v_dual_fmac_f32 v94, s65, v37 :: v_dual_fmac_f32 v95, s69, v37
        v_dual_fmac_f32 v96, s41, v41 :: v_dual_fmac_f32 v97, s45, v41
        v_dual_fmac_f32 v98, s49, v41 :: v_dual_fmac_f32 v99, s53, v41
        v_dual_fmac_f32 v100, s57, v41 :: v_dual_fmac_f32 v101, s61, v41
        v_dual_fmac_f32 v102, s65, v41 :: v_dual_fmac_f32 v103, s69, v41
        v_dual_fmac_f32 v104, s41, v45 :: v_dual_fmac_f32 v105, s45, v45
        v_dual_fmac_f32 v106, s49, v45 :: v_dual_fmac_f32 v107, s53, v45
        v_dual_fmac_f32 v108, s57, v45 :: v_dual_fmac_f32 v109, s61, v45
        v_dual_fmac_f32 v110, s65, v45 :: v_dual_fmac_f32 v111, s69, v45
        v_dual_fmac_f32 v80, s42, v34 :: v_dual_fmac_f32 v81, s46, v34
        v_dual_fmac_f32 v82, s50, v34 :: v_dual_fmac_f32 v83, s54, v34
        v_dual_fmac_f32 v84, s58, v34 :: v_dual_fmac_f32 v85, s62, v34
        v_dual_fmac_f32 v86, s66, v34 :: v_dual_fmac_f32 v87, s70, v34
        v_dual_fmac_f32 v88, s42, v38 :: v_dual_fmac_f32 v89, s46, v38
        v_dual_fmac_f32 v90, s50, v38 :: v_dual_fmac_f32 v91, s54, v38
        v_dual_fmac_f32 v92, s58, v38 :: v_dual_fmac_f32 v93, s62, v38
        v_dual_fmac_f32 v94, s66, v38 :: v_dual_fmac_f32 v95, s70, v38
        v_dual_fmac_f32 v96, s42, v42 :: v_dual_fmac_f32 v97, s46, v42
        v_dual_fmac_f32 v98, s50, v42 :: v_dual_fmac_f32 v99, s54, v42
        v_dual_fmac_f32 v100, s58, v42 :: v_dual_fmac_f32 v101, s62, v42
        v_dual_fmac_f32 v102, s66, v42 :: v_dual_fmac_f32 v103, s70, v42
        v_dual_fmac_f32 v104, s42, v46 :: v_dual_fmac_f32 v105, s46, v46
        v_dual_fmac_f32 v106, s50, v46 :: v_dual_fmac_f32 v107, s54, v46
        v_dual_fmac_f32 v108, s58, v46 :: v_dual_fmac_f32 v109, s62, v46
        v_dual_fmac_f32 v110, s66, v46 :: v_dual_fmac_f32 v111, s70, v46
        v_dual_fmac_f32 v80, s43, v35 :: v_dual_fmac_f32 v81, s47, v35
        v_dual_fmac_f32 v82, s51, v35 :: v_dual_fmac_f32 v83, s55, v35
        v_dual_fmac_f32 v84, s59, v35 :: v_dual_fmac_f32 v85, s63, v35
        v_dual_fmac_f32 v86, s67, v35 :: v_dual_fmac_f32 v87, s71, v35
        v_dual_fmac_f32 v88, s43, v39 :: v_dual_fmac_f32 v89, s47, v39
        v_dual_fmac_f32 v90, s51, v39 :: v_dual_fmac_f32 v91, s55, v39
        v_dual_fmac_f32 v92, s59, v39 :: v_dual_fmac_f32 v93, s63, v39
        v_dual_fmac_f32 v94, s67, v39 :: v_dual_fmac_f32 v95, s71, v39
        v_dual_fmac_f32 v96, s43, v43 :: v_dual_fmac_f32 v97, s47, v43
        v_dual_fmac_f32 v98, s51, v43 :: v_dual_fmac_f32 v99, s55, v43
        v_dual_fmac_f32 v100, s59, v43 :: v_dual_fmac_f32 v101, s63, v43
        v_dual_fmac_f32 v102, s67, v43 :: v_dual_fmac_f32 v103, s71, v43
        v_dual_fmac_f32 v104, s43, v47 :: v_dual_fmac_f32 v105, s47, v47
        v_dual_fmac_f32 v106, s51, v47 :: v_dual_fmac_f32 v107, s55, v47
        v_dual_fmac_f32 v108, s59, v47 :: v_dual_fmac_f32 v109, s63, v47
        v_dual_fmac_f32 v110, s67, v47 :: v_dual_fmac_f32 v111, s71, v47
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_dual_fmac_f32 v80, s72, v48 :: v_dual_fmac_f32 v81, s76, v48
        v_dual_fmac_f32 v82, s80, v48 :: v_dual_fmac_f32 v83, s84, v48
        v_dual_fmac_f32 v84, s88, v48 :: v_dual_fmac_f32 v85, s92, v48
        v_dual_fmac_f32 v86, s96, v48 :: v_dual_fmac_f32 v87, s100, v48
        v_dual_fmac_f32 v88, s72, v52 :: v_dual_fmac_f32 v89, s76, v52
        v_dual_fmac_f32 v90, s80, v52 :: v_dual_fmac_f32 v91, s84, v52
        v_dual_fmac_f32 v92, s88, v52 :: v_dual_fmac_f32 v93, s92, v52
        v_dual_fmac_f32 v94, s96, v52 :: v_dual_fmac_f32 v95, s100, v52
        v_dual_fmac_f32 v96, s72, v56 :: v_dual_fmac_f32 v97, s76, v56
        v_dual_fmac_f32 v98, s80, v56 :: v_dual_fmac_f32 v99, s84, v56
        v_dual_fmac_f32 v100, s88, v56 :: v_dual_fmac_f32 v101, s92, v56
        v_dual_fmac_f32 v102, s96, v56 :: v_dual_fmac_f32 v103, s100, v56
        v_dual_fmac_f32 v104, s72, v60 :: v_dual_fmac_f32 v105, s76, v60
        v_dual_fmac_f32 v106, s80, v60 :: v_dual_fmac_f32 v107, s84, v60
        v_dual_fmac_f32 v108, s88, v60 :: v_dual_fmac_f32 v109, s92, v60
        v_dual_fmac_f32 v110, s96, v60 :: v_dual_fmac_f32 v111, s100, v60
        v_dual_fmac_f32 v80, s73, v49 :: v_dual_fmac_f32 v81, s77, v49
        v_dual_fmac_f32 v82, s81, v49 :: v_dual_fmac_f32 v83, s85, v49
        v_dual_fmac_f32 v84, s89, v49 :: v_dual_fmac_f32 v85, s93, v49
        v_dual_fmac_f32 v86, s97, v49 :: v_dual_fmac_f32 v87, s101, v49
        v_dual_fmac_f32 v88, s73, v53 :: v_dual_fmac_f32 v89, s77, v53
        v_dual_fmac_f32 v90, s81, v53 :: v_dual_fmac_f32 v91, s85, v53
        v_dual_fmac_f32 v92, s89, v53 :: v_dual_fmac_f32 v93, s93, v53
        v_dual_fmac_f32 v94, s97, v53 :: v_dual_fmac_f32 v95, s101, v53
        v_dual_fmac_f32 v96, s73, v57 :: v_dual_fmac_f32 v97, s77, v57
        v_dual_fmac_f32 v98, s81, v57 :: v_dual_fmac_f32 v99, s85, v57
        v_dual_fmac_f32 v100, s89, v57 :: v_dual_fmac_f32 v101, s93, v57
        v_dual_fmac_f32 v102, s97, v57 :: v_dual_fmac_f32 v103, s101, v57
        v_dual_fmac_f32 v104, s73, v61 :: v_dual_fmac_f32 v105, s77, v61
        v_dual_fmac_f32 v106, s81, v61 :: v_dual_fmac_f32 v107, s85, v61
        v_dual_fmac_f32 v108, s89, v61 :: v_dual_fmac_f32 v109, s93, v61
        v_dual_fmac_f32 v110, s97, v61 :: v_dual_fmac_f32 v111, s101, v61
        v_dual_fmac_f32 v80, s74, v50 :: v_dual_fmac_f32 v81, s78, v50
        v_dual_fmac_f32 v82, s82, v50 :: v_dual_fmac_f32 v83, s86, v50
        v_dual_fmac_f32 v84, s90, v50 :: v_dual_fmac_f32 v85, s94, v50
        v_dual_fmac_f32 v86, s98, v50 :: v_dual_fmac_f32 v87, s102, v50
        v_dual_fmac_f32 v88, s74, v54 :: v_dual_fmac_f32 v89, s78, v54
        v_dual_fmac_f32 v90, s82, v54 :: v_dual_fmac_f32 v91, s86, v54
        v_dual_fmac_f32 v92, s90, v54 :: v_dual_fmac_f32 v93, s94, v54
        v_dual_fmac_f32 v94, s98, v54 :: v_dual_fmac_f32 v95, s102, v54
        v_dual_fmac_f32 v96, s74, v58 :: v_dual_fmac_f32 v97, s78, v58
        v_dual_fmac_f32 v98, s82, v58 :: v_dual_fmac_f32 v99, s86, v58
        v_dual_fmac_f32 v100, s90, v58 :: v_dual_fmac_f32 v101, s94, v58
        v_dual_fmac_f32 v102, s98, v58 :: v_dual_fmac_f32 v103, s102, v58
        v_dual_fmac_f32 v104, s74, v62 :: v_dual_fmac_f32 v105, s78, v62
        v_dual_fmac_f32 v106, s82, v62 :: v_dual_fmac_f32 v107, s86, v62
        v_dual_fmac_f32 v108, s90, v62 :: v_dual_fmac_f32 v109, s94, v62
        v_dual_fmac_f32 v110, s98, v62 :: v_dual_fmac_f32 v111, s102, v62
        v_dual_fmac_f32 v80, s75, v51 :: v_dual_fmac_f32 v81, s79, v51
        v_dual_fmac_f32 v82, s83, v51 :: v_dual_fmac_f32 v83, s87, v51
        v_dual_fmac_f32 v84, s91, v51 :: v_dual_fmac_f32 v85, s95, v51
        v_dual_fmac_f32 v86, s99, v51 :: v_dual_fmac_f32 v87, s103, v51
        v_dual_fmac_f32 v88, s75, v55 :: v_dual_fmac_f32 v89, s79, v55
        v_dual_fmac_f32 v90, s83, v55 :: v_dual_fmac_f32 v91, s87, v55
        v_dual_fmac_f32 v92, s91, v55 :: v_dual_fmac_f32 v93, s95, v55
        v_dual_fmac_f32 v94, s99, v55 :: v_dual_fmac_f32 v95, s103, v55
        v_dual_fmac_f32 v96, s75, v59 :: v_dual_fmac_f32 v97, s79, v59
        v_dual_fmac_f32 v98, s83, v59 :: v_dual_fmac_f32 v99, s87, v59
        v_dual_fmac_f32 v100, s91, v59 :: v_dual_fmac_f32 v101, s95, v59
        v_dual_fmac_f32 v102, s99, v59 :: v_dual_fmac_f32 v103, s103, v59
        v_dual_fmac_f32 v104, s75, v63 :: v_dual_fmac_f32 v105, s79, v63
        v_dual_fmac_f32 v106, s83, v63 :: v_dual_fmac_f32 v107, s87, v63
        v_dual_fmac_f32 v108, s91, v63 :: v_dual_fmac_f32 v109, s95, v63
        v_dual_fmac_f32 v110, s99, v63 :: v_dual_fmac_f32 v111, s103, v63
        // the epilogue: the bias of the wave's outputs in s[40:47]
        s_lshl_b32 s3, s37, 2
        s_load_b256 s[40:47], s[10:11], s3
        s_wait_kmcnt 0x0
        s_cmp_lg_u64 s[12:13], 0
        s_cbranch_scc1 .Lresidual
        s_cmp_lg_u32 s15, 0
        s_cbranch_scc1 .Lgelu_tokens
        // token 0: t = t0 + lane + 0
        v_add_nc_u32 v7, 0, v1
        v_cmp_gt_u32 vcc_lo, s16, v7
        s_and_saveexec_b32 s105, vcc_lo
        s_cbranch_execz .Lskip_plain_0
        // v24 = (t ldc + o0) 4
        v_mul_lo_u32 v24, v7, s14
        v_add_nc_u32 v24, s37, v24
        v_lshlrev_b32 v24, 2, v24
        v_add_f32_e64 v112, v80, s40
        v_add_f32_e64 v113, v81, s41
        v_add_f32_e64 v114, v82, s42
        v_add_f32_e64 v115, v83, s43
        v_add_f32_e64 v116, v84, s44
        v_add_f32_e64 v117, v85, s45
        v_add_f32_e64 v118, v86, s46
        v_add_f32_e64 v119, v87, s47
        global_store_b128 v24, v[112:115], s[4:5]
        global_store_b128 v24, v[116:119], s[4:5] offset:16
.Lskip_plain_0:
        s_mov_b32 exec_lo, s104
        // token 1: t = t0 + lane + 32
        v_add_nc_u32 v7, 32, v1
        v_cmp_gt_u32 vcc_lo, s16, v7
        s_and_saveexec_b32 s105, vcc_lo
        s_cbranch_execz .Lskip_plain_1
        // v24 = (t ldc + o0) 4
        v_mul_lo_u32 v24, v7, s14
        v_add_nc_u32 v24, s37, v24
        v_lshlrev_b32 v24, 2, v24
        v_add_f32_e64 v112, v88, s40
        v_add_f32_e64 v113, v89, s41
        v_add_f32_e64 v114, v90, s42
        v_add_f32_e64 v115, v91, s43
        v_add_f32_e64 v116, v92, s44
        v_add_f32_e64 v117, v93, s45
        v_add_f32_e64 v118, v94, s46
        v_add_f32_e64 v119, v95, s47
        global_store_b128 v24, v[112:115], s[4:5]
        global_store_b128 v24, v[116:119], s[4:5] offset:16
.Lskip_plain_1:
        s_mov_b32 exec_lo, s104
        // token 2: t = t0 + lane + 64
        v_add_nc_u32 v7, 64, v1
        v_cmp_gt_u32 vcc_lo, s16, v7
        s_and_saveexec_b32 s105, vcc_lo
        s_cbranch_execz .Lskip_plain_2
        // v24 = (t ldc + o0) 4
        v_mul_lo_u32 v24, v7, s14
        v_add_nc_u32 v24, s37, v24
        v_lshlrev_b32 v24, 2, v24
        v_add_f32_e64 v112, v96, s40
        v_add_f32_e64 v113, v97, s41
        v_add_f32_e64 v114, v98, s42
        v_add_f32_e64 v115, v99, s43
        v_add_f32_e64 v116, v100, s44
        v_add_f32_e64 v117, v101, s45
        v_add_f32_e64 v118, v102, s46
        v_add_f32_e64 v119, v103, s47
        global_store_b128 v24, v[112:115], s[4:5]
        global_store_b128 v24, v[116:119], s[4:5] offset:16
.Lskip_plain_2:
        s_mov_b32 exec_lo, s104
        // token 3: t = t0 + lane + 96
        v_add_nc_u32 v7, 96, v1
        v_cmp_gt_u32 vcc_lo, s16, v7
        s_and_saveexec_b32 s105, vcc_lo
        s_cbranch_execz .Lskip_plain_3
        // v24 = (t ldc + o0) 4
        v_mul_lo_u32 v24, v7, s14
        v_add_nc_u32 v24, s37, v24
        v_lshlrev_b32 v24, 2, v24
        v_add_f32_e64 v112, v104, s40
        v_add_f32_e64 v113, v105, s41
        v_add_f32_e64 v114, v106, s42
        v_add_f32_e64 v115, v107, s43
        v_add_f32_e64 v116, v108, s44
        v_add_f32_e64 v117, v109, s45
        v_add_f32_e64 v118, v110, s46
        v_add_f32_e64 v119, v111, s47
        global_store_b128 v24, v[112:115], s[4:5]
        global_store_b128 v24, v[116:119], s[4:5] offset:16
.Lskip_plain_3:
        s_mov_b32 exec_lo, s104
        s_endpgm
.Lresidual:
        // token 0: t = t0 + lane + 0
        v_add_nc_u32 v7, 0, v1
        v_cmp_gt_u32 vcc_lo, s16, v7
        s_and_saveexec_b32 s105, vcc_lo
        s_cbranch_execz .Lskip_residual_0
        // v24 = (t ldc + o0) 4
        v_mul_lo_u32 v24, v7, s14
        v_add_nc_u32 v24, s37, v24
        v_lshlrev_b32 v24, 2, v24
        global_load_b128 v[120:123], v24, s[12:13]
        global_load_b128 v[124:127], v24, s[12:13] offset:16
        v_add_f32_e64 v112, v80, s40
        v_add_f32_e64 v113, v81, s41
        v_add_f32_e64 v114, v82, s42
        v_add_f32_e64 v115, v83, s43
        v_add_f32_e64 v116, v84, s44
        v_add_f32_e64 v117, v85, s45
        v_add_f32_e64 v118, v86, s46
        v_add_f32_e64 v119, v87, s47
        s_wait_loadcnt 0x0
        v_add_f32 v112, v112, v120
        v_add_f32 v113, v113, v121
        v_add_f32 v114, v114, v122
        v_add_f32 v115, v115, v123
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        global_store_b128 v24, v[112:115], s[4:5]
        global_store_b128 v24, v[116:119], s[4:5] offset:16
.Lskip_residual_0:
        s_mov_b32 exec_lo, s104
        // token 1: t = t0 + lane + 32
        v_add_nc_u32 v7, 32, v1
        v_cmp_gt_u32 vcc_lo, s16, v7
        s_and_saveexec_b32 s105, vcc_lo
        s_cbranch_execz .Lskip_residual_1
        // v24 = (t ldc + o0) 4
        v_mul_lo_u32 v24, v7, s14
        v_add_nc_u32 v24, s37, v24
        v_lshlrev_b32 v24, 2, v24
        global_load_b128 v[120:123], v24, s[12:13]
        global_load_b128 v[124:127], v24, s[12:13] offset:16
        v_add_f32_e64 v112, v88, s40
        v_add_f32_e64 v113, v89, s41
        v_add_f32_e64 v114, v90, s42
        v_add_f32_e64 v115, v91, s43
        v_add_f32_e64 v116, v92, s44
        v_add_f32_e64 v117, v93, s45
        v_add_f32_e64 v118, v94, s46
        v_add_f32_e64 v119, v95, s47
        s_wait_loadcnt 0x0
        v_add_f32 v112, v112, v120
        v_add_f32 v113, v113, v121
        v_add_f32 v114, v114, v122
        v_add_f32 v115, v115, v123
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        global_store_b128 v24, v[112:115], s[4:5]
        global_store_b128 v24, v[116:119], s[4:5] offset:16
.Lskip_residual_1:
        s_mov_b32 exec_lo, s104
        // token 2: t = t0 + lane + 64
        v_add_nc_u32 v7, 64, v1
        v_cmp_gt_u32 vcc_lo, s16, v7
        s_and_saveexec_b32 s105, vcc_lo
        s_cbranch_execz .Lskip_residual_2
        // v24 = (t ldc + o0) 4
        v_mul_lo_u32 v24, v7, s14
        v_add_nc_u32 v24, s37, v24
        v_lshlrev_b32 v24, 2, v24
        global_load_b128 v[120:123], v24, s[12:13]
        global_load_b128 v[124:127], v24, s[12:13] offset:16
        v_add_f32_e64 v112, v96, s40
        v_add_f32_e64 v113, v97, s41
        v_add_f32_e64 v114, v98, s42
        v_add_f32_e64 v115, v99, s43
        v_add_f32_e64 v116, v100, s44
        v_add_f32_e64 v117, v101, s45
        v_add_f32_e64 v118, v102, s46
        v_add_f32_e64 v119, v103, s47
        s_wait_loadcnt 0x0
        v_add_f32 v112, v112, v120
        v_add_f32 v113, v113, v121
        v_add_f32 v114, v114, v122
        v_add_f32 v115, v115, v123
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        global_store_b128 v24, v[112:115], s[4:5]
        global_store_b128 v24, v[116:119], s[4:5] offset:16
.Lskip_residual_2:
        s_mov_b32 exec_lo, s104
        // token 3: t = t0 + lane + 96
        v_add_nc_u32 v7, 96, v1
        v_cmp_gt_u32 vcc_lo, s16, v7
        s_and_saveexec_b32 s105, vcc_lo
        s_cbranch_execz .Lskip_residual_3
        // v24 = (t ldc + o0) 4
        v_mul_lo_u32 v24, v7, s14
        v_add_nc_u32 v24, s37, v24
        v_lshlrev_b32 v24, 2, v24
        global_load_b128 v[120:123], v24, s[12:13]
        global_load_b128 v[124:127], v24, s[12:13] offset:16
        v_add_f32_e64 v112, v104, s40
        v_add_f32_e64 v113, v105, s41
        v_add_f32_e64 v114, v106, s42
        v_add_f32_e64 v115, v107, s43
        v_add_f32_e64 v116, v108, s44
        v_add_f32_e64 v117, v109, s45
        v_add_f32_e64 v118, v110, s46
        v_add_f32_e64 v119, v111, s47
        s_wait_loadcnt 0x0
        v_add_f32 v112, v112, v120
        v_add_f32 v113, v113, v121
        v_add_f32 v114, v114, v122
        v_add_f32 v115, v115, v123
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        global_store_b128 v24, v[112:115], s[4:5]
        global_store_b128 v24, v[116:119], s[4:5] offset:16
.Lskip_residual_3:
        s_mov_b32 exec_lo, s104
        s_endpgm
.Lgelu_tokens:
        // token 0: t = t0 + lane + 0
        v_add_nc_u32 v7, 0, v1
        v_cmp_gt_u32 vcc_lo, s16, v7
        s_and_saveexec_b32 s105, vcc_lo
        s_cbranch_execz .Lskip_gelu_0
        // v24 = (t ldc + o0) 4
        v_mul_lo_u32 v24, v7, s14
        v_add_nc_u32 v24, s37, v24
        v_lshlrev_b32 v24, 2, v24
        v_add_f32_e64 v112, v80, s40
        v_add_f32_e64 v113, v81, s41
        v_add_f32_e64 v114, v82, s42
        v_add_f32_e64 v115, v83, s43
        v_add_f32_e64 v116, v84, s44
        v_add_f32_e64 v117, v85, s45
        v_add_f32_e64 v118, v86, s46
        v_add_f32_e64 v119, v87, s47
        s_call_b64 s[48:49], .Lgelu
        global_store_b128 v24, v[112:115], s[4:5]
        global_store_b128 v24, v[116:119], s[4:5] offset:16
.Lskip_gelu_0:
        s_mov_b32 exec_lo, s104
        // token 1: t = t0 + lane + 32
        v_add_nc_u32 v7, 32, v1
        v_cmp_gt_u32 vcc_lo, s16, v7
        s_and_saveexec_b32 s105, vcc_lo
        s_cbranch_execz .Lskip_gelu_1
        // v24 = (t ldc + o0) 4
        v_mul_lo_u32 v24, v7, s14
        v_add_nc_u32 v24, s37, v24
        v_lshlrev_b32 v24, 2, v24
        v_add_f32_e64 v112, v88, s40
        v_add_f32_e64 v113, v89, s41
        v_add_f32_e64 v114, v90, s42
        v_add_f32_e64 v115, v91, s43
        v_add_f32_e64 v116, v92, s44
        v_add_f32_e64 v117, v93, s45
        v_add_f32_e64 v118, v94, s46
        v_add_f32_e64 v119, v95, s47
        s_call_b64 s[48:49], .Lgelu
        global_store_b128 v24, v[112:115], s[4:5]
        global_store_b128 v24, v[116:119], s[4:5] offset:16
.Lskip_gelu_1:
        s_mov_b32 exec_lo, s104
        // token 2: t = t0 + lane + 64
        v_add_nc_u32 v7, 64, v1
        v_cmp_gt_u32 vcc_lo, s16, v7
        s_and_saveexec_b32 s105, vcc_lo
        s_cbranch_execz .Lskip_gelu_2
        // v24 = (t ldc + o0) 4
        v_mul_lo_u32 v24, v7, s14
        v_add_nc_u32 v24, s37, v24
        v_lshlrev_b32 v24, 2, v24
        v_add_f32_e64 v112, v96, s40
        v_add_f32_e64 v113, v97, s41
        v_add_f32_e64 v114, v98, s42
        v_add_f32_e64 v115, v99, s43
        v_add_f32_e64 v116, v100, s44
        v_add_f32_e64 v117, v101, s45
        v_add_f32_e64 v118, v102, s46
        v_add_f32_e64 v119, v103, s47
        s_call_b64 s[48:49], .Lgelu
        global_store_b128 v24, v[112:115], s[4:5]
        global_store_b128 v24, v[116:119], s[4:5] offset:16
.Lskip_gelu_2:
        s_mov_b32 exec_lo, s104
        // token 3: t = t0 + lane + 96
        v_add_nc_u32 v7, 96, v1
        v_cmp_gt_u32 vcc_lo, s16, v7
        s_and_saveexec_b32 s105, vcc_lo
        s_cbranch_execz .Lskip_gelu_3
        // v24 = (t ldc + o0) 4
        v_mul_lo_u32 v24, v7, s14
        v_add_nc_u32 v24, s37, v24
        v_lshlrev_b32 v24, 2, v24
        v_add_f32_e64 v112, v104, s40
        v_add_f32_e64 v113, v105, s41
        v_add_f32_e64 v114, v106, s42
        v_add_f32_e64 v115, v107, s43
        v_add_f32_e64 v116, v108, s44
        v_add_f32_e64 v117, v109, s45
        v_add_f32_e64 v118, v110, s46
        v_add_f32_e64 v119, v111, s47
        s_call_b64 s[48:49], .Lgelu
        global_store_b128 v24, v[112:115], s[4:5]
        global_store_b128 v24, v[116:119], s[4:5] offset:16
.Lskip_gelu_3:
        s_mov_b32 exec_lo, s104
        s_endpgm
.Lgelu:
        v_mul_f32 v134, v112, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v134, v134
        v_and_b32 v128, 0x80000000, v134
        v_and_b32 v129, 0x7fffffff, v134
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v130, v129, v129
        v_mul_f32 v130, 2.0, v130
        v_add_f32 v130, -1.0, v130
        v_mov_b32 v131, 0xaf6050a4
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x318e34b9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb3a14f68, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x35a4326c, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb7931cc9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x39641552, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbb15c816, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3ca2a1b4, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbe0fe8b1, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3f7728f6, v131
        v_mul_f32 v131, v129, v131
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v130, 0x3f2f57ac, v129
        v_add_f32 v130, 0xbfd7abd6, v130
        v_mov_b32 v132, 0x3964b69f
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x37747a27, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbad4cbbe, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3acf644c, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b5a7ffc, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc13dc7b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bf0d391, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bd4b623, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbce90c2b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3d38c34d, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbd388367, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3cfaac72, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc643668, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b7e27e8, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3f7fdf03, v132
        v_mov_b32 v133, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v132
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v131, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v132, v132, v128
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v134, v132, v134, s52
        v_add_f32 v134, v134, 1.0
        v_mul_f32 v134, v134, v112
        v_mul_f32 v112, v134, 0.5
        v_mul_f32 v134, v113, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v134, v134
        v_and_b32 v128, 0x80000000, v134
        v_and_b32 v129, 0x7fffffff, v134
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v130, v129, v129
        v_mul_f32 v130, 2.0, v130
        v_add_f32 v130, -1.0, v130
        v_mov_b32 v131, 0xaf6050a4
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x318e34b9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb3a14f68, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x35a4326c, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb7931cc9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x39641552, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbb15c816, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3ca2a1b4, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbe0fe8b1, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3f7728f6, v131
        v_mul_f32 v131, v129, v131
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v130, 0x3f2f57ac, v129
        v_add_f32 v130, 0xbfd7abd6, v130
        v_mov_b32 v132, 0x3964b69f
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x37747a27, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbad4cbbe, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3acf644c, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b5a7ffc, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc13dc7b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bf0d391, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bd4b623, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbce90c2b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3d38c34d, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbd388367, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3cfaac72, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc643668, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b7e27e8, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3f7fdf03, v132
        v_mov_b32 v133, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v132
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v131, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v132, v132, v128
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v134, v132, v134, s52
        v_add_f32 v134, v134, 1.0
        v_mul_f32 v134, v134, v113
        v_mul_f32 v113, v134, 0.5
        v_mul_f32 v134, v114, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v134, v134
        v_and_b32 v128, 0x80000000, v134
        v_and_b32 v129, 0x7fffffff, v134
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v130, v129, v129
        v_mul_f32 v130, 2.0, v130
        v_add_f32 v130, -1.0, v130
        v_mov_b32 v131, 0xaf6050a4
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x318e34b9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb3a14f68, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x35a4326c, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb7931cc9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x39641552, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbb15c816, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3ca2a1b4, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbe0fe8b1, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3f7728f6, v131
        v_mul_f32 v131, v129, v131
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v130, 0x3f2f57ac, v129
        v_add_f32 v130, 0xbfd7abd6, v130
        v_mov_b32 v132, 0x3964b69f
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x37747a27, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbad4cbbe, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3acf644c, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b5a7ffc, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc13dc7b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bf0d391, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bd4b623, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbce90c2b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3d38c34d, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbd388367, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3cfaac72, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc643668, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b7e27e8, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3f7fdf03, v132
        v_mov_b32 v133, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v132
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v131, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v132, v132, v128
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v134, v132, v134, s52
        v_add_f32 v134, v134, 1.0
        v_mul_f32 v134, v134, v114
        v_mul_f32 v114, v134, 0.5
        v_mul_f32 v134, v115, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v134, v134
        v_and_b32 v128, 0x80000000, v134
        v_and_b32 v129, 0x7fffffff, v134
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v130, v129, v129
        v_mul_f32 v130, 2.0, v130
        v_add_f32 v130, -1.0, v130
        v_mov_b32 v131, 0xaf6050a4
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x318e34b9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb3a14f68, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x35a4326c, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb7931cc9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x39641552, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbb15c816, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3ca2a1b4, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbe0fe8b1, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3f7728f6, v131
        v_mul_f32 v131, v129, v131
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v130, 0x3f2f57ac, v129
        v_add_f32 v130, 0xbfd7abd6, v130
        v_mov_b32 v132, 0x3964b69f
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x37747a27, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbad4cbbe, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3acf644c, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b5a7ffc, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc13dc7b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bf0d391, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bd4b623, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbce90c2b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3d38c34d, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbd388367, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3cfaac72, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc643668, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b7e27e8, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3f7fdf03, v132
        v_mov_b32 v133, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v132
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v131, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v132, v132, v128
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v134, v132, v134, s52
        v_add_f32 v134, v134, 1.0
        v_mul_f32 v134, v134, v115
        v_mul_f32 v115, v134, 0.5
        v_mul_f32 v134, v116, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v134, v134
        v_and_b32 v128, 0x80000000, v134
        v_and_b32 v129, 0x7fffffff, v134
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v130, v129, v129
        v_mul_f32 v130, 2.0, v130
        v_add_f32 v130, -1.0, v130
        v_mov_b32 v131, 0xaf6050a4
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x318e34b9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb3a14f68, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x35a4326c, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb7931cc9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x39641552, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbb15c816, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3ca2a1b4, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbe0fe8b1, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3f7728f6, v131
        v_mul_f32 v131, v129, v131
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v130, 0x3f2f57ac, v129
        v_add_f32 v130, 0xbfd7abd6, v130
        v_mov_b32 v132, 0x3964b69f
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x37747a27, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbad4cbbe, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3acf644c, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b5a7ffc, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc13dc7b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bf0d391, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bd4b623, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbce90c2b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3d38c34d, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbd388367, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3cfaac72, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc643668, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b7e27e8, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3f7fdf03, v132
        v_mov_b32 v133, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v132
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v131, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v132, v132, v128
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v134, v132, v134, s52
        v_add_f32 v134, v134, 1.0
        v_mul_f32 v134, v134, v116
        v_mul_f32 v116, v134, 0.5
        v_mul_f32 v134, v117, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v134, v134
        v_and_b32 v128, 0x80000000, v134
        v_and_b32 v129, 0x7fffffff, v134
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v130, v129, v129
        v_mul_f32 v130, 2.0, v130
        v_add_f32 v130, -1.0, v130
        v_mov_b32 v131, 0xaf6050a4
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x318e34b9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb3a14f68, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x35a4326c, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb7931cc9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x39641552, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbb15c816, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3ca2a1b4, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbe0fe8b1, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3f7728f6, v131
        v_mul_f32 v131, v129, v131
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v130, 0x3f2f57ac, v129
        v_add_f32 v130, 0xbfd7abd6, v130
        v_mov_b32 v132, 0x3964b69f
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x37747a27, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbad4cbbe, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3acf644c, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b5a7ffc, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc13dc7b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bf0d391, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bd4b623, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbce90c2b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3d38c34d, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbd388367, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3cfaac72, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc643668, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b7e27e8, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3f7fdf03, v132
        v_mov_b32 v133, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v132
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v131, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v132, v132, v128
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v134, v132, v134, s52
        v_add_f32 v134, v134, 1.0
        v_mul_f32 v134, v134, v117
        v_mul_f32 v117, v134, 0.5
        v_mul_f32 v134, v118, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v134, v134
        v_and_b32 v128, 0x80000000, v134
        v_and_b32 v129, 0x7fffffff, v134
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v130, v129, v129
        v_mul_f32 v130, 2.0, v130
        v_add_f32 v130, -1.0, v130
        v_mov_b32 v131, 0xaf6050a4
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x318e34b9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb3a14f68, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x35a4326c, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb7931cc9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x39641552, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbb15c816, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3ca2a1b4, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbe0fe8b1, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3f7728f6, v131
        v_mul_f32 v131, v129, v131
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v130, 0x3f2f57ac, v129
        v_add_f32 v130, 0xbfd7abd6, v130
        v_mov_b32 v132, 0x3964b69f
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x37747a27, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbad4cbbe, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3acf644c, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b5a7ffc, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc13dc7b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bf0d391, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bd4b623, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbce90c2b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3d38c34d, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbd388367, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3cfaac72, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc643668, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b7e27e8, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3f7fdf03, v132
        v_mov_b32 v133, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v132
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v131, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v132, v132, v128
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v134, v132, v134, s52
        v_add_f32 v134, v134, 1.0
        v_mul_f32 v134, v134, v118
        v_mul_f32 v118, v134, 0.5
        v_mul_f32 v134, v119, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v134, v134
        v_and_b32 v128, 0x80000000, v134
        v_and_b32 v129, 0x7fffffff, v134
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v130, v129, v129
        v_mul_f32 v130, 2.0, v130
        v_add_f32 v130, -1.0, v130
        v_mov_b32 v131, 0xaf6050a4
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x318e34b9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb3a14f68, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x35a4326c, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xb7931cc9, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x39641552, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbb15c816, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3ca2a1b4, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0xbe0fe8b1, v131
        v_mul_f32 v131, v131, v130
        v_add_f32 v131, 0x3f7728f6, v131
        v_mul_f32 v131, v129, v131
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v130, 0x3f2f57ac, v129
        v_add_f32 v130, 0xbfd7abd6, v130
        v_mov_b32 v132, 0x3964b69f
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x37747a27, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbad4cbbe, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3acf644c, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b5a7ffc, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc13dc7b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bf0d391, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3bd4b623, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbce90c2b, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3d38c34d, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbd388367, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3cfaac72, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0xbc643668, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3b7e27e8, v132
        v_mul_f32 v132, v132, v130
        v_add_f32 v132, 0x3f7fdf03, v132
        v_mov_b32 v133, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v132
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v131, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v132, v133, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v132, v132, v128
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v134, v132, v134, s52
        v_add_f32 v134, v134, 1.0
        v_mul_f32 v134, v134, v119
        v_mul_f32 v119, v134, 0.5
        s_wait_alu 0xfffe
        s_setpc_b64 s[48:49]
