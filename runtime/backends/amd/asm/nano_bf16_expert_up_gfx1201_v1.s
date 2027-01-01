// =============================================================================
// File: nano_bf16_expert_up_gfx1201_v1.s
// Description: Nano's MXFP4 expert rows by listed FP32 token rows on the BF16 matrix unit, activated, stored as BF16 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_bf16_expert_up_gfx1201_v1.s
// =============================================================================

        .text
        // weights, token rows, output, records of eight words
        // workgroups of a record, 2^32 over them rounded up, columns (two spans of 128 or more), bytes of a stored row
        // bytes between token rows, bytes between output rows, the source row of every slot, a fault word a source row
        // a record: weight bytes, output bytes, first token tile, token rows, 0, 0
        s_mov_b32 s62, 0x7f7f8000
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx2 s[20:21], s[0:1], 0x40
        s_mov_b32 s60, 0x07060302
        s_mov_b32 s61, 0x7fff
        s_mov_b32 s50, 0x07070707
        s_mov_b32 s51, 0x80808080
        s_mov_b32 s52, 0xc0800000
        s_mov_b32 s53, 0xc0804000
        s_mov_b32 s54, 0x3f3f3f00
        s_mov_b32 s55, 0x40404040
        s_mov_b32 s56, 0x05010400
        s_mov_b32 s57, 0x07030602
        v_and_b32 v0, 0x3ff, v0
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s46, v1
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s40, ttmp9, s13
        s_cmp_eq_u32 s12, 1
        s_cselect_b32 s40, ttmp9, s40
        s_mul_i32 s41, s40, s12
        s_sub_u32 s41, ttmp9, s41
        s_lshl_b32 s40, s40, 5
        s_add_u32 s10, s10, s40
        s_addc_u32 s11, s11, 0
        s_load_dwordx8 s[24:31], s[10:11], 0x0
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s29, 0
        s_cbranch_scc1 .Lempty
        s_lshl_b32 s41, s41, 3
        s_add_u32 s41, s41, s46
        s_lshl_b32 s41, s41, 5
        s_add_u32 s4, s4, s24
        s_addc_u32 s5, s5, s25
        s_add_u32 s8, s8, s26
        s_addc_u32 s9, s9, s27
        s_lshl_b32 s28, s28, 4
        // s41 the wave's first matrix row, s28 the record's first slot and s29 how many follow
        s_lshl_b32 s42, s28, 2
        s_add_u32 s18, s18, s42
        s_addc_u32 s19, s19, 0
        s_mul_i32 s42, s41, s15
        s_mul_hi_u32 s43, s41, s15
        s_add_u32 s32, s4, s42
        s_addc_u32 s33, s5, s43
        s_lshl_b32 s42, s15, 4
        s_add_u32 s34, s32, s42
        s_addc_u32 s35, s33, 0
        s_lshl_b32 s42, s41, 1
        s_add_u32 s8, s8, s42
        s_addc_u32 s9, s9, 0
        s_lshl_b32 s25, s14, 2
        s_lshr_b32 s24, s14, 7
        s_sub_u32 s44, s29, 1
        v_and_b32 v13, 15, v0
        v_lshrrev_b32 v14, 4, v0
        v_mul_u32_u24 v2, s15, v13
        v_lshl_add_u32 v1, v14, 3, v2
        v_add_nc_u32 v1, 1, v1
        // the source rows of the lanes, a place behind the last one repeats that one
        v_add_nc_u32 v3, 0, v13
        v_min_u32 v3, s44, v3
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v3, v3, s[18:19]
        v_add_nc_u32 v4, 16, v13
        v_min_u32 v4, s44, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v4, v4, s[18:19]
        v_add_nc_u32 v5, 32, v13
        v_min_u32 v5, s44, v5
        v_lshlrev_b32 v5, 2, v5
        global_load_dword v5, v5, s[18:19]
        v_add_nc_u32 v6, 48, v13
        v_min_u32 v6, s44, v6
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v6, v6, s[18:19]
        s_wait_loadcnt 0
        s_mul_i32 s45, s46, 64
        v_mul_u32_u24 v15, 32, v14
        s_wait_alu 0xfffe
        v_add_nc_u32 v15, s45, v15
        v_mul_lo_u32 v3, s16, v3
        v_add_nc_u32 v3, v3, v15
        v_mov_b32 v9, 0
        v_mul_lo_u32 v4, s16, v4
        v_add_nc_u32 v4, v4, v15
        v_mov_b32 v10, 0
        v_mul_lo_u32 v5, s16, v5
        v_add_nc_u32 v5, v5, v15
        v_mov_b32 v11, 0
        v_mul_lo_u32 v6, s16, v6
        v_add_nc_u32 v6, v6, v15
        v_mov_b32 v12, 0
        v_lshlrev_b32 v8, 4, v0
        s_mul_i32 s45, s46, 2048
        s_wait_alu 0xfffe
        v_add_nc_u32 v7, s45, v8
        v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0
        v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v19, 0
        v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v21, 0
        v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v23, 0
        v_dual_mov_b32 v24, 0 :: v_dual_mov_b32 v25, 0
        v_dual_mov_b32 v26, 0 :: v_dual_mov_b32 v27, 0
        v_dual_mov_b32 v28, 0 :: v_dual_mov_b32 v29, 0
        v_dual_mov_b32 v30, 0 :: v_dual_mov_b32 v31, 0
        v_dual_mov_b32 v32, 0 :: v_dual_mov_b32 v33, 0
        v_dual_mov_b32 v34, 0 :: v_dual_mov_b32 v35, 0
        v_dual_mov_b32 v36, 0 :: v_dual_mov_b32 v37, 0
        v_dual_mov_b32 v38, 0 :: v_dual_mov_b32 v39, 0
        v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
        v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
        v_dual_mov_b32 v44, 0 :: v_dual_mov_b32 v45, 0
        v_dual_mov_b32 v46, 0 :: v_dual_mov_b32 v47, 0
        v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
        v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v51, 0
        v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v53, 0
        v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v55, 0
        v_dual_mov_b32 v56, 0 :: v_dual_mov_b32 v57, 0
        v_dual_mov_b32 v58, 0 :: v_dual_mov_b32 v59, 0
        v_dual_mov_b32 v60, 0 :: v_dual_mov_b32 v61, 0
        v_dual_mov_b32 v62, 0 :: v_dual_mov_b32 v63, 0
        v_dual_mov_b32 v64, 0 :: v_dual_mov_b32 v65, 0
        v_dual_mov_b32 v66, 0 :: v_dual_mov_b32 v67, 0
        v_dual_mov_b32 v68, 0 :: v_dual_mov_b32 v69, 0
        v_dual_mov_b32 v70, 0 :: v_dual_mov_b32 v71, 0
        v_dual_mov_b32 v72, 0 :: v_dual_mov_b32 v73, 0
        v_dual_mov_b32 v74, 0 :: v_dual_mov_b32 v75, 0
        v_dual_mov_b32 v76, 0 :: v_dual_mov_b32 v77, 0
        v_dual_mov_b32 v78, 0 :: v_dual_mov_b32 v79, 0
        s_cmp_le_u32 s29, 16
        s_cbranch_scc1 .Lrecord1
        s_cmp_le_u32 s29, 32
        s_cbranch_scc1 .Lrecord2
        s_cmp_le_u32 s29, 48
        s_cbranch_scc1 .Lrecord3
.Lrecord4:
        global_load_dwordx4 v[184:187], v3, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v3, s[6:7] offset:16
        global_load_dwordx4 v[192:195], v4, s[6:7] offset:0
        global_load_dwordx4 v[196:199], v4, s[6:7] offset:16
        global_load_dwordx4 v[200:203], v5, s[6:7] offset:0
        global_load_dwordx4 v[204:207], v5, s[6:7] offset:16
        global_load_dwordx4 v[208:211], v6, s[6:7] offset:0
        global_load_dwordx4 v[212:215], v6, s[6:7] offset:16
        s_wait_loadcnt 0
        v_maximum3_f32 v80, |v184|, |v185|, |v186|
        v_maximum3_f32 v81, |v187|, |v188|, |v189|
        v_maximum3_f32 v82, |v190|, |v191|, v9
        v_maximum3_f32 v9, v80, v81, v82
        v_bfe_u32 v80, v184, 16, 1
        v_bfe_u32 v81, v185, 16, 1
        v_bfe_u32 v82, v186, 16, 1
        v_bfe_u32 v83, v187, 16, 1
        v_bfe_u32 v84, v188, 16, 1
        v_bfe_u32 v85, v189, 16, 1
        v_bfe_u32 v86, v190, 16, 1
        v_bfe_u32 v87, v191, 16, 1
        v_add3_u32 v184, v184, v80, s61
        v_add3_u32 v185, v185, v81, s61
        v_add3_u32 v186, v186, v82, s61
        v_add3_u32 v187, v187, v83, s61
        v_add3_u32 v188, v188, v84, s61
        v_add3_u32 v189, v189, v85, s61
        v_add3_u32 v190, v190, v86, s61
        v_add3_u32 v191, v191, v87, s61
        v_perm_b32 v184, v185, v184, s60
        v_perm_b32 v185, v187, v186, s60
        v_perm_b32 v186, v189, v188, s60
        v_perm_b32 v187, v191, v190, s60
        ds_store_b128 v7, v[184:187] offset:0
        v_maximum3_f32 v80, |v192|, |v193|, |v194|
        v_maximum3_f32 v81, |v195|, |v196|, |v197|
        v_maximum3_f32 v82, |v198|, |v199|, v10
        v_maximum3_f32 v10, v80, v81, v82
        v_bfe_u32 v80, v192, 16, 1
        v_bfe_u32 v81, v193, 16, 1
        v_bfe_u32 v82, v194, 16, 1
        v_bfe_u32 v83, v195, 16, 1
        v_bfe_u32 v84, v196, 16, 1
        v_bfe_u32 v85, v197, 16, 1
        v_bfe_u32 v86, v198, 16, 1
        v_bfe_u32 v87, v199, 16, 1
        v_add3_u32 v192, v192, v80, s61
        v_add3_u32 v193, v193, v81, s61
        v_add3_u32 v194, v194, v82, s61
        v_add3_u32 v195, v195, v83, s61
        v_add3_u32 v196, v196, v84, s61
        v_add3_u32 v197, v197, v85, s61
        v_add3_u32 v198, v198, v86, s61
        v_add3_u32 v199, v199, v87, s61
        v_perm_b32 v192, v193, v192, s60
        v_perm_b32 v193, v195, v194, s60
        v_perm_b32 v194, v197, v196, s60
        v_perm_b32 v195, v199, v198, s60
        ds_store_b128 v7, v[192:195] offset:512
        v_maximum3_f32 v80, |v200|, |v201|, |v202|
        v_maximum3_f32 v81, |v203|, |v204|, |v205|
        v_maximum3_f32 v82, |v206|, |v207|, v11
        v_maximum3_f32 v11, v80, v81, v82
        v_bfe_u32 v80, v200, 16, 1
        v_bfe_u32 v81, v201, 16, 1
        v_bfe_u32 v82, v202, 16, 1
        v_bfe_u32 v83, v203, 16, 1
        v_bfe_u32 v84, v204, 16, 1
        v_bfe_u32 v85, v205, 16, 1
        v_bfe_u32 v86, v206, 16, 1
        v_bfe_u32 v87, v207, 16, 1
        v_add3_u32 v200, v200, v80, s61
        v_add3_u32 v201, v201, v81, s61
        v_add3_u32 v202, v202, v82, s61
        v_add3_u32 v203, v203, v83, s61
        v_add3_u32 v204, v204, v84, s61
        v_add3_u32 v205, v205, v85, s61
        v_add3_u32 v206, v206, v86, s61
        v_add3_u32 v207, v207, v87, s61
        v_perm_b32 v200, v201, v200, s60
        v_perm_b32 v201, v203, v202, s60
        v_perm_b32 v202, v205, v204, s60
        v_perm_b32 v203, v207, v206, s60
        ds_store_b128 v7, v[200:203] offset:1024
        v_maximum3_f32 v80, |v208|, |v209|, |v210|
        v_maximum3_f32 v81, |v211|, |v212|, |v213|
        v_maximum3_f32 v82, |v214|, |v215|, v12
        v_maximum3_f32 v12, v80, v81, v82
        v_bfe_u32 v80, v208, 16, 1
        v_bfe_u32 v81, v209, 16, 1
        v_bfe_u32 v82, v210, 16, 1
        v_bfe_u32 v83, v211, 16, 1
        v_bfe_u32 v84, v212, 16, 1
        v_bfe_u32 v85, v213, 16, 1
        v_bfe_u32 v86, v214, 16, 1
        v_bfe_u32 v87, v215, 16, 1
        v_add3_u32 v208, v208, v80, s61
        v_add3_u32 v209, v209, v81, s61
        v_add3_u32 v210, v210, v82, s61
        v_add3_u32 v211, v211, v83, s61
        v_add3_u32 v212, v212, v84, s61
        v_add3_u32 v213, v213, v85, s61
        v_add3_u32 v214, v214, v86, s61
        v_add3_u32 v215, v215, v87, s61
        v_perm_b32 v208, v209, v208, s60
        v_perm_b32 v209, v211, v210, s60
        v_perm_b32 v210, v213, v212, s60
        v_perm_b32 v211, v215, v214, s60
        ds_store_b128 v7, v[208:211] offset:1536
        v_add_nc_u32 v3, 512, v3
        v_add_nc_u32 v4, 512, v4
        v_add_nc_u32 v5, 512, v5
        v_add_nc_u32 v6, 512, v6
        global_load_dwordx4 v[184:187], v3, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v3, s[6:7] offset:16
        global_load_dwordx4 v[192:195], v4, s[6:7] offset:0
        global_load_dwordx4 v[196:199], v4, s[6:7] offset:16
        global_load_dwordx4 v[200:203], v5, s[6:7] offset:0
        global_load_dwordx4 v[204:207], v5, s[6:7] offset:16
        global_load_dwordx4 v[208:211], v6, s[6:7] offset:0
        global_load_dwordx4 v[212:215], v6, s[6:7] offset:16
        global_load_dwordx2 v[128:129], v1, s[32:33] offset:0
        global_load_ubyte v130, v2, s[32:33] offset:0
        global_load_dwordx2 v[131:132], v1, s[34:35] offset:0
        global_load_ubyte v133, v2, s[34:35] offset:0
        global_load_dwordx2 v[134:135], v1, s[32:33] offset:17
        global_load_ubyte v136, v2, s[32:33] offset:17
        global_load_dwordx2 v[137:138], v1, s[34:35] offset:17
        global_load_ubyte v139, v2, s[34:35] offset:17
        global_load_dwordx2 v[140:141], v1, s[32:33] offset:34
        global_load_ubyte v142, v2, s[32:33] offset:34
        global_load_dwordx2 v[143:144], v1, s[34:35] offset:34
        global_load_ubyte v145, v2, s[34:35] offset:34
        global_load_dwordx2 v[146:147], v1, s[32:33] offset:51
        global_load_ubyte v148, v2, s[32:33] offset:51
        global_load_dwordx2 v[149:150], v1, s[34:35] offset:51
        global_load_ubyte v151, v2, s[34:35] offset:51
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
.Lturn4:
        ds_load_b128 v[152:155], v8 offset:0
        ds_load_b128 v[156:159], v8 offset:2048
        ds_load_b128 v[160:163], v8 offset:512
        ds_load_b128 v[164:167], v8 offset:2560
        ds_load_b128 v[168:171], v8 offset:1024
        ds_load_b128 v[172:175], v8 offset:3072
        ds_load_b128 v[176:179], v8 offset:1536
        ds_load_b128 v[180:183], v8 offset:3584
        s_wait_loadcnt 16
        v_xor_b32 v7, 16384, v7
        v_add_nc_u32 v1, 68, v1
        v_add_nc_u32 v2, 68, v2
        s_cmp_eq_u32 s24, 1
        s_cbranch_scc0 .Lmore4
        v_sub_nc_u32 v1, v1, s15
        v_sub_nc_u32 v2, v2, s15
.Lmore4:
        v_maximum3_f32 v80, |v184|, |v185|, |v186|
        v_maximum3_f32 v81, |v187|, |v188|, |v189|
        v_maximum3_f32 v82, |v190|, |v191|, v9
        v_maximum3_f32 v9, v80, v81, v82
        v_bfe_u32 v80, v184, 16, 1
        v_bfe_u32 v81, v185, 16, 1
        v_bfe_u32 v82, v186, 16, 1
        v_bfe_u32 v83, v187, 16, 1
        v_bfe_u32 v84, v188, 16, 1
        v_bfe_u32 v85, v189, 16, 1
        v_bfe_u32 v86, v190, 16, 1
        v_bfe_u32 v87, v191, 16, 1
        v_add3_u32 v184, v184, v80, s61
        v_add3_u32 v185, v185, v81, s61
        v_add3_u32 v186, v186, v82, s61
        v_add3_u32 v187, v187, v83, s61
        v_add3_u32 v188, v188, v84, s61
        v_add3_u32 v189, v189, v85, s61
        v_add3_u32 v190, v190, v86, s61
        v_add3_u32 v191, v191, v87, s61
        v_perm_b32 v184, v185, v184, s60
        v_perm_b32 v185, v187, v186, s60
        v_perm_b32 v186, v189, v188, s60
        v_perm_b32 v187, v191, v190, s60
        ds_store_b128 v7, v[184:187] offset:0
        v_maximum3_f32 v80, |v192|, |v193|, |v194|
        v_maximum3_f32 v81, |v195|, |v196|, |v197|
        v_maximum3_f32 v82, |v198|, |v199|, v10
        v_maximum3_f32 v10, v80, v81, v82
        v_bfe_u32 v80, v192, 16, 1
        v_bfe_u32 v81, v193, 16, 1
        v_bfe_u32 v82, v194, 16, 1
        v_bfe_u32 v83, v195, 16, 1
        v_bfe_u32 v84, v196, 16, 1
        v_bfe_u32 v85, v197, 16, 1
        v_bfe_u32 v86, v198, 16, 1
        v_bfe_u32 v87, v199, 16, 1
        v_add3_u32 v192, v192, v80, s61
        v_add3_u32 v193, v193, v81, s61
        v_add3_u32 v194, v194, v82, s61
        v_add3_u32 v195, v195, v83, s61
        v_add3_u32 v196, v196, v84, s61
        v_add3_u32 v197, v197, v85, s61
        v_add3_u32 v198, v198, v86, s61
        v_add3_u32 v199, v199, v87, s61
        v_perm_b32 v192, v193, v192, s60
        v_perm_b32 v193, v195, v194, s60
        v_perm_b32 v194, v197, v196, s60
        v_perm_b32 v195, v199, v198, s60
        ds_store_b128 v7, v[192:195] offset:512
        v_maximum3_f32 v80, |v200|, |v201|, |v202|
        v_maximum3_f32 v81, |v203|, |v204|, |v205|
        v_maximum3_f32 v82, |v206|, |v207|, v11
        v_maximum3_f32 v11, v80, v81, v82
        v_bfe_u32 v80, v200, 16, 1
        v_bfe_u32 v81, v201, 16, 1
        v_bfe_u32 v82, v202, 16, 1
        v_bfe_u32 v83, v203, 16, 1
        v_bfe_u32 v84, v204, 16, 1
        v_bfe_u32 v85, v205, 16, 1
        v_bfe_u32 v86, v206, 16, 1
        v_bfe_u32 v87, v207, 16, 1
        v_add3_u32 v200, v200, v80, s61
        v_add3_u32 v201, v201, v81, s61
        v_add3_u32 v202, v202, v82, s61
        v_add3_u32 v203, v203, v83, s61
        v_add3_u32 v204, v204, v84, s61
        v_add3_u32 v205, v205, v85, s61
        v_add3_u32 v206, v206, v86, s61
        v_add3_u32 v207, v207, v87, s61
        v_perm_b32 v200, v201, v200, s60
        v_perm_b32 v201, v203, v202, s60
        v_perm_b32 v202, v205, v204, s60
        v_perm_b32 v203, v207, v206, s60
        ds_store_b128 v7, v[200:203] offset:1024
        v_maximum3_f32 v80, |v208|, |v209|, |v210|
        v_maximum3_f32 v81, |v211|, |v212|, |v213|
        v_maximum3_f32 v82, |v214|, |v215|, v12
        v_maximum3_f32 v12, v80, v81, v82
        v_bfe_u32 v80, v208, 16, 1
        v_bfe_u32 v81, v209, 16, 1
        v_bfe_u32 v82, v210, 16, 1
        v_bfe_u32 v83, v211, 16, 1
        v_bfe_u32 v84, v212, 16, 1
        v_bfe_u32 v85, v213, 16, 1
        v_bfe_u32 v86, v214, 16, 1
        v_bfe_u32 v87, v215, 16, 1
        v_add3_u32 v208, v208, v80, s61
        v_add3_u32 v209, v209, v81, s61
        v_add3_u32 v210, v210, v82, s61
        v_add3_u32 v211, v211, v83, s61
        v_add3_u32 v212, v212, v84, s61
        v_add3_u32 v213, v213, v85, s61
        v_add3_u32 v214, v214, v86, s61
        v_add3_u32 v215, v215, v87, s61
        v_perm_b32 v208, v209, v208, s60
        v_perm_b32 v209, v211, v210, s60
        v_perm_b32 v210, v213, v212, s60
        v_perm_b32 v211, v215, v214, s60
        ds_store_b128 v7, v[208:211] offset:1536
        v_add_nc_u32 v3, 512, v3
        v_add_nc_u32 v4, 512, v4
        v_add_nc_u32 v5, 512, v5
        v_add_nc_u32 v6, 512, v6
        s_cmp_eq_u32 s24, 2
        s_cbranch_scc0 .Lahead4
        v_sub_nc_u32 v3, v3, s25
        v_sub_nc_u32 v4, v4, s25
        v_sub_nc_u32 v5, v5, s25
        v_sub_nc_u32 v6, v6, s25
.Lahead4:
        global_load_dwordx4 v[184:187], v3, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v3, s[6:7] offset:16
        global_load_dwordx4 v[192:195], v4, s[6:7] offset:0
        global_load_dwordx4 v[196:199], v4, s[6:7] offset:16
        global_load_dwordx4 v[200:203], v5, s[6:7] offset:0
        global_load_dwordx4 v[204:207], v5, s[6:7] offset:16
        global_load_dwordx4 v[208:211], v6, s[6:7] offset:0
        global_load_dwordx4 v[212:215], v6, s[6:7] offset:16
        s_wait_loadcnt 20
        v_and_b32 v80, s50, v128
        v_lshlrev_b32 v83, 4, v128
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v129
        v_lshlrev_b32 v83, 4, v129
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v128
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v128, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v129
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v129, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v130
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v131
        v_lshlrev_b32 v83, 4, v131
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v132
        v_lshlrev_b32 v83, 4, v132
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v131
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v131, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v132
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v132, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v133
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[128:129], v1, s[32:33] offset:0
        global_load_ubyte v130, v2, s[32:33] offset:0
        global_load_dwordx2 v[131:132], v1, s[34:35] offset:0
        global_load_ubyte v133, v2, s[34:35] offset:0
        s_wait_dscnt 8
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[160:163], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[160:163], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[164:167], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[164:167], v[124:127], v[104:111]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        v_dual_fmac_f32 v32, v96, v0 :: v_dual_fmac_f32 v33, v97, v13
        v_dual_fmac_f32 v34, v98, v0 :: v_dual_fmac_f32 v35, v99, v13
        v_dual_fmac_f32 v36, v100, v0 :: v_dual_fmac_f32 v37, v101, v13
        v_dual_fmac_f32 v38, v102, v0 :: v_dual_fmac_f32 v39, v103, v13
        v_dual_fmac_f32 v40, v104, v14 :: v_dual_fmac_f32 v41, v105, v15
        v_dual_fmac_f32 v42, v106, v14 :: v_dual_fmac_f32 v43, v107, v15
        v_dual_fmac_f32 v44, v108, v14 :: v_dual_fmac_f32 v45, v109, v15
        v_dual_fmac_f32 v46, v110, v14 :: v_dual_fmac_f32 v47, v111, v15
        ds_load_b128 v[152:155], v8 offset:4096
        ds_load_b128 v[156:159], v8 offset:6144
        ds_load_b128 v[160:163], v8 offset:4608
        ds_load_b128 v[164:167], v8 offset:6656
        s_wait_dscnt 8
        v_wmma_f32_16x16x16_bf16 v[80:87], v[168:171], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[168:171], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[176:179], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[176:179], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[172:175], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[172:175], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[180:183], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[180:183], v[124:127], v[104:111]
        v_dual_fmac_f32 v48, v80, v0 :: v_dual_fmac_f32 v49, v81, v13
        v_dual_fmac_f32 v50, v82, v0 :: v_dual_fmac_f32 v51, v83, v13
        v_dual_fmac_f32 v52, v84, v0 :: v_dual_fmac_f32 v53, v85, v13
        v_dual_fmac_f32 v54, v86, v0 :: v_dual_fmac_f32 v55, v87, v13
        v_dual_fmac_f32 v56, v88, v14 :: v_dual_fmac_f32 v57, v89, v15
        v_dual_fmac_f32 v58, v90, v14 :: v_dual_fmac_f32 v59, v91, v15
        v_dual_fmac_f32 v60, v92, v14 :: v_dual_fmac_f32 v61, v93, v15
        v_dual_fmac_f32 v62, v94, v14 :: v_dual_fmac_f32 v63, v95, v15
        v_dual_fmac_f32 v64, v96, v0 :: v_dual_fmac_f32 v65, v97, v13
        v_dual_fmac_f32 v66, v98, v0 :: v_dual_fmac_f32 v67, v99, v13
        v_dual_fmac_f32 v68, v100, v0 :: v_dual_fmac_f32 v69, v101, v13
        v_dual_fmac_f32 v70, v102, v0 :: v_dual_fmac_f32 v71, v103, v13
        v_dual_fmac_f32 v72, v104, v14 :: v_dual_fmac_f32 v73, v105, v15
        v_dual_fmac_f32 v74, v106, v14 :: v_dual_fmac_f32 v75, v107, v15
        v_dual_fmac_f32 v76, v108, v14 :: v_dual_fmac_f32 v77, v109, v15
        v_dual_fmac_f32 v78, v110, v14 :: v_dual_fmac_f32 v79, v111, v15
        ds_load_b128 v[168:171], v8 offset:5120
        ds_load_b128 v[172:175], v8 offset:7168
        ds_load_b128 v[176:179], v8 offset:5632
        ds_load_b128 v[180:183], v8 offset:7680
        s_wait_loadcnt 20
        v_and_b32 v80, s50, v134
        v_lshlrev_b32 v83, 4, v134
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v135
        v_lshlrev_b32 v83, 4, v135
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v134
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v134, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v135
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v135, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v136
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v137
        v_lshlrev_b32 v83, 4, v137
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v138
        v_lshlrev_b32 v83, 4, v138
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v137
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v137, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v138
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v138, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v139
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[134:135], v1, s[32:33] offset:17
        global_load_ubyte v136, v2, s[32:33] offset:17
        global_load_dwordx2 v[137:138], v1, s[34:35] offset:17
        global_load_ubyte v139, v2, s[34:35] offset:17
        s_wait_dscnt 4
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[160:163], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[160:163], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[164:167], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[164:167], v[124:127], v[104:111]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        v_dual_fmac_f32 v32, v96, v0 :: v_dual_fmac_f32 v33, v97, v13
        v_dual_fmac_f32 v34, v98, v0 :: v_dual_fmac_f32 v35, v99, v13
        v_dual_fmac_f32 v36, v100, v0 :: v_dual_fmac_f32 v37, v101, v13
        v_dual_fmac_f32 v38, v102, v0 :: v_dual_fmac_f32 v39, v103, v13
        v_dual_fmac_f32 v40, v104, v14 :: v_dual_fmac_f32 v41, v105, v15
        v_dual_fmac_f32 v42, v106, v14 :: v_dual_fmac_f32 v43, v107, v15
        v_dual_fmac_f32 v44, v108, v14 :: v_dual_fmac_f32 v45, v109, v15
        v_dual_fmac_f32 v46, v110, v14 :: v_dual_fmac_f32 v47, v111, v15
        ds_load_b128 v[152:155], v8 offset:8192
        ds_load_b128 v[156:159], v8 offset:10240
        ds_load_b128 v[160:163], v8 offset:8704
        ds_load_b128 v[164:167], v8 offset:10752
        s_wait_dscnt 4
        v_wmma_f32_16x16x16_bf16 v[80:87], v[168:171], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[168:171], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[176:179], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[176:179], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[172:175], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[172:175], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[180:183], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[180:183], v[124:127], v[104:111]
        v_dual_fmac_f32 v48, v80, v0 :: v_dual_fmac_f32 v49, v81, v13
        v_dual_fmac_f32 v50, v82, v0 :: v_dual_fmac_f32 v51, v83, v13
        v_dual_fmac_f32 v52, v84, v0 :: v_dual_fmac_f32 v53, v85, v13
        v_dual_fmac_f32 v54, v86, v0 :: v_dual_fmac_f32 v55, v87, v13
        v_dual_fmac_f32 v56, v88, v14 :: v_dual_fmac_f32 v57, v89, v15
        v_dual_fmac_f32 v58, v90, v14 :: v_dual_fmac_f32 v59, v91, v15
        v_dual_fmac_f32 v60, v92, v14 :: v_dual_fmac_f32 v61, v93, v15
        v_dual_fmac_f32 v62, v94, v14 :: v_dual_fmac_f32 v63, v95, v15
        v_dual_fmac_f32 v64, v96, v0 :: v_dual_fmac_f32 v65, v97, v13
        v_dual_fmac_f32 v66, v98, v0 :: v_dual_fmac_f32 v67, v99, v13
        v_dual_fmac_f32 v68, v100, v0 :: v_dual_fmac_f32 v69, v101, v13
        v_dual_fmac_f32 v70, v102, v0 :: v_dual_fmac_f32 v71, v103, v13
        v_dual_fmac_f32 v72, v104, v14 :: v_dual_fmac_f32 v73, v105, v15
        v_dual_fmac_f32 v74, v106, v14 :: v_dual_fmac_f32 v75, v107, v15
        v_dual_fmac_f32 v76, v108, v14 :: v_dual_fmac_f32 v77, v109, v15
        v_dual_fmac_f32 v78, v110, v14 :: v_dual_fmac_f32 v79, v111, v15
        ds_load_b128 v[168:171], v8 offset:9216
        ds_load_b128 v[172:175], v8 offset:11264
        ds_load_b128 v[176:179], v8 offset:9728
        ds_load_b128 v[180:183], v8 offset:11776
        s_wait_loadcnt 20
        v_and_b32 v80, s50, v140
        v_lshlrev_b32 v83, 4, v140
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v141
        v_lshlrev_b32 v83, 4, v141
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v140
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v140, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v141
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v141, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v142
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v143
        v_lshlrev_b32 v83, 4, v143
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v144
        v_lshlrev_b32 v83, 4, v144
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v143
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v143, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v144
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v144, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v145
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[140:141], v1, s[32:33] offset:34
        global_load_ubyte v142, v2, s[32:33] offset:34
        global_load_dwordx2 v[143:144], v1, s[34:35] offset:34
        global_load_ubyte v145, v2, s[34:35] offset:34
        s_wait_dscnt 4
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[160:163], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[160:163], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[164:167], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[164:167], v[124:127], v[104:111]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        v_dual_fmac_f32 v32, v96, v0 :: v_dual_fmac_f32 v33, v97, v13
        v_dual_fmac_f32 v34, v98, v0 :: v_dual_fmac_f32 v35, v99, v13
        v_dual_fmac_f32 v36, v100, v0 :: v_dual_fmac_f32 v37, v101, v13
        v_dual_fmac_f32 v38, v102, v0 :: v_dual_fmac_f32 v39, v103, v13
        v_dual_fmac_f32 v40, v104, v14 :: v_dual_fmac_f32 v41, v105, v15
        v_dual_fmac_f32 v42, v106, v14 :: v_dual_fmac_f32 v43, v107, v15
        v_dual_fmac_f32 v44, v108, v14 :: v_dual_fmac_f32 v45, v109, v15
        v_dual_fmac_f32 v46, v110, v14 :: v_dual_fmac_f32 v47, v111, v15
        ds_load_b128 v[152:155], v8 offset:12288
        ds_load_b128 v[156:159], v8 offset:14336
        ds_load_b128 v[160:163], v8 offset:12800
        ds_load_b128 v[164:167], v8 offset:14848
        s_wait_dscnt 4
        v_wmma_f32_16x16x16_bf16 v[80:87], v[168:171], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[168:171], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[176:179], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[176:179], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[172:175], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[172:175], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[180:183], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[180:183], v[124:127], v[104:111]
        v_dual_fmac_f32 v48, v80, v0 :: v_dual_fmac_f32 v49, v81, v13
        v_dual_fmac_f32 v50, v82, v0 :: v_dual_fmac_f32 v51, v83, v13
        v_dual_fmac_f32 v52, v84, v0 :: v_dual_fmac_f32 v53, v85, v13
        v_dual_fmac_f32 v54, v86, v0 :: v_dual_fmac_f32 v55, v87, v13
        v_dual_fmac_f32 v56, v88, v14 :: v_dual_fmac_f32 v57, v89, v15
        v_dual_fmac_f32 v58, v90, v14 :: v_dual_fmac_f32 v59, v91, v15
        v_dual_fmac_f32 v60, v92, v14 :: v_dual_fmac_f32 v61, v93, v15
        v_dual_fmac_f32 v62, v94, v14 :: v_dual_fmac_f32 v63, v95, v15
        v_dual_fmac_f32 v64, v96, v0 :: v_dual_fmac_f32 v65, v97, v13
        v_dual_fmac_f32 v66, v98, v0 :: v_dual_fmac_f32 v67, v99, v13
        v_dual_fmac_f32 v68, v100, v0 :: v_dual_fmac_f32 v69, v101, v13
        v_dual_fmac_f32 v70, v102, v0 :: v_dual_fmac_f32 v71, v103, v13
        v_dual_fmac_f32 v72, v104, v14 :: v_dual_fmac_f32 v73, v105, v15
        v_dual_fmac_f32 v74, v106, v14 :: v_dual_fmac_f32 v75, v107, v15
        v_dual_fmac_f32 v76, v108, v14 :: v_dual_fmac_f32 v77, v109, v15
        v_dual_fmac_f32 v78, v110, v14 :: v_dual_fmac_f32 v79, v111, v15
        ds_load_b128 v[168:171], v8 offset:13312
        ds_load_b128 v[172:175], v8 offset:15360
        ds_load_b128 v[176:179], v8 offset:13824
        ds_load_b128 v[180:183], v8 offset:15872
        s_wait_loadcnt 20
        v_and_b32 v80, s50, v146
        v_lshlrev_b32 v83, 4, v146
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v147
        v_lshlrev_b32 v83, 4, v147
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v146
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v146, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v147
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v147, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v148
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v149
        v_lshlrev_b32 v83, 4, v149
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v150
        v_lshlrev_b32 v83, 4, v150
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v149
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v149, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v150
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v150, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v151
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[146:147], v1, s[32:33] offset:51
        global_load_ubyte v148, v2, s[32:33] offset:51
        global_load_dwordx2 v[149:150], v1, s[34:35] offset:51
        global_load_ubyte v151, v2, s[34:35] offset:51
        s_wait_dscnt 4
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[160:163], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[160:163], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[164:167], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[164:167], v[124:127], v[104:111]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        v_dual_fmac_f32 v32, v96, v0 :: v_dual_fmac_f32 v33, v97, v13
        v_dual_fmac_f32 v34, v98, v0 :: v_dual_fmac_f32 v35, v99, v13
        v_dual_fmac_f32 v36, v100, v0 :: v_dual_fmac_f32 v37, v101, v13
        v_dual_fmac_f32 v38, v102, v0 :: v_dual_fmac_f32 v39, v103, v13
        v_dual_fmac_f32 v40, v104, v14 :: v_dual_fmac_f32 v41, v105, v15
        v_dual_fmac_f32 v42, v106, v14 :: v_dual_fmac_f32 v43, v107, v15
        v_dual_fmac_f32 v44, v108, v14 :: v_dual_fmac_f32 v45, v109, v15
        v_dual_fmac_f32 v46, v110, v14 :: v_dual_fmac_f32 v47, v111, v15
        s_wait_dscnt 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[168:171], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[168:171], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[176:179], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[176:179], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[172:175], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[172:175], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[180:183], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[180:183], v[124:127], v[104:111]
        v_dual_fmac_f32 v48, v80, v0 :: v_dual_fmac_f32 v49, v81, v13
        v_dual_fmac_f32 v50, v82, v0 :: v_dual_fmac_f32 v51, v83, v13
        v_dual_fmac_f32 v52, v84, v0 :: v_dual_fmac_f32 v53, v85, v13
        v_dual_fmac_f32 v54, v86, v0 :: v_dual_fmac_f32 v55, v87, v13
        v_dual_fmac_f32 v56, v88, v14 :: v_dual_fmac_f32 v57, v89, v15
        v_dual_fmac_f32 v58, v90, v14 :: v_dual_fmac_f32 v59, v91, v15
        v_dual_fmac_f32 v60, v92, v14 :: v_dual_fmac_f32 v61, v93, v15
        v_dual_fmac_f32 v62, v94, v14 :: v_dual_fmac_f32 v63, v95, v15
        v_dual_fmac_f32 v64, v96, v0 :: v_dual_fmac_f32 v65, v97, v13
        v_dual_fmac_f32 v66, v98, v0 :: v_dual_fmac_f32 v67, v99, v13
        v_dual_fmac_f32 v68, v100, v0 :: v_dual_fmac_f32 v69, v101, v13
        v_dual_fmac_f32 v70, v102, v0 :: v_dual_fmac_f32 v71, v103, v13
        v_dual_fmac_f32 v72, v104, v14 :: v_dual_fmac_f32 v73, v105, v15
        v_dual_fmac_f32 v74, v106, v14 :: v_dual_fmac_f32 v75, v107, v15
        v_dual_fmac_f32 v76, v108, v14 :: v_dual_fmac_f32 v77, v109, v15
        v_dual_fmac_f32 v78, v110, v14 :: v_dual_fmac_f32 v79, v111, v15
        v_xor_b32 v8, 16384, v8
        s_barrier_signal -1
        s_barrier_wait -1
        s_sub_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s24, 0
        s_cbranch_scc0 .Lturn4
        s_branch .Lsums
.Lrecord3:
        global_load_dwordx4 v[184:187], v3, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v3, s[6:7] offset:16
        global_load_dwordx4 v[192:195], v4, s[6:7] offset:0
        global_load_dwordx4 v[196:199], v4, s[6:7] offset:16
        global_load_dwordx4 v[200:203], v5, s[6:7] offset:0
        global_load_dwordx4 v[204:207], v5, s[6:7] offset:16
        s_wait_loadcnt 0
        v_maximum3_f32 v80, |v184|, |v185|, |v186|
        v_maximum3_f32 v81, |v187|, |v188|, |v189|
        v_maximum3_f32 v82, |v190|, |v191|, v9
        v_maximum3_f32 v9, v80, v81, v82
        v_bfe_u32 v80, v184, 16, 1
        v_bfe_u32 v81, v185, 16, 1
        v_bfe_u32 v82, v186, 16, 1
        v_bfe_u32 v83, v187, 16, 1
        v_bfe_u32 v84, v188, 16, 1
        v_bfe_u32 v85, v189, 16, 1
        v_bfe_u32 v86, v190, 16, 1
        v_bfe_u32 v87, v191, 16, 1
        v_add3_u32 v184, v184, v80, s61
        v_add3_u32 v185, v185, v81, s61
        v_add3_u32 v186, v186, v82, s61
        v_add3_u32 v187, v187, v83, s61
        v_add3_u32 v188, v188, v84, s61
        v_add3_u32 v189, v189, v85, s61
        v_add3_u32 v190, v190, v86, s61
        v_add3_u32 v191, v191, v87, s61
        v_perm_b32 v184, v185, v184, s60
        v_perm_b32 v185, v187, v186, s60
        v_perm_b32 v186, v189, v188, s60
        v_perm_b32 v187, v191, v190, s60
        ds_store_b128 v7, v[184:187] offset:0
        v_maximum3_f32 v80, |v192|, |v193|, |v194|
        v_maximum3_f32 v81, |v195|, |v196|, |v197|
        v_maximum3_f32 v82, |v198|, |v199|, v10
        v_maximum3_f32 v10, v80, v81, v82
        v_bfe_u32 v80, v192, 16, 1
        v_bfe_u32 v81, v193, 16, 1
        v_bfe_u32 v82, v194, 16, 1
        v_bfe_u32 v83, v195, 16, 1
        v_bfe_u32 v84, v196, 16, 1
        v_bfe_u32 v85, v197, 16, 1
        v_bfe_u32 v86, v198, 16, 1
        v_bfe_u32 v87, v199, 16, 1
        v_add3_u32 v192, v192, v80, s61
        v_add3_u32 v193, v193, v81, s61
        v_add3_u32 v194, v194, v82, s61
        v_add3_u32 v195, v195, v83, s61
        v_add3_u32 v196, v196, v84, s61
        v_add3_u32 v197, v197, v85, s61
        v_add3_u32 v198, v198, v86, s61
        v_add3_u32 v199, v199, v87, s61
        v_perm_b32 v192, v193, v192, s60
        v_perm_b32 v193, v195, v194, s60
        v_perm_b32 v194, v197, v196, s60
        v_perm_b32 v195, v199, v198, s60
        ds_store_b128 v7, v[192:195] offset:512
        v_maximum3_f32 v80, |v200|, |v201|, |v202|
        v_maximum3_f32 v81, |v203|, |v204|, |v205|
        v_maximum3_f32 v82, |v206|, |v207|, v11
        v_maximum3_f32 v11, v80, v81, v82
        v_bfe_u32 v80, v200, 16, 1
        v_bfe_u32 v81, v201, 16, 1
        v_bfe_u32 v82, v202, 16, 1
        v_bfe_u32 v83, v203, 16, 1
        v_bfe_u32 v84, v204, 16, 1
        v_bfe_u32 v85, v205, 16, 1
        v_bfe_u32 v86, v206, 16, 1
        v_bfe_u32 v87, v207, 16, 1
        v_add3_u32 v200, v200, v80, s61
        v_add3_u32 v201, v201, v81, s61
        v_add3_u32 v202, v202, v82, s61
        v_add3_u32 v203, v203, v83, s61
        v_add3_u32 v204, v204, v84, s61
        v_add3_u32 v205, v205, v85, s61
        v_add3_u32 v206, v206, v86, s61
        v_add3_u32 v207, v207, v87, s61
        v_perm_b32 v200, v201, v200, s60
        v_perm_b32 v201, v203, v202, s60
        v_perm_b32 v202, v205, v204, s60
        v_perm_b32 v203, v207, v206, s60
        ds_store_b128 v7, v[200:203] offset:1024
        v_add_nc_u32 v3, 512, v3
        v_add_nc_u32 v4, 512, v4
        v_add_nc_u32 v5, 512, v5
        global_load_dwordx4 v[184:187], v3, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v3, s[6:7] offset:16
        global_load_dwordx4 v[192:195], v4, s[6:7] offset:0
        global_load_dwordx4 v[196:199], v4, s[6:7] offset:16
        global_load_dwordx4 v[200:203], v5, s[6:7] offset:0
        global_load_dwordx4 v[204:207], v5, s[6:7] offset:16
        global_load_dwordx2 v[128:129], v1, s[32:33] offset:0
        global_load_ubyte v130, v2, s[32:33] offset:0
        global_load_dwordx2 v[131:132], v1, s[34:35] offset:0
        global_load_ubyte v133, v2, s[34:35] offset:0
        global_load_dwordx2 v[134:135], v1, s[32:33] offset:17
        global_load_ubyte v136, v2, s[32:33] offset:17
        global_load_dwordx2 v[137:138], v1, s[34:35] offset:17
        global_load_ubyte v139, v2, s[34:35] offset:17
        global_load_dwordx2 v[140:141], v1, s[32:33] offset:34
        global_load_ubyte v142, v2, s[32:33] offset:34
        global_load_dwordx2 v[143:144], v1, s[34:35] offset:34
        global_load_ubyte v145, v2, s[34:35] offset:34
        global_load_dwordx2 v[146:147], v1, s[32:33] offset:51
        global_load_ubyte v148, v2, s[32:33] offset:51
        global_load_dwordx2 v[149:150], v1, s[34:35] offset:51
        global_load_ubyte v151, v2, s[34:35] offset:51
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
.Lturn3:
        ds_load_b128 v[152:155], v8 offset:0
        ds_load_b128 v[156:159], v8 offset:2048
        ds_load_b128 v[160:163], v8 offset:512
        ds_load_b128 v[164:167], v8 offset:2560
        ds_load_b128 v[168:171], v8 offset:1024
        ds_load_b128 v[172:175], v8 offset:3072
        s_wait_loadcnt 16
        v_xor_b32 v7, 16384, v7
        v_add_nc_u32 v1, 68, v1
        v_add_nc_u32 v2, 68, v2
        s_cmp_eq_u32 s24, 1
        s_cbranch_scc0 .Lmore3
        v_sub_nc_u32 v1, v1, s15
        v_sub_nc_u32 v2, v2, s15
.Lmore3:
        v_maximum3_f32 v80, |v184|, |v185|, |v186|
        v_maximum3_f32 v81, |v187|, |v188|, |v189|
        v_maximum3_f32 v82, |v190|, |v191|, v9
        v_maximum3_f32 v9, v80, v81, v82
        v_bfe_u32 v80, v184, 16, 1
        v_bfe_u32 v81, v185, 16, 1
        v_bfe_u32 v82, v186, 16, 1
        v_bfe_u32 v83, v187, 16, 1
        v_bfe_u32 v84, v188, 16, 1
        v_bfe_u32 v85, v189, 16, 1
        v_bfe_u32 v86, v190, 16, 1
        v_bfe_u32 v87, v191, 16, 1
        v_add3_u32 v184, v184, v80, s61
        v_add3_u32 v185, v185, v81, s61
        v_add3_u32 v186, v186, v82, s61
        v_add3_u32 v187, v187, v83, s61
        v_add3_u32 v188, v188, v84, s61
        v_add3_u32 v189, v189, v85, s61
        v_add3_u32 v190, v190, v86, s61
        v_add3_u32 v191, v191, v87, s61
        v_perm_b32 v184, v185, v184, s60
        v_perm_b32 v185, v187, v186, s60
        v_perm_b32 v186, v189, v188, s60
        v_perm_b32 v187, v191, v190, s60
        ds_store_b128 v7, v[184:187] offset:0
        v_maximum3_f32 v80, |v192|, |v193|, |v194|
        v_maximum3_f32 v81, |v195|, |v196|, |v197|
        v_maximum3_f32 v82, |v198|, |v199|, v10
        v_maximum3_f32 v10, v80, v81, v82
        v_bfe_u32 v80, v192, 16, 1
        v_bfe_u32 v81, v193, 16, 1
        v_bfe_u32 v82, v194, 16, 1
        v_bfe_u32 v83, v195, 16, 1
        v_bfe_u32 v84, v196, 16, 1
        v_bfe_u32 v85, v197, 16, 1
        v_bfe_u32 v86, v198, 16, 1
        v_bfe_u32 v87, v199, 16, 1
        v_add3_u32 v192, v192, v80, s61
        v_add3_u32 v193, v193, v81, s61
        v_add3_u32 v194, v194, v82, s61
        v_add3_u32 v195, v195, v83, s61
        v_add3_u32 v196, v196, v84, s61
        v_add3_u32 v197, v197, v85, s61
        v_add3_u32 v198, v198, v86, s61
        v_add3_u32 v199, v199, v87, s61
        v_perm_b32 v192, v193, v192, s60
        v_perm_b32 v193, v195, v194, s60
        v_perm_b32 v194, v197, v196, s60
        v_perm_b32 v195, v199, v198, s60
        ds_store_b128 v7, v[192:195] offset:512
        v_maximum3_f32 v80, |v200|, |v201|, |v202|
        v_maximum3_f32 v81, |v203|, |v204|, |v205|
        v_maximum3_f32 v82, |v206|, |v207|, v11
        v_maximum3_f32 v11, v80, v81, v82
        v_bfe_u32 v80, v200, 16, 1
        v_bfe_u32 v81, v201, 16, 1
        v_bfe_u32 v82, v202, 16, 1
        v_bfe_u32 v83, v203, 16, 1
        v_bfe_u32 v84, v204, 16, 1
        v_bfe_u32 v85, v205, 16, 1
        v_bfe_u32 v86, v206, 16, 1
        v_bfe_u32 v87, v207, 16, 1
        v_add3_u32 v200, v200, v80, s61
        v_add3_u32 v201, v201, v81, s61
        v_add3_u32 v202, v202, v82, s61
        v_add3_u32 v203, v203, v83, s61
        v_add3_u32 v204, v204, v84, s61
        v_add3_u32 v205, v205, v85, s61
        v_add3_u32 v206, v206, v86, s61
        v_add3_u32 v207, v207, v87, s61
        v_perm_b32 v200, v201, v200, s60
        v_perm_b32 v201, v203, v202, s60
        v_perm_b32 v202, v205, v204, s60
        v_perm_b32 v203, v207, v206, s60
        ds_store_b128 v7, v[200:203] offset:1024
        v_add_nc_u32 v3, 512, v3
        v_add_nc_u32 v4, 512, v4
        v_add_nc_u32 v5, 512, v5
        s_cmp_eq_u32 s24, 2
        s_cbranch_scc0 .Lahead3
        v_sub_nc_u32 v3, v3, s25
        v_sub_nc_u32 v4, v4, s25
        v_sub_nc_u32 v5, v5, s25
.Lahead3:
        global_load_dwordx4 v[184:187], v3, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v3, s[6:7] offset:16
        global_load_dwordx4 v[192:195], v4, s[6:7] offset:0
        global_load_dwordx4 v[196:199], v4, s[6:7] offset:16
        global_load_dwordx4 v[200:203], v5, s[6:7] offset:0
        global_load_dwordx4 v[204:207], v5, s[6:7] offset:16
        s_wait_loadcnt 18
        v_and_b32 v80, s50, v128
        v_lshlrev_b32 v83, 4, v128
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v129
        v_lshlrev_b32 v83, 4, v129
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v128
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v128, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v129
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v129, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v130
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v131
        v_lshlrev_b32 v83, 4, v131
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v132
        v_lshlrev_b32 v83, 4, v132
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v131
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v131, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v132
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v132, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v133
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[128:129], v1, s[32:33] offset:0
        global_load_ubyte v130, v2, s[32:33] offset:0
        global_load_dwordx2 v[131:132], v1, s[34:35] offset:0
        global_load_ubyte v133, v2, s[34:35] offset:0
        s_wait_dscnt 5
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[160:163], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[160:163], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[164:167], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[164:167], v[124:127], v[104:111]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        v_dual_fmac_f32 v32, v96, v0 :: v_dual_fmac_f32 v33, v97, v13
        v_dual_fmac_f32 v34, v98, v0 :: v_dual_fmac_f32 v35, v99, v13
        v_dual_fmac_f32 v36, v100, v0 :: v_dual_fmac_f32 v37, v101, v13
        v_dual_fmac_f32 v38, v102, v0 :: v_dual_fmac_f32 v39, v103, v13
        v_dual_fmac_f32 v40, v104, v14 :: v_dual_fmac_f32 v41, v105, v15
        v_dual_fmac_f32 v42, v106, v14 :: v_dual_fmac_f32 v43, v107, v15
        v_dual_fmac_f32 v44, v108, v14 :: v_dual_fmac_f32 v45, v109, v15
        v_dual_fmac_f32 v46, v110, v14 :: v_dual_fmac_f32 v47, v111, v15
        ds_load_b128 v[152:155], v8 offset:4096
        ds_load_b128 v[156:159], v8 offset:6144
        ds_load_b128 v[160:163], v8 offset:4608
        ds_load_b128 v[164:167], v8 offset:6656
        s_wait_dscnt 7
        v_wmma_f32_16x16x16_bf16 v[80:87], v[168:171], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[168:171], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[172:175], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[172:175], v[124:127], v[88:95]
        v_dual_fmac_f32 v48, v80, v0 :: v_dual_fmac_f32 v49, v81, v13
        v_dual_fmac_f32 v50, v82, v0 :: v_dual_fmac_f32 v51, v83, v13
        v_dual_fmac_f32 v52, v84, v0 :: v_dual_fmac_f32 v53, v85, v13
        v_dual_fmac_f32 v54, v86, v0 :: v_dual_fmac_f32 v55, v87, v13
        v_dual_fmac_f32 v56, v88, v14 :: v_dual_fmac_f32 v57, v89, v15
        v_dual_fmac_f32 v58, v90, v14 :: v_dual_fmac_f32 v59, v91, v15
        v_dual_fmac_f32 v60, v92, v14 :: v_dual_fmac_f32 v61, v93, v15
        v_dual_fmac_f32 v62, v94, v14 :: v_dual_fmac_f32 v63, v95, v15
        ds_load_b128 v[168:171], v8 offset:5120
        ds_load_b128 v[172:175], v8 offset:7168
        s_wait_loadcnt 18
        v_and_b32 v80, s50, v134
        v_lshlrev_b32 v83, 4, v134
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v135
        v_lshlrev_b32 v83, 4, v135
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v134
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v134, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v135
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v135, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v136
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v137
        v_lshlrev_b32 v83, 4, v137
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v138
        v_lshlrev_b32 v83, 4, v138
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v137
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v137, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v138
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v138, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v139
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[134:135], v1, s[32:33] offset:17
        global_load_ubyte v136, v2, s[32:33] offset:17
        global_load_dwordx2 v[137:138], v1, s[34:35] offset:17
        global_load_ubyte v139, v2, s[34:35] offset:17
        s_wait_dscnt 2
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[160:163], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[160:163], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[164:167], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[164:167], v[124:127], v[104:111]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        v_dual_fmac_f32 v32, v96, v0 :: v_dual_fmac_f32 v33, v97, v13
        v_dual_fmac_f32 v34, v98, v0 :: v_dual_fmac_f32 v35, v99, v13
        v_dual_fmac_f32 v36, v100, v0 :: v_dual_fmac_f32 v37, v101, v13
        v_dual_fmac_f32 v38, v102, v0 :: v_dual_fmac_f32 v39, v103, v13
        v_dual_fmac_f32 v40, v104, v14 :: v_dual_fmac_f32 v41, v105, v15
        v_dual_fmac_f32 v42, v106, v14 :: v_dual_fmac_f32 v43, v107, v15
        v_dual_fmac_f32 v44, v108, v14 :: v_dual_fmac_f32 v45, v109, v15
        v_dual_fmac_f32 v46, v110, v14 :: v_dual_fmac_f32 v47, v111, v15
        ds_load_b128 v[152:155], v8 offset:8192
        ds_load_b128 v[156:159], v8 offset:10240
        ds_load_b128 v[160:163], v8 offset:8704
        ds_load_b128 v[164:167], v8 offset:10752
        s_wait_dscnt 4
        v_wmma_f32_16x16x16_bf16 v[80:87], v[168:171], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[168:171], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[172:175], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[172:175], v[124:127], v[88:95]
        v_dual_fmac_f32 v48, v80, v0 :: v_dual_fmac_f32 v49, v81, v13
        v_dual_fmac_f32 v50, v82, v0 :: v_dual_fmac_f32 v51, v83, v13
        v_dual_fmac_f32 v52, v84, v0 :: v_dual_fmac_f32 v53, v85, v13
        v_dual_fmac_f32 v54, v86, v0 :: v_dual_fmac_f32 v55, v87, v13
        v_dual_fmac_f32 v56, v88, v14 :: v_dual_fmac_f32 v57, v89, v15
        v_dual_fmac_f32 v58, v90, v14 :: v_dual_fmac_f32 v59, v91, v15
        v_dual_fmac_f32 v60, v92, v14 :: v_dual_fmac_f32 v61, v93, v15
        v_dual_fmac_f32 v62, v94, v14 :: v_dual_fmac_f32 v63, v95, v15
        ds_load_b128 v[168:171], v8 offset:9216
        ds_load_b128 v[172:175], v8 offset:11264
        s_wait_loadcnt 18
        v_and_b32 v80, s50, v140
        v_lshlrev_b32 v83, 4, v140
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v141
        v_lshlrev_b32 v83, 4, v141
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v140
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v140, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v141
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v141, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v142
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v143
        v_lshlrev_b32 v83, 4, v143
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v144
        v_lshlrev_b32 v83, 4, v144
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v143
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v143, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v144
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v144, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v145
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[140:141], v1, s[32:33] offset:34
        global_load_ubyte v142, v2, s[32:33] offset:34
        global_load_dwordx2 v[143:144], v1, s[34:35] offset:34
        global_load_ubyte v145, v2, s[34:35] offset:34
        s_wait_dscnt 2
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[160:163], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[160:163], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[164:167], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[164:167], v[124:127], v[104:111]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        v_dual_fmac_f32 v32, v96, v0 :: v_dual_fmac_f32 v33, v97, v13
        v_dual_fmac_f32 v34, v98, v0 :: v_dual_fmac_f32 v35, v99, v13
        v_dual_fmac_f32 v36, v100, v0 :: v_dual_fmac_f32 v37, v101, v13
        v_dual_fmac_f32 v38, v102, v0 :: v_dual_fmac_f32 v39, v103, v13
        v_dual_fmac_f32 v40, v104, v14 :: v_dual_fmac_f32 v41, v105, v15
        v_dual_fmac_f32 v42, v106, v14 :: v_dual_fmac_f32 v43, v107, v15
        v_dual_fmac_f32 v44, v108, v14 :: v_dual_fmac_f32 v45, v109, v15
        v_dual_fmac_f32 v46, v110, v14 :: v_dual_fmac_f32 v47, v111, v15
        ds_load_b128 v[152:155], v8 offset:12288
        ds_load_b128 v[156:159], v8 offset:14336
        ds_load_b128 v[160:163], v8 offset:12800
        ds_load_b128 v[164:167], v8 offset:14848
        s_wait_dscnt 4
        v_wmma_f32_16x16x16_bf16 v[80:87], v[168:171], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[168:171], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[172:175], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[172:175], v[124:127], v[88:95]
        v_dual_fmac_f32 v48, v80, v0 :: v_dual_fmac_f32 v49, v81, v13
        v_dual_fmac_f32 v50, v82, v0 :: v_dual_fmac_f32 v51, v83, v13
        v_dual_fmac_f32 v52, v84, v0 :: v_dual_fmac_f32 v53, v85, v13
        v_dual_fmac_f32 v54, v86, v0 :: v_dual_fmac_f32 v55, v87, v13
        v_dual_fmac_f32 v56, v88, v14 :: v_dual_fmac_f32 v57, v89, v15
        v_dual_fmac_f32 v58, v90, v14 :: v_dual_fmac_f32 v59, v91, v15
        v_dual_fmac_f32 v60, v92, v14 :: v_dual_fmac_f32 v61, v93, v15
        v_dual_fmac_f32 v62, v94, v14 :: v_dual_fmac_f32 v63, v95, v15
        ds_load_b128 v[168:171], v8 offset:13312
        ds_load_b128 v[172:175], v8 offset:15360
        s_wait_loadcnt 18
        v_and_b32 v80, s50, v146
        v_lshlrev_b32 v83, 4, v146
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v147
        v_lshlrev_b32 v83, 4, v147
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v146
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v146, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v147
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v147, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v148
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v149
        v_lshlrev_b32 v83, 4, v149
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v150
        v_lshlrev_b32 v83, 4, v150
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v149
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v149, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v150
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v150, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v151
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[146:147], v1, s[32:33] offset:51
        global_load_ubyte v148, v2, s[32:33] offset:51
        global_load_dwordx2 v[149:150], v1, s[34:35] offset:51
        global_load_ubyte v151, v2, s[34:35] offset:51
        s_wait_dscnt 2
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[160:163], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[160:163], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[164:167], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[164:167], v[124:127], v[104:111]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        v_dual_fmac_f32 v32, v96, v0 :: v_dual_fmac_f32 v33, v97, v13
        v_dual_fmac_f32 v34, v98, v0 :: v_dual_fmac_f32 v35, v99, v13
        v_dual_fmac_f32 v36, v100, v0 :: v_dual_fmac_f32 v37, v101, v13
        v_dual_fmac_f32 v38, v102, v0 :: v_dual_fmac_f32 v39, v103, v13
        v_dual_fmac_f32 v40, v104, v14 :: v_dual_fmac_f32 v41, v105, v15
        v_dual_fmac_f32 v42, v106, v14 :: v_dual_fmac_f32 v43, v107, v15
        v_dual_fmac_f32 v44, v108, v14 :: v_dual_fmac_f32 v45, v109, v15
        v_dual_fmac_f32 v46, v110, v14 :: v_dual_fmac_f32 v47, v111, v15
        s_wait_dscnt 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[168:171], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[168:171], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[172:175], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[172:175], v[124:127], v[88:95]
        v_dual_fmac_f32 v48, v80, v0 :: v_dual_fmac_f32 v49, v81, v13
        v_dual_fmac_f32 v50, v82, v0 :: v_dual_fmac_f32 v51, v83, v13
        v_dual_fmac_f32 v52, v84, v0 :: v_dual_fmac_f32 v53, v85, v13
        v_dual_fmac_f32 v54, v86, v0 :: v_dual_fmac_f32 v55, v87, v13
        v_dual_fmac_f32 v56, v88, v14 :: v_dual_fmac_f32 v57, v89, v15
        v_dual_fmac_f32 v58, v90, v14 :: v_dual_fmac_f32 v59, v91, v15
        v_dual_fmac_f32 v60, v92, v14 :: v_dual_fmac_f32 v61, v93, v15
        v_dual_fmac_f32 v62, v94, v14 :: v_dual_fmac_f32 v63, v95, v15
        v_xor_b32 v8, 16384, v8
        s_barrier_signal -1
        s_barrier_wait -1
        s_sub_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s24, 0
        s_cbranch_scc0 .Lturn3
        s_branch .Lsums
.Lrecord2:
        global_load_dwordx4 v[184:187], v3, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v3, s[6:7] offset:16
        global_load_dwordx4 v[192:195], v4, s[6:7] offset:0
        global_load_dwordx4 v[196:199], v4, s[6:7] offset:16
        s_wait_loadcnt 0
        v_maximum3_f32 v80, |v184|, |v185|, |v186|
        v_maximum3_f32 v81, |v187|, |v188|, |v189|
        v_maximum3_f32 v82, |v190|, |v191|, v9
        v_maximum3_f32 v9, v80, v81, v82
        v_bfe_u32 v80, v184, 16, 1
        v_bfe_u32 v81, v185, 16, 1
        v_bfe_u32 v82, v186, 16, 1
        v_bfe_u32 v83, v187, 16, 1
        v_bfe_u32 v84, v188, 16, 1
        v_bfe_u32 v85, v189, 16, 1
        v_bfe_u32 v86, v190, 16, 1
        v_bfe_u32 v87, v191, 16, 1
        v_add3_u32 v184, v184, v80, s61
        v_add3_u32 v185, v185, v81, s61
        v_add3_u32 v186, v186, v82, s61
        v_add3_u32 v187, v187, v83, s61
        v_add3_u32 v188, v188, v84, s61
        v_add3_u32 v189, v189, v85, s61
        v_add3_u32 v190, v190, v86, s61
        v_add3_u32 v191, v191, v87, s61
        v_perm_b32 v184, v185, v184, s60
        v_perm_b32 v185, v187, v186, s60
        v_perm_b32 v186, v189, v188, s60
        v_perm_b32 v187, v191, v190, s60
        ds_store_b128 v7, v[184:187] offset:0
        v_maximum3_f32 v80, |v192|, |v193|, |v194|
        v_maximum3_f32 v81, |v195|, |v196|, |v197|
        v_maximum3_f32 v82, |v198|, |v199|, v10
        v_maximum3_f32 v10, v80, v81, v82
        v_bfe_u32 v80, v192, 16, 1
        v_bfe_u32 v81, v193, 16, 1
        v_bfe_u32 v82, v194, 16, 1
        v_bfe_u32 v83, v195, 16, 1
        v_bfe_u32 v84, v196, 16, 1
        v_bfe_u32 v85, v197, 16, 1
        v_bfe_u32 v86, v198, 16, 1
        v_bfe_u32 v87, v199, 16, 1
        v_add3_u32 v192, v192, v80, s61
        v_add3_u32 v193, v193, v81, s61
        v_add3_u32 v194, v194, v82, s61
        v_add3_u32 v195, v195, v83, s61
        v_add3_u32 v196, v196, v84, s61
        v_add3_u32 v197, v197, v85, s61
        v_add3_u32 v198, v198, v86, s61
        v_add3_u32 v199, v199, v87, s61
        v_perm_b32 v192, v193, v192, s60
        v_perm_b32 v193, v195, v194, s60
        v_perm_b32 v194, v197, v196, s60
        v_perm_b32 v195, v199, v198, s60
        ds_store_b128 v7, v[192:195] offset:512
        v_add_nc_u32 v3, 512, v3
        v_add_nc_u32 v4, 512, v4
        global_load_dwordx4 v[184:187], v3, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v3, s[6:7] offset:16
        global_load_dwordx4 v[192:195], v4, s[6:7] offset:0
        global_load_dwordx4 v[196:199], v4, s[6:7] offset:16
        global_load_dwordx2 v[128:129], v1, s[32:33] offset:0
        global_load_ubyte v130, v2, s[32:33] offset:0
        global_load_dwordx2 v[131:132], v1, s[34:35] offset:0
        global_load_ubyte v133, v2, s[34:35] offset:0
        global_load_dwordx2 v[134:135], v1, s[32:33] offset:17
        global_load_ubyte v136, v2, s[32:33] offset:17
        global_load_dwordx2 v[137:138], v1, s[34:35] offset:17
        global_load_ubyte v139, v2, s[34:35] offset:17
        global_load_dwordx2 v[140:141], v1, s[32:33] offset:34
        global_load_ubyte v142, v2, s[32:33] offset:34
        global_load_dwordx2 v[143:144], v1, s[34:35] offset:34
        global_load_ubyte v145, v2, s[34:35] offset:34
        global_load_dwordx2 v[146:147], v1, s[32:33] offset:51
        global_load_ubyte v148, v2, s[32:33] offset:51
        global_load_dwordx2 v[149:150], v1, s[34:35] offset:51
        global_load_ubyte v151, v2, s[34:35] offset:51
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
.Lturn2:
        ds_load_b128 v[152:155], v8 offset:0
        ds_load_b128 v[156:159], v8 offset:2048
        ds_load_b128 v[160:163], v8 offset:512
        ds_load_b128 v[164:167], v8 offset:2560
        s_wait_loadcnt 16
        v_xor_b32 v7, 16384, v7
        v_add_nc_u32 v1, 68, v1
        v_add_nc_u32 v2, 68, v2
        s_cmp_eq_u32 s24, 1
        s_cbranch_scc0 .Lmore2
        v_sub_nc_u32 v1, v1, s15
        v_sub_nc_u32 v2, v2, s15
.Lmore2:
        v_maximum3_f32 v80, |v184|, |v185|, |v186|
        v_maximum3_f32 v81, |v187|, |v188|, |v189|
        v_maximum3_f32 v82, |v190|, |v191|, v9
        v_maximum3_f32 v9, v80, v81, v82
        v_bfe_u32 v80, v184, 16, 1
        v_bfe_u32 v81, v185, 16, 1
        v_bfe_u32 v82, v186, 16, 1
        v_bfe_u32 v83, v187, 16, 1
        v_bfe_u32 v84, v188, 16, 1
        v_bfe_u32 v85, v189, 16, 1
        v_bfe_u32 v86, v190, 16, 1
        v_bfe_u32 v87, v191, 16, 1
        v_add3_u32 v184, v184, v80, s61
        v_add3_u32 v185, v185, v81, s61
        v_add3_u32 v186, v186, v82, s61
        v_add3_u32 v187, v187, v83, s61
        v_add3_u32 v188, v188, v84, s61
        v_add3_u32 v189, v189, v85, s61
        v_add3_u32 v190, v190, v86, s61
        v_add3_u32 v191, v191, v87, s61
        v_perm_b32 v184, v185, v184, s60
        v_perm_b32 v185, v187, v186, s60
        v_perm_b32 v186, v189, v188, s60
        v_perm_b32 v187, v191, v190, s60
        ds_store_b128 v7, v[184:187] offset:0
        v_maximum3_f32 v80, |v192|, |v193|, |v194|
        v_maximum3_f32 v81, |v195|, |v196|, |v197|
        v_maximum3_f32 v82, |v198|, |v199|, v10
        v_maximum3_f32 v10, v80, v81, v82
        v_bfe_u32 v80, v192, 16, 1
        v_bfe_u32 v81, v193, 16, 1
        v_bfe_u32 v82, v194, 16, 1
        v_bfe_u32 v83, v195, 16, 1
        v_bfe_u32 v84, v196, 16, 1
        v_bfe_u32 v85, v197, 16, 1
        v_bfe_u32 v86, v198, 16, 1
        v_bfe_u32 v87, v199, 16, 1
        v_add3_u32 v192, v192, v80, s61
        v_add3_u32 v193, v193, v81, s61
        v_add3_u32 v194, v194, v82, s61
        v_add3_u32 v195, v195, v83, s61
        v_add3_u32 v196, v196, v84, s61
        v_add3_u32 v197, v197, v85, s61
        v_add3_u32 v198, v198, v86, s61
        v_add3_u32 v199, v199, v87, s61
        v_perm_b32 v192, v193, v192, s60
        v_perm_b32 v193, v195, v194, s60
        v_perm_b32 v194, v197, v196, s60
        v_perm_b32 v195, v199, v198, s60
        ds_store_b128 v7, v[192:195] offset:512
        v_add_nc_u32 v3, 512, v3
        v_add_nc_u32 v4, 512, v4
        s_cmp_eq_u32 s24, 2
        s_cbranch_scc0 .Lahead2
        v_sub_nc_u32 v3, v3, s25
        v_sub_nc_u32 v4, v4, s25
.Lahead2:
        global_load_dwordx4 v[184:187], v3, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v3, s[6:7] offset:16
        global_load_dwordx4 v[192:195], v4, s[6:7] offset:0
        global_load_dwordx4 v[196:199], v4, s[6:7] offset:16
        s_wait_loadcnt 16
        v_and_b32 v80, s50, v128
        v_lshlrev_b32 v83, 4, v128
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v129
        v_lshlrev_b32 v83, 4, v129
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v128
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v128, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v129
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v129, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v130
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v131
        v_lshlrev_b32 v83, 4, v131
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v132
        v_lshlrev_b32 v83, 4, v132
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v131
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v131, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v132
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v132, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v133
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[128:129], v1, s[32:33] offset:0
        global_load_ubyte v130, v2, s[32:33] offset:0
        global_load_dwordx2 v[131:132], v1, s[34:35] offset:0
        global_load_ubyte v133, v2, s[34:35] offset:0
        s_wait_dscnt 2
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[160:163], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[160:163], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[164:167], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[164:167], v[124:127], v[104:111]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        v_dual_fmac_f32 v32, v96, v0 :: v_dual_fmac_f32 v33, v97, v13
        v_dual_fmac_f32 v34, v98, v0 :: v_dual_fmac_f32 v35, v99, v13
        v_dual_fmac_f32 v36, v100, v0 :: v_dual_fmac_f32 v37, v101, v13
        v_dual_fmac_f32 v38, v102, v0 :: v_dual_fmac_f32 v39, v103, v13
        v_dual_fmac_f32 v40, v104, v14 :: v_dual_fmac_f32 v41, v105, v15
        v_dual_fmac_f32 v42, v106, v14 :: v_dual_fmac_f32 v43, v107, v15
        v_dual_fmac_f32 v44, v108, v14 :: v_dual_fmac_f32 v45, v109, v15
        v_dual_fmac_f32 v46, v110, v14 :: v_dual_fmac_f32 v47, v111, v15
        ds_load_b128 v[152:155], v8 offset:4096
        ds_load_b128 v[156:159], v8 offset:6144
        ds_load_b128 v[160:163], v8 offset:4608
        ds_load_b128 v[164:167], v8 offset:6656
        s_wait_loadcnt 16
        v_and_b32 v80, s50, v134
        v_lshlrev_b32 v83, 4, v134
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v135
        v_lshlrev_b32 v83, 4, v135
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v134
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v134, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v135
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v135, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v136
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v137
        v_lshlrev_b32 v83, 4, v137
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v138
        v_lshlrev_b32 v83, 4, v138
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v137
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v137, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v138
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v138, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v139
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[134:135], v1, s[32:33] offset:17
        global_load_ubyte v136, v2, s[32:33] offset:17
        global_load_dwordx2 v[137:138], v1, s[34:35] offset:17
        global_load_ubyte v139, v2, s[34:35] offset:17
        s_wait_dscnt 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[160:163], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[160:163], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[164:167], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[164:167], v[124:127], v[104:111]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        v_dual_fmac_f32 v32, v96, v0 :: v_dual_fmac_f32 v33, v97, v13
        v_dual_fmac_f32 v34, v98, v0 :: v_dual_fmac_f32 v35, v99, v13
        v_dual_fmac_f32 v36, v100, v0 :: v_dual_fmac_f32 v37, v101, v13
        v_dual_fmac_f32 v38, v102, v0 :: v_dual_fmac_f32 v39, v103, v13
        v_dual_fmac_f32 v40, v104, v14 :: v_dual_fmac_f32 v41, v105, v15
        v_dual_fmac_f32 v42, v106, v14 :: v_dual_fmac_f32 v43, v107, v15
        v_dual_fmac_f32 v44, v108, v14 :: v_dual_fmac_f32 v45, v109, v15
        v_dual_fmac_f32 v46, v110, v14 :: v_dual_fmac_f32 v47, v111, v15
        ds_load_b128 v[152:155], v8 offset:8192
        ds_load_b128 v[156:159], v8 offset:10240
        ds_load_b128 v[160:163], v8 offset:8704
        ds_load_b128 v[164:167], v8 offset:10752
        s_wait_loadcnt 16
        v_and_b32 v80, s50, v140
        v_lshlrev_b32 v83, 4, v140
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v141
        v_lshlrev_b32 v83, 4, v141
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v140
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v140, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v141
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v141, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v142
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v143
        v_lshlrev_b32 v83, 4, v143
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v144
        v_lshlrev_b32 v83, 4, v144
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v143
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v143, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v144
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v144, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v145
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[140:141], v1, s[32:33] offset:34
        global_load_ubyte v142, v2, s[32:33] offset:34
        global_load_dwordx2 v[143:144], v1, s[34:35] offset:34
        global_load_ubyte v145, v2, s[34:35] offset:34
        s_wait_dscnt 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[160:163], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[160:163], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[164:167], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[164:167], v[124:127], v[104:111]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        v_dual_fmac_f32 v32, v96, v0 :: v_dual_fmac_f32 v33, v97, v13
        v_dual_fmac_f32 v34, v98, v0 :: v_dual_fmac_f32 v35, v99, v13
        v_dual_fmac_f32 v36, v100, v0 :: v_dual_fmac_f32 v37, v101, v13
        v_dual_fmac_f32 v38, v102, v0 :: v_dual_fmac_f32 v39, v103, v13
        v_dual_fmac_f32 v40, v104, v14 :: v_dual_fmac_f32 v41, v105, v15
        v_dual_fmac_f32 v42, v106, v14 :: v_dual_fmac_f32 v43, v107, v15
        v_dual_fmac_f32 v44, v108, v14 :: v_dual_fmac_f32 v45, v109, v15
        v_dual_fmac_f32 v46, v110, v14 :: v_dual_fmac_f32 v47, v111, v15
        ds_load_b128 v[152:155], v8 offset:12288
        ds_load_b128 v[156:159], v8 offset:14336
        ds_load_b128 v[160:163], v8 offset:12800
        ds_load_b128 v[164:167], v8 offset:14848
        s_wait_loadcnt 16
        v_and_b32 v80, s50, v146
        v_lshlrev_b32 v83, 4, v146
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v147
        v_lshlrev_b32 v83, 4, v147
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v146
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v146, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v147
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v147, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v148
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v149
        v_lshlrev_b32 v83, 4, v149
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v150
        v_lshlrev_b32 v83, 4, v150
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v149
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v149, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v150
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v150, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v151
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[146:147], v1, s[32:33] offset:51
        global_load_ubyte v148, v2, s[32:33] offset:51
        global_load_dwordx2 v[149:150], v1, s[34:35] offset:51
        global_load_ubyte v151, v2, s[34:35] offset:51
        s_wait_dscnt 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[96:103], v[160:163], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[104:111], v[160:163], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_wmma_f32_16x16x16_bf16 v[96:103], v[164:167], v[116:119], v[96:103]
        v_wmma_f32_16x16x16_bf16 v[104:111], v[164:167], v[124:127], v[104:111]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        v_dual_fmac_f32 v32, v96, v0 :: v_dual_fmac_f32 v33, v97, v13
        v_dual_fmac_f32 v34, v98, v0 :: v_dual_fmac_f32 v35, v99, v13
        v_dual_fmac_f32 v36, v100, v0 :: v_dual_fmac_f32 v37, v101, v13
        v_dual_fmac_f32 v38, v102, v0 :: v_dual_fmac_f32 v39, v103, v13
        v_dual_fmac_f32 v40, v104, v14 :: v_dual_fmac_f32 v41, v105, v15
        v_dual_fmac_f32 v42, v106, v14 :: v_dual_fmac_f32 v43, v107, v15
        v_dual_fmac_f32 v44, v108, v14 :: v_dual_fmac_f32 v45, v109, v15
        v_dual_fmac_f32 v46, v110, v14 :: v_dual_fmac_f32 v47, v111, v15
        v_xor_b32 v8, 16384, v8
        s_barrier_signal -1
        s_barrier_wait -1
        s_sub_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s24, 0
        s_cbranch_scc0 .Lturn2
        s_branch .Lsums
.Lrecord1:
        global_load_dwordx4 v[184:187], v3, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v3, s[6:7] offset:16
        s_wait_loadcnt 0
        v_maximum3_f32 v80, |v184|, |v185|, |v186|
        v_maximum3_f32 v81, |v187|, |v188|, |v189|
        v_maximum3_f32 v82, |v190|, |v191|, v9
        v_maximum3_f32 v9, v80, v81, v82
        v_bfe_u32 v80, v184, 16, 1
        v_bfe_u32 v81, v185, 16, 1
        v_bfe_u32 v82, v186, 16, 1
        v_bfe_u32 v83, v187, 16, 1
        v_bfe_u32 v84, v188, 16, 1
        v_bfe_u32 v85, v189, 16, 1
        v_bfe_u32 v86, v190, 16, 1
        v_bfe_u32 v87, v191, 16, 1
        v_add3_u32 v184, v184, v80, s61
        v_add3_u32 v185, v185, v81, s61
        v_add3_u32 v186, v186, v82, s61
        v_add3_u32 v187, v187, v83, s61
        v_add3_u32 v188, v188, v84, s61
        v_add3_u32 v189, v189, v85, s61
        v_add3_u32 v190, v190, v86, s61
        v_add3_u32 v191, v191, v87, s61
        v_perm_b32 v184, v185, v184, s60
        v_perm_b32 v185, v187, v186, s60
        v_perm_b32 v186, v189, v188, s60
        v_perm_b32 v187, v191, v190, s60
        ds_store_b128 v7, v[184:187] offset:0
        v_add_nc_u32 v3, 512, v3
        global_load_dwordx4 v[184:187], v3, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v3, s[6:7] offset:16
        global_load_dwordx2 v[128:129], v1, s[32:33] offset:0
        global_load_ubyte v130, v2, s[32:33] offset:0
        global_load_dwordx2 v[131:132], v1, s[34:35] offset:0
        global_load_ubyte v133, v2, s[34:35] offset:0
        global_load_dwordx2 v[134:135], v1, s[32:33] offset:17
        global_load_ubyte v136, v2, s[32:33] offset:17
        global_load_dwordx2 v[137:138], v1, s[34:35] offset:17
        global_load_ubyte v139, v2, s[34:35] offset:17
        global_load_dwordx2 v[140:141], v1, s[32:33] offset:34
        global_load_ubyte v142, v2, s[32:33] offset:34
        global_load_dwordx2 v[143:144], v1, s[34:35] offset:34
        global_load_ubyte v145, v2, s[34:35] offset:34
        global_load_dwordx2 v[146:147], v1, s[32:33] offset:51
        global_load_ubyte v148, v2, s[32:33] offset:51
        global_load_dwordx2 v[149:150], v1, s[34:35] offset:51
        global_load_ubyte v151, v2, s[34:35] offset:51
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
.Lturn1:
        ds_load_b128 v[152:155], v8 offset:0
        ds_load_b128 v[156:159], v8 offset:2048
        s_wait_loadcnt 16
        v_xor_b32 v7, 16384, v7
        v_add_nc_u32 v1, 68, v1
        v_add_nc_u32 v2, 68, v2
        s_cmp_eq_u32 s24, 1
        s_cbranch_scc0 .Lmore1
        v_sub_nc_u32 v1, v1, s15
        v_sub_nc_u32 v2, v2, s15
.Lmore1:
        v_maximum3_f32 v80, |v184|, |v185|, |v186|
        v_maximum3_f32 v81, |v187|, |v188|, |v189|
        v_maximum3_f32 v82, |v190|, |v191|, v9
        v_maximum3_f32 v9, v80, v81, v82
        v_bfe_u32 v80, v184, 16, 1
        v_bfe_u32 v81, v185, 16, 1
        v_bfe_u32 v82, v186, 16, 1
        v_bfe_u32 v83, v187, 16, 1
        v_bfe_u32 v84, v188, 16, 1
        v_bfe_u32 v85, v189, 16, 1
        v_bfe_u32 v86, v190, 16, 1
        v_bfe_u32 v87, v191, 16, 1
        v_add3_u32 v184, v184, v80, s61
        v_add3_u32 v185, v185, v81, s61
        v_add3_u32 v186, v186, v82, s61
        v_add3_u32 v187, v187, v83, s61
        v_add3_u32 v188, v188, v84, s61
        v_add3_u32 v189, v189, v85, s61
        v_add3_u32 v190, v190, v86, s61
        v_add3_u32 v191, v191, v87, s61
        v_perm_b32 v184, v185, v184, s60
        v_perm_b32 v185, v187, v186, s60
        v_perm_b32 v186, v189, v188, s60
        v_perm_b32 v187, v191, v190, s60
        ds_store_b128 v7, v[184:187] offset:0
        v_add_nc_u32 v3, 512, v3
        s_cmp_eq_u32 s24, 2
        s_cbranch_scc0 .Lahead1
        v_sub_nc_u32 v3, v3, s25
.Lahead1:
        global_load_dwordx4 v[184:187], v3, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v3, s[6:7] offset:16
        s_wait_loadcnt 14
        v_and_b32 v80, s50, v128
        v_lshlrev_b32 v83, 4, v128
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v129
        v_lshlrev_b32 v83, 4, v129
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v128
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v128, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v129
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v129, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v130
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v131
        v_lshlrev_b32 v83, 4, v131
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v132
        v_lshlrev_b32 v83, 4, v132
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v131
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v131, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v132
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v132, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v133
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[128:129], v1, s[32:33] offset:0
        global_load_ubyte v130, v2, s[32:33] offset:0
        global_load_dwordx2 v[131:132], v1, s[34:35] offset:0
        global_load_ubyte v133, v2, s[34:35] offset:0
        s_wait_dscnt 1
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        ds_load_b128 v[152:155], v8 offset:4096
        ds_load_b128 v[156:159], v8 offset:6144
        s_wait_loadcnt 14
        v_and_b32 v80, s50, v134
        v_lshlrev_b32 v83, 4, v134
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v135
        v_lshlrev_b32 v83, 4, v135
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v134
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v134, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v135
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v135, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v136
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v137
        v_lshlrev_b32 v83, 4, v137
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v138
        v_lshlrev_b32 v83, 4, v138
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v137
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v137, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v138
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v138, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v139
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[134:135], v1, s[32:33] offset:17
        global_load_ubyte v136, v2, s[32:33] offset:17
        global_load_dwordx2 v[137:138], v1, s[34:35] offset:17
        global_load_ubyte v139, v2, s[34:35] offset:17
        s_wait_dscnt 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        ds_load_b128 v[152:155], v8 offset:8192
        ds_load_b128 v[156:159], v8 offset:10240
        s_wait_loadcnt 14
        v_and_b32 v80, s50, v140
        v_lshlrev_b32 v83, 4, v140
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v141
        v_lshlrev_b32 v83, 4, v141
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v140
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v140, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v141
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v141, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v142
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v143
        v_lshlrev_b32 v83, 4, v143
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v144
        v_lshlrev_b32 v83, 4, v144
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v143
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v143, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v144
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v144, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v145
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[140:141], v1, s[32:33] offset:34
        global_load_ubyte v142, v2, s[32:33] offset:34
        global_load_dwordx2 v[143:144], v1, s[34:35] offset:34
        global_load_ubyte v145, v2, s[34:35] offset:34
        s_wait_dscnt 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        ds_load_b128 v[152:155], v8 offset:12288
        ds_load_b128 v[156:159], v8 offset:14336
        s_wait_loadcnt 14
        v_and_b32 v80, s50, v146
        v_lshlrev_b32 v83, 4, v146
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v112, v82, v81, s56
        v_perm_b32 v113, v82, v81, s57
        v_and_b32 v80, s50, v147
        v_lshlrev_b32 v83, 4, v147
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v114, v82, v81, s56
        v_perm_b32 v115, v82, v81, s57
        v_lshrrev_b32 v80, 4, v146
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v146, s51, v82
        v_perm_b32 v116, v82, v81, s56
        v_perm_b32 v117, v82, v81, s57
        v_lshrrev_b32 v80, 4, v147
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v147, s51, v82
        v_perm_b32 v118, v82, v81, s56
        v_perm_b32 v119, v82, v81, s57
        v_lshlrev_b32 v0, 23, v148
        v_max_u32 v0, 0x400000, v0
        v_mov_b32 v13, v0
        v_and_b32 v80, s50, v149
        v_lshlrev_b32 v83, 4, v149
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v120, v82, v81, s56
        v_perm_b32 v121, v82, v81, s57
        v_and_b32 v80, s50, v150
        v_lshlrev_b32 v83, 4, v150
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v83, s51, v82
        v_perm_b32 v122, v82, v81, s56
        v_perm_b32 v123, v82, v81, s57
        v_lshrrev_b32 v80, 4, v149
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v149, s51, v82
        v_perm_b32 v124, v82, v81, s56
        v_perm_b32 v125, v82, v81, s57
        v_lshrrev_b32 v80, 4, v150
        v_and_b32 v80, s50, v80
        v_perm_b32 v82, s55, s54, v80
        v_perm_b32 v81, s53, s52, v80
        v_and_or_b32 v82, v150, s51, v82
        v_perm_b32 v126, v82, v81, s56
        v_perm_b32 v127, v82, v81, s57
        v_lshlrev_b32 v14, 23, v151
        v_max_u32 v14, 0x400000, v14
        v_mov_b32 v15, v14
        global_load_dwordx2 v[146:147], v1, s[32:33] offset:51
        global_load_ubyte v148, v2, s[32:33] offset:51
        global_load_dwordx2 v[149:150], v1, s[34:35] offset:51
        global_load_ubyte v151, v2, s[34:35] offset:51
        s_wait_dscnt 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[152:155], v[112:115], 0
        v_wmma_f32_16x16x16_bf16 v[88:95], v[152:155], v[120:123], 0
        v_wmma_f32_16x16x16_bf16 v[80:87], v[156:159], v[116:119], v[80:87]
        v_wmma_f32_16x16x16_bf16 v[88:95], v[156:159], v[124:127], v[88:95]
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v13
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v13
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v13
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v13
        v_dual_fmac_f32 v24, v88, v14 :: v_dual_fmac_f32 v25, v89, v15
        v_dual_fmac_f32 v26, v90, v14 :: v_dual_fmac_f32 v27, v91, v15
        v_dual_fmac_f32 v28, v92, v14 :: v_dual_fmac_f32 v29, v93, v15
        v_dual_fmac_f32 v30, v94, v14 :: v_dual_fmac_f32 v31, v95, v15
        v_xor_b32 v8, 16384, v8
        s_barrier_signal -1
        s_barrier_wait -1
        s_sub_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s24, 0
        s_cbranch_scc0 .Lturn1
        s_branch .Lsums
.Lsums:
        s_wait_loadcnt 0
        v_mbcnt_lo_u32_b32 v184, -1, 0
        v_lshrrev_b32 v185, 4, v184
        v_and_b32 v184, 15, v184
        // a one in the fault word of a source row with a value that BF16 does not hold
        v_cmp_ngt_f32 vcc_lo, s62, v9
        s_cbranch_vccz .Lheld0
        v_add_nc_u32 v186, 0, v184
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v186
        v_lshlrev_b32 v192, 2, v186
        global_load_dword v192, v192, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v192, 2, v192
        v_mov_b32 v193, 1
        global_store_dword v192, v193, s[20:21]
        s_mov_b32 exec_lo, -1
.Lheld0:
        v_cmp_ngt_f32 vcc_lo, s62, v10
        s_cbranch_vccz .Lheld1
        v_add_nc_u32 v186, 16, v184
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v186
        v_lshlrev_b32 v192, 2, v186
        global_load_dword v192, v192, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v192, 2, v192
        v_mov_b32 v193, 1
        global_store_dword v192, v193, s[20:21]
        s_mov_b32 exec_lo, -1
.Lheld1:
        v_cmp_ngt_f32 vcc_lo, s62, v11
        s_cbranch_vccz .Lheld2
        v_add_nc_u32 v186, 32, v184
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v186
        v_lshlrev_b32 v192, 2, v186
        global_load_dword v192, v192, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v192, 2, v192
        v_mov_b32 v193, 1
        global_store_dword v192, v193, s[20:21]
        s_mov_b32 exec_lo, -1
.Lheld2:
        v_cmp_ngt_f32 vcc_lo, s62, v12
        s_cbranch_vccz .Lheld3
        v_add_nc_u32 v186, 48, v184
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v186
        v_lshlrev_b32 v192, 2, v186
        global_load_dword v192, v192, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v192, 2, v192
        v_mov_b32 v193, 1
        global_store_dword v192, v193, s[20:21]
        s_mov_b32 exec_lo, -1
.Lheld3:
        // the lane's first slot in a token tile, and its place in that slot's row
        v_lshlrev_b32 v186, 3, v185
        v_mul_u32_u24 v187, s17, v186
        v_lshl_add_u32 v187, v184, 1, v187
        s_mul_i32 s47, s17, 9
        v_maximum3_f32 v192, |v16|, |v17|, |v18|
        v_maximum3_f32 v193, |v19|, |v20|, |v21|
        v_maximum3_f32 v194, |v22|, |v23|, |v24|
        v_maximum3_f32 v195, |v25|, |v26|, |v27|
        v_maximum3_f32 v196, |v28|, |v29|, |v30|
        v_maximum3_f32 v192, v192, v193, v194
        v_maximum3_f32 v195, v195, v196, |v31|
        v_maximum_f32 v192, v192, v195
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v192
        s_cbranch_vccz .Lfinite0
        v_add_nc_u32 v192, 0, v186
        v_maximum_f32 v193, |v16|, |v24|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 1, v186
        v_maximum_f32 v193, |v17|, |v25|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 2, v186
        v_maximum_f32 v193, |v18|, |v26|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 3, v186
        v_maximum_f32 v193, |v19|, |v27|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 4, v186
        v_maximum_f32 v193, |v20|, |v28|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 5, v186
        v_maximum_f32 v193, |v21|, |v29|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 6, v186
        v_maximum_f32 v193, |v22|, |v30|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 7, v186
        v_maximum_f32 v193, |v23|, |v31|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
.Lfinite0:
        v_mov_b32 v192, 0
        v_maximum_f32 v16, v16, v192
        v_mul_f32 v193, 0x3d800000, v16
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        v_cndmask_b32 v16, v199, v195, vcc_lo
        v_mul_f32 v16, 0x41800000, v16
        v_mul_f32 v16, v16, v16
        v_bfe_u32 v192, v16, 16, 1
        v_add3_u32 v16, v16, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v17, v17, v192
        v_mul_f32 v193, 0x3d800000, v17
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v199, v195, vcc_lo
        v_mul_f32 v17, 0x41800000, v17
        v_mul_f32 v17, v17, v17
        v_bfe_u32 v192, v17, 16, 1
        v_add3_u32 v17, v17, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v18, v18, v192
        v_mul_f32 v193, 0x3d800000, v18
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v18, v199, v195, vcc_lo
        v_mul_f32 v18, 0x41800000, v18
        v_mul_f32 v18, v18, v18
        v_bfe_u32 v192, v18, 16, 1
        v_add3_u32 v18, v18, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v19, v19, v192
        v_mul_f32 v193, 0x3d800000, v19
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v199, v195, vcc_lo
        v_mul_f32 v19, 0x41800000, v19
        v_mul_f32 v19, v19, v19
        v_bfe_u32 v192, v19, 16, 1
        v_add3_u32 v19, v19, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v20, v20, v192
        v_mul_f32 v193, 0x3d800000, v20
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v199, v195, vcc_lo
        v_mul_f32 v20, 0x41800000, v20
        v_mul_f32 v20, v20, v20
        v_bfe_u32 v192, v20, 16, 1
        v_add3_u32 v20, v20, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v21, v21, v192
        v_mul_f32 v193, 0x3d800000, v21
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v21, v199, v195, vcc_lo
        v_mul_f32 v21, 0x41800000, v21
        v_mul_f32 v21, v21, v21
        v_bfe_u32 v192, v21, 16, 1
        v_add3_u32 v21, v21, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v22, v22, v192
        v_mul_f32 v193, 0x3d800000, v22
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v199, v195, vcc_lo
        v_mul_f32 v22, 0x41800000, v22
        v_mul_f32 v22, v22, v22
        v_bfe_u32 v192, v22, 16, 1
        v_add3_u32 v22, v22, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v23, v23, v192
        v_mul_f32 v193, 0x3d800000, v23
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, v199, v195, vcc_lo
        v_mul_f32 v23, 0x41800000, v23
        v_mul_f32 v23, v23, v23
        v_bfe_u32 v192, v23, 16, 1
        v_add3_u32 v23, v23, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v24, v24, v192
        v_mul_f32 v193, 0x3d800000, v24
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v24, v199, v195, vcc_lo
        v_mul_f32 v24, 0x41800000, v24
        v_mul_f32 v24, v24, v24
        v_bfe_u32 v192, v24, 16, 1
        v_add3_u32 v24, v24, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v25, v25, v192
        v_mul_f32 v193, 0x3d800000, v25
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, v199, v195, vcc_lo
        v_mul_f32 v25, 0x41800000, v25
        v_mul_f32 v25, v25, v25
        v_bfe_u32 v192, v25, 16, 1
        v_add3_u32 v25, v25, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v26, v26, v192
        v_mul_f32 v193, 0x3d800000, v26
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v26, v199, v195, vcc_lo
        v_mul_f32 v26, 0x41800000, v26
        v_mul_f32 v26, v26, v26
        v_bfe_u32 v192, v26, 16, 1
        v_add3_u32 v26, v26, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v27, v27, v192
        v_mul_f32 v193, 0x3d800000, v27
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v27, v199, v195, vcc_lo
        v_mul_f32 v27, 0x41800000, v27
        v_mul_f32 v27, v27, v27
        v_bfe_u32 v192, v27, 16, 1
        v_add3_u32 v27, v27, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v28, v28, v192
        v_mul_f32 v193, 0x3d800000, v28
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v28, v199, v195, vcc_lo
        v_mul_f32 v28, 0x41800000, v28
        v_mul_f32 v28, v28, v28
        v_bfe_u32 v192, v28, 16, 1
        v_add3_u32 v28, v28, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v29, v29, v192
        v_mul_f32 v193, 0x3d800000, v29
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v29, v199, v195, vcc_lo
        v_mul_f32 v29, 0x41800000, v29
        v_mul_f32 v29, v29, v29
        v_bfe_u32 v192, v29, 16, 1
        v_add3_u32 v29, v29, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v30, v30, v192
        v_mul_f32 v193, 0x3d800000, v30
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v30, v199, v195, vcc_lo
        v_mul_f32 v30, 0x41800000, v30
        v_mul_f32 v30, v30, v30
        v_bfe_u32 v192, v30, 16, 1
        v_add3_u32 v30, v30, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v31, v31, v192
        v_mul_f32 v193, 0x3d800000, v31
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v199, v195, vcc_lo
        v_mul_f32 v31, 0x41800000, v31
        v_mul_f32 v31, v31, v31
        v_bfe_u32 v192, v31, 16, 1
        v_add3_u32 v31, v31, v192, s61
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v16, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v24, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v17, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v25, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v18, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v26, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v19, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v27, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v20, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v28, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v21, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v29, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v22, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v30, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v23, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v31, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s29, 16
        s_cbranch_scc1 .Ldone
        v_add_nc_u32 v186, 9, v186
        v_add_nc_u32 v187, s47, v187
        v_maximum3_f32 v192, |v32|, |v33|, |v34|
        v_maximum3_f32 v193, |v35|, |v36|, |v37|
        v_maximum3_f32 v194, |v38|, |v39|, |v40|
        v_maximum3_f32 v195, |v41|, |v42|, |v43|
        v_maximum3_f32 v196, |v44|, |v45|, |v46|
        v_maximum3_f32 v192, v192, v193, v194
        v_maximum3_f32 v195, v195, v196, |v47|
        v_maximum_f32 v192, v192, v195
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v192
        s_cbranch_vccz .Lfinite1
        v_add_nc_u32 v192, 0, v186
        v_maximum_f32 v193, |v32|, |v40|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 1, v186
        v_maximum_f32 v193, |v33|, |v41|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 2, v186
        v_maximum_f32 v193, |v34|, |v42|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 3, v186
        v_maximum_f32 v193, |v35|, |v43|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 4, v186
        v_maximum_f32 v193, |v36|, |v44|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 5, v186
        v_maximum_f32 v193, |v37|, |v45|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 6, v186
        v_maximum_f32 v193, |v38|, |v46|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 7, v186
        v_maximum_f32 v193, |v39|, |v47|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
.Lfinite1:
        v_mov_b32 v192, 0
        v_maximum_f32 v32, v32, v192
        v_mul_f32 v193, 0x3d800000, v32
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v199, v195, vcc_lo
        v_mul_f32 v32, 0x41800000, v32
        v_mul_f32 v32, v32, v32
        v_bfe_u32 v192, v32, 16, 1
        v_add3_u32 v32, v32, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v33, v33, v192
        v_mul_f32 v193, 0x3d800000, v33
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v33, v199, v195, vcc_lo
        v_mul_f32 v33, 0x41800000, v33
        v_mul_f32 v33, v33, v33
        v_bfe_u32 v192, v33, 16, 1
        v_add3_u32 v33, v33, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v34, v34, v192
        v_mul_f32 v193, 0x3d800000, v34
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v34, v199, v195, vcc_lo
        v_mul_f32 v34, 0x41800000, v34
        v_mul_f32 v34, v34, v34
        v_bfe_u32 v192, v34, 16, 1
        v_add3_u32 v34, v34, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v35, v35, v192
        v_mul_f32 v193, 0x3d800000, v35
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v35, v199, v195, vcc_lo
        v_mul_f32 v35, 0x41800000, v35
        v_mul_f32 v35, v35, v35
        v_bfe_u32 v192, v35, 16, 1
        v_add3_u32 v35, v35, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v36, v36, v192
        v_mul_f32 v193, 0x3d800000, v36
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v199, v195, vcc_lo
        v_mul_f32 v36, 0x41800000, v36
        v_mul_f32 v36, v36, v36
        v_bfe_u32 v192, v36, 16, 1
        v_add3_u32 v36, v36, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v37, v37, v192
        v_mul_f32 v193, 0x3d800000, v37
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v37, v199, v195, vcc_lo
        v_mul_f32 v37, 0x41800000, v37
        v_mul_f32 v37, v37, v37
        v_bfe_u32 v192, v37, 16, 1
        v_add3_u32 v37, v37, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v38, v38, v192
        v_mul_f32 v193, 0x3d800000, v38
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v199, v195, vcc_lo
        v_mul_f32 v38, 0x41800000, v38
        v_mul_f32 v38, v38, v38
        v_bfe_u32 v192, v38, 16, 1
        v_add3_u32 v38, v38, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v39, v39, v192
        v_mul_f32 v193, 0x3d800000, v39
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, v199, v195, vcc_lo
        v_mul_f32 v39, 0x41800000, v39
        v_mul_f32 v39, v39, v39
        v_bfe_u32 v192, v39, 16, 1
        v_add3_u32 v39, v39, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v40, v40, v192
        v_mul_f32 v193, 0x3d800000, v40
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v40, v199, v195, vcc_lo
        v_mul_f32 v40, 0x41800000, v40
        v_mul_f32 v40, v40, v40
        v_bfe_u32 v192, v40, 16, 1
        v_add3_u32 v40, v40, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v41, v41, v192
        v_mul_f32 v193, 0x3d800000, v41
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v41, v199, v195, vcc_lo
        v_mul_f32 v41, 0x41800000, v41
        v_mul_f32 v41, v41, v41
        v_bfe_u32 v192, v41, 16, 1
        v_add3_u32 v41, v41, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v42, v42, v192
        v_mul_f32 v193, 0x3d800000, v42
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v42, v199, v195, vcc_lo
        v_mul_f32 v42, 0x41800000, v42
        v_mul_f32 v42, v42, v42
        v_bfe_u32 v192, v42, 16, 1
        v_add3_u32 v42, v42, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v43, v43, v192
        v_mul_f32 v193, 0x3d800000, v43
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v199, v195, vcc_lo
        v_mul_f32 v43, 0x41800000, v43
        v_mul_f32 v43, v43, v43
        v_bfe_u32 v192, v43, 16, 1
        v_add3_u32 v43, v43, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v44, v44, v192
        v_mul_f32 v193, 0x3d800000, v44
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v44, v199, v195, vcc_lo
        v_mul_f32 v44, 0x41800000, v44
        v_mul_f32 v44, v44, v44
        v_bfe_u32 v192, v44, 16, 1
        v_add3_u32 v44, v44, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v45, v45, v192
        v_mul_f32 v193, 0x3d800000, v45
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, v199, v195, vcc_lo
        v_mul_f32 v45, 0x41800000, v45
        v_mul_f32 v45, v45, v45
        v_bfe_u32 v192, v45, 16, 1
        v_add3_u32 v45, v45, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v46, v46, v192
        v_mul_f32 v193, 0x3d800000, v46
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v199, v195, vcc_lo
        v_mul_f32 v46, 0x41800000, v46
        v_mul_f32 v46, v46, v46
        v_bfe_u32 v192, v46, 16, 1
        v_add3_u32 v46, v46, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v47, v47, v192
        v_mul_f32 v193, 0x3d800000, v47
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, v199, v195, vcc_lo
        v_mul_f32 v47, 0x41800000, v47
        v_mul_f32 v47, v47, v47
        v_bfe_u32 v192, v47, 16, 1
        v_add3_u32 v47, v47, v192, s61
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v32, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v40, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v33, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v41, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v34, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v42, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v35, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v43, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v36, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v44, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v37, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v45, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v38, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v46, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v39, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v47, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s29, 32
        s_cbranch_scc1 .Ldone
        v_add_nc_u32 v186, 9, v186
        v_add_nc_u32 v187, s47, v187
        v_maximum3_f32 v192, |v48|, |v49|, |v50|
        v_maximum3_f32 v193, |v51|, |v52|, |v53|
        v_maximum3_f32 v194, |v54|, |v55|, |v56|
        v_maximum3_f32 v195, |v57|, |v58|, |v59|
        v_maximum3_f32 v196, |v60|, |v61|, |v62|
        v_maximum3_f32 v192, v192, v193, v194
        v_maximum3_f32 v195, v195, v196, |v63|
        v_maximum_f32 v192, v192, v195
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v192
        s_cbranch_vccz .Lfinite2
        v_add_nc_u32 v192, 0, v186
        v_maximum_f32 v193, |v48|, |v56|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 1, v186
        v_maximum_f32 v193, |v49|, |v57|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 2, v186
        v_maximum_f32 v193, |v50|, |v58|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 3, v186
        v_maximum_f32 v193, |v51|, |v59|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 4, v186
        v_maximum_f32 v193, |v52|, |v60|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 5, v186
        v_maximum_f32 v193, |v53|, |v61|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 6, v186
        v_maximum_f32 v193, |v54|, |v62|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 7, v186
        v_maximum_f32 v193, |v55|, |v63|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
.Lfinite2:
        v_mov_b32 v192, 0
        v_maximum_f32 v48, v48, v192
        v_mul_f32 v193, 0x3d800000, v48
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v48, v199, v195, vcc_lo
        v_mul_f32 v48, 0x41800000, v48
        v_mul_f32 v48, v48, v48
        v_bfe_u32 v192, v48, 16, 1
        v_add3_u32 v48, v48, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v49, v49, v192
        v_mul_f32 v193, 0x3d800000, v49
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v49, v199, v195, vcc_lo
        v_mul_f32 v49, 0x41800000, v49
        v_mul_f32 v49, v49, v49
        v_bfe_u32 v192, v49, 16, 1
        v_add3_u32 v49, v49, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v50, v50, v192
        v_mul_f32 v193, 0x3d800000, v50
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v50, v199, v195, vcc_lo
        v_mul_f32 v50, 0x41800000, v50
        v_mul_f32 v50, v50, v50
        v_bfe_u32 v192, v50, 16, 1
        v_add3_u32 v50, v50, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v51, v51, v192
        v_mul_f32 v193, 0x3d800000, v51
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v51, v199, v195, vcc_lo
        v_mul_f32 v51, 0x41800000, v51
        v_mul_f32 v51, v51, v51
        v_bfe_u32 v192, v51, 16, 1
        v_add3_u32 v51, v51, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v52, v52, v192
        v_mul_f32 v193, 0x3d800000, v52
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v52, v199, v195, vcc_lo
        v_mul_f32 v52, 0x41800000, v52
        v_mul_f32 v52, v52, v52
        v_bfe_u32 v192, v52, 16, 1
        v_add3_u32 v52, v52, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v53, v53, v192
        v_mul_f32 v193, 0x3d800000, v53
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v53, v199, v195, vcc_lo
        v_mul_f32 v53, 0x41800000, v53
        v_mul_f32 v53, v53, v53
        v_bfe_u32 v192, v53, 16, 1
        v_add3_u32 v53, v53, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v54, v54, v192
        v_mul_f32 v193, 0x3d800000, v54
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v54, v199, v195, vcc_lo
        v_mul_f32 v54, 0x41800000, v54
        v_mul_f32 v54, v54, v54
        v_bfe_u32 v192, v54, 16, 1
        v_add3_u32 v54, v54, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v55, v55, v192
        v_mul_f32 v193, 0x3d800000, v55
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v55, v199, v195, vcc_lo
        v_mul_f32 v55, 0x41800000, v55
        v_mul_f32 v55, v55, v55
        v_bfe_u32 v192, v55, 16, 1
        v_add3_u32 v55, v55, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v56, v56, v192
        v_mul_f32 v193, 0x3d800000, v56
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v56, v199, v195, vcc_lo
        v_mul_f32 v56, 0x41800000, v56
        v_mul_f32 v56, v56, v56
        v_bfe_u32 v192, v56, 16, 1
        v_add3_u32 v56, v56, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v57, v57, v192
        v_mul_f32 v193, 0x3d800000, v57
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v57, v199, v195, vcc_lo
        v_mul_f32 v57, 0x41800000, v57
        v_mul_f32 v57, v57, v57
        v_bfe_u32 v192, v57, 16, 1
        v_add3_u32 v57, v57, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v58, v58, v192
        v_mul_f32 v193, 0x3d800000, v58
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v58, v199, v195, vcc_lo
        v_mul_f32 v58, 0x41800000, v58
        v_mul_f32 v58, v58, v58
        v_bfe_u32 v192, v58, 16, 1
        v_add3_u32 v58, v58, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v59, v59, v192
        v_mul_f32 v193, 0x3d800000, v59
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, v199, v195, vcc_lo
        v_mul_f32 v59, 0x41800000, v59
        v_mul_f32 v59, v59, v59
        v_bfe_u32 v192, v59, 16, 1
        v_add3_u32 v59, v59, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v60, v60, v192
        v_mul_f32 v193, 0x3d800000, v60
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v60, v199, v195, vcc_lo
        v_mul_f32 v60, 0x41800000, v60
        v_mul_f32 v60, v60, v60
        v_bfe_u32 v192, v60, 16, 1
        v_add3_u32 v60, v60, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v61, v61, v192
        v_mul_f32 v193, 0x3d800000, v61
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v61, v199, v195, vcc_lo
        v_mul_f32 v61, 0x41800000, v61
        v_mul_f32 v61, v61, v61
        v_bfe_u32 v192, v61, 16, 1
        v_add3_u32 v61, v61, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v62, v62, v192
        v_mul_f32 v193, 0x3d800000, v62
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v62, v199, v195, vcc_lo
        v_mul_f32 v62, 0x41800000, v62
        v_mul_f32 v62, v62, v62
        v_bfe_u32 v192, v62, 16, 1
        v_add3_u32 v62, v62, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v63, v63, v192
        v_mul_f32 v193, 0x3d800000, v63
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v63, v199, v195, vcc_lo
        v_mul_f32 v63, 0x41800000, v63
        v_mul_f32 v63, v63, v63
        v_bfe_u32 v192, v63, 16, 1
        v_add3_u32 v63, v63, v192, s61
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v48, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v56, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v49, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v57, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v50, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v58, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v51, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v59, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v52, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v60, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v53, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v61, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v54, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v62, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v55, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v63, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s29, 48
        s_cbranch_scc1 .Ldone
        v_add_nc_u32 v186, 9, v186
        v_add_nc_u32 v187, s47, v187
        v_maximum3_f32 v192, |v64|, |v65|, |v66|
        v_maximum3_f32 v193, |v67|, |v68|, |v69|
        v_maximum3_f32 v194, |v70|, |v71|, |v72|
        v_maximum3_f32 v195, |v73|, |v74|, |v75|
        v_maximum3_f32 v196, |v76|, |v77|, |v78|
        v_maximum3_f32 v192, v192, v193, v194
        v_maximum3_f32 v195, v195, v196, |v79|
        v_maximum_f32 v192, v192, v195
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v192
        s_cbranch_vccz .Lfinite3
        v_add_nc_u32 v192, 0, v186
        v_maximum_f32 v193, |v64|, |v72|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 1, v186
        v_maximum_f32 v193, |v65|, |v73|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 2, v186
        v_maximum_f32 v193, |v66|, |v74|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 3, v186
        v_maximum_f32 v193, |v67|, |v75|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 4, v186
        v_maximum_f32 v193, |v68|, |v76|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 5, v186
        v_maximum_f32 v193, |v69|, |v77|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 6, v186
        v_maximum_f32 v193, |v70|, |v78|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v192, 7, v186
        v_maximum_f32 v193, |v71|, |v79|
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v193
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_cmpx_gt_u32 s29, v192
        v_lshlrev_b32 v193, 2, v192
        global_load_dword v193, v193, s[18:19]
        s_wait_loadcnt 0
        v_lshlrev_b32 v193, 2, v193
        v_mov_b32 v194, 1
        global_store_dword v193, v194, s[20:21]
        s_mov_b32 exec_lo, -1
.Lfinite3:
        v_mov_b32 v192, 0
        v_maximum_f32 v64, v64, v192
        v_mul_f32 v193, 0x3d800000, v64
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v64, v199, v195, vcc_lo
        v_mul_f32 v64, 0x41800000, v64
        v_mul_f32 v64, v64, v64
        v_bfe_u32 v192, v64, 16, 1
        v_add3_u32 v64, v64, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v65, v65, v192
        v_mul_f32 v193, 0x3d800000, v65
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v65, v199, v195, vcc_lo
        v_mul_f32 v65, 0x41800000, v65
        v_mul_f32 v65, v65, v65
        v_bfe_u32 v192, v65, 16, 1
        v_add3_u32 v65, v65, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v66, v66, v192
        v_mul_f32 v193, 0x3d800000, v66
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v199, v195, vcc_lo
        v_mul_f32 v66, 0x41800000, v66
        v_mul_f32 v66, v66, v66
        v_bfe_u32 v192, v66, 16, 1
        v_add3_u32 v66, v66, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v67, v67, v192
        v_mul_f32 v193, 0x3d800000, v67
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, v199, v195, vcc_lo
        v_mul_f32 v67, 0x41800000, v67
        v_mul_f32 v67, v67, v67
        v_bfe_u32 v192, v67, 16, 1
        v_add3_u32 v67, v67, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v68, v68, v192
        v_mul_f32 v193, 0x3d800000, v68
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v68, v199, v195, vcc_lo
        v_mul_f32 v68, 0x41800000, v68
        v_mul_f32 v68, v68, v68
        v_bfe_u32 v192, v68, 16, 1
        v_add3_u32 v68, v68, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v69, v69, v192
        v_mul_f32 v193, 0x3d800000, v69
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v69, v199, v195, vcc_lo
        v_mul_f32 v69, 0x41800000, v69
        v_mul_f32 v69, v69, v69
        v_bfe_u32 v192, v69, 16, 1
        v_add3_u32 v69, v69, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v70, v70, v192
        v_mul_f32 v193, 0x3d800000, v70
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v70, v199, v195, vcc_lo
        v_mul_f32 v70, 0x41800000, v70
        v_mul_f32 v70, v70, v70
        v_bfe_u32 v192, v70, 16, 1
        v_add3_u32 v70, v70, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v71, v71, v192
        v_mul_f32 v193, 0x3d800000, v71
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, v199, v195, vcc_lo
        v_mul_f32 v71, 0x41800000, v71
        v_mul_f32 v71, v71, v71
        v_bfe_u32 v192, v71, 16, 1
        v_add3_u32 v71, v71, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v72, v72, v192
        v_mul_f32 v193, 0x3d800000, v72
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v72, v199, v195, vcc_lo
        v_mul_f32 v72, 0x41800000, v72
        v_mul_f32 v72, v72, v72
        v_bfe_u32 v192, v72, 16, 1
        v_add3_u32 v72, v72, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v73, v73, v192
        v_mul_f32 v193, 0x3d800000, v73
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v73, v199, v195, vcc_lo
        v_mul_f32 v73, 0x41800000, v73
        v_mul_f32 v73, v73, v73
        v_bfe_u32 v192, v73, 16, 1
        v_add3_u32 v73, v73, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v74, v74, v192
        v_mul_f32 v193, 0x3d800000, v74
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v199, v195, vcc_lo
        v_mul_f32 v74, 0x41800000, v74
        v_mul_f32 v74, v74, v74
        v_bfe_u32 v192, v74, 16, 1
        v_add3_u32 v74, v74, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v75, v75, v192
        v_mul_f32 v193, 0x3d800000, v75
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, v199, v195, vcc_lo
        v_mul_f32 v75, 0x41800000, v75
        v_mul_f32 v75, v75, v75
        v_bfe_u32 v192, v75, 16, 1
        v_add3_u32 v75, v75, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v76, v76, v192
        v_mul_f32 v193, 0x3d800000, v76
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v76, v199, v195, vcc_lo
        v_mul_f32 v76, 0x41800000, v76
        v_mul_f32 v76, v76, v76
        v_bfe_u32 v192, v76, 16, 1
        v_add3_u32 v76, v76, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v77, v77, v192
        v_mul_f32 v193, 0x3d800000, v77
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v77, v199, v195, vcc_lo
        v_mul_f32 v77, 0x41800000, v77
        v_mul_f32 v77, v77, v77
        v_bfe_u32 v192, v77, 16, 1
        v_add3_u32 v77, v77, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v78, v78, v192
        v_mul_f32 v193, 0x3d800000, v78
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v78, v199, v195, vcc_lo
        v_mul_f32 v78, 0x41800000, v78
        v_mul_f32 v78, v78, v78
        v_bfe_u32 v192, v78, 16, 1
        v_add3_u32 v78, v78, v192, s61
        v_mov_b32 v192, 0
        v_maximum_f32 v79, v79, v192
        v_mul_f32 v193, 0x3d800000, v79
        v_mul_f32 v196, 0xc038aa3b, v193
        v_exp_f32 v196, v196
        v_mul_f32 v194, v193, v193
        v_mov_b32 v195, 0x3cb327a4
        v_fma_f32 v195, v195, v194, 0xbd5d0dd1
        v_sub_f32 v197, 1.0, v196
        v_add_f32 v198, 1.0, v196
        v_rcp_f32 v198, v198
        v_fma_f32 v195, v195, v194, 0x3e088889
        v_fma_f32 v195, v195, v194, 0xbeaaaaab
        v_fma_f32 v195, v195, v194, 1.0
        v_mul_f32 v195, v195, v193
        v_mul_f32 v199, v197, v198
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, v199, v195, vcc_lo
        v_mul_f32 v79, 0x41800000, v79
        v_mul_f32 v79, v79, v79
        v_bfe_u32 v192, v79, 16, 1
        v_add3_u32 v79, v79, v192, s61
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v64, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v72, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v65, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v73, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v66, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v74, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v67, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v75, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v68, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v76, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v69, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v77, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v70, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v78, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v186, 1, v186
        v_add_nc_u32 v187, s17, v187
        v_cmpx_gt_u32 s29, v186
        global_store_d16_hi_b16 v187, v71, s[8:9] offset:0
        global_store_d16_hi_b16 v187, v79, s[8:9] offset:32
        s_mov_b32 exec_lo, -1
.Ldone:
        s_endpgm
.Lempty:
        s_endpgm
