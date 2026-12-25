// =============================================================================
// File: nano_sparse_sums_gfx1201_v1.s
// Description: The sums of a Nano row's listed values by the weights of sixteen heads, 128 columns a wave.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sparse_sums_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        v_and_b32 v0, 31, v0
        s_lshr_b32 s16, ttmp9, 1
        s_and_b32 s17, ttmp9, 1
        s_wait_kmcnt 0x0
        s_lshr_b32 s20, s16, s15
        s_lshl_b32 s21, s20, s15
        s_sub_u32 s21, s16, s21
        s_lshl_b32 s21, s21, 7
        s_lshl_b32 s19, s20, 2
        s_load_dword s18, s[8:9], s19
        s_mul_i32 s19, s20, s14
        s_add_u32 s6, s6, s19
        s_addc_u32 s7, s7, 0
        s_lshl_b32 s19, s21, 2
        s_add_u32 s6, s6, s19
        s_addc_u32 s7, s7, 0
        s_lshl_b32 s19, s20, 17
        s_add_u32 s10, s10, s19
        s_addc_u32 s11, s11, 0
        s_lshl_b32 s19, s21, 6
        s_add_u32 s10, s10, s19
        s_addc_u32 s11, s11, 0
        s_mov_b32 s22, 0
        s_lshl_b32 s19, s17, 7
        v_lshlrev_b32 v1, 2, v0
        v_add_nc_u32 v1, s19, v1
        v_add_co_u32 v8, vcc_lo, s4, v1
        v_add_co_ci_u32_e64 v9, vcc_lo, s5, 0, vcc_lo
        v_mov_b32 v64, 0
        v_mov_b32 v65, 0
        v_mov_b32 v66, 0
        v_mov_b32 v67, 0
        v_mov_b32 v68, 0
        v_mov_b32 v69, 0
        v_mov_b32 v70, 0
        v_mov_b32 v71, 0
        v_mov_b32 v72, 0
        v_mov_b32 v73, 0
        v_mov_b32 v74, 0
        v_mov_b32 v75, 0
        v_mov_b32 v76, 0
        v_mov_b32 v77, 0
        v_mov_b32 v78, 0
        v_mov_b32 v79, 0
        v_mov_b32 v80, 0
        v_mov_b32 v81, 0
        v_mov_b32 v82, 0
        v_mov_b32 v83, 0
        v_mov_b32 v84, 0
        v_mov_b32 v85, 0
        v_mov_b32 v86, 0
        v_mov_b32 v87, 0
        v_mov_b32 v88, 0
        v_mov_b32 v89, 0
        v_mov_b32 v90, 0
        v_mov_b32 v91, 0
        v_mov_b32 v92, 0
        v_mov_b32 v93, 0
        v_mov_b32 v94, 0
        v_mov_b32 v95, 0
        v_mov_b32 v96, 0
        v_mov_b32 v97, 0
        v_mov_b32 v98, 0
        v_mov_b32 v99, 0
        v_mov_b32 v100, 0
        v_mov_b32 v101, 0
        v_mov_b32 v102, 0
        v_mov_b32 v103, 0
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
        v_mov_b32 v116, 0
        v_mov_b32 v117, 0
        v_mov_b32 v118, 0
        v_mov_b32 v119, 0
        v_mov_b32 v120, 0
        v_mov_b32 v121, 0
        v_mov_b32 v122, 0
        v_mov_b32 v123, 0
        v_mov_b32 v124, 0
        v_mov_b32 v125, 0
        v_mov_b32 v126, 0
        v_mov_b32 v127, 0
        v_mov_b32 v128, 0
        v_mov_b32 v129, 0
        v_mov_b32 v130, 0
        v_mov_b32 v131, 0
        v_mov_b32 v132, 0
        v_mov_b32 v133, 0
        v_mov_b32 v134, 0
        v_mov_b32 v135, 0
        v_mov_b32 v136, 0
        v_mov_b32 v137, 0
        v_mov_b32 v138, 0
        v_mov_b32 v139, 0
        v_mov_b32 v140, 0
        v_mov_b32 v141, 0
        v_mov_b32 v142, 0
        v_mov_b32 v143, 0
        v_mov_b32 v144, 0
        v_mov_b32 v145, 0
        v_mov_b32 v146, 0
        v_mov_b32 v147, 0
        v_mov_b32 v148, 0
        v_mov_b32 v149, 0
        v_mov_b32 v150, 0
        v_mov_b32 v151, 0
        v_mov_b32 v152, 0
        v_mov_b32 v153, 0
        v_mov_b32 v154, 0
        v_mov_b32 v155, 0
        v_mov_b32 v156, 0
        v_mov_b32 v157, 0
        v_mov_b32 v158, 0
        v_mov_b32 v159, 0
        v_mov_b32 v160, 0
        v_mov_b32 v161, 0
        v_mov_b32 v162, 0
        v_mov_b32 v163, 0
        v_mov_b32 v164, 0
        v_mov_b32 v165, 0
        v_mov_b32 v166, 0
        v_mov_b32 v167, 0
        v_mov_b32 v168, 0
        v_mov_b32 v169, 0
        v_mov_b32 v170, 0
        v_mov_b32 v171, 0
        v_mov_b32 v172, 0
        v_mov_b32 v173, 0
        v_mov_b32 v174, 0
        v_mov_b32 v175, 0
        v_mov_b32 v176, 0
        v_mov_b32 v177, 0
        v_mov_b32 v178, 0
        v_mov_b32 v179, 0
        v_mov_b32 v180, 0
        v_mov_b32 v181, 0
        v_mov_b32 v182, 0
        v_mov_b32 v183, 0
        v_mov_b32 v184, 0
        v_mov_b32 v185, 0
        v_mov_b32 v186, 0
        v_mov_b32 v187, 0
        v_mov_b32 v188, 0
        v_mov_b32 v189, 0
        v_mov_b32 v190, 0
        v_mov_b32 v191, 0
        s_wait_kmcnt 0x0
        s_cmp_le_u32 s18, s21
        s_cbranch_scc1 .Lstore
        s_sub_u32 s18, s18, s21
        s_wait_alu 0xfffe
        s_min_u32 s19, s18, 128
        s_cmp_eq_u32 s15, 0
        s_wait_alu 0xfffe
        s_cselect_b32 s18, s18, s19
        s_load_dwordx16 s[88:103], s[6:7], 0x0
        s_wait_kmcnt 0x0
        v_mad_co_u64_u32 v[2:3], null, s88, 0x100, v[8:9]
        global_load_dword v16, v[2:3], off
        s_wait_alu 0xfffe
        s_cmp_le_u32 s18, 1
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s89, 0x100, v[8:9]
        global_load_dword v17, v[2:3], off
        s_cmp_le_u32 s18, 2
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s90, 0x100, v[8:9]
        global_load_dword v18, v[2:3], off
        s_cmp_le_u32 s18, 3
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s91, 0x100, v[8:9]
        global_load_dword v19, v[2:3], off
        s_cmp_le_u32 s18, 4
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s92, 0x100, v[8:9]
        global_load_dword v20, v[2:3], off
        s_cmp_le_u32 s18, 5
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s93, 0x100, v[8:9]
        global_load_dword v21, v[2:3], off
        s_cmp_le_u32 s18, 6
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s94, 0x100, v[8:9]
        global_load_dword v22, v[2:3], off
        s_cmp_le_u32 s18, 7
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s95, 0x100, v[8:9]
        global_load_dword v23, v[2:3], off
        s_cmp_le_u32 s18, 8
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s96, 0x100, v[8:9]
        global_load_dword v24, v[2:3], off
        s_cmp_le_u32 s18, 9
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s97, 0x100, v[8:9]
        global_load_dword v25, v[2:3], off
        s_cmp_le_u32 s18, 10
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s98, 0x100, v[8:9]
        global_load_dword v26, v[2:3], off
        s_cmp_le_u32 s18, 11
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s99, 0x100, v[8:9]
        global_load_dword v27, v[2:3], off
        s_cmp_le_u32 s18, 12
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s100, 0x100, v[8:9]
        global_load_dword v28, v[2:3], off
        s_cmp_le_u32 s18, 13
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s101, 0x100, v[8:9]
        global_load_dword v29, v[2:3], off
        s_cmp_le_u32 s18, 14
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s102, 0x100, v[8:9]
        global_load_dword v30, v[2:3], off
        s_cmp_le_u32 s18, 15
        s_cbranch_scc1 .Lfirst
        v_mad_co_u64_u32 v[2:3], null, s103, 0x100, v[8:9]
        global_load_dword v31, v[2:3], off
.Lfirst:
        s_load_dwordx16 s[24:39], s[10:11], 0x0
        s_load_dwordx16 s[40:55], s[10:11], 0x40
        s_load_dwordx16 s[88:103], s[6:7], 0x40
.Lturns:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_wait_alu 0xfffe
        s_cmp_le_u32 s18, 16
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s88, 0x100, v[8:9]
        global_load_dword v32, v[2:3], off
        s_cmp_le_u32 s18, 17
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s89, 0x100, v[8:9]
        global_load_dword v33, v[2:3], off
        s_cmp_le_u32 s18, 18
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s90, 0x100, v[8:9]
        global_load_dword v34, v[2:3], off
        s_cmp_le_u32 s18, 19
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s91, 0x100, v[8:9]
        global_load_dword v35, v[2:3], off
        s_cmp_le_u32 s18, 20
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s92, 0x100, v[8:9]
        global_load_dword v36, v[2:3], off
        s_cmp_le_u32 s18, 21
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s93, 0x100, v[8:9]
        global_load_dword v37, v[2:3], off
        s_cmp_le_u32 s18, 22
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s94, 0x100, v[8:9]
        global_load_dword v38, v[2:3], off
        s_cmp_le_u32 s18, 23
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s95, 0x100, v[8:9]
        global_load_dword v39, v[2:3], off
        s_cmp_le_u32 s18, 24
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s96, 0x100, v[8:9]
        global_load_dword v40, v[2:3], off
        s_cmp_le_u32 s18, 25
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s97, 0x100, v[8:9]
        global_load_dword v41, v[2:3], off
        s_cmp_le_u32 s18, 26
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s98, 0x100, v[8:9]
        global_load_dword v42, v[2:3], off
        s_cmp_le_u32 s18, 27
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s99, 0x100, v[8:9]
        global_load_dword v43, v[2:3], off
        s_cmp_le_u32 s18, 28
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s100, 0x100, v[8:9]
        global_load_dword v44, v[2:3], off
        s_cmp_le_u32 s18, 29
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s101, 0x100, v[8:9]
        global_load_dword v45, v[2:3], off
        s_cmp_le_u32 s18, 30
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s102, 0x100, v[8:9]
        global_load_dword v46, v[2:3], off
        s_cmp_le_u32 s18, 31
        s_cbranch_scc1 .Lnext0
        v_mad_co_u64_u32 v[2:3], null, s103, 0x100, v[8:9]
        global_load_dword v47, v[2:3], off
.Lnext0:
        s_load_dwordx16 s[56:71], s[10:11], 0x80
        s_load_dwordx16 s[72:87], s[10:11], 0xc0
        v_cvt_pk_f32_fp8 v[4:5], v16 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v16 op_sel:[1,0]
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 1
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v17 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v17 op_sel:[1,0]
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 2
        s_cbranch_scc1 .Lstore
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[10:11], 0x100
        s_load_dwordx16 s[40:55], s[10:11], 0x140
        s_load_dwordx16 s[88:103], s[6:7], 0x80
        v_cvt_pk_f32_fp8 v[4:5], v18 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v18 op_sel:[1,0]
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 3
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v19 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v19 op_sel:[1,0]
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 4
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[10:11], 0x180
        s_load_dwordx16 s[72:87], s[10:11], 0x1c0
        v_cvt_pk_f32_fp8 v[4:5], v20 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v20 op_sel:[1,0]
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 5
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v21 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v21 op_sel:[1,0]
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 6
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[10:11], 0x200
        s_load_dwordx16 s[40:55], s[10:11], 0x240
        v_cvt_pk_f32_fp8 v[4:5], v22 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v22 op_sel:[1,0]
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 7
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v23 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v23 op_sel:[1,0]
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 8
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[10:11], 0x280
        s_load_dwordx16 s[72:87], s[10:11], 0x2c0
        v_cvt_pk_f32_fp8 v[4:5], v24 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v24 op_sel:[1,0]
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 9
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v25 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v25 op_sel:[1,0]
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 10
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[10:11], 0x300
        s_load_dwordx16 s[40:55], s[10:11], 0x340
        v_cvt_pk_f32_fp8 v[4:5], v26 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v26 op_sel:[1,0]
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 11
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v27 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v27 op_sel:[1,0]
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 12
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[10:11], 0x380
        s_load_dwordx16 s[72:87], s[10:11], 0x3c0
        v_cvt_pk_f32_fp8 v[4:5], v28 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v28 op_sel:[1,0]
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 13
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v29 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v29 op_sel:[1,0]
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 14
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[10:11], 0x400
        s_load_dwordx16 s[40:55], s[10:11], 0x440
        v_cvt_pk_f32_fp8 v[4:5], v30 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v30 op_sel:[1,0]
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 15
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v31 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v31 op_sel:[1,0]
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 16
        s_cbranch_scc1 .Lstore
        s_sub_u32 s18, s18, 16
        s_add_u32 s6, s6, 64
        s_addc_u32 s7, s7, 0
        s_add_u32 s10, s10, 1024
        s_addc_u32 s11, s11, 0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_kmcnt 0x0
        s_wait_alu 0xfffe
        s_cmp_le_u32 s18, 16
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s88, 0x100, v[8:9]
        global_load_dword v16, v[2:3], off
        s_cmp_le_u32 s18, 17
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s89, 0x100, v[8:9]
        global_load_dword v17, v[2:3], off
        s_cmp_le_u32 s18, 18
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s90, 0x100, v[8:9]
        global_load_dword v18, v[2:3], off
        s_cmp_le_u32 s18, 19
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s91, 0x100, v[8:9]
        global_load_dword v19, v[2:3], off
        s_cmp_le_u32 s18, 20
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s92, 0x100, v[8:9]
        global_load_dword v20, v[2:3], off
        s_cmp_le_u32 s18, 21
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s93, 0x100, v[8:9]
        global_load_dword v21, v[2:3], off
        s_cmp_le_u32 s18, 22
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s94, 0x100, v[8:9]
        global_load_dword v22, v[2:3], off
        s_cmp_le_u32 s18, 23
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s95, 0x100, v[8:9]
        global_load_dword v23, v[2:3], off
        s_cmp_le_u32 s18, 24
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s96, 0x100, v[8:9]
        global_load_dword v24, v[2:3], off
        s_cmp_le_u32 s18, 25
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s97, 0x100, v[8:9]
        global_load_dword v25, v[2:3], off
        s_cmp_le_u32 s18, 26
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s98, 0x100, v[8:9]
        global_load_dword v26, v[2:3], off
        s_cmp_le_u32 s18, 27
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s99, 0x100, v[8:9]
        global_load_dword v27, v[2:3], off
        s_cmp_le_u32 s18, 28
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s100, 0x100, v[8:9]
        global_load_dword v28, v[2:3], off
        s_cmp_le_u32 s18, 29
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s101, 0x100, v[8:9]
        global_load_dword v29, v[2:3], off
        s_cmp_le_u32 s18, 30
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s102, 0x100, v[8:9]
        global_load_dword v30, v[2:3], off
        s_cmp_le_u32 s18, 31
        s_cbranch_scc1 .Lnext1
        v_mad_co_u64_u32 v[2:3], null, s103, 0x100, v[8:9]
        global_load_dword v31, v[2:3], off
.Lnext1:
        s_load_dwordx16 s[56:71], s[10:11], 0x80
        s_load_dwordx16 s[72:87], s[10:11], 0xc0
        v_cvt_pk_f32_fp8 v[4:5], v32 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v32 op_sel:[1,0]
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 1
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v33 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v33 op_sel:[1,0]
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 2
        s_cbranch_scc1 .Lstore
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[10:11], 0x100
        s_load_dwordx16 s[40:55], s[10:11], 0x140
        s_load_dwordx16 s[88:103], s[6:7], 0x80
        v_cvt_pk_f32_fp8 v[4:5], v34 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v34 op_sel:[1,0]
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 3
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v35 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v35 op_sel:[1,0]
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 4
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[10:11], 0x180
        s_load_dwordx16 s[72:87], s[10:11], 0x1c0
        v_cvt_pk_f32_fp8 v[4:5], v36 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v36 op_sel:[1,0]
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 5
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v37 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v37 op_sel:[1,0]
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 6
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[10:11], 0x200
        s_load_dwordx16 s[40:55], s[10:11], 0x240
        v_cvt_pk_f32_fp8 v[4:5], v38 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v38 op_sel:[1,0]
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 7
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v39 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v39 op_sel:[1,0]
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 8
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[10:11], 0x280
        s_load_dwordx16 s[72:87], s[10:11], 0x2c0
        v_cvt_pk_f32_fp8 v[4:5], v40 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v40 op_sel:[1,0]
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 9
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v41 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v41 op_sel:[1,0]
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 10
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[10:11], 0x300
        s_load_dwordx16 s[40:55], s[10:11], 0x340
        v_cvt_pk_f32_fp8 v[4:5], v42 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v42 op_sel:[1,0]
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 11
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v43 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v43 op_sel:[1,0]
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 12
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[10:11], 0x380
        s_load_dwordx16 s[72:87], s[10:11], 0x3c0
        v_cvt_pk_f32_fp8 v[4:5], v44 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v44 op_sel:[1,0]
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 13
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v45 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v45 op_sel:[1,0]
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 14
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[10:11], 0x400
        s_load_dwordx16 s[40:55], s[10:11], 0x440
        v_cvt_pk_f32_fp8 v[4:5], v46 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v46 op_sel:[1,0]
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 15
        s_cbranch_scc1 .Lstore
        v_cvt_pk_f32_fp8 v[4:5], v47 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[6:7], v47 op_sel:[1,0]
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 16
        s_cbranch_scc1 .Lstore
        s_sub_u32 s18, s18, 16
        s_add_u32 s6, s6, 64
        s_addc_u32 s7, s7, 0
        s_add_u32 s10, s10, 1024
        s_addc_u32 s11, s11, 0
        s_add_u32 s22, s22, 1
        s_and_b32 s19, s22, 3
        s_cbranch_scc1 .Lturns
        v_add_f32 v128, v128, v64
        v_add_f32 v129, v129, v65
        v_add_f32 v130, v130, v66
        v_add_f32 v131, v131, v67
        v_add_f32 v132, v132, v68
        v_add_f32 v133, v133, v69
        v_add_f32 v134, v134, v70
        v_add_f32 v135, v135, v71
        v_add_f32 v136, v136, v72
        v_add_f32 v137, v137, v73
        v_add_f32 v138, v138, v74
        v_add_f32 v139, v139, v75
        v_add_f32 v140, v140, v76
        v_add_f32 v141, v141, v77
        v_add_f32 v142, v142, v78
        v_add_f32 v143, v143, v79
        v_add_f32 v144, v144, v80
        v_add_f32 v145, v145, v81
        v_add_f32 v146, v146, v82
        v_add_f32 v147, v147, v83
        v_add_f32 v148, v148, v84
        v_add_f32 v149, v149, v85
        v_add_f32 v150, v150, v86
        v_add_f32 v151, v151, v87
        v_add_f32 v152, v152, v88
        v_add_f32 v153, v153, v89
        v_add_f32 v154, v154, v90
        v_add_f32 v155, v155, v91
        v_add_f32 v156, v156, v92
        v_add_f32 v157, v157, v93
        v_add_f32 v158, v158, v94
        v_add_f32 v159, v159, v95
        v_add_f32 v160, v160, v96
        v_add_f32 v161, v161, v97
        v_add_f32 v162, v162, v98
        v_add_f32 v163, v163, v99
        v_add_f32 v164, v164, v100
        v_add_f32 v165, v165, v101
        v_add_f32 v166, v166, v102
        v_add_f32 v167, v167, v103
        v_add_f32 v168, v168, v104
        v_add_f32 v169, v169, v105
        v_add_f32 v170, v170, v106
        v_add_f32 v171, v171, v107
        v_add_f32 v172, v172, v108
        v_add_f32 v173, v173, v109
        v_add_f32 v174, v174, v110
        v_add_f32 v175, v175, v111
        v_add_f32 v176, v176, v112
        v_add_f32 v177, v177, v113
        v_add_f32 v178, v178, v114
        v_add_f32 v179, v179, v115
        v_add_f32 v180, v180, v116
        v_add_f32 v181, v181, v117
        v_add_f32 v182, v182, v118
        v_add_f32 v183, v183, v119
        v_add_f32 v184, v184, v120
        v_add_f32 v185, v185, v121
        v_add_f32 v186, v186, v122
        v_add_f32 v187, v187, v123
        v_add_f32 v188, v188, v124
        v_add_f32 v189, v189, v125
        v_add_f32 v190, v190, v126
        v_add_f32 v191, v191, v127
        v_mov_b32 v64, 0
        v_mov_b32 v65, 0
        v_mov_b32 v66, 0
        v_mov_b32 v67, 0
        v_mov_b32 v68, 0
        v_mov_b32 v69, 0
        v_mov_b32 v70, 0
        v_mov_b32 v71, 0
        v_mov_b32 v72, 0
        v_mov_b32 v73, 0
        v_mov_b32 v74, 0
        v_mov_b32 v75, 0
        v_mov_b32 v76, 0
        v_mov_b32 v77, 0
        v_mov_b32 v78, 0
        v_mov_b32 v79, 0
        v_mov_b32 v80, 0
        v_mov_b32 v81, 0
        v_mov_b32 v82, 0
        v_mov_b32 v83, 0
        v_mov_b32 v84, 0
        v_mov_b32 v85, 0
        v_mov_b32 v86, 0
        v_mov_b32 v87, 0
        v_mov_b32 v88, 0
        v_mov_b32 v89, 0
        v_mov_b32 v90, 0
        v_mov_b32 v91, 0
        v_mov_b32 v92, 0
        v_mov_b32 v93, 0
        v_mov_b32 v94, 0
        v_mov_b32 v95, 0
        v_mov_b32 v96, 0
        v_mov_b32 v97, 0
        v_mov_b32 v98, 0
        v_mov_b32 v99, 0
        v_mov_b32 v100, 0
        v_mov_b32 v101, 0
        v_mov_b32 v102, 0
        v_mov_b32 v103, 0
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
        v_mov_b32 v116, 0
        v_mov_b32 v117, 0
        v_mov_b32 v118, 0
        v_mov_b32 v119, 0
        v_mov_b32 v120, 0
        v_mov_b32 v121, 0
        v_mov_b32 v122, 0
        v_mov_b32 v123, 0
        v_mov_b32 v124, 0
        v_mov_b32 v125, 0
        v_mov_b32 v126, 0
        v_mov_b32 v127, 0
        s_branch .Lturns
.Lstore:
        v_add_f32 v128, v128, v64
        v_add_f32 v129, v129, v65
        v_add_f32 v130, v130, v66
        v_add_f32 v131, v131, v67
        v_add_f32 v132, v132, v68
        v_add_f32 v133, v133, v69
        v_add_f32 v134, v134, v70
        v_add_f32 v135, v135, v71
        v_add_f32 v136, v136, v72
        v_add_f32 v137, v137, v73
        v_add_f32 v138, v138, v74
        v_add_f32 v139, v139, v75
        v_add_f32 v140, v140, v76
        v_add_f32 v141, v141, v77
        v_add_f32 v142, v142, v78
        v_add_f32 v143, v143, v79
        v_add_f32 v144, v144, v80
        v_add_f32 v145, v145, v81
        v_add_f32 v146, v146, v82
        v_add_f32 v147, v147, v83
        v_add_f32 v148, v148, v84
        v_add_f32 v149, v149, v85
        v_add_f32 v150, v150, v86
        v_add_f32 v151, v151, v87
        v_add_f32 v152, v152, v88
        v_add_f32 v153, v153, v89
        v_add_f32 v154, v154, v90
        v_add_f32 v155, v155, v91
        v_add_f32 v156, v156, v92
        v_add_f32 v157, v157, v93
        v_add_f32 v158, v158, v94
        v_add_f32 v159, v159, v95
        v_add_f32 v160, v160, v96
        v_add_f32 v161, v161, v97
        v_add_f32 v162, v162, v98
        v_add_f32 v163, v163, v99
        v_add_f32 v164, v164, v100
        v_add_f32 v165, v165, v101
        v_add_f32 v166, v166, v102
        v_add_f32 v167, v167, v103
        v_add_f32 v168, v168, v104
        v_add_f32 v169, v169, v105
        v_add_f32 v170, v170, v106
        v_add_f32 v171, v171, v107
        v_add_f32 v172, v172, v108
        v_add_f32 v173, v173, v109
        v_add_f32 v174, v174, v110
        v_add_f32 v175, v175, v111
        v_add_f32 v176, v176, v112
        v_add_f32 v177, v177, v113
        v_add_f32 v178, v178, v114
        v_add_f32 v179, v179, v115
        v_add_f32 v180, v180, v116
        v_add_f32 v181, v181, v117
        v_add_f32 v182, v182, v118
        v_add_f32 v183, v183, v119
        v_add_f32 v184, v184, v120
        v_add_f32 v185, v185, v121
        v_add_f32 v186, v186, v122
        v_add_f32 v187, v187, v123
        v_add_f32 v188, v188, v124
        v_add_f32 v189, v189, v125
        v_add_f32 v190, v190, v126
        v_add_f32 v191, v191, v127
        // a lane's four columns of a head lie side by side in the row
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s19, s16, 14
        s_lshl_b32 s20, s17, 9
        s_wait_alu 0xfffe
        s_add_u32 s19, s19, s20
        v_lshlrev_b32 v1, 4, v0
        s_wait_alu 0xfffe
        v_add_nc_u32 v1, s19, v1
        v_mov_b32 v4, v128
        v_mov_b32 v5, v130
        v_mov_b32 v6, v132
        v_mov_b32 v7, v134
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:0
        v_mov_b32 v4, v129
        v_mov_b32 v5, v131
        v_mov_b32 v6, v133
        v_mov_b32 v7, v135
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:1024
        v_mov_b32 v4, v136
        v_mov_b32 v5, v138
        v_mov_b32 v6, v140
        v_mov_b32 v7, v142
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:2048
        v_mov_b32 v4, v137
        v_mov_b32 v5, v139
        v_mov_b32 v6, v141
        v_mov_b32 v7, v143
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:3072
        v_mov_b32 v4, v144
        v_mov_b32 v5, v146
        v_mov_b32 v6, v148
        v_mov_b32 v7, v150
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:4096
        v_mov_b32 v4, v145
        v_mov_b32 v5, v147
        v_mov_b32 v6, v149
        v_mov_b32 v7, v151
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:5120
        v_mov_b32 v4, v152
        v_mov_b32 v5, v154
        v_mov_b32 v6, v156
        v_mov_b32 v7, v158
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:6144
        v_mov_b32 v4, v153
        v_mov_b32 v5, v155
        v_mov_b32 v6, v157
        v_mov_b32 v7, v159
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:7168
        v_mov_b32 v4, v160
        v_mov_b32 v5, v162
        v_mov_b32 v6, v164
        v_mov_b32 v7, v166
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:8192
        v_mov_b32 v4, v161
        v_mov_b32 v5, v163
        v_mov_b32 v6, v165
        v_mov_b32 v7, v167
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:9216
        v_mov_b32 v4, v168
        v_mov_b32 v5, v170
        v_mov_b32 v6, v172
        v_mov_b32 v7, v174
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:10240
        v_mov_b32 v4, v169
        v_mov_b32 v5, v171
        v_mov_b32 v6, v173
        v_mov_b32 v7, v175
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:11264
        v_mov_b32 v4, v176
        v_mov_b32 v5, v178
        v_mov_b32 v6, v180
        v_mov_b32 v7, v182
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:12288
        v_mov_b32 v4, v177
        v_mov_b32 v5, v179
        v_mov_b32 v6, v181
        v_mov_b32 v7, v183
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:13312
        v_mov_b32 v4, v184
        v_mov_b32 v5, v186
        v_mov_b32 v6, v188
        v_mov_b32 v7, v190
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:14336
        v_mov_b32 v4, v185
        v_mov_b32 v5, v187
        v_mov_b32 v6, v189
        v_mov_b32 v7, v191
        global_store_dwordx4 v1, v[4:7], s[12:13] offset:15360
        s_endpgm
