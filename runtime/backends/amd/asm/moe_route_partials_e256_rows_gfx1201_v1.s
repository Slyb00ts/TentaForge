// =============================================================================
// File: moe_route_partials_e256_rows_gfx1201_v1.s
// Description: Project-owned gfx1201 partials of the qwen4exp router (ADR-0068) for a pass of 128 rows or more (a prompt's or a decode step's), one workgroup eight rows and every scored row: a wave one quad of partials, a lane four experts, the rows' quads through the scalar cache, each term a separate f32 multiply then an add from +0 in ascending order, dual-issued four products apart, the loads a step ahead, the decode program's partials bit for bit.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj moe_route_partials_e256_rows_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] partials out, s[6:7] hidden rows, s[8:9] router, s10 n, s11 rows
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx4 s[8:11], s[0:1], 0x10
        s_wait_kmcnt 0x0
        // s14 = the first row, s15 = the last row, s16 = a row's bytes
        s_lshl_b32 s14, ttmp9, 3
        s_sub_u32 s15, s11, 1
        s_lshl_b32 s16, s10, 2
        // s[20 + 2r] = row r of the workgroup (clamped to the last row)
        s_add_u32 s19, s14, 0
        s_min_u32 s19, s19, s15
        s_mul_i32 s19, s19, s16
        s_add_u32 s20, s6, s19
        s_addc_u32 s21, s7, 0
        s_add_u32 s19, s14, 1
        s_min_u32 s19, s19, s15
        s_mul_i32 s19, s19, s16
        s_add_u32 s22, s6, s19
        s_addc_u32 s23, s7, 0
        s_add_u32 s19, s14, 2
        s_min_u32 s19, s19, s15
        s_mul_i32 s19, s19, s16
        s_add_u32 s24, s6, s19
        s_addc_u32 s25, s7, 0
        s_add_u32 s19, s14, 3
        s_min_u32 s19, s19, s15
        s_mul_i32 s19, s19, s16
        s_add_u32 s26, s6, s19
        s_addc_u32 s27, s7, 0
        s_add_u32 s19, s14, 4
        s_min_u32 s19, s19, s15
        s_mul_i32 s19, s19, s16
        s_add_u32 s28, s6, s19
        s_addc_u32 s29, s7, 0
        s_add_u32 s19, s14, 5
        s_min_u32 s19, s19, s15
        s_mul_i32 s19, s19, s16
        s_add_u32 s30, s6, s19
        s_addc_u32 s31, s7, 0
        s_add_u32 s19, s14, 6
        s_min_u32 s19, s19, s15
        s_mul_i32 s19, s19, s16
        s_add_u32 s32, s6, s19
        s_addc_u32 s33, s7, 0
        s_add_u32 s19, s14, 7
        s_min_u32 s19, s19, s15
        s_mul_i32 s19, s19, s16
        s_add_u32 s34, s6, s19
        s_addc_u32 s35, s7, 0
        // s17 = the wave's quad q, s18 = its group g; s12 = 16 q, the step's offset into a row
        v_lshrrev_b32 v7, 5, v0
        v_readfirstlane_b32 s19, v7
        s_and_b32 s17, s19, 3
        s_lshr_b32 s18, s19, 2
        s_lshl_b32 s12, s17, 4
        // v6 = the lane's first expert e = 128 g + 4 t; v[180 + i] = the router's address of expert e + i at the step
        v_and_b32 v5, 31, v0
        v_lshlrev_b32 v6, 2, v5
        s_lshl_b32 s19, s18, 7
        v_add_nc_u32 v6, s19, v6
        v_add_nc_u32 v180, 0, v6
        v_mul_lo_u32 v180, v180, s16
        v_add_nc_u32 v180, s12, v180
        v_add_nc_u32 v181, 1, v6
        v_mul_lo_u32 v181, v181, s16
        v_add_nc_u32 v181, s12, v181
        v_add_nc_u32 v182, 2, v6
        v_mul_lo_u32 v182, v182, s16
        v_add_nc_u32 v182, s12, v182
        v_add_nc_u32 v183, 3, v6
        v_mul_lo_u32 v183, v183, s16
        v_add_nc_u32 v183, s12, v183
        // v11 = the shared gate's address at the step (row 256), v8 = where the lane's quads land, 64 e + 16 q
        s_mul_i32 s19, s16, 256
        s_wait_alu 0xfffe
        s_add_u32 s19, s19, s12
        s_wait_alu 0xfffe
        v_mov_b32 v11, s19
        v_lshlrev_b32 v8, 6, v6
        v_add_nc_u32 v8, s12, v8
        v_mov_b32 v52, 0
        v_mov_b32 v53, 0
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        v_mov_b32 v56, 0
        v_mov_b32 v57, 0
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        v_mov_b32 v60, 0
        v_mov_b32 v61, 0
        v_mov_b32 v62, 0
        v_mov_b32 v63, 0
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
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        // the first step's loads: the router's quads in order (five in flight from here on), the rows' quads
        global_load_dwordx4 v[16:19], v180, s[8:9]
        v_add_nc_u32 v180, 64, v180
        global_load_dwordx4 v[20:23], v181, s[8:9]
        v_add_nc_u32 v181, 64, v181
        global_load_dwordx4 v[24:27], v182, s[8:9]
        v_add_nc_u32 v182, 64, v182
        global_load_dwordx4 v[28:31], v183, s[8:9]
        v_add_nc_u32 v183, 64, v183
        global_load_dwordx4 v[32:35], v11, s[8:9]
        v_add_nc_u32 v11, 64, v11
        s_load_dwordx4 s[36:39], s[20:21], s12
        s_load_dwordx4 s[40:43], s[22:23], s12
        s_load_dwordx4 s[44:47], s[24:25], s12
        s_load_dwordx4 s[48:51], s[26:27], s12
        s_load_dwordx4 s[52:55], s[28:29], s12
        s_load_dwordx4 s[56:59], s[30:31], s12
        s_load_dwordx4 s[60:63], s[32:33], s12
        s_load_dwordx4 s[64:67], s[34:35], s12
        s_add_u32 s12, s12, 64
        // s13 = the steps (an even count)
        s_lshr_b32 s13, s10, 4
.Lgroup0:
        s_cmp_eq_u32 s18, 0
        s_cbranch_scc0 .Lgroup1
.Lgroup0_turn:
        s_wait_alu 0xfffe
        s_cmp_le_u32 s13, 2
        s_cbranch_scc1 .Lgroup0_tail
        // this step's rows' quads (asked a step ago), then the next step's into the other set
        s_wait_kmcnt 0x0
        s_load_dwordx4 s[68:71], s[20:21], s12
        s_load_dwordx4 s[72:75], s[22:23], s12
        s_load_dwordx4 s[76:79], s[24:25], s12
        s_load_dwordx4 s[80:83], s[26:27], s12
        s_load_dwordx4 s[84:87], s[28:29], s12
        s_load_dwordx4 s[88:91], s[30:31], s12
        s_load_dwordx4 s[92:95], s[32:33], s12
        s_load_dwordx4 s[96:99], s[34:35], s12
        s_add_u32 s12, s12, 64
        // each term rounded on its own, then added: never fused
        s_wait_loadcnt 0x4
        v_mul_f32 v1, s36, v16
        v_mul_f32 v0, s37, v17
        v_mul_f32 v3, s38, v18
        v_mul_f32 v2, s39, v19
        v_dual_mul_f32 v5, s40, v16 :: v_dual_add_f32 v52, v52, v1
        v_dual_mul_f32 v4, s41, v17 :: v_dual_add_f32 v53, v53, v0
        v_dual_mul_f32 v7, s42, v18 :: v_dual_add_f32 v54, v54, v3
        v_dual_mul_f32 v6, s43, v19 :: v_dual_add_f32 v55, v55, v2
        v_dual_mul_f32 v1, s44, v16 :: v_dual_add_f32 v68, v68, v5
        v_dual_mul_f32 v0, s45, v17 :: v_dual_add_f32 v69, v69, v4
        v_dual_mul_f32 v3, s46, v18 :: v_dual_add_f32 v70, v70, v7
        v_dual_mul_f32 v2, s47, v19 :: v_dual_add_f32 v71, v71, v6
        v_dual_mul_f32 v5, s48, v16 :: v_dual_add_f32 v84, v84, v1
        v_dual_mul_f32 v4, s49, v17 :: v_dual_add_f32 v85, v85, v0
        v_dual_mul_f32 v7, s50, v18 :: v_dual_add_f32 v86, v86, v3
        v_dual_mul_f32 v6, s51, v19 :: v_dual_add_f32 v87, v87, v2
        v_dual_mul_f32 v1, s52, v16 :: v_dual_add_f32 v100, v100, v5
        v_dual_mul_f32 v0, s53, v17 :: v_dual_add_f32 v101, v101, v4
        v_dual_mul_f32 v3, s54, v18 :: v_dual_add_f32 v102, v102, v7
        v_dual_mul_f32 v2, s55, v19 :: v_dual_add_f32 v103, v103, v6
        v_dual_mul_f32 v5, s56, v16 :: v_dual_add_f32 v116, v116, v1
        v_dual_mul_f32 v4, s57, v17 :: v_dual_add_f32 v117, v117, v0
        v_dual_mul_f32 v7, s58, v18 :: v_dual_add_f32 v118, v118, v3
        v_dual_mul_f32 v6, s59, v19 :: v_dual_add_f32 v119, v119, v2
        v_dual_mul_f32 v1, s60, v16 :: v_dual_add_f32 v132, v132, v5
        v_dual_mul_f32 v0, s61, v17 :: v_dual_add_f32 v133, v133, v4
        v_dual_mul_f32 v3, s62, v18 :: v_dual_add_f32 v134, v134, v7
        v_dual_mul_f32 v2, s63, v19 :: v_dual_add_f32 v135, v135, v6
        v_dual_mul_f32 v5, s64, v16 :: v_dual_add_f32 v148, v148, v1
        v_dual_mul_f32 v4, s65, v17 :: v_dual_add_f32 v149, v149, v0
        v_dual_mul_f32 v7, s66, v18 :: v_dual_add_f32 v150, v150, v3
        v_dual_mul_f32 v6, s67, v19 :: v_dual_add_f32 v151, v151, v2
        global_load_dwordx4 v[16:19], v180, s[8:9]
        v_add_nc_u32 v180, 64, v180
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s36, v20 :: v_dual_add_f32 v164, v164, v5
        v_dual_mul_f32 v0, s37, v21 :: v_dual_add_f32 v165, v165, v4
        v_dual_mul_f32 v3, s38, v22 :: v_dual_add_f32 v166, v166, v7
        v_dual_mul_f32 v2, s39, v23 :: v_dual_add_f32 v167, v167, v6
        v_dual_mul_f32 v5, s40, v20 :: v_dual_add_f32 v56, v56, v1
        v_dual_mul_f32 v4, s41, v21 :: v_dual_add_f32 v57, v57, v0
        v_dual_mul_f32 v7, s42, v22 :: v_dual_add_f32 v58, v58, v3
        v_dual_mul_f32 v6, s43, v23 :: v_dual_add_f32 v59, v59, v2
        v_dual_mul_f32 v1, s44, v20 :: v_dual_add_f32 v72, v72, v5
        v_dual_mul_f32 v0, s45, v21 :: v_dual_add_f32 v73, v73, v4
        v_dual_mul_f32 v3, s46, v22 :: v_dual_add_f32 v74, v74, v7
        v_dual_mul_f32 v2, s47, v23 :: v_dual_add_f32 v75, v75, v6
        v_dual_mul_f32 v5, s48, v20 :: v_dual_add_f32 v88, v88, v1
        v_dual_mul_f32 v4, s49, v21 :: v_dual_add_f32 v89, v89, v0
        v_dual_mul_f32 v7, s50, v22 :: v_dual_add_f32 v90, v90, v3
        v_dual_mul_f32 v6, s51, v23 :: v_dual_add_f32 v91, v91, v2
        v_dual_mul_f32 v1, s52, v20 :: v_dual_add_f32 v104, v104, v5
        v_dual_mul_f32 v0, s53, v21 :: v_dual_add_f32 v105, v105, v4
        v_dual_mul_f32 v3, s54, v22 :: v_dual_add_f32 v106, v106, v7
        v_dual_mul_f32 v2, s55, v23 :: v_dual_add_f32 v107, v107, v6
        v_dual_mul_f32 v5, s56, v20 :: v_dual_add_f32 v120, v120, v1
        v_dual_mul_f32 v4, s57, v21 :: v_dual_add_f32 v121, v121, v0
        v_dual_mul_f32 v7, s58, v22 :: v_dual_add_f32 v122, v122, v3
        v_dual_mul_f32 v6, s59, v23 :: v_dual_add_f32 v123, v123, v2
        v_dual_mul_f32 v1, s60, v20 :: v_dual_add_f32 v136, v136, v5
        v_dual_mul_f32 v0, s61, v21 :: v_dual_add_f32 v137, v137, v4
        v_dual_mul_f32 v3, s62, v22 :: v_dual_add_f32 v138, v138, v7
        v_dual_mul_f32 v2, s63, v23 :: v_dual_add_f32 v139, v139, v6
        v_dual_mul_f32 v5, s64, v20 :: v_dual_add_f32 v152, v152, v1
        v_dual_mul_f32 v4, s65, v21 :: v_dual_add_f32 v153, v153, v0
        v_dual_mul_f32 v7, s66, v22 :: v_dual_add_f32 v154, v154, v3
        v_dual_mul_f32 v6, s67, v23 :: v_dual_add_f32 v155, v155, v2
        global_load_dwordx4 v[20:23], v181, s[8:9]
        v_add_nc_u32 v181, 64, v181
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s36, v24 :: v_dual_add_f32 v168, v168, v5
        v_dual_mul_f32 v0, s37, v25 :: v_dual_add_f32 v169, v169, v4
        v_dual_mul_f32 v3, s38, v26 :: v_dual_add_f32 v170, v170, v7
        v_dual_mul_f32 v2, s39, v27 :: v_dual_add_f32 v171, v171, v6
        v_dual_mul_f32 v5, s40, v24 :: v_dual_add_f32 v60, v60, v1
        v_dual_mul_f32 v4, s41, v25 :: v_dual_add_f32 v61, v61, v0
        v_dual_mul_f32 v7, s42, v26 :: v_dual_add_f32 v62, v62, v3
        v_dual_mul_f32 v6, s43, v27 :: v_dual_add_f32 v63, v63, v2
        v_dual_mul_f32 v1, s44, v24 :: v_dual_add_f32 v76, v76, v5
        v_dual_mul_f32 v0, s45, v25 :: v_dual_add_f32 v77, v77, v4
        v_dual_mul_f32 v3, s46, v26 :: v_dual_add_f32 v78, v78, v7
        v_dual_mul_f32 v2, s47, v27 :: v_dual_add_f32 v79, v79, v6
        v_dual_mul_f32 v5, s48, v24 :: v_dual_add_f32 v92, v92, v1
        v_dual_mul_f32 v4, s49, v25 :: v_dual_add_f32 v93, v93, v0
        v_dual_mul_f32 v7, s50, v26 :: v_dual_add_f32 v94, v94, v3
        v_dual_mul_f32 v6, s51, v27 :: v_dual_add_f32 v95, v95, v2
        v_dual_mul_f32 v1, s52, v24 :: v_dual_add_f32 v108, v108, v5
        v_dual_mul_f32 v0, s53, v25 :: v_dual_add_f32 v109, v109, v4
        v_dual_mul_f32 v3, s54, v26 :: v_dual_add_f32 v110, v110, v7
        v_dual_mul_f32 v2, s55, v27 :: v_dual_add_f32 v111, v111, v6
        v_dual_mul_f32 v5, s56, v24 :: v_dual_add_f32 v124, v124, v1
        v_dual_mul_f32 v4, s57, v25 :: v_dual_add_f32 v125, v125, v0
        v_dual_mul_f32 v7, s58, v26 :: v_dual_add_f32 v126, v126, v3
        v_dual_mul_f32 v6, s59, v27 :: v_dual_add_f32 v127, v127, v2
        v_dual_mul_f32 v1, s60, v24 :: v_dual_add_f32 v140, v140, v5
        v_dual_mul_f32 v0, s61, v25 :: v_dual_add_f32 v141, v141, v4
        v_dual_mul_f32 v3, s62, v26 :: v_dual_add_f32 v142, v142, v7
        v_dual_mul_f32 v2, s63, v27 :: v_dual_add_f32 v143, v143, v6
        v_dual_mul_f32 v5, s64, v24 :: v_dual_add_f32 v156, v156, v1
        v_dual_mul_f32 v4, s65, v25 :: v_dual_add_f32 v157, v157, v0
        v_dual_mul_f32 v7, s66, v26 :: v_dual_add_f32 v158, v158, v3
        v_dual_mul_f32 v6, s67, v27 :: v_dual_add_f32 v159, v159, v2
        global_load_dwordx4 v[24:27], v182, s[8:9]
        v_add_nc_u32 v182, 64, v182
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s36, v28 :: v_dual_add_f32 v172, v172, v5
        v_dual_mul_f32 v0, s37, v29 :: v_dual_add_f32 v173, v173, v4
        v_dual_mul_f32 v3, s38, v30 :: v_dual_add_f32 v174, v174, v7
        v_dual_mul_f32 v2, s39, v31 :: v_dual_add_f32 v175, v175, v6
        v_dual_mul_f32 v5, s40, v28 :: v_dual_add_f32 v64, v64, v1
        v_dual_mul_f32 v4, s41, v29 :: v_dual_add_f32 v65, v65, v0
        v_dual_mul_f32 v7, s42, v30 :: v_dual_add_f32 v66, v66, v3
        v_dual_mul_f32 v6, s43, v31 :: v_dual_add_f32 v67, v67, v2
        v_dual_mul_f32 v1, s44, v28 :: v_dual_add_f32 v80, v80, v5
        v_dual_mul_f32 v0, s45, v29 :: v_dual_add_f32 v81, v81, v4
        v_dual_mul_f32 v3, s46, v30 :: v_dual_add_f32 v82, v82, v7
        v_dual_mul_f32 v2, s47, v31 :: v_dual_add_f32 v83, v83, v6
        v_dual_mul_f32 v5, s48, v28 :: v_dual_add_f32 v96, v96, v1
        v_dual_mul_f32 v4, s49, v29 :: v_dual_add_f32 v97, v97, v0
        v_dual_mul_f32 v7, s50, v30 :: v_dual_add_f32 v98, v98, v3
        v_dual_mul_f32 v6, s51, v31 :: v_dual_add_f32 v99, v99, v2
        v_dual_mul_f32 v1, s52, v28 :: v_dual_add_f32 v112, v112, v5
        v_dual_mul_f32 v0, s53, v29 :: v_dual_add_f32 v113, v113, v4
        v_dual_mul_f32 v3, s54, v30 :: v_dual_add_f32 v114, v114, v7
        v_dual_mul_f32 v2, s55, v31 :: v_dual_add_f32 v115, v115, v6
        v_dual_mul_f32 v5, s56, v28 :: v_dual_add_f32 v128, v128, v1
        v_dual_mul_f32 v4, s57, v29 :: v_dual_add_f32 v129, v129, v0
        v_dual_mul_f32 v7, s58, v30 :: v_dual_add_f32 v130, v130, v3
        v_dual_mul_f32 v6, s59, v31 :: v_dual_add_f32 v131, v131, v2
        v_dual_mul_f32 v1, s60, v28 :: v_dual_add_f32 v144, v144, v5
        v_dual_mul_f32 v0, s61, v29 :: v_dual_add_f32 v145, v145, v4
        v_dual_mul_f32 v3, s62, v30 :: v_dual_add_f32 v146, v146, v7
        v_dual_mul_f32 v2, s63, v31 :: v_dual_add_f32 v147, v147, v6
        v_dual_mul_f32 v5, s64, v28 :: v_dual_add_f32 v160, v160, v1
        v_dual_mul_f32 v4, s65, v29 :: v_dual_add_f32 v161, v161, v0
        v_dual_mul_f32 v7, s66, v30 :: v_dual_add_f32 v162, v162, v3
        v_dual_mul_f32 v6, s67, v31 :: v_dual_add_f32 v163, v163, v2
        global_load_dwordx4 v[28:31], v183, s[8:9]
        v_add_nc_u32 v183, 64, v183
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s36, v32 :: v_dual_add_f32 v176, v176, v5
        v_dual_mul_f32 v0, s37, v33 :: v_dual_add_f32 v177, v177, v4
        v_dual_mul_f32 v3, s38, v34 :: v_dual_add_f32 v178, v178, v7
        v_dual_mul_f32 v2, s39, v35 :: v_dual_add_f32 v179, v179, v6
        v_dual_mul_f32 v5, s40, v32 :: v_dual_add_f32 v36, v36, v1
        v_dual_mul_f32 v4, s41, v33 :: v_dual_add_f32 v37, v37, v0
        v_dual_mul_f32 v7, s42, v34 :: v_dual_add_f32 v38, v38, v3
        v_dual_mul_f32 v6, s43, v35 :: v_dual_add_f32 v39, v39, v2
        v_dual_mul_f32 v1, s44, v32 :: v_dual_add_f32 v40, v40, v5
        v_dual_mul_f32 v0, s45, v33 :: v_dual_add_f32 v41, v41, v4
        v_dual_mul_f32 v3, s46, v34 :: v_dual_add_f32 v42, v42, v7
        v_dual_mul_f32 v2, s47, v35 :: v_dual_add_f32 v43, v43, v6
        v_dual_mul_f32 v5, s48, v32 :: v_dual_add_f32 v44, v44, v1
        v_dual_mul_f32 v4, s49, v33 :: v_dual_add_f32 v45, v45, v0
        v_dual_mul_f32 v7, s50, v34 :: v_dual_add_f32 v46, v46, v3
        v_dual_mul_f32 v6, s51, v35 :: v_dual_add_f32 v47, v47, v2
        global_load_dwordx4 v[32:35], v11, s[8:9]
        v_add_nc_u32 v11, 64, v11
        v_add_f32 v48, v48, v5
        v_add_f32 v49, v49, v4
        v_add_f32 v50, v50, v7
        v_add_f32 v51, v51, v6
        // this step's rows' quads (asked a step ago), then the next step's into the other set
        s_wait_kmcnt 0x0
        s_load_dwordx4 s[36:39], s[20:21], s12
        s_load_dwordx4 s[40:43], s[22:23], s12
        s_load_dwordx4 s[44:47], s[24:25], s12
        s_load_dwordx4 s[48:51], s[26:27], s12
        s_load_dwordx4 s[52:55], s[28:29], s12
        s_load_dwordx4 s[56:59], s[30:31], s12
        s_load_dwordx4 s[60:63], s[32:33], s12
        s_load_dwordx4 s[64:67], s[34:35], s12
        s_wait_alu 0xfffe
        s_add_u32 s12, s12, 64
        // each term rounded on its own, then added: never fused
        s_wait_loadcnt 0x4
        v_mul_f32 v1, s68, v16
        v_mul_f32 v0, s69, v17
        v_mul_f32 v3, s70, v18
        v_mul_f32 v2, s71, v19
        v_dual_mul_f32 v5, s72, v16 :: v_dual_add_f32 v52, v52, v1
        v_dual_mul_f32 v4, s73, v17 :: v_dual_add_f32 v53, v53, v0
        v_dual_mul_f32 v7, s74, v18 :: v_dual_add_f32 v54, v54, v3
        v_dual_mul_f32 v6, s75, v19 :: v_dual_add_f32 v55, v55, v2
        v_dual_mul_f32 v1, s76, v16 :: v_dual_add_f32 v68, v68, v5
        v_dual_mul_f32 v0, s77, v17 :: v_dual_add_f32 v69, v69, v4
        v_dual_mul_f32 v3, s78, v18 :: v_dual_add_f32 v70, v70, v7
        v_dual_mul_f32 v2, s79, v19 :: v_dual_add_f32 v71, v71, v6
        v_dual_mul_f32 v5, s80, v16 :: v_dual_add_f32 v84, v84, v1
        v_dual_mul_f32 v4, s81, v17 :: v_dual_add_f32 v85, v85, v0
        v_dual_mul_f32 v7, s82, v18 :: v_dual_add_f32 v86, v86, v3
        v_dual_mul_f32 v6, s83, v19 :: v_dual_add_f32 v87, v87, v2
        v_dual_mul_f32 v1, s84, v16 :: v_dual_add_f32 v100, v100, v5
        v_dual_mul_f32 v0, s85, v17 :: v_dual_add_f32 v101, v101, v4
        v_dual_mul_f32 v3, s86, v18 :: v_dual_add_f32 v102, v102, v7
        v_dual_mul_f32 v2, s87, v19 :: v_dual_add_f32 v103, v103, v6
        v_dual_mul_f32 v5, s88, v16 :: v_dual_add_f32 v116, v116, v1
        v_dual_mul_f32 v4, s89, v17 :: v_dual_add_f32 v117, v117, v0
        v_dual_mul_f32 v7, s90, v18 :: v_dual_add_f32 v118, v118, v3
        v_dual_mul_f32 v6, s91, v19 :: v_dual_add_f32 v119, v119, v2
        v_dual_mul_f32 v1, s92, v16 :: v_dual_add_f32 v132, v132, v5
        v_dual_mul_f32 v0, s93, v17 :: v_dual_add_f32 v133, v133, v4
        v_dual_mul_f32 v3, s94, v18 :: v_dual_add_f32 v134, v134, v7
        v_dual_mul_f32 v2, s95, v19 :: v_dual_add_f32 v135, v135, v6
        v_dual_mul_f32 v5, s96, v16 :: v_dual_add_f32 v148, v148, v1
        v_dual_mul_f32 v4, s97, v17 :: v_dual_add_f32 v149, v149, v0
        v_dual_mul_f32 v7, s98, v18 :: v_dual_add_f32 v150, v150, v3
        v_dual_mul_f32 v6, s99, v19 :: v_dual_add_f32 v151, v151, v2
        global_load_dwordx4 v[16:19], v180, s[8:9]
        v_add_nc_u32 v180, 64, v180
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s68, v20 :: v_dual_add_f32 v164, v164, v5
        v_dual_mul_f32 v0, s69, v21 :: v_dual_add_f32 v165, v165, v4
        v_dual_mul_f32 v3, s70, v22 :: v_dual_add_f32 v166, v166, v7
        v_dual_mul_f32 v2, s71, v23 :: v_dual_add_f32 v167, v167, v6
        v_dual_mul_f32 v5, s72, v20 :: v_dual_add_f32 v56, v56, v1
        v_dual_mul_f32 v4, s73, v21 :: v_dual_add_f32 v57, v57, v0
        v_dual_mul_f32 v7, s74, v22 :: v_dual_add_f32 v58, v58, v3
        v_dual_mul_f32 v6, s75, v23 :: v_dual_add_f32 v59, v59, v2
        v_dual_mul_f32 v1, s76, v20 :: v_dual_add_f32 v72, v72, v5
        v_dual_mul_f32 v0, s77, v21 :: v_dual_add_f32 v73, v73, v4
        v_dual_mul_f32 v3, s78, v22 :: v_dual_add_f32 v74, v74, v7
        v_dual_mul_f32 v2, s79, v23 :: v_dual_add_f32 v75, v75, v6
        v_dual_mul_f32 v5, s80, v20 :: v_dual_add_f32 v88, v88, v1
        v_dual_mul_f32 v4, s81, v21 :: v_dual_add_f32 v89, v89, v0
        v_dual_mul_f32 v7, s82, v22 :: v_dual_add_f32 v90, v90, v3
        v_dual_mul_f32 v6, s83, v23 :: v_dual_add_f32 v91, v91, v2
        v_dual_mul_f32 v1, s84, v20 :: v_dual_add_f32 v104, v104, v5
        v_dual_mul_f32 v0, s85, v21 :: v_dual_add_f32 v105, v105, v4
        v_dual_mul_f32 v3, s86, v22 :: v_dual_add_f32 v106, v106, v7
        v_dual_mul_f32 v2, s87, v23 :: v_dual_add_f32 v107, v107, v6
        v_dual_mul_f32 v5, s88, v20 :: v_dual_add_f32 v120, v120, v1
        v_dual_mul_f32 v4, s89, v21 :: v_dual_add_f32 v121, v121, v0
        v_dual_mul_f32 v7, s90, v22 :: v_dual_add_f32 v122, v122, v3
        v_dual_mul_f32 v6, s91, v23 :: v_dual_add_f32 v123, v123, v2
        v_dual_mul_f32 v1, s92, v20 :: v_dual_add_f32 v136, v136, v5
        v_dual_mul_f32 v0, s93, v21 :: v_dual_add_f32 v137, v137, v4
        v_dual_mul_f32 v3, s94, v22 :: v_dual_add_f32 v138, v138, v7
        v_dual_mul_f32 v2, s95, v23 :: v_dual_add_f32 v139, v139, v6
        v_dual_mul_f32 v5, s96, v20 :: v_dual_add_f32 v152, v152, v1
        v_dual_mul_f32 v4, s97, v21 :: v_dual_add_f32 v153, v153, v0
        v_dual_mul_f32 v7, s98, v22 :: v_dual_add_f32 v154, v154, v3
        v_dual_mul_f32 v6, s99, v23 :: v_dual_add_f32 v155, v155, v2
        global_load_dwordx4 v[20:23], v181, s[8:9]
        v_add_nc_u32 v181, 64, v181
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s68, v24 :: v_dual_add_f32 v168, v168, v5
        v_dual_mul_f32 v0, s69, v25 :: v_dual_add_f32 v169, v169, v4
        v_dual_mul_f32 v3, s70, v26 :: v_dual_add_f32 v170, v170, v7
        v_dual_mul_f32 v2, s71, v27 :: v_dual_add_f32 v171, v171, v6
        v_dual_mul_f32 v5, s72, v24 :: v_dual_add_f32 v60, v60, v1
        v_dual_mul_f32 v4, s73, v25 :: v_dual_add_f32 v61, v61, v0
        v_dual_mul_f32 v7, s74, v26 :: v_dual_add_f32 v62, v62, v3
        v_dual_mul_f32 v6, s75, v27 :: v_dual_add_f32 v63, v63, v2
        v_dual_mul_f32 v1, s76, v24 :: v_dual_add_f32 v76, v76, v5
        v_dual_mul_f32 v0, s77, v25 :: v_dual_add_f32 v77, v77, v4
        v_dual_mul_f32 v3, s78, v26 :: v_dual_add_f32 v78, v78, v7
        v_dual_mul_f32 v2, s79, v27 :: v_dual_add_f32 v79, v79, v6
        v_dual_mul_f32 v5, s80, v24 :: v_dual_add_f32 v92, v92, v1
        v_dual_mul_f32 v4, s81, v25 :: v_dual_add_f32 v93, v93, v0
        v_dual_mul_f32 v7, s82, v26 :: v_dual_add_f32 v94, v94, v3
        v_dual_mul_f32 v6, s83, v27 :: v_dual_add_f32 v95, v95, v2
        v_dual_mul_f32 v1, s84, v24 :: v_dual_add_f32 v108, v108, v5
        v_dual_mul_f32 v0, s85, v25 :: v_dual_add_f32 v109, v109, v4
        v_dual_mul_f32 v3, s86, v26 :: v_dual_add_f32 v110, v110, v7
        v_dual_mul_f32 v2, s87, v27 :: v_dual_add_f32 v111, v111, v6
        v_dual_mul_f32 v5, s88, v24 :: v_dual_add_f32 v124, v124, v1
        v_dual_mul_f32 v4, s89, v25 :: v_dual_add_f32 v125, v125, v0
        v_dual_mul_f32 v7, s90, v26 :: v_dual_add_f32 v126, v126, v3
        v_dual_mul_f32 v6, s91, v27 :: v_dual_add_f32 v127, v127, v2
        v_dual_mul_f32 v1, s92, v24 :: v_dual_add_f32 v140, v140, v5
        v_dual_mul_f32 v0, s93, v25 :: v_dual_add_f32 v141, v141, v4
        v_dual_mul_f32 v3, s94, v26 :: v_dual_add_f32 v142, v142, v7
        v_dual_mul_f32 v2, s95, v27 :: v_dual_add_f32 v143, v143, v6
        v_dual_mul_f32 v5, s96, v24 :: v_dual_add_f32 v156, v156, v1
        v_dual_mul_f32 v4, s97, v25 :: v_dual_add_f32 v157, v157, v0
        v_dual_mul_f32 v7, s98, v26 :: v_dual_add_f32 v158, v158, v3
        v_dual_mul_f32 v6, s99, v27 :: v_dual_add_f32 v159, v159, v2
        global_load_dwordx4 v[24:27], v182, s[8:9]
        v_add_nc_u32 v182, 64, v182
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s68, v28 :: v_dual_add_f32 v172, v172, v5
        v_dual_mul_f32 v0, s69, v29 :: v_dual_add_f32 v173, v173, v4
        v_dual_mul_f32 v3, s70, v30 :: v_dual_add_f32 v174, v174, v7
        v_dual_mul_f32 v2, s71, v31 :: v_dual_add_f32 v175, v175, v6
        v_dual_mul_f32 v5, s72, v28 :: v_dual_add_f32 v64, v64, v1
        v_dual_mul_f32 v4, s73, v29 :: v_dual_add_f32 v65, v65, v0
        v_dual_mul_f32 v7, s74, v30 :: v_dual_add_f32 v66, v66, v3
        v_dual_mul_f32 v6, s75, v31 :: v_dual_add_f32 v67, v67, v2
        v_dual_mul_f32 v1, s76, v28 :: v_dual_add_f32 v80, v80, v5
        v_dual_mul_f32 v0, s77, v29 :: v_dual_add_f32 v81, v81, v4
        v_dual_mul_f32 v3, s78, v30 :: v_dual_add_f32 v82, v82, v7
        v_dual_mul_f32 v2, s79, v31 :: v_dual_add_f32 v83, v83, v6
        v_dual_mul_f32 v5, s80, v28 :: v_dual_add_f32 v96, v96, v1
        v_dual_mul_f32 v4, s81, v29 :: v_dual_add_f32 v97, v97, v0
        v_dual_mul_f32 v7, s82, v30 :: v_dual_add_f32 v98, v98, v3
        v_dual_mul_f32 v6, s83, v31 :: v_dual_add_f32 v99, v99, v2
        v_dual_mul_f32 v1, s84, v28 :: v_dual_add_f32 v112, v112, v5
        v_dual_mul_f32 v0, s85, v29 :: v_dual_add_f32 v113, v113, v4
        v_dual_mul_f32 v3, s86, v30 :: v_dual_add_f32 v114, v114, v7
        v_dual_mul_f32 v2, s87, v31 :: v_dual_add_f32 v115, v115, v6
        v_dual_mul_f32 v5, s88, v28 :: v_dual_add_f32 v128, v128, v1
        v_dual_mul_f32 v4, s89, v29 :: v_dual_add_f32 v129, v129, v0
        v_dual_mul_f32 v7, s90, v30 :: v_dual_add_f32 v130, v130, v3
        v_dual_mul_f32 v6, s91, v31 :: v_dual_add_f32 v131, v131, v2
        v_dual_mul_f32 v1, s92, v28 :: v_dual_add_f32 v144, v144, v5
        v_dual_mul_f32 v0, s93, v29 :: v_dual_add_f32 v145, v145, v4
        v_dual_mul_f32 v3, s94, v30 :: v_dual_add_f32 v146, v146, v7
        v_dual_mul_f32 v2, s95, v31 :: v_dual_add_f32 v147, v147, v6
        v_dual_mul_f32 v5, s96, v28 :: v_dual_add_f32 v160, v160, v1
        v_dual_mul_f32 v4, s97, v29 :: v_dual_add_f32 v161, v161, v0
        v_dual_mul_f32 v7, s98, v30 :: v_dual_add_f32 v162, v162, v3
        v_dual_mul_f32 v6, s99, v31 :: v_dual_add_f32 v163, v163, v2
        global_load_dwordx4 v[28:31], v183, s[8:9]
        v_add_nc_u32 v183, 64, v183
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s68, v32 :: v_dual_add_f32 v176, v176, v5
        v_dual_mul_f32 v0, s69, v33 :: v_dual_add_f32 v177, v177, v4
        v_dual_mul_f32 v3, s70, v34 :: v_dual_add_f32 v178, v178, v7
        v_dual_mul_f32 v2, s71, v35 :: v_dual_add_f32 v179, v179, v6
        v_dual_mul_f32 v5, s72, v32 :: v_dual_add_f32 v36, v36, v1
        v_dual_mul_f32 v4, s73, v33 :: v_dual_add_f32 v37, v37, v0
        v_dual_mul_f32 v7, s74, v34 :: v_dual_add_f32 v38, v38, v3
        v_dual_mul_f32 v6, s75, v35 :: v_dual_add_f32 v39, v39, v2
        v_dual_mul_f32 v1, s76, v32 :: v_dual_add_f32 v40, v40, v5
        v_dual_mul_f32 v0, s77, v33 :: v_dual_add_f32 v41, v41, v4
        v_dual_mul_f32 v3, s78, v34 :: v_dual_add_f32 v42, v42, v7
        v_dual_mul_f32 v2, s79, v35 :: v_dual_add_f32 v43, v43, v6
        v_dual_mul_f32 v5, s80, v32 :: v_dual_add_f32 v44, v44, v1
        v_dual_mul_f32 v4, s81, v33 :: v_dual_add_f32 v45, v45, v0
        v_dual_mul_f32 v7, s82, v34 :: v_dual_add_f32 v46, v46, v3
        v_dual_mul_f32 v6, s83, v35 :: v_dual_add_f32 v47, v47, v2
        global_load_dwordx4 v[32:35], v11, s[8:9]
        v_add_nc_u32 v11, 64, v11
        v_add_f32 v48, v48, v5
        v_add_f32 v49, v49, v4
        v_add_f32 v50, v50, v7
        v_add_f32 v51, v51, v6
        s_sub_u32 s13, s13, 2
        s_branch .Lgroup0_turn
.Lgroup0_tail:
        // the last two steps, the last asking for nothing
        // this step's rows' quads (asked a step ago), then the next step's into the other set
        s_wait_kmcnt 0x0
        s_load_dwordx4 s[68:71], s[20:21], s12
        s_load_dwordx4 s[72:75], s[22:23], s12
        s_load_dwordx4 s[76:79], s[24:25], s12
        s_load_dwordx4 s[80:83], s[26:27], s12
        s_load_dwordx4 s[84:87], s[28:29], s12
        s_load_dwordx4 s[88:91], s[30:31], s12
        s_load_dwordx4 s[92:95], s[32:33], s12
        s_load_dwordx4 s[96:99], s[34:35], s12
        s_add_u32 s12, s12, 64
        // each term rounded on its own, then added: never fused
        s_wait_loadcnt 0x4
        v_mul_f32 v1, s36, v16
        v_mul_f32 v0, s37, v17
        v_mul_f32 v3, s38, v18
        v_mul_f32 v2, s39, v19
        v_dual_mul_f32 v5, s40, v16 :: v_dual_add_f32 v52, v52, v1
        v_dual_mul_f32 v4, s41, v17 :: v_dual_add_f32 v53, v53, v0
        v_dual_mul_f32 v7, s42, v18 :: v_dual_add_f32 v54, v54, v3
        v_dual_mul_f32 v6, s43, v19 :: v_dual_add_f32 v55, v55, v2
        v_dual_mul_f32 v1, s44, v16 :: v_dual_add_f32 v68, v68, v5
        v_dual_mul_f32 v0, s45, v17 :: v_dual_add_f32 v69, v69, v4
        v_dual_mul_f32 v3, s46, v18 :: v_dual_add_f32 v70, v70, v7
        v_dual_mul_f32 v2, s47, v19 :: v_dual_add_f32 v71, v71, v6
        v_dual_mul_f32 v5, s48, v16 :: v_dual_add_f32 v84, v84, v1
        v_dual_mul_f32 v4, s49, v17 :: v_dual_add_f32 v85, v85, v0
        v_dual_mul_f32 v7, s50, v18 :: v_dual_add_f32 v86, v86, v3
        v_dual_mul_f32 v6, s51, v19 :: v_dual_add_f32 v87, v87, v2
        v_dual_mul_f32 v1, s52, v16 :: v_dual_add_f32 v100, v100, v5
        v_dual_mul_f32 v0, s53, v17 :: v_dual_add_f32 v101, v101, v4
        v_dual_mul_f32 v3, s54, v18 :: v_dual_add_f32 v102, v102, v7
        v_dual_mul_f32 v2, s55, v19 :: v_dual_add_f32 v103, v103, v6
        v_dual_mul_f32 v5, s56, v16 :: v_dual_add_f32 v116, v116, v1
        v_dual_mul_f32 v4, s57, v17 :: v_dual_add_f32 v117, v117, v0
        v_dual_mul_f32 v7, s58, v18 :: v_dual_add_f32 v118, v118, v3
        v_dual_mul_f32 v6, s59, v19 :: v_dual_add_f32 v119, v119, v2
        v_dual_mul_f32 v1, s60, v16 :: v_dual_add_f32 v132, v132, v5
        v_dual_mul_f32 v0, s61, v17 :: v_dual_add_f32 v133, v133, v4
        v_dual_mul_f32 v3, s62, v18 :: v_dual_add_f32 v134, v134, v7
        v_dual_mul_f32 v2, s63, v19 :: v_dual_add_f32 v135, v135, v6
        v_dual_mul_f32 v5, s64, v16 :: v_dual_add_f32 v148, v148, v1
        v_dual_mul_f32 v4, s65, v17 :: v_dual_add_f32 v149, v149, v0
        v_dual_mul_f32 v7, s66, v18 :: v_dual_add_f32 v150, v150, v3
        v_dual_mul_f32 v6, s67, v19 :: v_dual_add_f32 v151, v151, v2
        global_load_dwordx4 v[16:19], v180, s[8:9]
        v_add_nc_u32 v180, 64, v180
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s36, v20 :: v_dual_add_f32 v164, v164, v5
        v_dual_mul_f32 v0, s37, v21 :: v_dual_add_f32 v165, v165, v4
        v_dual_mul_f32 v3, s38, v22 :: v_dual_add_f32 v166, v166, v7
        v_dual_mul_f32 v2, s39, v23 :: v_dual_add_f32 v167, v167, v6
        v_dual_mul_f32 v5, s40, v20 :: v_dual_add_f32 v56, v56, v1
        v_dual_mul_f32 v4, s41, v21 :: v_dual_add_f32 v57, v57, v0
        v_dual_mul_f32 v7, s42, v22 :: v_dual_add_f32 v58, v58, v3
        v_dual_mul_f32 v6, s43, v23 :: v_dual_add_f32 v59, v59, v2
        v_dual_mul_f32 v1, s44, v20 :: v_dual_add_f32 v72, v72, v5
        v_dual_mul_f32 v0, s45, v21 :: v_dual_add_f32 v73, v73, v4
        v_dual_mul_f32 v3, s46, v22 :: v_dual_add_f32 v74, v74, v7
        v_dual_mul_f32 v2, s47, v23 :: v_dual_add_f32 v75, v75, v6
        v_dual_mul_f32 v5, s48, v20 :: v_dual_add_f32 v88, v88, v1
        v_dual_mul_f32 v4, s49, v21 :: v_dual_add_f32 v89, v89, v0
        v_dual_mul_f32 v7, s50, v22 :: v_dual_add_f32 v90, v90, v3
        v_dual_mul_f32 v6, s51, v23 :: v_dual_add_f32 v91, v91, v2
        v_dual_mul_f32 v1, s52, v20 :: v_dual_add_f32 v104, v104, v5
        v_dual_mul_f32 v0, s53, v21 :: v_dual_add_f32 v105, v105, v4
        v_dual_mul_f32 v3, s54, v22 :: v_dual_add_f32 v106, v106, v7
        v_dual_mul_f32 v2, s55, v23 :: v_dual_add_f32 v107, v107, v6
        v_dual_mul_f32 v5, s56, v20 :: v_dual_add_f32 v120, v120, v1
        v_dual_mul_f32 v4, s57, v21 :: v_dual_add_f32 v121, v121, v0
        v_dual_mul_f32 v7, s58, v22 :: v_dual_add_f32 v122, v122, v3
        v_dual_mul_f32 v6, s59, v23 :: v_dual_add_f32 v123, v123, v2
        v_dual_mul_f32 v1, s60, v20 :: v_dual_add_f32 v136, v136, v5
        v_dual_mul_f32 v0, s61, v21 :: v_dual_add_f32 v137, v137, v4
        v_dual_mul_f32 v3, s62, v22 :: v_dual_add_f32 v138, v138, v7
        v_dual_mul_f32 v2, s63, v23 :: v_dual_add_f32 v139, v139, v6
        v_dual_mul_f32 v5, s64, v20 :: v_dual_add_f32 v152, v152, v1
        v_dual_mul_f32 v4, s65, v21 :: v_dual_add_f32 v153, v153, v0
        v_dual_mul_f32 v7, s66, v22 :: v_dual_add_f32 v154, v154, v3
        v_dual_mul_f32 v6, s67, v23 :: v_dual_add_f32 v155, v155, v2
        global_load_dwordx4 v[20:23], v181, s[8:9]
        v_add_nc_u32 v181, 64, v181
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s36, v24 :: v_dual_add_f32 v168, v168, v5
        v_dual_mul_f32 v0, s37, v25 :: v_dual_add_f32 v169, v169, v4
        v_dual_mul_f32 v3, s38, v26 :: v_dual_add_f32 v170, v170, v7
        v_dual_mul_f32 v2, s39, v27 :: v_dual_add_f32 v171, v171, v6
        v_dual_mul_f32 v5, s40, v24 :: v_dual_add_f32 v60, v60, v1
        v_dual_mul_f32 v4, s41, v25 :: v_dual_add_f32 v61, v61, v0
        v_dual_mul_f32 v7, s42, v26 :: v_dual_add_f32 v62, v62, v3
        v_dual_mul_f32 v6, s43, v27 :: v_dual_add_f32 v63, v63, v2
        v_dual_mul_f32 v1, s44, v24 :: v_dual_add_f32 v76, v76, v5
        v_dual_mul_f32 v0, s45, v25 :: v_dual_add_f32 v77, v77, v4
        v_dual_mul_f32 v3, s46, v26 :: v_dual_add_f32 v78, v78, v7
        v_dual_mul_f32 v2, s47, v27 :: v_dual_add_f32 v79, v79, v6
        v_dual_mul_f32 v5, s48, v24 :: v_dual_add_f32 v92, v92, v1
        v_dual_mul_f32 v4, s49, v25 :: v_dual_add_f32 v93, v93, v0
        v_dual_mul_f32 v7, s50, v26 :: v_dual_add_f32 v94, v94, v3
        v_dual_mul_f32 v6, s51, v27 :: v_dual_add_f32 v95, v95, v2
        v_dual_mul_f32 v1, s52, v24 :: v_dual_add_f32 v108, v108, v5
        v_dual_mul_f32 v0, s53, v25 :: v_dual_add_f32 v109, v109, v4
        v_dual_mul_f32 v3, s54, v26 :: v_dual_add_f32 v110, v110, v7
        v_dual_mul_f32 v2, s55, v27 :: v_dual_add_f32 v111, v111, v6
        v_dual_mul_f32 v5, s56, v24 :: v_dual_add_f32 v124, v124, v1
        v_dual_mul_f32 v4, s57, v25 :: v_dual_add_f32 v125, v125, v0
        v_dual_mul_f32 v7, s58, v26 :: v_dual_add_f32 v126, v126, v3
        v_dual_mul_f32 v6, s59, v27 :: v_dual_add_f32 v127, v127, v2
        v_dual_mul_f32 v1, s60, v24 :: v_dual_add_f32 v140, v140, v5
        v_dual_mul_f32 v0, s61, v25 :: v_dual_add_f32 v141, v141, v4
        v_dual_mul_f32 v3, s62, v26 :: v_dual_add_f32 v142, v142, v7
        v_dual_mul_f32 v2, s63, v27 :: v_dual_add_f32 v143, v143, v6
        v_dual_mul_f32 v5, s64, v24 :: v_dual_add_f32 v156, v156, v1
        v_dual_mul_f32 v4, s65, v25 :: v_dual_add_f32 v157, v157, v0
        v_dual_mul_f32 v7, s66, v26 :: v_dual_add_f32 v158, v158, v3
        v_dual_mul_f32 v6, s67, v27 :: v_dual_add_f32 v159, v159, v2
        global_load_dwordx4 v[24:27], v182, s[8:9]
        v_add_nc_u32 v182, 64, v182
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s36, v28 :: v_dual_add_f32 v172, v172, v5
        v_dual_mul_f32 v0, s37, v29 :: v_dual_add_f32 v173, v173, v4
        v_dual_mul_f32 v3, s38, v30 :: v_dual_add_f32 v174, v174, v7
        v_dual_mul_f32 v2, s39, v31 :: v_dual_add_f32 v175, v175, v6
        v_dual_mul_f32 v5, s40, v28 :: v_dual_add_f32 v64, v64, v1
        v_dual_mul_f32 v4, s41, v29 :: v_dual_add_f32 v65, v65, v0
        v_dual_mul_f32 v7, s42, v30 :: v_dual_add_f32 v66, v66, v3
        v_dual_mul_f32 v6, s43, v31 :: v_dual_add_f32 v67, v67, v2
        v_dual_mul_f32 v1, s44, v28 :: v_dual_add_f32 v80, v80, v5
        v_dual_mul_f32 v0, s45, v29 :: v_dual_add_f32 v81, v81, v4
        v_dual_mul_f32 v3, s46, v30 :: v_dual_add_f32 v82, v82, v7
        v_dual_mul_f32 v2, s47, v31 :: v_dual_add_f32 v83, v83, v6
        v_dual_mul_f32 v5, s48, v28 :: v_dual_add_f32 v96, v96, v1
        v_dual_mul_f32 v4, s49, v29 :: v_dual_add_f32 v97, v97, v0
        v_dual_mul_f32 v7, s50, v30 :: v_dual_add_f32 v98, v98, v3
        v_dual_mul_f32 v6, s51, v31 :: v_dual_add_f32 v99, v99, v2
        v_dual_mul_f32 v1, s52, v28 :: v_dual_add_f32 v112, v112, v5
        v_dual_mul_f32 v0, s53, v29 :: v_dual_add_f32 v113, v113, v4
        v_dual_mul_f32 v3, s54, v30 :: v_dual_add_f32 v114, v114, v7
        v_dual_mul_f32 v2, s55, v31 :: v_dual_add_f32 v115, v115, v6
        v_dual_mul_f32 v5, s56, v28 :: v_dual_add_f32 v128, v128, v1
        v_dual_mul_f32 v4, s57, v29 :: v_dual_add_f32 v129, v129, v0
        v_dual_mul_f32 v7, s58, v30 :: v_dual_add_f32 v130, v130, v3
        v_dual_mul_f32 v6, s59, v31 :: v_dual_add_f32 v131, v131, v2
        v_dual_mul_f32 v1, s60, v28 :: v_dual_add_f32 v144, v144, v5
        v_dual_mul_f32 v0, s61, v29 :: v_dual_add_f32 v145, v145, v4
        v_dual_mul_f32 v3, s62, v30 :: v_dual_add_f32 v146, v146, v7
        v_dual_mul_f32 v2, s63, v31 :: v_dual_add_f32 v147, v147, v6
        v_dual_mul_f32 v5, s64, v28 :: v_dual_add_f32 v160, v160, v1
        v_dual_mul_f32 v4, s65, v29 :: v_dual_add_f32 v161, v161, v0
        v_dual_mul_f32 v7, s66, v30 :: v_dual_add_f32 v162, v162, v3
        v_dual_mul_f32 v6, s67, v31 :: v_dual_add_f32 v163, v163, v2
        global_load_dwordx4 v[28:31], v183, s[8:9]
        v_add_nc_u32 v183, 64, v183
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s36, v32 :: v_dual_add_f32 v176, v176, v5
        v_dual_mul_f32 v0, s37, v33 :: v_dual_add_f32 v177, v177, v4
        v_dual_mul_f32 v3, s38, v34 :: v_dual_add_f32 v178, v178, v7
        v_dual_mul_f32 v2, s39, v35 :: v_dual_add_f32 v179, v179, v6
        v_dual_mul_f32 v5, s40, v32 :: v_dual_add_f32 v36, v36, v1
        v_dual_mul_f32 v4, s41, v33 :: v_dual_add_f32 v37, v37, v0
        v_dual_mul_f32 v7, s42, v34 :: v_dual_add_f32 v38, v38, v3
        v_dual_mul_f32 v6, s43, v35 :: v_dual_add_f32 v39, v39, v2
        v_dual_mul_f32 v1, s44, v32 :: v_dual_add_f32 v40, v40, v5
        v_dual_mul_f32 v0, s45, v33 :: v_dual_add_f32 v41, v41, v4
        v_dual_mul_f32 v3, s46, v34 :: v_dual_add_f32 v42, v42, v7
        v_dual_mul_f32 v2, s47, v35 :: v_dual_add_f32 v43, v43, v6
        v_dual_mul_f32 v5, s48, v32 :: v_dual_add_f32 v44, v44, v1
        v_dual_mul_f32 v4, s49, v33 :: v_dual_add_f32 v45, v45, v0
        v_dual_mul_f32 v7, s50, v34 :: v_dual_add_f32 v46, v46, v3
        v_dual_mul_f32 v6, s51, v35 :: v_dual_add_f32 v47, v47, v2
        global_load_dwordx4 v[32:35], v11, s[8:9]
        v_add_nc_u32 v11, 64, v11
        v_add_f32 v48, v48, v5
        v_add_f32 v49, v49, v4
        v_add_f32 v50, v50, v7
        v_add_f32 v51, v51, v6
        // this step's rows' quads (asked a step ago), then the next step's into the other set
        s_wait_kmcnt 0x0
        // each term rounded on its own, then added: never fused
        s_wait_loadcnt 0x4
        v_mul_f32 v1, s68, v16
        v_mul_f32 v0, s69, v17
        v_mul_f32 v3, s70, v18
        v_mul_f32 v2, s71, v19
        v_dual_mul_f32 v5, s72, v16 :: v_dual_add_f32 v52, v52, v1
        v_dual_mul_f32 v4, s73, v17 :: v_dual_add_f32 v53, v53, v0
        v_dual_mul_f32 v7, s74, v18 :: v_dual_add_f32 v54, v54, v3
        v_dual_mul_f32 v6, s75, v19 :: v_dual_add_f32 v55, v55, v2
        v_dual_mul_f32 v1, s76, v16 :: v_dual_add_f32 v68, v68, v5
        v_dual_mul_f32 v0, s77, v17 :: v_dual_add_f32 v69, v69, v4
        v_dual_mul_f32 v3, s78, v18 :: v_dual_add_f32 v70, v70, v7
        v_dual_mul_f32 v2, s79, v19 :: v_dual_add_f32 v71, v71, v6
        v_dual_mul_f32 v5, s80, v16 :: v_dual_add_f32 v84, v84, v1
        v_dual_mul_f32 v4, s81, v17 :: v_dual_add_f32 v85, v85, v0
        v_dual_mul_f32 v7, s82, v18 :: v_dual_add_f32 v86, v86, v3
        v_dual_mul_f32 v6, s83, v19 :: v_dual_add_f32 v87, v87, v2
        v_dual_mul_f32 v1, s84, v16 :: v_dual_add_f32 v100, v100, v5
        v_dual_mul_f32 v0, s85, v17 :: v_dual_add_f32 v101, v101, v4
        v_dual_mul_f32 v3, s86, v18 :: v_dual_add_f32 v102, v102, v7
        v_dual_mul_f32 v2, s87, v19 :: v_dual_add_f32 v103, v103, v6
        v_dual_mul_f32 v5, s88, v16 :: v_dual_add_f32 v116, v116, v1
        v_dual_mul_f32 v4, s89, v17 :: v_dual_add_f32 v117, v117, v0
        v_dual_mul_f32 v7, s90, v18 :: v_dual_add_f32 v118, v118, v3
        v_dual_mul_f32 v6, s91, v19 :: v_dual_add_f32 v119, v119, v2
        v_dual_mul_f32 v1, s92, v16 :: v_dual_add_f32 v132, v132, v5
        v_dual_mul_f32 v0, s93, v17 :: v_dual_add_f32 v133, v133, v4
        v_dual_mul_f32 v3, s94, v18 :: v_dual_add_f32 v134, v134, v7
        v_dual_mul_f32 v2, s95, v19 :: v_dual_add_f32 v135, v135, v6
        v_dual_mul_f32 v5, s96, v16 :: v_dual_add_f32 v148, v148, v1
        v_dual_mul_f32 v4, s97, v17 :: v_dual_add_f32 v149, v149, v0
        v_dual_mul_f32 v7, s98, v18 :: v_dual_add_f32 v150, v150, v3
        v_dual_mul_f32 v6, s99, v19 :: v_dual_add_f32 v151, v151, v2
        s_wait_loadcnt 0x3
        v_dual_mul_f32 v1, s68, v20 :: v_dual_add_f32 v164, v164, v5
        v_dual_mul_f32 v0, s69, v21 :: v_dual_add_f32 v165, v165, v4
        v_dual_mul_f32 v3, s70, v22 :: v_dual_add_f32 v166, v166, v7
        v_dual_mul_f32 v2, s71, v23 :: v_dual_add_f32 v167, v167, v6
        v_dual_mul_f32 v5, s72, v20 :: v_dual_add_f32 v56, v56, v1
        v_dual_mul_f32 v4, s73, v21 :: v_dual_add_f32 v57, v57, v0
        v_dual_mul_f32 v7, s74, v22 :: v_dual_add_f32 v58, v58, v3
        v_dual_mul_f32 v6, s75, v23 :: v_dual_add_f32 v59, v59, v2
        v_dual_mul_f32 v1, s76, v20 :: v_dual_add_f32 v72, v72, v5
        v_dual_mul_f32 v0, s77, v21 :: v_dual_add_f32 v73, v73, v4
        v_dual_mul_f32 v3, s78, v22 :: v_dual_add_f32 v74, v74, v7
        v_dual_mul_f32 v2, s79, v23 :: v_dual_add_f32 v75, v75, v6
        v_dual_mul_f32 v5, s80, v20 :: v_dual_add_f32 v88, v88, v1
        v_dual_mul_f32 v4, s81, v21 :: v_dual_add_f32 v89, v89, v0
        v_dual_mul_f32 v7, s82, v22 :: v_dual_add_f32 v90, v90, v3
        v_dual_mul_f32 v6, s83, v23 :: v_dual_add_f32 v91, v91, v2
        v_dual_mul_f32 v1, s84, v20 :: v_dual_add_f32 v104, v104, v5
        v_dual_mul_f32 v0, s85, v21 :: v_dual_add_f32 v105, v105, v4
        v_dual_mul_f32 v3, s86, v22 :: v_dual_add_f32 v106, v106, v7
        v_dual_mul_f32 v2, s87, v23 :: v_dual_add_f32 v107, v107, v6
        v_dual_mul_f32 v5, s88, v20 :: v_dual_add_f32 v120, v120, v1
        v_dual_mul_f32 v4, s89, v21 :: v_dual_add_f32 v121, v121, v0
        v_dual_mul_f32 v7, s90, v22 :: v_dual_add_f32 v122, v122, v3
        v_dual_mul_f32 v6, s91, v23 :: v_dual_add_f32 v123, v123, v2
        v_dual_mul_f32 v1, s92, v20 :: v_dual_add_f32 v136, v136, v5
        v_dual_mul_f32 v0, s93, v21 :: v_dual_add_f32 v137, v137, v4
        v_dual_mul_f32 v3, s94, v22 :: v_dual_add_f32 v138, v138, v7
        v_dual_mul_f32 v2, s95, v23 :: v_dual_add_f32 v139, v139, v6
        v_dual_mul_f32 v5, s96, v20 :: v_dual_add_f32 v152, v152, v1
        v_dual_mul_f32 v4, s97, v21 :: v_dual_add_f32 v153, v153, v0
        v_dual_mul_f32 v7, s98, v22 :: v_dual_add_f32 v154, v154, v3
        v_dual_mul_f32 v6, s99, v23 :: v_dual_add_f32 v155, v155, v2
        s_wait_loadcnt 0x2
        v_dual_mul_f32 v1, s68, v24 :: v_dual_add_f32 v168, v168, v5
        v_dual_mul_f32 v0, s69, v25 :: v_dual_add_f32 v169, v169, v4
        v_dual_mul_f32 v3, s70, v26 :: v_dual_add_f32 v170, v170, v7
        v_dual_mul_f32 v2, s71, v27 :: v_dual_add_f32 v171, v171, v6
        v_dual_mul_f32 v5, s72, v24 :: v_dual_add_f32 v60, v60, v1
        v_dual_mul_f32 v4, s73, v25 :: v_dual_add_f32 v61, v61, v0
        v_dual_mul_f32 v7, s74, v26 :: v_dual_add_f32 v62, v62, v3
        v_dual_mul_f32 v6, s75, v27 :: v_dual_add_f32 v63, v63, v2
        v_dual_mul_f32 v1, s76, v24 :: v_dual_add_f32 v76, v76, v5
        v_dual_mul_f32 v0, s77, v25 :: v_dual_add_f32 v77, v77, v4
        v_dual_mul_f32 v3, s78, v26 :: v_dual_add_f32 v78, v78, v7
        v_dual_mul_f32 v2, s79, v27 :: v_dual_add_f32 v79, v79, v6
        v_dual_mul_f32 v5, s80, v24 :: v_dual_add_f32 v92, v92, v1
        v_dual_mul_f32 v4, s81, v25 :: v_dual_add_f32 v93, v93, v0
        v_dual_mul_f32 v7, s82, v26 :: v_dual_add_f32 v94, v94, v3
        v_dual_mul_f32 v6, s83, v27 :: v_dual_add_f32 v95, v95, v2
        v_dual_mul_f32 v1, s84, v24 :: v_dual_add_f32 v108, v108, v5
        v_dual_mul_f32 v0, s85, v25 :: v_dual_add_f32 v109, v109, v4
        v_dual_mul_f32 v3, s86, v26 :: v_dual_add_f32 v110, v110, v7
        v_dual_mul_f32 v2, s87, v27 :: v_dual_add_f32 v111, v111, v6
        v_dual_mul_f32 v5, s88, v24 :: v_dual_add_f32 v124, v124, v1
        v_dual_mul_f32 v4, s89, v25 :: v_dual_add_f32 v125, v125, v0
        v_dual_mul_f32 v7, s90, v26 :: v_dual_add_f32 v126, v126, v3
        v_dual_mul_f32 v6, s91, v27 :: v_dual_add_f32 v127, v127, v2
        v_dual_mul_f32 v1, s92, v24 :: v_dual_add_f32 v140, v140, v5
        v_dual_mul_f32 v0, s93, v25 :: v_dual_add_f32 v141, v141, v4
        v_dual_mul_f32 v3, s94, v26 :: v_dual_add_f32 v142, v142, v7
        v_dual_mul_f32 v2, s95, v27 :: v_dual_add_f32 v143, v143, v6
        v_dual_mul_f32 v5, s96, v24 :: v_dual_add_f32 v156, v156, v1
        v_dual_mul_f32 v4, s97, v25 :: v_dual_add_f32 v157, v157, v0
        v_dual_mul_f32 v7, s98, v26 :: v_dual_add_f32 v158, v158, v3
        v_dual_mul_f32 v6, s99, v27 :: v_dual_add_f32 v159, v159, v2
        s_wait_loadcnt 0x1
        v_dual_mul_f32 v1, s68, v28 :: v_dual_add_f32 v172, v172, v5
        v_dual_mul_f32 v0, s69, v29 :: v_dual_add_f32 v173, v173, v4
        v_dual_mul_f32 v3, s70, v30 :: v_dual_add_f32 v174, v174, v7
        v_dual_mul_f32 v2, s71, v31 :: v_dual_add_f32 v175, v175, v6
        v_dual_mul_f32 v5, s72, v28 :: v_dual_add_f32 v64, v64, v1
        v_dual_mul_f32 v4, s73, v29 :: v_dual_add_f32 v65, v65, v0
        v_dual_mul_f32 v7, s74, v30 :: v_dual_add_f32 v66, v66, v3
        v_dual_mul_f32 v6, s75, v31 :: v_dual_add_f32 v67, v67, v2
        v_dual_mul_f32 v1, s76, v28 :: v_dual_add_f32 v80, v80, v5
        v_dual_mul_f32 v0, s77, v29 :: v_dual_add_f32 v81, v81, v4
        v_dual_mul_f32 v3, s78, v30 :: v_dual_add_f32 v82, v82, v7
        v_dual_mul_f32 v2, s79, v31 :: v_dual_add_f32 v83, v83, v6
        v_dual_mul_f32 v5, s80, v28 :: v_dual_add_f32 v96, v96, v1
        v_dual_mul_f32 v4, s81, v29 :: v_dual_add_f32 v97, v97, v0
        v_dual_mul_f32 v7, s82, v30 :: v_dual_add_f32 v98, v98, v3
        v_dual_mul_f32 v6, s83, v31 :: v_dual_add_f32 v99, v99, v2
        v_dual_mul_f32 v1, s84, v28 :: v_dual_add_f32 v112, v112, v5
        v_dual_mul_f32 v0, s85, v29 :: v_dual_add_f32 v113, v113, v4
        v_dual_mul_f32 v3, s86, v30 :: v_dual_add_f32 v114, v114, v7
        v_dual_mul_f32 v2, s87, v31 :: v_dual_add_f32 v115, v115, v6
        v_dual_mul_f32 v5, s88, v28 :: v_dual_add_f32 v128, v128, v1
        v_dual_mul_f32 v4, s89, v29 :: v_dual_add_f32 v129, v129, v0
        v_dual_mul_f32 v7, s90, v30 :: v_dual_add_f32 v130, v130, v3
        v_dual_mul_f32 v6, s91, v31 :: v_dual_add_f32 v131, v131, v2
        v_dual_mul_f32 v1, s92, v28 :: v_dual_add_f32 v144, v144, v5
        v_dual_mul_f32 v0, s93, v29 :: v_dual_add_f32 v145, v145, v4
        v_dual_mul_f32 v3, s94, v30 :: v_dual_add_f32 v146, v146, v7
        v_dual_mul_f32 v2, s95, v31 :: v_dual_add_f32 v147, v147, v6
        v_dual_mul_f32 v5, s96, v28 :: v_dual_add_f32 v160, v160, v1
        v_dual_mul_f32 v4, s97, v29 :: v_dual_add_f32 v161, v161, v0
        v_dual_mul_f32 v7, s98, v30 :: v_dual_add_f32 v162, v162, v3
        v_dual_mul_f32 v6, s99, v31 :: v_dual_add_f32 v163, v163, v2
        s_wait_loadcnt 0x0
        v_dual_mul_f32 v1, s68, v32 :: v_dual_add_f32 v176, v176, v5
        v_dual_mul_f32 v0, s69, v33 :: v_dual_add_f32 v177, v177, v4
        v_dual_mul_f32 v3, s70, v34 :: v_dual_add_f32 v178, v178, v7
        v_dual_mul_f32 v2, s71, v35 :: v_dual_add_f32 v179, v179, v6
        v_dual_mul_f32 v5, s72, v32 :: v_dual_add_f32 v36, v36, v1
        v_dual_mul_f32 v4, s73, v33 :: v_dual_add_f32 v37, v37, v0
        v_dual_mul_f32 v7, s74, v34 :: v_dual_add_f32 v38, v38, v3
        v_dual_mul_f32 v6, s75, v35 :: v_dual_add_f32 v39, v39, v2
        v_dual_mul_f32 v1, s76, v32 :: v_dual_add_f32 v40, v40, v5
        v_dual_mul_f32 v0, s77, v33 :: v_dual_add_f32 v41, v41, v4
        v_dual_mul_f32 v3, s78, v34 :: v_dual_add_f32 v42, v42, v7
        v_dual_mul_f32 v2, s79, v35 :: v_dual_add_f32 v43, v43, v6
        v_dual_mul_f32 v5, s80, v32 :: v_dual_add_f32 v44, v44, v1
        v_dual_mul_f32 v4, s81, v33 :: v_dual_add_f32 v45, v45, v0
        v_dual_mul_f32 v7, s82, v34 :: v_dual_add_f32 v46, v46, v3
        v_dual_mul_f32 v6, s83, v35 :: v_dual_add_f32 v47, v47, v2
        v_add_f32 v48, v48, v5
        v_add_f32 v49, v49, v4
        v_add_f32 v50, v50, v7
        v_add_f32 v51, v51, v6
        // the first lane: the shared gate's quads of the group's rows, a row past the count storing none
        s_mov_b32 s30, exec_lo
        s_mov_b32 exec_lo, 1
        s_lshl_b32 s19, s17, 4
        s_wait_alu 0xfffe
        v_mov_b32 v9, s19
        s_add_u32 s19, s14, 0
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Lgroup0_shared_done
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s19, s19, 0x4000
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v9, v[36:39], s[24:25]
        s_add_u32 s19, s14, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Lgroup0_shared_done
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s19, s19, 0x4000
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v9, v[40:43], s[24:25]
        s_add_u32 s19, s14, 2
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Lgroup0_shared_done
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s19, s19, 0x4000
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v9, v[44:47], s[24:25]
        s_add_u32 s19, s14, 3
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Lgroup0_shared_done
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s19, s19, 0x4000
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v9, v[48:51], s[24:25]
.Lgroup0_shared_done:
        s_mov_b32 exec_lo, s30
        s_branch .Lstore
.Lgroup1:
.Lgroup1_turn:
        s_wait_alu 0xfffe
        s_cmp_le_u32 s13, 2
        s_cbranch_scc1 .Lgroup1_tail
        // this step's rows' quads (asked a step ago), then the next step's into the other set
        s_wait_kmcnt 0x0
        s_load_dwordx4 s[68:71], s[20:21], s12
        s_load_dwordx4 s[72:75], s[22:23], s12
        s_load_dwordx4 s[76:79], s[24:25], s12
        s_load_dwordx4 s[80:83], s[26:27], s12
        s_load_dwordx4 s[84:87], s[28:29], s12
        s_load_dwordx4 s[88:91], s[30:31], s12
        s_load_dwordx4 s[92:95], s[32:33], s12
        s_load_dwordx4 s[96:99], s[34:35], s12
        s_add_u32 s12, s12, 64
        // each term rounded on its own, then added: never fused
        s_wait_loadcnt 0x4
        v_mul_f32 v1, s36, v16
        v_mul_f32 v0, s37, v17
        v_mul_f32 v3, s38, v18
        v_mul_f32 v2, s39, v19
        v_dual_mul_f32 v5, s40, v16 :: v_dual_add_f32 v52, v52, v1
        v_dual_mul_f32 v4, s41, v17 :: v_dual_add_f32 v53, v53, v0
        v_dual_mul_f32 v7, s42, v18 :: v_dual_add_f32 v54, v54, v3
        v_dual_mul_f32 v6, s43, v19 :: v_dual_add_f32 v55, v55, v2
        v_dual_mul_f32 v1, s44, v16 :: v_dual_add_f32 v68, v68, v5
        v_dual_mul_f32 v0, s45, v17 :: v_dual_add_f32 v69, v69, v4
        v_dual_mul_f32 v3, s46, v18 :: v_dual_add_f32 v70, v70, v7
        v_dual_mul_f32 v2, s47, v19 :: v_dual_add_f32 v71, v71, v6
        v_dual_mul_f32 v5, s48, v16 :: v_dual_add_f32 v84, v84, v1
        v_dual_mul_f32 v4, s49, v17 :: v_dual_add_f32 v85, v85, v0
        v_dual_mul_f32 v7, s50, v18 :: v_dual_add_f32 v86, v86, v3
        v_dual_mul_f32 v6, s51, v19 :: v_dual_add_f32 v87, v87, v2
        v_dual_mul_f32 v1, s52, v16 :: v_dual_add_f32 v100, v100, v5
        v_dual_mul_f32 v0, s53, v17 :: v_dual_add_f32 v101, v101, v4
        v_dual_mul_f32 v3, s54, v18 :: v_dual_add_f32 v102, v102, v7
        v_dual_mul_f32 v2, s55, v19 :: v_dual_add_f32 v103, v103, v6
        v_dual_mul_f32 v5, s56, v16 :: v_dual_add_f32 v116, v116, v1
        v_dual_mul_f32 v4, s57, v17 :: v_dual_add_f32 v117, v117, v0
        v_dual_mul_f32 v7, s58, v18 :: v_dual_add_f32 v118, v118, v3
        v_dual_mul_f32 v6, s59, v19 :: v_dual_add_f32 v119, v119, v2
        v_dual_mul_f32 v1, s60, v16 :: v_dual_add_f32 v132, v132, v5
        v_dual_mul_f32 v0, s61, v17 :: v_dual_add_f32 v133, v133, v4
        v_dual_mul_f32 v3, s62, v18 :: v_dual_add_f32 v134, v134, v7
        v_dual_mul_f32 v2, s63, v19 :: v_dual_add_f32 v135, v135, v6
        v_dual_mul_f32 v5, s64, v16 :: v_dual_add_f32 v148, v148, v1
        v_dual_mul_f32 v4, s65, v17 :: v_dual_add_f32 v149, v149, v0
        v_dual_mul_f32 v7, s66, v18 :: v_dual_add_f32 v150, v150, v3
        v_dual_mul_f32 v6, s67, v19 :: v_dual_add_f32 v151, v151, v2
        global_load_dwordx4 v[16:19], v180, s[8:9]
        v_add_nc_u32 v180, 64, v180
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s36, v20 :: v_dual_add_f32 v164, v164, v5
        v_dual_mul_f32 v0, s37, v21 :: v_dual_add_f32 v165, v165, v4
        v_dual_mul_f32 v3, s38, v22 :: v_dual_add_f32 v166, v166, v7
        v_dual_mul_f32 v2, s39, v23 :: v_dual_add_f32 v167, v167, v6
        v_dual_mul_f32 v5, s40, v20 :: v_dual_add_f32 v56, v56, v1
        v_dual_mul_f32 v4, s41, v21 :: v_dual_add_f32 v57, v57, v0
        v_dual_mul_f32 v7, s42, v22 :: v_dual_add_f32 v58, v58, v3
        v_dual_mul_f32 v6, s43, v23 :: v_dual_add_f32 v59, v59, v2
        v_dual_mul_f32 v1, s44, v20 :: v_dual_add_f32 v72, v72, v5
        v_dual_mul_f32 v0, s45, v21 :: v_dual_add_f32 v73, v73, v4
        v_dual_mul_f32 v3, s46, v22 :: v_dual_add_f32 v74, v74, v7
        v_dual_mul_f32 v2, s47, v23 :: v_dual_add_f32 v75, v75, v6
        v_dual_mul_f32 v5, s48, v20 :: v_dual_add_f32 v88, v88, v1
        v_dual_mul_f32 v4, s49, v21 :: v_dual_add_f32 v89, v89, v0
        v_dual_mul_f32 v7, s50, v22 :: v_dual_add_f32 v90, v90, v3
        v_dual_mul_f32 v6, s51, v23 :: v_dual_add_f32 v91, v91, v2
        v_dual_mul_f32 v1, s52, v20 :: v_dual_add_f32 v104, v104, v5
        v_dual_mul_f32 v0, s53, v21 :: v_dual_add_f32 v105, v105, v4
        v_dual_mul_f32 v3, s54, v22 :: v_dual_add_f32 v106, v106, v7
        v_dual_mul_f32 v2, s55, v23 :: v_dual_add_f32 v107, v107, v6
        v_dual_mul_f32 v5, s56, v20 :: v_dual_add_f32 v120, v120, v1
        v_dual_mul_f32 v4, s57, v21 :: v_dual_add_f32 v121, v121, v0
        v_dual_mul_f32 v7, s58, v22 :: v_dual_add_f32 v122, v122, v3
        v_dual_mul_f32 v6, s59, v23 :: v_dual_add_f32 v123, v123, v2
        v_dual_mul_f32 v1, s60, v20 :: v_dual_add_f32 v136, v136, v5
        v_dual_mul_f32 v0, s61, v21 :: v_dual_add_f32 v137, v137, v4
        v_dual_mul_f32 v3, s62, v22 :: v_dual_add_f32 v138, v138, v7
        v_dual_mul_f32 v2, s63, v23 :: v_dual_add_f32 v139, v139, v6
        v_dual_mul_f32 v5, s64, v20 :: v_dual_add_f32 v152, v152, v1
        v_dual_mul_f32 v4, s65, v21 :: v_dual_add_f32 v153, v153, v0
        v_dual_mul_f32 v7, s66, v22 :: v_dual_add_f32 v154, v154, v3
        v_dual_mul_f32 v6, s67, v23 :: v_dual_add_f32 v155, v155, v2
        global_load_dwordx4 v[20:23], v181, s[8:9]
        v_add_nc_u32 v181, 64, v181
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s36, v24 :: v_dual_add_f32 v168, v168, v5
        v_dual_mul_f32 v0, s37, v25 :: v_dual_add_f32 v169, v169, v4
        v_dual_mul_f32 v3, s38, v26 :: v_dual_add_f32 v170, v170, v7
        v_dual_mul_f32 v2, s39, v27 :: v_dual_add_f32 v171, v171, v6
        v_dual_mul_f32 v5, s40, v24 :: v_dual_add_f32 v60, v60, v1
        v_dual_mul_f32 v4, s41, v25 :: v_dual_add_f32 v61, v61, v0
        v_dual_mul_f32 v7, s42, v26 :: v_dual_add_f32 v62, v62, v3
        v_dual_mul_f32 v6, s43, v27 :: v_dual_add_f32 v63, v63, v2
        v_dual_mul_f32 v1, s44, v24 :: v_dual_add_f32 v76, v76, v5
        v_dual_mul_f32 v0, s45, v25 :: v_dual_add_f32 v77, v77, v4
        v_dual_mul_f32 v3, s46, v26 :: v_dual_add_f32 v78, v78, v7
        v_dual_mul_f32 v2, s47, v27 :: v_dual_add_f32 v79, v79, v6
        v_dual_mul_f32 v5, s48, v24 :: v_dual_add_f32 v92, v92, v1
        v_dual_mul_f32 v4, s49, v25 :: v_dual_add_f32 v93, v93, v0
        v_dual_mul_f32 v7, s50, v26 :: v_dual_add_f32 v94, v94, v3
        v_dual_mul_f32 v6, s51, v27 :: v_dual_add_f32 v95, v95, v2
        v_dual_mul_f32 v1, s52, v24 :: v_dual_add_f32 v108, v108, v5
        v_dual_mul_f32 v0, s53, v25 :: v_dual_add_f32 v109, v109, v4
        v_dual_mul_f32 v3, s54, v26 :: v_dual_add_f32 v110, v110, v7
        v_dual_mul_f32 v2, s55, v27 :: v_dual_add_f32 v111, v111, v6
        v_dual_mul_f32 v5, s56, v24 :: v_dual_add_f32 v124, v124, v1
        v_dual_mul_f32 v4, s57, v25 :: v_dual_add_f32 v125, v125, v0
        v_dual_mul_f32 v7, s58, v26 :: v_dual_add_f32 v126, v126, v3
        v_dual_mul_f32 v6, s59, v27 :: v_dual_add_f32 v127, v127, v2
        v_dual_mul_f32 v1, s60, v24 :: v_dual_add_f32 v140, v140, v5
        v_dual_mul_f32 v0, s61, v25 :: v_dual_add_f32 v141, v141, v4
        v_dual_mul_f32 v3, s62, v26 :: v_dual_add_f32 v142, v142, v7
        v_dual_mul_f32 v2, s63, v27 :: v_dual_add_f32 v143, v143, v6
        v_dual_mul_f32 v5, s64, v24 :: v_dual_add_f32 v156, v156, v1
        v_dual_mul_f32 v4, s65, v25 :: v_dual_add_f32 v157, v157, v0
        v_dual_mul_f32 v7, s66, v26 :: v_dual_add_f32 v158, v158, v3
        v_dual_mul_f32 v6, s67, v27 :: v_dual_add_f32 v159, v159, v2
        global_load_dwordx4 v[24:27], v182, s[8:9]
        v_add_nc_u32 v182, 64, v182
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s36, v28 :: v_dual_add_f32 v172, v172, v5
        v_dual_mul_f32 v0, s37, v29 :: v_dual_add_f32 v173, v173, v4
        v_dual_mul_f32 v3, s38, v30 :: v_dual_add_f32 v174, v174, v7
        v_dual_mul_f32 v2, s39, v31 :: v_dual_add_f32 v175, v175, v6
        v_dual_mul_f32 v5, s40, v28 :: v_dual_add_f32 v64, v64, v1
        v_dual_mul_f32 v4, s41, v29 :: v_dual_add_f32 v65, v65, v0
        v_dual_mul_f32 v7, s42, v30 :: v_dual_add_f32 v66, v66, v3
        v_dual_mul_f32 v6, s43, v31 :: v_dual_add_f32 v67, v67, v2
        v_dual_mul_f32 v1, s44, v28 :: v_dual_add_f32 v80, v80, v5
        v_dual_mul_f32 v0, s45, v29 :: v_dual_add_f32 v81, v81, v4
        v_dual_mul_f32 v3, s46, v30 :: v_dual_add_f32 v82, v82, v7
        v_dual_mul_f32 v2, s47, v31 :: v_dual_add_f32 v83, v83, v6
        v_dual_mul_f32 v5, s48, v28 :: v_dual_add_f32 v96, v96, v1
        v_dual_mul_f32 v4, s49, v29 :: v_dual_add_f32 v97, v97, v0
        v_dual_mul_f32 v7, s50, v30 :: v_dual_add_f32 v98, v98, v3
        v_dual_mul_f32 v6, s51, v31 :: v_dual_add_f32 v99, v99, v2
        v_dual_mul_f32 v1, s52, v28 :: v_dual_add_f32 v112, v112, v5
        v_dual_mul_f32 v0, s53, v29 :: v_dual_add_f32 v113, v113, v4
        v_dual_mul_f32 v3, s54, v30 :: v_dual_add_f32 v114, v114, v7
        v_dual_mul_f32 v2, s55, v31 :: v_dual_add_f32 v115, v115, v6
        v_dual_mul_f32 v5, s56, v28 :: v_dual_add_f32 v128, v128, v1
        v_dual_mul_f32 v4, s57, v29 :: v_dual_add_f32 v129, v129, v0
        v_dual_mul_f32 v7, s58, v30 :: v_dual_add_f32 v130, v130, v3
        v_dual_mul_f32 v6, s59, v31 :: v_dual_add_f32 v131, v131, v2
        v_dual_mul_f32 v1, s60, v28 :: v_dual_add_f32 v144, v144, v5
        v_dual_mul_f32 v0, s61, v29 :: v_dual_add_f32 v145, v145, v4
        v_dual_mul_f32 v3, s62, v30 :: v_dual_add_f32 v146, v146, v7
        v_dual_mul_f32 v2, s63, v31 :: v_dual_add_f32 v147, v147, v6
        v_dual_mul_f32 v5, s64, v28 :: v_dual_add_f32 v160, v160, v1
        v_dual_mul_f32 v4, s65, v29 :: v_dual_add_f32 v161, v161, v0
        v_dual_mul_f32 v7, s66, v30 :: v_dual_add_f32 v162, v162, v3
        v_dual_mul_f32 v6, s67, v31 :: v_dual_add_f32 v163, v163, v2
        global_load_dwordx4 v[28:31], v183, s[8:9]
        v_add_nc_u32 v183, 64, v183
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s52, v32 :: v_dual_add_f32 v176, v176, v5
        v_dual_mul_f32 v0, s53, v33 :: v_dual_add_f32 v177, v177, v4
        v_dual_mul_f32 v3, s54, v34 :: v_dual_add_f32 v178, v178, v7
        v_dual_mul_f32 v2, s55, v35 :: v_dual_add_f32 v179, v179, v6
        v_dual_mul_f32 v5, s56, v32 :: v_dual_add_f32 v36, v36, v1
        v_dual_mul_f32 v4, s57, v33 :: v_dual_add_f32 v37, v37, v0
        v_dual_mul_f32 v7, s58, v34 :: v_dual_add_f32 v38, v38, v3
        v_dual_mul_f32 v6, s59, v35 :: v_dual_add_f32 v39, v39, v2
        v_dual_mul_f32 v1, s60, v32 :: v_dual_add_f32 v40, v40, v5
        v_dual_mul_f32 v0, s61, v33 :: v_dual_add_f32 v41, v41, v4
        v_dual_mul_f32 v3, s62, v34 :: v_dual_add_f32 v42, v42, v7
        v_dual_mul_f32 v2, s63, v35 :: v_dual_add_f32 v43, v43, v6
        v_dual_mul_f32 v5, s64, v32 :: v_dual_add_f32 v44, v44, v1
        v_dual_mul_f32 v4, s65, v33 :: v_dual_add_f32 v45, v45, v0
        v_dual_mul_f32 v7, s66, v34 :: v_dual_add_f32 v46, v46, v3
        v_dual_mul_f32 v6, s67, v35 :: v_dual_add_f32 v47, v47, v2
        global_load_dwordx4 v[32:35], v11, s[8:9]
        v_add_nc_u32 v11, 64, v11
        v_add_f32 v48, v48, v5
        v_add_f32 v49, v49, v4
        v_add_f32 v50, v50, v7
        v_add_f32 v51, v51, v6
        // this step's rows' quads (asked a step ago), then the next step's into the other set
        s_wait_kmcnt 0x0
        s_load_dwordx4 s[36:39], s[20:21], s12
        s_load_dwordx4 s[40:43], s[22:23], s12
        s_load_dwordx4 s[44:47], s[24:25], s12
        s_load_dwordx4 s[48:51], s[26:27], s12
        s_load_dwordx4 s[52:55], s[28:29], s12
        s_load_dwordx4 s[56:59], s[30:31], s12
        s_load_dwordx4 s[60:63], s[32:33], s12
        s_load_dwordx4 s[64:67], s[34:35], s12
        s_wait_alu 0xfffe
        s_add_u32 s12, s12, 64
        // each term rounded on its own, then added: never fused
        s_wait_loadcnt 0x4
        v_mul_f32 v1, s68, v16
        v_mul_f32 v0, s69, v17
        v_mul_f32 v3, s70, v18
        v_mul_f32 v2, s71, v19
        v_dual_mul_f32 v5, s72, v16 :: v_dual_add_f32 v52, v52, v1
        v_dual_mul_f32 v4, s73, v17 :: v_dual_add_f32 v53, v53, v0
        v_dual_mul_f32 v7, s74, v18 :: v_dual_add_f32 v54, v54, v3
        v_dual_mul_f32 v6, s75, v19 :: v_dual_add_f32 v55, v55, v2
        v_dual_mul_f32 v1, s76, v16 :: v_dual_add_f32 v68, v68, v5
        v_dual_mul_f32 v0, s77, v17 :: v_dual_add_f32 v69, v69, v4
        v_dual_mul_f32 v3, s78, v18 :: v_dual_add_f32 v70, v70, v7
        v_dual_mul_f32 v2, s79, v19 :: v_dual_add_f32 v71, v71, v6
        v_dual_mul_f32 v5, s80, v16 :: v_dual_add_f32 v84, v84, v1
        v_dual_mul_f32 v4, s81, v17 :: v_dual_add_f32 v85, v85, v0
        v_dual_mul_f32 v7, s82, v18 :: v_dual_add_f32 v86, v86, v3
        v_dual_mul_f32 v6, s83, v19 :: v_dual_add_f32 v87, v87, v2
        v_dual_mul_f32 v1, s84, v16 :: v_dual_add_f32 v100, v100, v5
        v_dual_mul_f32 v0, s85, v17 :: v_dual_add_f32 v101, v101, v4
        v_dual_mul_f32 v3, s86, v18 :: v_dual_add_f32 v102, v102, v7
        v_dual_mul_f32 v2, s87, v19 :: v_dual_add_f32 v103, v103, v6
        v_dual_mul_f32 v5, s88, v16 :: v_dual_add_f32 v116, v116, v1
        v_dual_mul_f32 v4, s89, v17 :: v_dual_add_f32 v117, v117, v0
        v_dual_mul_f32 v7, s90, v18 :: v_dual_add_f32 v118, v118, v3
        v_dual_mul_f32 v6, s91, v19 :: v_dual_add_f32 v119, v119, v2
        v_dual_mul_f32 v1, s92, v16 :: v_dual_add_f32 v132, v132, v5
        v_dual_mul_f32 v0, s93, v17 :: v_dual_add_f32 v133, v133, v4
        v_dual_mul_f32 v3, s94, v18 :: v_dual_add_f32 v134, v134, v7
        v_dual_mul_f32 v2, s95, v19 :: v_dual_add_f32 v135, v135, v6
        v_dual_mul_f32 v5, s96, v16 :: v_dual_add_f32 v148, v148, v1
        v_dual_mul_f32 v4, s97, v17 :: v_dual_add_f32 v149, v149, v0
        v_dual_mul_f32 v7, s98, v18 :: v_dual_add_f32 v150, v150, v3
        v_dual_mul_f32 v6, s99, v19 :: v_dual_add_f32 v151, v151, v2
        global_load_dwordx4 v[16:19], v180, s[8:9]
        v_add_nc_u32 v180, 64, v180
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s68, v20 :: v_dual_add_f32 v164, v164, v5
        v_dual_mul_f32 v0, s69, v21 :: v_dual_add_f32 v165, v165, v4
        v_dual_mul_f32 v3, s70, v22 :: v_dual_add_f32 v166, v166, v7
        v_dual_mul_f32 v2, s71, v23 :: v_dual_add_f32 v167, v167, v6
        v_dual_mul_f32 v5, s72, v20 :: v_dual_add_f32 v56, v56, v1
        v_dual_mul_f32 v4, s73, v21 :: v_dual_add_f32 v57, v57, v0
        v_dual_mul_f32 v7, s74, v22 :: v_dual_add_f32 v58, v58, v3
        v_dual_mul_f32 v6, s75, v23 :: v_dual_add_f32 v59, v59, v2
        v_dual_mul_f32 v1, s76, v20 :: v_dual_add_f32 v72, v72, v5
        v_dual_mul_f32 v0, s77, v21 :: v_dual_add_f32 v73, v73, v4
        v_dual_mul_f32 v3, s78, v22 :: v_dual_add_f32 v74, v74, v7
        v_dual_mul_f32 v2, s79, v23 :: v_dual_add_f32 v75, v75, v6
        v_dual_mul_f32 v5, s80, v20 :: v_dual_add_f32 v88, v88, v1
        v_dual_mul_f32 v4, s81, v21 :: v_dual_add_f32 v89, v89, v0
        v_dual_mul_f32 v7, s82, v22 :: v_dual_add_f32 v90, v90, v3
        v_dual_mul_f32 v6, s83, v23 :: v_dual_add_f32 v91, v91, v2
        v_dual_mul_f32 v1, s84, v20 :: v_dual_add_f32 v104, v104, v5
        v_dual_mul_f32 v0, s85, v21 :: v_dual_add_f32 v105, v105, v4
        v_dual_mul_f32 v3, s86, v22 :: v_dual_add_f32 v106, v106, v7
        v_dual_mul_f32 v2, s87, v23 :: v_dual_add_f32 v107, v107, v6
        v_dual_mul_f32 v5, s88, v20 :: v_dual_add_f32 v120, v120, v1
        v_dual_mul_f32 v4, s89, v21 :: v_dual_add_f32 v121, v121, v0
        v_dual_mul_f32 v7, s90, v22 :: v_dual_add_f32 v122, v122, v3
        v_dual_mul_f32 v6, s91, v23 :: v_dual_add_f32 v123, v123, v2
        v_dual_mul_f32 v1, s92, v20 :: v_dual_add_f32 v136, v136, v5
        v_dual_mul_f32 v0, s93, v21 :: v_dual_add_f32 v137, v137, v4
        v_dual_mul_f32 v3, s94, v22 :: v_dual_add_f32 v138, v138, v7
        v_dual_mul_f32 v2, s95, v23 :: v_dual_add_f32 v139, v139, v6
        v_dual_mul_f32 v5, s96, v20 :: v_dual_add_f32 v152, v152, v1
        v_dual_mul_f32 v4, s97, v21 :: v_dual_add_f32 v153, v153, v0
        v_dual_mul_f32 v7, s98, v22 :: v_dual_add_f32 v154, v154, v3
        v_dual_mul_f32 v6, s99, v23 :: v_dual_add_f32 v155, v155, v2
        global_load_dwordx4 v[20:23], v181, s[8:9]
        v_add_nc_u32 v181, 64, v181
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s68, v24 :: v_dual_add_f32 v168, v168, v5
        v_dual_mul_f32 v0, s69, v25 :: v_dual_add_f32 v169, v169, v4
        v_dual_mul_f32 v3, s70, v26 :: v_dual_add_f32 v170, v170, v7
        v_dual_mul_f32 v2, s71, v27 :: v_dual_add_f32 v171, v171, v6
        v_dual_mul_f32 v5, s72, v24 :: v_dual_add_f32 v60, v60, v1
        v_dual_mul_f32 v4, s73, v25 :: v_dual_add_f32 v61, v61, v0
        v_dual_mul_f32 v7, s74, v26 :: v_dual_add_f32 v62, v62, v3
        v_dual_mul_f32 v6, s75, v27 :: v_dual_add_f32 v63, v63, v2
        v_dual_mul_f32 v1, s76, v24 :: v_dual_add_f32 v76, v76, v5
        v_dual_mul_f32 v0, s77, v25 :: v_dual_add_f32 v77, v77, v4
        v_dual_mul_f32 v3, s78, v26 :: v_dual_add_f32 v78, v78, v7
        v_dual_mul_f32 v2, s79, v27 :: v_dual_add_f32 v79, v79, v6
        v_dual_mul_f32 v5, s80, v24 :: v_dual_add_f32 v92, v92, v1
        v_dual_mul_f32 v4, s81, v25 :: v_dual_add_f32 v93, v93, v0
        v_dual_mul_f32 v7, s82, v26 :: v_dual_add_f32 v94, v94, v3
        v_dual_mul_f32 v6, s83, v27 :: v_dual_add_f32 v95, v95, v2
        v_dual_mul_f32 v1, s84, v24 :: v_dual_add_f32 v108, v108, v5
        v_dual_mul_f32 v0, s85, v25 :: v_dual_add_f32 v109, v109, v4
        v_dual_mul_f32 v3, s86, v26 :: v_dual_add_f32 v110, v110, v7
        v_dual_mul_f32 v2, s87, v27 :: v_dual_add_f32 v111, v111, v6
        v_dual_mul_f32 v5, s88, v24 :: v_dual_add_f32 v124, v124, v1
        v_dual_mul_f32 v4, s89, v25 :: v_dual_add_f32 v125, v125, v0
        v_dual_mul_f32 v7, s90, v26 :: v_dual_add_f32 v126, v126, v3
        v_dual_mul_f32 v6, s91, v27 :: v_dual_add_f32 v127, v127, v2
        v_dual_mul_f32 v1, s92, v24 :: v_dual_add_f32 v140, v140, v5
        v_dual_mul_f32 v0, s93, v25 :: v_dual_add_f32 v141, v141, v4
        v_dual_mul_f32 v3, s94, v26 :: v_dual_add_f32 v142, v142, v7
        v_dual_mul_f32 v2, s95, v27 :: v_dual_add_f32 v143, v143, v6
        v_dual_mul_f32 v5, s96, v24 :: v_dual_add_f32 v156, v156, v1
        v_dual_mul_f32 v4, s97, v25 :: v_dual_add_f32 v157, v157, v0
        v_dual_mul_f32 v7, s98, v26 :: v_dual_add_f32 v158, v158, v3
        v_dual_mul_f32 v6, s99, v27 :: v_dual_add_f32 v159, v159, v2
        global_load_dwordx4 v[24:27], v182, s[8:9]
        v_add_nc_u32 v182, 64, v182
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s68, v28 :: v_dual_add_f32 v172, v172, v5
        v_dual_mul_f32 v0, s69, v29 :: v_dual_add_f32 v173, v173, v4
        v_dual_mul_f32 v3, s70, v30 :: v_dual_add_f32 v174, v174, v7
        v_dual_mul_f32 v2, s71, v31 :: v_dual_add_f32 v175, v175, v6
        v_dual_mul_f32 v5, s72, v28 :: v_dual_add_f32 v64, v64, v1
        v_dual_mul_f32 v4, s73, v29 :: v_dual_add_f32 v65, v65, v0
        v_dual_mul_f32 v7, s74, v30 :: v_dual_add_f32 v66, v66, v3
        v_dual_mul_f32 v6, s75, v31 :: v_dual_add_f32 v67, v67, v2
        v_dual_mul_f32 v1, s76, v28 :: v_dual_add_f32 v80, v80, v5
        v_dual_mul_f32 v0, s77, v29 :: v_dual_add_f32 v81, v81, v4
        v_dual_mul_f32 v3, s78, v30 :: v_dual_add_f32 v82, v82, v7
        v_dual_mul_f32 v2, s79, v31 :: v_dual_add_f32 v83, v83, v6
        v_dual_mul_f32 v5, s80, v28 :: v_dual_add_f32 v96, v96, v1
        v_dual_mul_f32 v4, s81, v29 :: v_dual_add_f32 v97, v97, v0
        v_dual_mul_f32 v7, s82, v30 :: v_dual_add_f32 v98, v98, v3
        v_dual_mul_f32 v6, s83, v31 :: v_dual_add_f32 v99, v99, v2
        v_dual_mul_f32 v1, s84, v28 :: v_dual_add_f32 v112, v112, v5
        v_dual_mul_f32 v0, s85, v29 :: v_dual_add_f32 v113, v113, v4
        v_dual_mul_f32 v3, s86, v30 :: v_dual_add_f32 v114, v114, v7
        v_dual_mul_f32 v2, s87, v31 :: v_dual_add_f32 v115, v115, v6
        v_dual_mul_f32 v5, s88, v28 :: v_dual_add_f32 v128, v128, v1
        v_dual_mul_f32 v4, s89, v29 :: v_dual_add_f32 v129, v129, v0
        v_dual_mul_f32 v7, s90, v30 :: v_dual_add_f32 v130, v130, v3
        v_dual_mul_f32 v6, s91, v31 :: v_dual_add_f32 v131, v131, v2
        v_dual_mul_f32 v1, s92, v28 :: v_dual_add_f32 v144, v144, v5
        v_dual_mul_f32 v0, s93, v29 :: v_dual_add_f32 v145, v145, v4
        v_dual_mul_f32 v3, s94, v30 :: v_dual_add_f32 v146, v146, v7
        v_dual_mul_f32 v2, s95, v31 :: v_dual_add_f32 v147, v147, v6
        v_dual_mul_f32 v5, s96, v28 :: v_dual_add_f32 v160, v160, v1
        v_dual_mul_f32 v4, s97, v29 :: v_dual_add_f32 v161, v161, v0
        v_dual_mul_f32 v7, s98, v30 :: v_dual_add_f32 v162, v162, v3
        v_dual_mul_f32 v6, s99, v31 :: v_dual_add_f32 v163, v163, v2
        global_load_dwordx4 v[28:31], v183, s[8:9]
        v_add_nc_u32 v183, 64, v183
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s84, v32 :: v_dual_add_f32 v176, v176, v5
        v_dual_mul_f32 v0, s85, v33 :: v_dual_add_f32 v177, v177, v4
        v_dual_mul_f32 v3, s86, v34 :: v_dual_add_f32 v178, v178, v7
        v_dual_mul_f32 v2, s87, v35 :: v_dual_add_f32 v179, v179, v6
        v_dual_mul_f32 v5, s88, v32 :: v_dual_add_f32 v36, v36, v1
        v_dual_mul_f32 v4, s89, v33 :: v_dual_add_f32 v37, v37, v0
        v_dual_mul_f32 v7, s90, v34 :: v_dual_add_f32 v38, v38, v3
        v_dual_mul_f32 v6, s91, v35 :: v_dual_add_f32 v39, v39, v2
        v_dual_mul_f32 v1, s92, v32 :: v_dual_add_f32 v40, v40, v5
        v_dual_mul_f32 v0, s93, v33 :: v_dual_add_f32 v41, v41, v4
        v_dual_mul_f32 v3, s94, v34 :: v_dual_add_f32 v42, v42, v7
        v_dual_mul_f32 v2, s95, v35 :: v_dual_add_f32 v43, v43, v6
        v_dual_mul_f32 v5, s96, v32 :: v_dual_add_f32 v44, v44, v1
        v_dual_mul_f32 v4, s97, v33 :: v_dual_add_f32 v45, v45, v0
        v_dual_mul_f32 v7, s98, v34 :: v_dual_add_f32 v46, v46, v3
        v_dual_mul_f32 v6, s99, v35 :: v_dual_add_f32 v47, v47, v2
        global_load_dwordx4 v[32:35], v11, s[8:9]
        v_add_nc_u32 v11, 64, v11
        v_add_f32 v48, v48, v5
        v_add_f32 v49, v49, v4
        v_add_f32 v50, v50, v7
        v_add_f32 v51, v51, v6
        s_sub_u32 s13, s13, 2
        s_branch .Lgroup1_turn
.Lgroup1_tail:
        // the last two steps, the last asking for nothing
        // this step's rows' quads (asked a step ago), then the next step's into the other set
        s_wait_kmcnt 0x0
        s_load_dwordx4 s[68:71], s[20:21], s12
        s_load_dwordx4 s[72:75], s[22:23], s12
        s_load_dwordx4 s[76:79], s[24:25], s12
        s_load_dwordx4 s[80:83], s[26:27], s12
        s_load_dwordx4 s[84:87], s[28:29], s12
        s_load_dwordx4 s[88:91], s[30:31], s12
        s_load_dwordx4 s[92:95], s[32:33], s12
        s_load_dwordx4 s[96:99], s[34:35], s12
        s_add_u32 s12, s12, 64
        // each term rounded on its own, then added: never fused
        s_wait_loadcnt 0x4
        v_mul_f32 v1, s36, v16
        v_mul_f32 v0, s37, v17
        v_mul_f32 v3, s38, v18
        v_mul_f32 v2, s39, v19
        v_dual_mul_f32 v5, s40, v16 :: v_dual_add_f32 v52, v52, v1
        v_dual_mul_f32 v4, s41, v17 :: v_dual_add_f32 v53, v53, v0
        v_dual_mul_f32 v7, s42, v18 :: v_dual_add_f32 v54, v54, v3
        v_dual_mul_f32 v6, s43, v19 :: v_dual_add_f32 v55, v55, v2
        v_dual_mul_f32 v1, s44, v16 :: v_dual_add_f32 v68, v68, v5
        v_dual_mul_f32 v0, s45, v17 :: v_dual_add_f32 v69, v69, v4
        v_dual_mul_f32 v3, s46, v18 :: v_dual_add_f32 v70, v70, v7
        v_dual_mul_f32 v2, s47, v19 :: v_dual_add_f32 v71, v71, v6
        v_dual_mul_f32 v5, s48, v16 :: v_dual_add_f32 v84, v84, v1
        v_dual_mul_f32 v4, s49, v17 :: v_dual_add_f32 v85, v85, v0
        v_dual_mul_f32 v7, s50, v18 :: v_dual_add_f32 v86, v86, v3
        v_dual_mul_f32 v6, s51, v19 :: v_dual_add_f32 v87, v87, v2
        v_dual_mul_f32 v1, s52, v16 :: v_dual_add_f32 v100, v100, v5
        v_dual_mul_f32 v0, s53, v17 :: v_dual_add_f32 v101, v101, v4
        v_dual_mul_f32 v3, s54, v18 :: v_dual_add_f32 v102, v102, v7
        v_dual_mul_f32 v2, s55, v19 :: v_dual_add_f32 v103, v103, v6
        v_dual_mul_f32 v5, s56, v16 :: v_dual_add_f32 v116, v116, v1
        v_dual_mul_f32 v4, s57, v17 :: v_dual_add_f32 v117, v117, v0
        v_dual_mul_f32 v7, s58, v18 :: v_dual_add_f32 v118, v118, v3
        v_dual_mul_f32 v6, s59, v19 :: v_dual_add_f32 v119, v119, v2
        v_dual_mul_f32 v1, s60, v16 :: v_dual_add_f32 v132, v132, v5
        v_dual_mul_f32 v0, s61, v17 :: v_dual_add_f32 v133, v133, v4
        v_dual_mul_f32 v3, s62, v18 :: v_dual_add_f32 v134, v134, v7
        v_dual_mul_f32 v2, s63, v19 :: v_dual_add_f32 v135, v135, v6
        v_dual_mul_f32 v5, s64, v16 :: v_dual_add_f32 v148, v148, v1
        v_dual_mul_f32 v4, s65, v17 :: v_dual_add_f32 v149, v149, v0
        v_dual_mul_f32 v7, s66, v18 :: v_dual_add_f32 v150, v150, v3
        v_dual_mul_f32 v6, s67, v19 :: v_dual_add_f32 v151, v151, v2
        global_load_dwordx4 v[16:19], v180, s[8:9]
        v_add_nc_u32 v180, 64, v180
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s36, v20 :: v_dual_add_f32 v164, v164, v5
        v_dual_mul_f32 v0, s37, v21 :: v_dual_add_f32 v165, v165, v4
        v_dual_mul_f32 v3, s38, v22 :: v_dual_add_f32 v166, v166, v7
        v_dual_mul_f32 v2, s39, v23 :: v_dual_add_f32 v167, v167, v6
        v_dual_mul_f32 v5, s40, v20 :: v_dual_add_f32 v56, v56, v1
        v_dual_mul_f32 v4, s41, v21 :: v_dual_add_f32 v57, v57, v0
        v_dual_mul_f32 v7, s42, v22 :: v_dual_add_f32 v58, v58, v3
        v_dual_mul_f32 v6, s43, v23 :: v_dual_add_f32 v59, v59, v2
        v_dual_mul_f32 v1, s44, v20 :: v_dual_add_f32 v72, v72, v5
        v_dual_mul_f32 v0, s45, v21 :: v_dual_add_f32 v73, v73, v4
        v_dual_mul_f32 v3, s46, v22 :: v_dual_add_f32 v74, v74, v7
        v_dual_mul_f32 v2, s47, v23 :: v_dual_add_f32 v75, v75, v6
        v_dual_mul_f32 v5, s48, v20 :: v_dual_add_f32 v88, v88, v1
        v_dual_mul_f32 v4, s49, v21 :: v_dual_add_f32 v89, v89, v0
        v_dual_mul_f32 v7, s50, v22 :: v_dual_add_f32 v90, v90, v3
        v_dual_mul_f32 v6, s51, v23 :: v_dual_add_f32 v91, v91, v2
        v_dual_mul_f32 v1, s52, v20 :: v_dual_add_f32 v104, v104, v5
        v_dual_mul_f32 v0, s53, v21 :: v_dual_add_f32 v105, v105, v4
        v_dual_mul_f32 v3, s54, v22 :: v_dual_add_f32 v106, v106, v7
        v_dual_mul_f32 v2, s55, v23 :: v_dual_add_f32 v107, v107, v6
        v_dual_mul_f32 v5, s56, v20 :: v_dual_add_f32 v120, v120, v1
        v_dual_mul_f32 v4, s57, v21 :: v_dual_add_f32 v121, v121, v0
        v_dual_mul_f32 v7, s58, v22 :: v_dual_add_f32 v122, v122, v3
        v_dual_mul_f32 v6, s59, v23 :: v_dual_add_f32 v123, v123, v2
        v_dual_mul_f32 v1, s60, v20 :: v_dual_add_f32 v136, v136, v5
        v_dual_mul_f32 v0, s61, v21 :: v_dual_add_f32 v137, v137, v4
        v_dual_mul_f32 v3, s62, v22 :: v_dual_add_f32 v138, v138, v7
        v_dual_mul_f32 v2, s63, v23 :: v_dual_add_f32 v139, v139, v6
        v_dual_mul_f32 v5, s64, v20 :: v_dual_add_f32 v152, v152, v1
        v_dual_mul_f32 v4, s65, v21 :: v_dual_add_f32 v153, v153, v0
        v_dual_mul_f32 v7, s66, v22 :: v_dual_add_f32 v154, v154, v3
        v_dual_mul_f32 v6, s67, v23 :: v_dual_add_f32 v155, v155, v2
        global_load_dwordx4 v[20:23], v181, s[8:9]
        v_add_nc_u32 v181, 64, v181
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s36, v24 :: v_dual_add_f32 v168, v168, v5
        v_dual_mul_f32 v0, s37, v25 :: v_dual_add_f32 v169, v169, v4
        v_dual_mul_f32 v3, s38, v26 :: v_dual_add_f32 v170, v170, v7
        v_dual_mul_f32 v2, s39, v27 :: v_dual_add_f32 v171, v171, v6
        v_dual_mul_f32 v5, s40, v24 :: v_dual_add_f32 v60, v60, v1
        v_dual_mul_f32 v4, s41, v25 :: v_dual_add_f32 v61, v61, v0
        v_dual_mul_f32 v7, s42, v26 :: v_dual_add_f32 v62, v62, v3
        v_dual_mul_f32 v6, s43, v27 :: v_dual_add_f32 v63, v63, v2
        v_dual_mul_f32 v1, s44, v24 :: v_dual_add_f32 v76, v76, v5
        v_dual_mul_f32 v0, s45, v25 :: v_dual_add_f32 v77, v77, v4
        v_dual_mul_f32 v3, s46, v26 :: v_dual_add_f32 v78, v78, v7
        v_dual_mul_f32 v2, s47, v27 :: v_dual_add_f32 v79, v79, v6
        v_dual_mul_f32 v5, s48, v24 :: v_dual_add_f32 v92, v92, v1
        v_dual_mul_f32 v4, s49, v25 :: v_dual_add_f32 v93, v93, v0
        v_dual_mul_f32 v7, s50, v26 :: v_dual_add_f32 v94, v94, v3
        v_dual_mul_f32 v6, s51, v27 :: v_dual_add_f32 v95, v95, v2
        v_dual_mul_f32 v1, s52, v24 :: v_dual_add_f32 v108, v108, v5
        v_dual_mul_f32 v0, s53, v25 :: v_dual_add_f32 v109, v109, v4
        v_dual_mul_f32 v3, s54, v26 :: v_dual_add_f32 v110, v110, v7
        v_dual_mul_f32 v2, s55, v27 :: v_dual_add_f32 v111, v111, v6
        v_dual_mul_f32 v5, s56, v24 :: v_dual_add_f32 v124, v124, v1
        v_dual_mul_f32 v4, s57, v25 :: v_dual_add_f32 v125, v125, v0
        v_dual_mul_f32 v7, s58, v26 :: v_dual_add_f32 v126, v126, v3
        v_dual_mul_f32 v6, s59, v27 :: v_dual_add_f32 v127, v127, v2
        v_dual_mul_f32 v1, s60, v24 :: v_dual_add_f32 v140, v140, v5
        v_dual_mul_f32 v0, s61, v25 :: v_dual_add_f32 v141, v141, v4
        v_dual_mul_f32 v3, s62, v26 :: v_dual_add_f32 v142, v142, v7
        v_dual_mul_f32 v2, s63, v27 :: v_dual_add_f32 v143, v143, v6
        v_dual_mul_f32 v5, s64, v24 :: v_dual_add_f32 v156, v156, v1
        v_dual_mul_f32 v4, s65, v25 :: v_dual_add_f32 v157, v157, v0
        v_dual_mul_f32 v7, s66, v26 :: v_dual_add_f32 v158, v158, v3
        v_dual_mul_f32 v6, s67, v27 :: v_dual_add_f32 v159, v159, v2
        global_load_dwordx4 v[24:27], v182, s[8:9]
        v_add_nc_u32 v182, 64, v182
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s36, v28 :: v_dual_add_f32 v172, v172, v5
        v_dual_mul_f32 v0, s37, v29 :: v_dual_add_f32 v173, v173, v4
        v_dual_mul_f32 v3, s38, v30 :: v_dual_add_f32 v174, v174, v7
        v_dual_mul_f32 v2, s39, v31 :: v_dual_add_f32 v175, v175, v6
        v_dual_mul_f32 v5, s40, v28 :: v_dual_add_f32 v64, v64, v1
        v_dual_mul_f32 v4, s41, v29 :: v_dual_add_f32 v65, v65, v0
        v_dual_mul_f32 v7, s42, v30 :: v_dual_add_f32 v66, v66, v3
        v_dual_mul_f32 v6, s43, v31 :: v_dual_add_f32 v67, v67, v2
        v_dual_mul_f32 v1, s44, v28 :: v_dual_add_f32 v80, v80, v5
        v_dual_mul_f32 v0, s45, v29 :: v_dual_add_f32 v81, v81, v4
        v_dual_mul_f32 v3, s46, v30 :: v_dual_add_f32 v82, v82, v7
        v_dual_mul_f32 v2, s47, v31 :: v_dual_add_f32 v83, v83, v6
        v_dual_mul_f32 v5, s48, v28 :: v_dual_add_f32 v96, v96, v1
        v_dual_mul_f32 v4, s49, v29 :: v_dual_add_f32 v97, v97, v0
        v_dual_mul_f32 v7, s50, v30 :: v_dual_add_f32 v98, v98, v3
        v_dual_mul_f32 v6, s51, v31 :: v_dual_add_f32 v99, v99, v2
        v_dual_mul_f32 v1, s52, v28 :: v_dual_add_f32 v112, v112, v5
        v_dual_mul_f32 v0, s53, v29 :: v_dual_add_f32 v113, v113, v4
        v_dual_mul_f32 v3, s54, v30 :: v_dual_add_f32 v114, v114, v7
        v_dual_mul_f32 v2, s55, v31 :: v_dual_add_f32 v115, v115, v6
        v_dual_mul_f32 v5, s56, v28 :: v_dual_add_f32 v128, v128, v1
        v_dual_mul_f32 v4, s57, v29 :: v_dual_add_f32 v129, v129, v0
        v_dual_mul_f32 v7, s58, v30 :: v_dual_add_f32 v130, v130, v3
        v_dual_mul_f32 v6, s59, v31 :: v_dual_add_f32 v131, v131, v2
        v_dual_mul_f32 v1, s60, v28 :: v_dual_add_f32 v144, v144, v5
        v_dual_mul_f32 v0, s61, v29 :: v_dual_add_f32 v145, v145, v4
        v_dual_mul_f32 v3, s62, v30 :: v_dual_add_f32 v146, v146, v7
        v_dual_mul_f32 v2, s63, v31 :: v_dual_add_f32 v147, v147, v6
        v_dual_mul_f32 v5, s64, v28 :: v_dual_add_f32 v160, v160, v1
        v_dual_mul_f32 v4, s65, v29 :: v_dual_add_f32 v161, v161, v0
        v_dual_mul_f32 v7, s66, v30 :: v_dual_add_f32 v162, v162, v3
        v_dual_mul_f32 v6, s67, v31 :: v_dual_add_f32 v163, v163, v2
        global_load_dwordx4 v[28:31], v183, s[8:9]
        v_add_nc_u32 v183, 64, v183
        s_wait_loadcnt 0x4
        v_dual_mul_f32 v1, s52, v32 :: v_dual_add_f32 v176, v176, v5
        v_dual_mul_f32 v0, s53, v33 :: v_dual_add_f32 v177, v177, v4
        v_dual_mul_f32 v3, s54, v34 :: v_dual_add_f32 v178, v178, v7
        v_dual_mul_f32 v2, s55, v35 :: v_dual_add_f32 v179, v179, v6
        v_dual_mul_f32 v5, s56, v32 :: v_dual_add_f32 v36, v36, v1
        v_dual_mul_f32 v4, s57, v33 :: v_dual_add_f32 v37, v37, v0
        v_dual_mul_f32 v7, s58, v34 :: v_dual_add_f32 v38, v38, v3
        v_dual_mul_f32 v6, s59, v35 :: v_dual_add_f32 v39, v39, v2
        v_dual_mul_f32 v1, s60, v32 :: v_dual_add_f32 v40, v40, v5
        v_dual_mul_f32 v0, s61, v33 :: v_dual_add_f32 v41, v41, v4
        v_dual_mul_f32 v3, s62, v34 :: v_dual_add_f32 v42, v42, v7
        v_dual_mul_f32 v2, s63, v35 :: v_dual_add_f32 v43, v43, v6
        v_dual_mul_f32 v5, s64, v32 :: v_dual_add_f32 v44, v44, v1
        v_dual_mul_f32 v4, s65, v33 :: v_dual_add_f32 v45, v45, v0
        v_dual_mul_f32 v7, s66, v34 :: v_dual_add_f32 v46, v46, v3
        v_dual_mul_f32 v6, s67, v35 :: v_dual_add_f32 v47, v47, v2
        global_load_dwordx4 v[32:35], v11, s[8:9]
        v_add_nc_u32 v11, 64, v11
        v_add_f32 v48, v48, v5
        v_add_f32 v49, v49, v4
        v_add_f32 v50, v50, v7
        v_add_f32 v51, v51, v6
        // this step's rows' quads (asked a step ago), then the next step's into the other set
        s_wait_kmcnt 0x0
        // each term rounded on its own, then added: never fused
        s_wait_loadcnt 0x4
        v_mul_f32 v1, s68, v16
        v_mul_f32 v0, s69, v17
        v_mul_f32 v3, s70, v18
        v_mul_f32 v2, s71, v19
        v_dual_mul_f32 v5, s72, v16 :: v_dual_add_f32 v52, v52, v1
        v_dual_mul_f32 v4, s73, v17 :: v_dual_add_f32 v53, v53, v0
        v_dual_mul_f32 v7, s74, v18 :: v_dual_add_f32 v54, v54, v3
        v_dual_mul_f32 v6, s75, v19 :: v_dual_add_f32 v55, v55, v2
        v_dual_mul_f32 v1, s76, v16 :: v_dual_add_f32 v68, v68, v5
        v_dual_mul_f32 v0, s77, v17 :: v_dual_add_f32 v69, v69, v4
        v_dual_mul_f32 v3, s78, v18 :: v_dual_add_f32 v70, v70, v7
        v_dual_mul_f32 v2, s79, v19 :: v_dual_add_f32 v71, v71, v6
        v_dual_mul_f32 v5, s80, v16 :: v_dual_add_f32 v84, v84, v1
        v_dual_mul_f32 v4, s81, v17 :: v_dual_add_f32 v85, v85, v0
        v_dual_mul_f32 v7, s82, v18 :: v_dual_add_f32 v86, v86, v3
        v_dual_mul_f32 v6, s83, v19 :: v_dual_add_f32 v87, v87, v2
        v_dual_mul_f32 v1, s84, v16 :: v_dual_add_f32 v100, v100, v5
        v_dual_mul_f32 v0, s85, v17 :: v_dual_add_f32 v101, v101, v4
        v_dual_mul_f32 v3, s86, v18 :: v_dual_add_f32 v102, v102, v7
        v_dual_mul_f32 v2, s87, v19 :: v_dual_add_f32 v103, v103, v6
        v_dual_mul_f32 v5, s88, v16 :: v_dual_add_f32 v116, v116, v1
        v_dual_mul_f32 v4, s89, v17 :: v_dual_add_f32 v117, v117, v0
        v_dual_mul_f32 v7, s90, v18 :: v_dual_add_f32 v118, v118, v3
        v_dual_mul_f32 v6, s91, v19 :: v_dual_add_f32 v119, v119, v2
        v_dual_mul_f32 v1, s92, v16 :: v_dual_add_f32 v132, v132, v5
        v_dual_mul_f32 v0, s93, v17 :: v_dual_add_f32 v133, v133, v4
        v_dual_mul_f32 v3, s94, v18 :: v_dual_add_f32 v134, v134, v7
        v_dual_mul_f32 v2, s95, v19 :: v_dual_add_f32 v135, v135, v6
        v_dual_mul_f32 v5, s96, v16 :: v_dual_add_f32 v148, v148, v1
        v_dual_mul_f32 v4, s97, v17 :: v_dual_add_f32 v149, v149, v0
        v_dual_mul_f32 v7, s98, v18 :: v_dual_add_f32 v150, v150, v3
        v_dual_mul_f32 v6, s99, v19 :: v_dual_add_f32 v151, v151, v2
        s_wait_loadcnt 0x3
        v_dual_mul_f32 v1, s68, v20 :: v_dual_add_f32 v164, v164, v5
        v_dual_mul_f32 v0, s69, v21 :: v_dual_add_f32 v165, v165, v4
        v_dual_mul_f32 v3, s70, v22 :: v_dual_add_f32 v166, v166, v7
        v_dual_mul_f32 v2, s71, v23 :: v_dual_add_f32 v167, v167, v6
        v_dual_mul_f32 v5, s72, v20 :: v_dual_add_f32 v56, v56, v1
        v_dual_mul_f32 v4, s73, v21 :: v_dual_add_f32 v57, v57, v0
        v_dual_mul_f32 v7, s74, v22 :: v_dual_add_f32 v58, v58, v3
        v_dual_mul_f32 v6, s75, v23 :: v_dual_add_f32 v59, v59, v2
        v_dual_mul_f32 v1, s76, v20 :: v_dual_add_f32 v72, v72, v5
        v_dual_mul_f32 v0, s77, v21 :: v_dual_add_f32 v73, v73, v4
        v_dual_mul_f32 v3, s78, v22 :: v_dual_add_f32 v74, v74, v7
        v_dual_mul_f32 v2, s79, v23 :: v_dual_add_f32 v75, v75, v6
        v_dual_mul_f32 v5, s80, v20 :: v_dual_add_f32 v88, v88, v1
        v_dual_mul_f32 v4, s81, v21 :: v_dual_add_f32 v89, v89, v0
        v_dual_mul_f32 v7, s82, v22 :: v_dual_add_f32 v90, v90, v3
        v_dual_mul_f32 v6, s83, v23 :: v_dual_add_f32 v91, v91, v2
        v_dual_mul_f32 v1, s84, v20 :: v_dual_add_f32 v104, v104, v5
        v_dual_mul_f32 v0, s85, v21 :: v_dual_add_f32 v105, v105, v4
        v_dual_mul_f32 v3, s86, v22 :: v_dual_add_f32 v106, v106, v7
        v_dual_mul_f32 v2, s87, v23 :: v_dual_add_f32 v107, v107, v6
        v_dual_mul_f32 v5, s88, v20 :: v_dual_add_f32 v120, v120, v1
        v_dual_mul_f32 v4, s89, v21 :: v_dual_add_f32 v121, v121, v0
        v_dual_mul_f32 v7, s90, v22 :: v_dual_add_f32 v122, v122, v3
        v_dual_mul_f32 v6, s91, v23 :: v_dual_add_f32 v123, v123, v2
        v_dual_mul_f32 v1, s92, v20 :: v_dual_add_f32 v136, v136, v5
        v_dual_mul_f32 v0, s93, v21 :: v_dual_add_f32 v137, v137, v4
        v_dual_mul_f32 v3, s94, v22 :: v_dual_add_f32 v138, v138, v7
        v_dual_mul_f32 v2, s95, v23 :: v_dual_add_f32 v139, v139, v6
        v_dual_mul_f32 v5, s96, v20 :: v_dual_add_f32 v152, v152, v1
        v_dual_mul_f32 v4, s97, v21 :: v_dual_add_f32 v153, v153, v0
        v_dual_mul_f32 v7, s98, v22 :: v_dual_add_f32 v154, v154, v3
        v_dual_mul_f32 v6, s99, v23 :: v_dual_add_f32 v155, v155, v2
        s_wait_loadcnt 0x2
        v_dual_mul_f32 v1, s68, v24 :: v_dual_add_f32 v168, v168, v5
        v_dual_mul_f32 v0, s69, v25 :: v_dual_add_f32 v169, v169, v4
        v_dual_mul_f32 v3, s70, v26 :: v_dual_add_f32 v170, v170, v7
        v_dual_mul_f32 v2, s71, v27 :: v_dual_add_f32 v171, v171, v6
        v_dual_mul_f32 v5, s72, v24 :: v_dual_add_f32 v60, v60, v1
        v_dual_mul_f32 v4, s73, v25 :: v_dual_add_f32 v61, v61, v0
        v_dual_mul_f32 v7, s74, v26 :: v_dual_add_f32 v62, v62, v3
        v_dual_mul_f32 v6, s75, v27 :: v_dual_add_f32 v63, v63, v2
        v_dual_mul_f32 v1, s76, v24 :: v_dual_add_f32 v76, v76, v5
        v_dual_mul_f32 v0, s77, v25 :: v_dual_add_f32 v77, v77, v4
        v_dual_mul_f32 v3, s78, v26 :: v_dual_add_f32 v78, v78, v7
        v_dual_mul_f32 v2, s79, v27 :: v_dual_add_f32 v79, v79, v6
        v_dual_mul_f32 v5, s80, v24 :: v_dual_add_f32 v92, v92, v1
        v_dual_mul_f32 v4, s81, v25 :: v_dual_add_f32 v93, v93, v0
        v_dual_mul_f32 v7, s82, v26 :: v_dual_add_f32 v94, v94, v3
        v_dual_mul_f32 v6, s83, v27 :: v_dual_add_f32 v95, v95, v2
        v_dual_mul_f32 v1, s84, v24 :: v_dual_add_f32 v108, v108, v5
        v_dual_mul_f32 v0, s85, v25 :: v_dual_add_f32 v109, v109, v4
        v_dual_mul_f32 v3, s86, v26 :: v_dual_add_f32 v110, v110, v7
        v_dual_mul_f32 v2, s87, v27 :: v_dual_add_f32 v111, v111, v6
        v_dual_mul_f32 v5, s88, v24 :: v_dual_add_f32 v124, v124, v1
        v_dual_mul_f32 v4, s89, v25 :: v_dual_add_f32 v125, v125, v0
        v_dual_mul_f32 v7, s90, v26 :: v_dual_add_f32 v126, v126, v3
        v_dual_mul_f32 v6, s91, v27 :: v_dual_add_f32 v127, v127, v2
        v_dual_mul_f32 v1, s92, v24 :: v_dual_add_f32 v140, v140, v5
        v_dual_mul_f32 v0, s93, v25 :: v_dual_add_f32 v141, v141, v4
        v_dual_mul_f32 v3, s94, v26 :: v_dual_add_f32 v142, v142, v7
        v_dual_mul_f32 v2, s95, v27 :: v_dual_add_f32 v143, v143, v6
        v_dual_mul_f32 v5, s96, v24 :: v_dual_add_f32 v156, v156, v1
        v_dual_mul_f32 v4, s97, v25 :: v_dual_add_f32 v157, v157, v0
        v_dual_mul_f32 v7, s98, v26 :: v_dual_add_f32 v158, v158, v3
        v_dual_mul_f32 v6, s99, v27 :: v_dual_add_f32 v159, v159, v2
        s_wait_loadcnt 0x1
        v_dual_mul_f32 v1, s68, v28 :: v_dual_add_f32 v172, v172, v5
        v_dual_mul_f32 v0, s69, v29 :: v_dual_add_f32 v173, v173, v4
        v_dual_mul_f32 v3, s70, v30 :: v_dual_add_f32 v174, v174, v7
        v_dual_mul_f32 v2, s71, v31 :: v_dual_add_f32 v175, v175, v6
        v_dual_mul_f32 v5, s72, v28 :: v_dual_add_f32 v64, v64, v1
        v_dual_mul_f32 v4, s73, v29 :: v_dual_add_f32 v65, v65, v0
        v_dual_mul_f32 v7, s74, v30 :: v_dual_add_f32 v66, v66, v3
        v_dual_mul_f32 v6, s75, v31 :: v_dual_add_f32 v67, v67, v2
        v_dual_mul_f32 v1, s76, v28 :: v_dual_add_f32 v80, v80, v5
        v_dual_mul_f32 v0, s77, v29 :: v_dual_add_f32 v81, v81, v4
        v_dual_mul_f32 v3, s78, v30 :: v_dual_add_f32 v82, v82, v7
        v_dual_mul_f32 v2, s79, v31 :: v_dual_add_f32 v83, v83, v6
        v_dual_mul_f32 v5, s80, v28 :: v_dual_add_f32 v96, v96, v1
        v_dual_mul_f32 v4, s81, v29 :: v_dual_add_f32 v97, v97, v0
        v_dual_mul_f32 v7, s82, v30 :: v_dual_add_f32 v98, v98, v3
        v_dual_mul_f32 v6, s83, v31 :: v_dual_add_f32 v99, v99, v2
        v_dual_mul_f32 v1, s84, v28 :: v_dual_add_f32 v112, v112, v5
        v_dual_mul_f32 v0, s85, v29 :: v_dual_add_f32 v113, v113, v4
        v_dual_mul_f32 v3, s86, v30 :: v_dual_add_f32 v114, v114, v7
        v_dual_mul_f32 v2, s87, v31 :: v_dual_add_f32 v115, v115, v6
        v_dual_mul_f32 v5, s88, v28 :: v_dual_add_f32 v128, v128, v1
        v_dual_mul_f32 v4, s89, v29 :: v_dual_add_f32 v129, v129, v0
        v_dual_mul_f32 v7, s90, v30 :: v_dual_add_f32 v130, v130, v3
        v_dual_mul_f32 v6, s91, v31 :: v_dual_add_f32 v131, v131, v2
        v_dual_mul_f32 v1, s92, v28 :: v_dual_add_f32 v144, v144, v5
        v_dual_mul_f32 v0, s93, v29 :: v_dual_add_f32 v145, v145, v4
        v_dual_mul_f32 v3, s94, v30 :: v_dual_add_f32 v146, v146, v7
        v_dual_mul_f32 v2, s95, v31 :: v_dual_add_f32 v147, v147, v6
        v_dual_mul_f32 v5, s96, v28 :: v_dual_add_f32 v160, v160, v1
        v_dual_mul_f32 v4, s97, v29 :: v_dual_add_f32 v161, v161, v0
        v_dual_mul_f32 v7, s98, v30 :: v_dual_add_f32 v162, v162, v3
        v_dual_mul_f32 v6, s99, v31 :: v_dual_add_f32 v163, v163, v2
        s_wait_loadcnt 0x0
        v_dual_mul_f32 v1, s84, v32 :: v_dual_add_f32 v176, v176, v5
        v_dual_mul_f32 v0, s85, v33 :: v_dual_add_f32 v177, v177, v4
        v_dual_mul_f32 v3, s86, v34 :: v_dual_add_f32 v178, v178, v7
        v_dual_mul_f32 v2, s87, v35 :: v_dual_add_f32 v179, v179, v6
        v_dual_mul_f32 v5, s88, v32 :: v_dual_add_f32 v36, v36, v1
        v_dual_mul_f32 v4, s89, v33 :: v_dual_add_f32 v37, v37, v0
        v_dual_mul_f32 v7, s90, v34 :: v_dual_add_f32 v38, v38, v3
        v_dual_mul_f32 v6, s91, v35 :: v_dual_add_f32 v39, v39, v2
        v_dual_mul_f32 v1, s92, v32 :: v_dual_add_f32 v40, v40, v5
        v_dual_mul_f32 v0, s93, v33 :: v_dual_add_f32 v41, v41, v4
        v_dual_mul_f32 v3, s94, v34 :: v_dual_add_f32 v42, v42, v7
        v_dual_mul_f32 v2, s95, v35 :: v_dual_add_f32 v43, v43, v6
        v_dual_mul_f32 v5, s96, v32 :: v_dual_add_f32 v44, v44, v1
        v_dual_mul_f32 v4, s97, v33 :: v_dual_add_f32 v45, v45, v0
        v_dual_mul_f32 v7, s98, v34 :: v_dual_add_f32 v46, v46, v3
        v_dual_mul_f32 v6, s99, v35 :: v_dual_add_f32 v47, v47, v2
        v_add_f32 v48, v48, v5
        v_add_f32 v49, v49, v4
        v_add_f32 v50, v50, v7
        v_add_f32 v51, v51, v6
        // the first lane: the shared gate's quads of the group's rows, a row past the count storing none
        s_mov_b32 s30, exec_lo
        s_mov_b32 exec_lo, 1
        s_lshl_b32 s19, s17, 4
        s_wait_alu 0xfffe
        v_mov_b32 v9, s19
        s_add_u32 s19, s14, 4
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Lgroup1_shared_done
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s19, s19, 0x4000
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v9, v[36:39], s[24:25]
        s_add_u32 s19, s14, 5
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Lgroup1_shared_done
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s19, s19, 0x4000
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v9, v[40:43], s[24:25]
        s_add_u32 s19, s14, 6
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Lgroup1_shared_done
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s19, s19, 0x4000
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v9, v[44:47], s[24:25]
        s_add_u32 s19, s14, 7
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Lgroup1_shared_done
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s19, s19, 0x4000
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v9, v[48:51], s[24:25]
.Lgroup1_shared_done:
        s_mov_b32 exec_lo, s30
        s_branch .Lstore
.Lstore:
        // each row's quads at its place, a row past the count storing none
        s_add_u32 s19, s14, 0
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Ldone
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v8, v[52:55], s[24:25] offset:0
        global_store_dwordx4 v8, v[56:59], s[24:25] offset:64
        global_store_dwordx4 v8, v[60:63], s[24:25] offset:128
        global_store_dwordx4 v8, v[64:67], s[24:25] offset:192
        s_add_u32 s19, s14, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Ldone
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v8, v[68:71], s[24:25] offset:0
        global_store_dwordx4 v8, v[72:75], s[24:25] offset:64
        global_store_dwordx4 v8, v[76:79], s[24:25] offset:128
        global_store_dwordx4 v8, v[80:83], s[24:25] offset:192
        s_add_u32 s19, s14, 2
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Ldone
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v8, v[84:87], s[24:25] offset:0
        global_store_dwordx4 v8, v[88:91], s[24:25] offset:64
        global_store_dwordx4 v8, v[92:95], s[24:25] offset:128
        global_store_dwordx4 v8, v[96:99], s[24:25] offset:192
        s_add_u32 s19, s14, 3
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Ldone
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v8, v[100:103], s[24:25] offset:0
        global_store_dwordx4 v8, v[104:107], s[24:25] offset:64
        global_store_dwordx4 v8, v[108:111], s[24:25] offset:128
        global_store_dwordx4 v8, v[112:115], s[24:25] offset:192
        s_add_u32 s19, s14, 4
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Ldone
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v8, v[116:119], s[24:25] offset:0
        global_store_dwordx4 v8, v[120:123], s[24:25] offset:64
        global_store_dwordx4 v8, v[124:127], s[24:25] offset:128
        global_store_dwordx4 v8, v[128:131], s[24:25] offset:192
        s_add_u32 s19, s14, 5
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Ldone
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v8, v[132:135], s[24:25] offset:0
        global_store_dwordx4 v8, v[136:139], s[24:25] offset:64
        global_store_dwordx4 v8, v[140:143], s[24:25] offset:128
        global_store_dwordx4 v8, v[144:147], s[24:25] offset:192
        s_add_u32 s19, s14, 6
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Ldone
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v8, v[148:151], s[24:25] offset:0
        global_store_dwordx4 v8, v[152:155], s[24:25] offset:64
        global_store_dwordx4 v8, v[156:159], s[24:25] offset:128
        global_store_dwordx4 v8, v[160:163], s[24:25] offset:192
        s_add_u32 s19, s14, 7
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s11
        s_cbranch_scc0 .Ldone
        s_mul_i32 s19, s19, 16448
        s_wait_alu 0xfffe
        s_add_u32 s24, s4, s19
        s_addc_u32 s25, s5, 0
        global_store_dwordx4 v8, v[164:167], s[24:25] offset:0
        global_store_dwordx4 v8, v[168:171], s[24:25] offset:64
        global_store_dwordx4 v8, v[172:175], s[24:25] offset:128
        global_store_dwordx4 v8, v[176:179], s[24:25] offset:192
.Ldone:
        s_endpgm
