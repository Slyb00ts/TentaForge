// =============================================================================
// File: nano_bf16_grouped_up_gfx1201_v1.s
// Description: BF16 matrix rows by FP32 token rows on the BF16 matrix unit, 128 of each a workgroup, activated and stored as FP32 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_bf16_grouped_up_gfx1201_v1.s
// =============================================================================

        .text
        // weights, token rows, output, columns (whole sixty-fours)
        // token rows, matrix rows, bytes between token rows, bytes between output rows
        // workgroups of one part of the matrix, 2^32 over them rounded up, a fault word a token row
        s_mov_b32 s62, 0x7f7f8000
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx2 s[16:17], s[0:1], 0x30
        s_load_dwordx2 s[48:49], s[0:1], 0x38
        s_mov_b32 s60, 0x07060302
        s_mov_b32 s61, 0x7fff
        v_and_b32 v0, 0x3ff, v0
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s46, v1
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s18, ttmp9, s17
        s_cmp_eq_u32 s16, 1
        s_cselect_b32 s18, ttmp9, s18
        s_mul_i32 s19, s18, s16
        s_sub_u32 s19, ttmp9, s19
        s_lshl_b32 s19, s19, 7
        s_sub_u32 s20, s12, s19
        s_lshl_b32 s18, s18, 2
        s_add_u32 s18, s18, s46
        s_lshl_b32 s18, s18, 5
        // s19 the first token row and s20 how many follow, s18 the wave's first matrix row, s26 the bytes of one
        s_mul_i32 s22, s19, s14
        s_mul_hi_u32 s23, s19, s14
        s_add_u32 s6, s6, s22
        s_addc_u32 s7, s7, s23
        s_mul_i32 s22, s19, s15
        s_mul_hi_u32 s23, s19, s15
        s_add_u32 s8, s8, s22
        s_addc_u32 s9, s9, s23
        s_lshl_b32 s22, s18, 2
        s_add_u32 s8, s8, s22
        s_addc_u32 s9, s9, 0
        s_lshl_b32 s22, s19, 2
        s_add_u32 s48, s48, s22
        s_addc_u32 s49, s49, 0
        s_lshl_b32 s26, s10, 1
        s_lshl_b32 s25, s10, 2
        s_mul_i32 s22, s18, s26
        s_mul_hi_u32 s23, s18, s26
        s_add_u32 s32, s4, s22
        s_addc_u32 s33, s5, s23
        s_lshl_b32 s22, s26, 4
        s_add_u32 s34, s32, s22
        s_addc_u32 s35, s33, 0
        s_sub_u32 s22, s20, 1
        v_and_b32 v6, 15, v0
        v_lshrrev_b32 v7, 4, v0
        v_mul_u32_u24 v3, s26, v6
        v_lshl_add_u32 v3, v7, 4, v3
        s_lshl_b32 s23, s46, 4
        s_add_u32 s23, s23, 0
        v_add_nc_u32 v1, s23, v6
        v_min_u32 v1, s22, v1
        v_mul_u32_u24 v1, s14, v1
        v_lshl_add_u32 v1, v7, 5, v1
        s_lshl_b32 s23, s46, 4
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 64
        s_wait_alu 0xfffe
        v_add_nc_u32 v2, s23, v6
        v_min_u32 v2, s22, v2
        v_mul_u32_u24 v2, s14, v2
        v_lshl_add_u32 v2, v7, 5, v2
        // the lane's place in the tiles the wave leaves in local memory, and in the first tile
        v_lshlrev_b32 v5, 4, v0
        s_mul_i32 s23, s46, 1024
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s23, v5
        v_dual_mov_b32 v8, 0 :: v_dual_mov_b32 v9, 0
        v_dual_mov_b32 v10, 0 :: v_dual_mov_b32 v11, 0
        v_dual_mov_b32 v12, 0 :: v_dual_mov_b32 v13, 0
        v_dual_mov_b32 v14, 0 :: v_dual_mov_b32 v15, 0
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
        v_dual_mov_b32 v112, 0 :: v_dual_mov_b32 v113, 0
        v_dual_mov_b32 v114, 0 :: v_dual_mov_b32 v115, 0
        v_dual_mov_b32 v116, 0 :: v_dual_mov_b32 v117, 0
        v_dual_mov_b32 v118, 0 :: v_dual_mov_b32 v119, 0
        v_dual_mov_b32 v120, 0 :: v_dual_mov_b32 v121, 0
        v_dual_mov_b32 v122, 0 :: v_dual_mov_b32 v123, 0
        v_dual_mov_b32 v124, 0 :: v_dual_mov_b32 v125, 0
        v_dual_mov_b32 v126, 0 :: v_dual_mov_b32 v127, 0
        v_dual_mov_b32 v128, 0 :: v_dual_mov_b32 v129, 0
        v_dual_mov_b32 v130, 0 :: v_dual_mov_b32 v131, 0
        v_dual_mov_b32 v132, 0 :: v_dual_mov_b32 v133, 0
        v_dual_mov_b32 v134, 0 :: v_dual_mov_b32 v135, 0
        v_mov_b32 v232, 0
        v_mov_b32 v233, 0
        global_load_dwordx4 v[136:139], v1, s[6:7] offset:0
        global_load_dwordx4 v[140:143], v1, s[6:7] offset:16
        global_load_dwordx4 v[144:147], v1, s[6:7] offset:64
        global_load_dwordx4 v[148:151], v1, s[6:7] offset:80
        global_load_dwordx4 v[152:155], v2, s[6:7] offset:0
        global_load_dwordx4 v[156:159], v2, s[6:7] offset:16
        global_load_dwordx4 v[160:163], v2, s[6:7] offset:64
        global_load_dwordx4 v[164:167], v2, s[6:7] offset:80
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:0
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:32
        global_load_dwordx4 v[176:179], v3, s[34:35] offset:0
        global_load_dwordx4 v[180:183], v3, s[34:35] offset:32
        s_wait_loadcnt 4
        s_wait_dscnt 0
        v_maximum3_f32 v200, |v136|, |v137|, |v138|
        v_maximum3_f32 v201, |v139|, |v140|, |v141|
        v_maximum3_f32 v202, |v142|, |v143|, v232
        v_maximum3_f32 v232, v200, v201, v202
        v_bfe_u32 v200, v136, 16, 1
        v_bfe_u32 v201, v137, 16, 1
        v_bfe_u32 v202, v138, 16, 1
        v_bfe_u32 v203, v139, 16, 1
        v_bfe_u32 v204, v140, 16, 1
        v_bfe_u32 v205, v141, 16, 1
        v_bfe_u32 v206, v142, 16, 1
        v_bfe_u32 v207, v143, 16, 1
        v_add3_u32 v136, v136, v200, s61
        v_add3_u32 v137, v137, v201, s61
        v_add3_u32 v138, v138, v202, s61
        v_add3_u32 v139, v139, v203, s61
        v_add3_u32 v140, v140, v204, s61
        v_add3_u32 v141, v141, v205, s61
        v_add3_u32 v142, v142, v206, s61
        v_add3_u32 v143, v143, v207, s61
        v_perm_b32 v136, v137, v136, s60
        v_perm_b32 v137, v139, v138, s60
        v_perm_b32 v138, v141, v140, s60
        v_perm_b32 v139, v143, v142, s60
        ds_store_b128 v4, v[136:139] offset:0
        v_maximum3_f32 v208, |v144|, |v145|, |v146|
        v_maximum3_f32 v209, |v147|, |v148|, |v149|
        v_maximum3_f32 v210, |v150|, |v151|, v232
        v_maximum3_f32 v232, v208, v209, v210
        v_bfe_u32 v208, v144, 16, 1
        v_bfe_u32 v209, v145, 16, 1
        v_bfe_u32 v210, v146, 16, 1
        v_bfe_u32 v211, v147, 16, 1
        v_bfe_u32 v212, v148, 16, 1
        v_bfe_u32 v213, v149, 16, 1
        v_bfe_u32 v214, v150, 16, 1
        v_bfe_u32 v215, v151, 16, 1
        v_add3_u32 v144, v144, v208, s61
        v_add3_u32 v145, v145, v209, s61
        v_add3_u32 v146, v146, v210, s61
        v_add3_u32 v147, v147, v211, s61
        v_add3_u32 v148, v148, v212, s61
        v_add3_u32 v149, v149, v213, s61
        v_add3_u32 v150, v150, v214, s61
        v_add3_u32 v151, v151, v215, s61
        v_perm_b32 v144, v145, v144, s60
        v_perm_b32 v145, v147, v146, s60
        v_perm_b32 v146, v149, v148, s60
        v_perm_b32 v147, v151, v150, s60
        ds_store_b128 v4, v[144:147] offset:512
        v_maximum3_f32 v216, |v152|, |v153|, |v154|
        v_maximum3_f32 v217, |v155|, |v156|, |v157|
        v_maximum3_f32 v218, |v158|, |v159|, v233
        v_maximum3_f32 v233, v216, v217, v218
        v_bfe_u32 v216, v152, 16, 1
        v_bfe_u32 v217, v153, 16, 1
        v_bfe_u32 v218, v154, 16, 1
        v_bfe_u32 v219, v155, 16, 1
        v_bfe_u32 v220, v156, 16, 1
        v_bfe_u32 v221, v157, 16, 1
        v_bfe_u32 v222, v158, 16, 1
        v_bfe_u32 v223, v159, 16, 1
        v_add3_u32 v152, v152, v216, s61
        v_add3_u32 v153, v153, v217, s61
        v_add3_u32 v154, v154, v218, s61
        v_add3_u32 v155, v155, v219, s61
        v_add3_u32 v156, v156, v220, s61
        v_add3_u32 v157, v157, v221, s61
        v_add3_u32 v158, v158, v222, s61
        v_add3_u32 v159, v159, v223, s61
        v_perm_b32 v152, v153, v152, s60
        v_perm_b32 v153, v155, v154, s60
        v_perm_b32 v154, v157, v156, s60
        v_perm_b32 v155, v159, v158, s60
        ds_store_b128 v4, v[152:155] offset:4096
        v_maximum3_f32 v224, |v160|, |v161|, |v162|
        v_maximum3_f32 v225, |v163|, |v164|, |v165|
        v_maximum3_f32 v226, |v166|, |v167|, v233
        v_maximum3_f32 v233, v224, v225, v226
        v_bfe_u32 v224, v160, 16, 1
        v_bfe_u32 v225, v161, 16, 1
        v_bfe_u32 v226, v162, 16, 1
        v_bfe_u32 v227, v163, 16, 1
        v_bfe_u32 v228, v164, 16, 1
        v_bfe_u32 v229, v165, 16, 1
        v_bfe_u32 v230, v166, 16, 1
        v_bfe_u32 v231, v167, 16, 1
        v_add3_u32 v160, v160, v224, s61
        v_add3_u32 v161, v161, v225, s61
        v_add3_u32 v162, v162, v226, s61
        v_add3_u32 v163, v163, v227, s61
        v_add3_u32 v164, v164, v228, s61
        v_add3_u32 v165, v165, v229, s61
        v_add3_u32 v166, v166, v230, s61
        v_add3_u32 v167, v167, v231, s61
        v_perm_b32 v160, v161, v160, s60
        v_perm_b32 v161, v163, v162, s60
        v_perm_b32 v162, v165, v164, s60
        v_perm_b32 v163, v167, v166, s60
        ds_store_b128 v4, v[160:163] offset:4608
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
        s_lshr_b32 s24, s10, 6
.Lturn:
        global_load_dwordx4 v[136:139], v1, s[6:7] offset:128
        global_load_dwordx4 v[140:143], v1, s[6:7] offset:144
        global_load_dwordx4 v[144:147], v1, s[6:7] offset:192
        global_load_dwordx4 v[148:151], v1, s[6:7] offset:208
        global_load_dwordx4 v[152:155], v2, s[6:7] offset:128
        global_load_dwordx4 v[156:159], v2, s[6:7] offset:144
        global_load_dwordx4 v[160:163], v2, s[6:7] offset:192
        global_load_dwordx4 v[164:167], v2, s[6:7] offset:208
        global_load_dwordx4 v[184:187], v3, s[32:33] offset:64
        global_load_dwordx4 v[188:191], v3, s[32:33] offset:96
        global_load_dwordx4 v[192:195], v3, s[34:35] offset:64
        global_load_dwordx4 v[196:199], v3, s[34:35] offset:96
        ds_load_b128 v[200:203], v5 offset:0
        ds_load_b128 v[204:207], v5 offset:512
        ds_load_b128 v[208:211], v5 offset:1024
        ds_load_b128 v[212:215], v5 offset:1536
        s_wait_loadcnt 12
        ds_load_b128 v[216:219], v5 offset:2048
        ds_load_b128 v[220:223], v5 offset:2560
        ds_load_b128 v[224:227], v5 offset:3072
        ds_load_b128 v[228:231], v5 offset:3584
        s_wait_dscnt 4
        v_wmma_f32_16x16x16_bf16 v[234:241], v[200:203], v[168:171], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[200:203], v[176:179], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[204:207], v[172:175], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[204:207], v[180:183], v[242:249]
        v_dual_add_f32 v8, v8, v234 :: v_dual_add_f32 v9, v9, v235
        v_dual_add_f32 v10, v10, v236 :: v_dual_add_f32 v11, v11, v237
        v_dual_add_f32 v12, v12, v238 :: v_dual_add_f32 v13, v13, v239
        v_dual_add_f32 v14, v14, v240 :: v_dual_add_f32 v15, v15, v241
        v_dual_add_f32 v16, v16, v242 :: v_dual_add_f32 v17, v17, v243
        v_dual_add_f32 v18, v18, v244 :: v_dual_add_f32 v19, v19, v245
        v_dual_add_f32 v20, v20, v246 :: v_dual_add_f32 v21, v21, v247
        v_dual_add_f32 v22, v22, v248 :: v_dual_add_f32 v23, v23, v249
        v_wmma_f32_16x16x16_bf16 v[234:241], v[208:211], v[168:171], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[208:211], v[176:179], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[212:215], v[172:175], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[212:215], v[180:183], v[242:249]
        v_dual_add_f32 v24, v24, v234 :: v_dual_add_f32 v25, v25, v235
        v_dual_add_f32 v26, v26, v236 :: v_dual_add_f32 v27, v27, v237
        v_dual_add_f32 v28, v28, v238 :: v_dual_add_f32 v29, v29, v239
        v_dual_add_f32 v30, v30, v240 :: v_dual_add_f32 v31, v31, v241
        v_dual_add_f32 v32, v32, v242 :: v_dual_add_f32 v33, v33, v243
        v_dual_add_f32 v34, v34, v244 :: v_dual_add_f32 v35, v35, v245
        v_dual_add_f32 v36, v36, v246 :: v_dual_add_f32 v37, v37, v247
        v_dual_add_f32 v38, v38, v248 :: v_dual_add_f32 v39, v39, v249
        s_cmp_le_u32 s20, 32
        s_cbranch_scc1 .Lspan0
        ds_load_b128 v[200:203], v5 offset:4096
        ds_load_b128 v[204:207], v5 offset:4608
        ds_load_b128 v[208:211], v5 offset:5120
        ds_load_b128 v[212:215], v5 offset:5632
        s_wait_dscnt 4
        v_wmma_f32_16x16x16_bf16 v[234:241], v[216:219], v[168:171], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[216:219], v[176:179], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[220:223], v[172:175], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[220:223], v[180:183], v[242:249]
        v_dual_add_f32 v40, v40, v234 :: v_dual_add_f32 v41, v41, v235
        v_dual_add_f32 v42, v42, v236 :: v_dual_add_f32 v43, v43, v237
        v_dual_add_f32 v44, v44, v238 :: v_dual_add_f32 v45, v45, v239
        v_dual_add_f32 v46, v46, v240 :: v_dual_add_f32 v47, v47, v241
        v_dual_add_f32 v48, v48, v242 :: v_dual_add_f32 v49, v49, v243
        v_dual_add_f32 v50, v50, v244 :: v_dual_add_f32 v51, v51, v245
        v_dual_add_f32 v52, v52, v246 :: v_dual_add_f32 v53, v53, v247
        v_dual_add_f32 v54, v54, v248 :: v_dual_add_f32 v55, v55, v249
        v_wmma_f32_16x16x16_bf16 v[234:241], v[224:227], v[168:171], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[224:227], v[176:179], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[228:231], v[172:175], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[228:231], v[180:183], v[242:249]
        v_dual_add_f32 v56, v56, v234 :: v_dual_add_f32 v57, v57, v235
        v_dual_add_f32 v58, v58, v236 :: v_dual_add_f32 v59, v59, v237
        v_dual_add_f32 v60, v60, v238 :: v_dual_add_f32 v61, v61, v239
        v_dual_add_f32 v62, v62, v240 :: v_dual_add_f32 v63, v63, v241
        v_dual_add_f32 v64, v64, v242 :: v_dual_add_f32 v65, v65, v243
        v_dual_add_f32 v66, v66, v244 :: v_dual_add_f32 v67, v67, v245
        v_dual_add_f32 v68, v68, v246 :: v_dual_add_f32 v69, v69, v247
        v_dual_add_f32 v70, v70, v248 :: v_dual_add_f32 v71, v71, v249
        s_cmp_le_u32 s20, 64
        s_cbranch_scc1 .Lspan0
        ds_load_b128 v[216:219], v5 offset:6144
        ds_load_b128 v[220:223], v5 offset:6656
        ds_load_b128 v[224:227], v5 offset:7168
        ds_load_b128 v[228:231], v5 offset:7680
        s_wait_dscnt 4
        v_wmma_f32_16x16x16_bf16 v[234:241], v[200:203], v[168:171], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[200:203], v[176:179], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[204:207], v[172:175], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[204:207], v[180:183], v[242:249]
        v_dual_add_f32 v72, v72, v234 :: v_dual_add_f32 v73, v73, v235
        v_dual_add_f32 v74, v74, v236 :: v_dual_add_f32 v75, v75, v237
        v_dual_add_f32 v76, v76, v238 :: v_dual_add_f32 v77, v77, v239
        v_dual_add_f32 v78, v78, v240 :: v_dual_add_f32 v79, v79, v241
        v_dual_add_f32 v80, v80, v242 :: v_dual_add_f32 v81, v81, v243
        v_dual_add_f32 v82, v82, v244 :: v_dual_add_f32 v83, v83, v245
        v_dual_add_f32 v84, v84, v246 :: v_dual_add_f32 v85, v85, v247
        v_dual_add_f32 v86, v86, v248 :: v_dual_add_f32 v87, v87, v249
        v_wmma_f32_16x16x16_bf16 v[234:241], v[208:211], v[168:171], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[208:211], v[176:179], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[212:215], v[172:175], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[212:215], v[180:183], v[242:249]
        v_dual_add_f32 v88, v88, v234 :: v_dual_add_f32 v89, v89, v235
        v_dual_add_f32 v90, v90, v236 :: v_dual_add_f32 v91, v91, v237
        v_dual_add_f32 v92, v92, v238 :: v_dual_add_f32 v93, v93, v239
        v_dual_add_f32 v94, v94, v240 :: v_dual_add_f32 v95, v95, v241
        v_dual_add_f32 v96, v96, v242 :: v_dual_add_f32 v97, v97, v243
        v_dual_add_f32 v98, v98, v244 :: v_dual_add_f32 v99, v99, v245
        v_dual_add_f32 v100, v100, v246 :: v_dual_add_f32 v101, v101, v247
        v_dual_add_f32 v102, v102, v248 :: v_dual_add_f32 v103, v103, v249
        s_cmp_le_u32 s20, 96
        s_cbranch_scc1 .Lspan0
        s_wait_dscnt 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[216:219], v[168:171], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[216:219], v[176:179], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[220:223], v[172:175], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[220:223], v[180:183], v[242:249]
        v_dual_add_f32 v104, v104, v234 :: v_dual_add_f32 v105, v105, v235
        v_dual_add_f32 v106, v106, v236 :: v_dual_add_f32 v107, v107, v237
        v_dual_add_f32 v108, v108, v238 :: v_dual_add_f32 v109, v109, v239
        v_dual_add_f32 v110, v110, v240 :: v_dual_add_f32 v111, v111, v241
        v_dual_add_f32 v112, v112, v242 :: v_dual_add_f32 v113, v113, v243
        v_dual_add_f32 v114, v114, v244 :: v_dual_add_f32 v115, v115, v245
        v_dual_add_f32 v116, v116, v246 :: v_dual_add_f32 v117, v117, v247
        v_dual_add_f32 v118, v118, v248 :: v_dual_add_f32 v119, v119, v249
        v_wmma_f32_16x16x16_bf16 v[234:241], v[224:227], v[168:171], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[224:227], v[176:179], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[228:231], v[172:175], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[228:231], v[180:183], v[242:249]
        v_dual_add_f32 v120, v120, v234 :: v_dual_add_f32 v121, v121, v235
        v_dual_add_f32 v122, v122, v236 :: v_dual_add_f32 v123, v123, v237
        v_dual_add_f32 v124, v124, v238 :: v_dual_add_f32 v125, v125, v239
        v_dual_add_f32 v126, v126, v240 :: v_dual_add_f32 v127, v127, v241
        v_dual_add_f32 v128, v128, v242 :: v_dual_add_f32 v129, v129, v243
        v_dual_add_f32 v130, v130, v244 :: v_dual_add_f32 v131, v131, v245
        v_dual_add_f32 v132, v132, v246 :: v_dual_add_f32 v133, v133, v247
        v_dual_add_f32 v134, v134, v248 :: v_dual_add_f32 v135, v135, v249
.Lspan0:
        s_wait_loadcnt 4
        s_wait_dscnt 0
        v_maximum3_f32 v200, |v136|, |v137|, |v138|
        v_maximum3_f32 v201, |v139|, |v140|, |v141|
        v_maximum3_f32 v202, |v142|, |v143|, v232
        v_maximum3_f32 v232, v200, v201, v202
        v_bfe_u32 v200, v136, 16, 1
        v_bfe_u32 v201, v137, 16, 1
        v_bfe_u32 v202, v138, 16, 1
        v_bfe_u32 v203, v139, 16, 1
        v_bfe_u32 v204, v140, 16, 1
        v_bfe_u32 v205, v141, 16, 1
        v_bfe_u32 v206, v142, 16, 1
        v_bfe_u32 v207, v143, 16, 1
        v_add3_u32 v136, v136, v200, s61
        v_add3_u32 v137, v137, v201, s61
        v_add3_u32 v138, v138, v202, s61
        v_add3_u32 v139, v139, v203, s61
        v_add3_u32 v140, v140, v204, s61
        v_add3_u32 v141, v141, v205, s61
        v_add3_u32 v142, v142, v206, s61
        v_add3_u32 v143, v143, v207, s61
        v_perm_b32 v136, v137, v136, s60
        v_perm_b32 v137, v139, v138, s60
        v_perm_b32 v138, v141, v140, s60
        v_perm_b32 v139, v143, v142, s60
        ds_store_b128 v4, v[136:139] offset:8192
        v_maximum3_f32 v208, |v144|, |v145|, |v146|
        v_maximum3_f32 v209, |v147|, |v148|, |v149|
        v_maximum3_f32 v210, |v150|, |v151|, v232
        v_maximum3_f32 v232, v208, v209, v210
        v_bfe_u32 v208, v144, 16, 1
        v_bfe_u32 v209, v145, 16, 1
        v_bfe_u32 v210, v146, 16, 1
        v_bfe_u32 v211, v147, 16, 1
        v_bfe_u32 v212, v148, 16, 1
        v_bfe_u32 v213, v149, 16, 1
        v_bfe_u32 v214, v150, 16, 1
        v_bfe_u32 v215, v151, 16, 1
        v_add3_u32 v144, v144, v208, s61
        v_add3_u32 v145, v145, v209, s61
        v_add3_u32 v146, v146, v210, s61
        v_add3_u32 v147, v147, v211, s61
        v_add3_u32 v148, v148, v212, s61
        v_add3_u32 v149, v149, v213, s61
        v_add3_u32 v150, v150, v214, s61
        v_add3_u32 v151, v151, v215, s61
        v_perm_b32 v144, v145, v144, s60
        v_perm_b32 v145, v147, v146, s60
        v_perm_b32 v146, v149, v148, s60
        v_perm_b32 v147, v151, v150, s60
        ds_store_b128 v4, v[144:147] offset:8704
        v_maximum3_f32 v216, |v152|, |v153|, |v154|
        v_maximum3_f32 v217, |v155|, |v156|, |v157|
        v_maximum3_f32 v218, |v158|, |v159|, v233
        v_maximum3_f32 v233, v216, v217, v218
        v_bfe_u32 v216, v152, 16, 1
        v_bfe_u32 v217, v153, 16, 1
        v_bfe_u32 v218, v154, 16, 1
        v_bfe_u32 v219, v155, 16, 1
        v_bfe_u32 v220, v156, 16, 1
        v_bfe_u32 v221, v157, 16, 1
        v_bfe_u32 v222, v158, 16, 1
        v_bfe_u32 v223, v159, 16, 1
        v_add3_u32 v152, v152, v216, s61
        v_add3_u32 v153, v153, v217, s61
        v_add3_u32 v154, v154, v218, s61
        v_add3_u32 v155, v155, v219, s61
        v_add3_u32 v156, v156, v220, s61
        v_add3_u32 v157, v157, v221, s61
        v_add3_u32 v158, v158, v222, s61
        v_add3_u32 v159, v159, v223, s61
        v_perm_b32 v152, v153, v152, s60
        v_perm_b32 v153, v155, v154, s60
        v_perm_b32 v154, v157, v156, s60
        v_perm_b32 v155, v159, v158, s60
        ds_store_b128 v4, v[152:155] offset:12288
        v_maximum3_f32 v224, |v160|, |v161|, |v162|
        v_maximum3_f32 v225, |v163|, |v164|, |v165|
        v_maximum3_f32 v226, |v166|, |v167|, v233
        v_maximum3_f32 v233, v224, v225, v226
        v_bfe_u32 v224, v160, 16, 1
        v_bfe_u32 v225, v161, 16, 1
        v_bfe_u32 v226, v162, 16, 1
        v_bfe_u32 v227, v163, 16, 1
        v_bfe_u32 v228, v164, 16, 1
        v_bfe_u32 v229, v165, 16, 1
        v_bfe_u32 v230, v166, 16, 1
        v_bfe_u32 v231, v167, 16, 1
        v_add3_u32 v160, v160, v224, s61
        v_add3_u32 v161, v161, v225, s61
        v_add3_u32 v162, v162, v226, s61
        v_add3_u32 v163, v163, v227, s61
        v_add3_u32 v164, v164, v228, s61
        v_add3_u32 v165, v165, v229, s61
        v_add3_u32 v166, v166, v230, s61
        v_add3_u32 v167, v167, v231, s61
        v_perm_b32 v160, v161, v160, s60
        v_perm_b32 v161, v163, v162, s60
        v_perm_b32 v162, v165, v164, s60
        v_perm_b32 v163, v167, v166, s60
        ds_store_b128 v4, v[160:163] offset:12800
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
        // behind the last span lies the start of the rows again, read and not used
        s_sub_u32 s27, 256, s25
        s_cmp_eq_u32 s24, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s27, s27, 256
        s_wait_alu 0xfffe
        v_add_nc_u32 v1, s27, v1
        v_add_nc_u32 v2, s27, v2
        s_sub_u32 s27, 128, s26
        s_cmp_eq_u32 s24, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s27, s27, 128
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s27, v3
        global_load_dwordx4 v[136:139], v1, s[6:7] offset:0
        global_load_dwordx4 v[140:143], v1, s[6:7] offset:16
        global_load_dwordx4 v[144:147], v1, s[6:7] offset:64
        global_load_dwordx4 v[148:151], v1, s[6:7] offset:80
        global_load_dwordx4 v[152:155], v2, s[6:7] offset:0
        global_load_dwordx4 v[156:159], v2, s[6:7] offset:16
        global_load_dwordx4 v[160:163], v2, s[6:7] offset:64
        global_load_dwordx4 v[164:167], v2, s[6:7] offset:80
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:0
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:32
        global_load_dwordx4 v[176:179], v3, s[34:35] offset:0
        global_load_dwordx4 v[180:183], v3, s[34:35] offset:32
        ds_load_b128 v[200:203], v5 offset:8192
        ds_load_b128 v[204:207], v5 offset:8704
        ds_load_b128 v[208:211], v5 offset:9216
        ds_load_b128 v[212:215], v5 offset:9728
        s_wait_loadcnt 12
        ds_load_b128 v[216:219], v5 offset:10240
        ds_load_b128 v[220:223], v5 offset:10752
        ds_load_b128 v[224:227], v5 offset:11264
        ds_load_b128 v[228:231], v5 offset:11776
        s_wait_dscnt 4
        v_wmma_f32_16x16x16_bf16 v[234:241], v[200:203], v[184:187], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[200:203], v[192:195], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[204:207], v[188:191], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[204:207], v[196:199], v[242:249]
        v_dual_add_f32 v8, v8, v234 :: v_dual_add_f32 v9, v9, v235
        v_dual_add_f32 v10, v10, v236 :: v_dual_add_f32 v11, v11, v237
        v_dual_add_f32 v12, v12, v238 :: v_dual_add_f32 v13, v13, v239
        v_dual_add_f32 v14, v14, v240 :: v_dual_add_f32 v15, v15, v241
        v_dual_add_f32 v16, v16, v242 :: v_dual_add_f32 v17, v17, v243
        v_dual_add_f32 v18, v18, v244 :: v_dual_add_f32 v19, v19, v245
        v_dual_add_f32 v20, v20, v246 :: v_dual_add_f32 v21, v21, v247
        v_dual_add_f32 v22, v22, v248 :: v_dual_add_f32 v23, v23, v249
        v_wmma_f32_16x16x16_bf16 v[234:241], v[208:211], v[184:187], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[208:211], v[192:195], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[212:215], v[188:191], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[212:215], v[196:199], v[242:249]
        v_dual_add_f32 v24, v24, v234 :: v_dual_add_f32 v25, v25, v235
        v_dual_add_f32 v26, v26, v236 :: v_dual_add_f32 v27, v27, v237
        v_dual_add_f32 v28, v28, v238 :: v_dual_add_f32 v29, v29, v239
        v_dual_add_f32 v30, v30, v240 :: v_dual_add_f32 v31, v31, v241
        v_dual_add_f32 v32, v32, v242 :: v_dual_add_f32 v33, v33, v243
        v_dual_add_f32 v34, v34, v244 :: v_dual_add_f32 v35, v35, v245
        v_dual_add_f32 v36, v36, v246 :: v_dual_add_f32 v37, v37, v247
        v_dual_add_f32 v38, v38, v248 :: v_dual_add_f32 v39, v39, v249
        s_cmp_le_u32 s20, 32
        s_cbranch_scc1 .Lspan1
        ds_load_b128 v[200:203], v5 offset:12288
        ds_load_b128 v[204:207], v5 offset:12800
        ds_load_b128 v[208:211], v5 offset:13312
        ds_load_b128 v[212:215], v5 offset:13824
        s_wait_dscnt 4
        v_wmma_f32_16x16x16_bf16 v[234:241], v[216:219], v[184:187], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[216:219], v[192:195], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[220:223], v[188:191], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[220:223], v[196:199], v[242:249]
        v_dual_add_f32 v40, v40, v234 :: v_dual_add_f32 v41, v41, v235
        v_dual_add_f32 v42, v42, v236 :: v_dual_add_f32 v43, v43, v237
        v_dual_add_f32 v44, v44, v238 :: v_dual_add_f32 v45, v45, v239
        v_dual_add_f32 v46, v46, v240 :: v_dual_add_f32 v47, v47, v241
        v_dual_add_f32 v48, v48, v242 :: v_dual_add_f32 v49, v49, v243
        v_dual_add_f32 v50, v50, v244 :: v_dual_add_f32 v51, v51, v245
        v_dual_add_f32 v52, v52, v246 :: v_dual_add_f32 v53, v53, v247
        v_dual_add_f32 v54, v54, v248 :: v_dual_add_f32 v55, v55, v249
        v_wmma_f32_16x16x16_bf16 v[234:241], v[224:227], v[184:187], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[224:227], v[192:195], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[228:231], v[188:191], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[228:231], v[196:199], v[242:249]
        v_dual_add_f32 v56, v56, v234 :: v_dual_add_f32 v57, v57, v235
        v_dual_add_f32 v58, v58, v236 :: v_dual_add_f32 v59, v59, v237
        v_dual_add_f32 v60, v60, v238 :: v_dual_add_f32 v61, v61, v239
        v_dual_add_f32 v62, v62, v240 :: v_dual_add_f32 v63, v63, v241
        v_dual_add_f32 v64, v64, v242 :: v_dual_add_f32 v65, v65, v243
        v_dual_add_f32 v66, v66, v244 :: v_dual_add_f32 v67, v67, v245
        v_dual_add_f32 v68, v68, v246 :: v_dual_add_f32 v69, v69, v247
        v_dual_add_f32 v70, v70, v248 :: v_dual_add_f32 v71, v71, v249
        s_cmp_le_u32 s20, 64
        s_cbranch_scc1 .Lspan1
        ds_load_b128 v[216:219], v5 offset:14336
        ds_load_b128 v[220:223], v5 offset:14848
        ds_load_b128 v[224:227], v5 offset:15360
        ds_load_b128 v[228:231], v5 offset:15872
        s_wait_dscnt 4
        v_wmma_f32_16x16x16_bf16 v[234:241], v[200:203], v[184:187], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[200:203], v[192:195], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[204:207], v[188:191], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[204:207], v[196:199], v[242:249]
        v_dual_add_f32 v72, v72, v234 :: v_dual_add_f32 v73, v73, v235
        v_dual_add_f32 v74, v74, v236 :: v_dual_add_f32 v75, v75, v237
        v_dual_add_f32 v76, v76, v238 :: v_dual_add_f32 v77, v77, v239
        v_dual_add_f32 v78, v78, v240 :: v_dual_add_f32 v79, v79, v241
        v_dual_add_f32 v80, v80, v242 :: v_dual_add_f32 v81, v81, v243
        v_dual_add_f32 v82, v82, v244 :: v_dual_add_f32 v83, v83, v245
        v_dual_add_f32 v84, v84, v246 :: v_dual_add_f32 v85, v85, v247
        v_dual_add_f32 v86, v86, v248 :: v_dual_add_f32 v87, v87, v249
        v_wmma_f32_16x16x16_bf16 v[234:241], v[208:211], v[184:187], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[208:211], v[192:195], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[212:215], v[188:191], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[212:215], v[196:199], v[242:249]
        v_dual_add_f32 v88, v88, v234 :: v_dual_add_f32 v89, v89, v235
        v_dual_add_f32 v90, v90, v236 :: v_dual_add_f32 v91, v91, v237
        v_dual_add_f32 v92, v92, v238 :: v_dual_add_f32 v93, v93, v239
        v_dual_add_f32 v94, v94, v240 :: v_dual_add_f32 v95, v95, v241
        v_dual_add_f32 v96, v96, v242 :: v_dual_add_f32 v97, v97, v243
        v_dual_add_f32 v98, v98, v244 :: v_dual_add_f32 v99, v99, v245
        v_dual_add_f32 v100, v100, v246 :: v_dual_add_f32 v101, v101, v247
        v_dual_add_f32 v102, v102, v248 :: v_dual_add_f32 v103, v103, v249
        s_cmp_le_u32 s20, 96
        s_cbranch_scc1 .Lspan1
        s_wait_dscnt 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[216:219], v[184:187], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[216:219], v[192:195], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[220:223], v[188:191], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[220:223], v[196:199], v[242:249]
        v_dual_add_f32 v104, v104, v234 :: v_dual_add_f32 v105, v105, v235
        v_dual_add_f32 v106, v106, v236 :: v_dual_add_f32 v107, v107, v237
        v_dual_add_f32 v108, v108, v238 :: v_dual_add_f32 v109, v109, v239
        v_dual_add_f32 v110, v110, v240 :: v_dual_add_f32 v111, v111, v241
        v_dual_add_f32 v112, v112, v242 :: v_dual_add_f32 v113, v113, v243
        v_dual_add_f32 v114, v114, v244 :: v_dual_add_f32 v115, v115, v245
        v_dual_add_f32 v116, v116, v246 :: v_dual_add_f32 v117, v117, v247
        v_dual_add_f32 v118, v118, v248 :: v_dual_add_f32 v119, v119, v249
        v_wmma_f32_16x16x16_bf16 v[234:241], v[224:227], v[184:187], 0
        v_wmma_f32_16x16x16_bf16 v[242:249], v[224:227], v[192:195], 0
        v_wmma_f32_16x16x16_bf16 v[234:241], v[228:231], v[188:191], v[234:241]
        v_wmma_f32_16x16x16_bf16 v[242:249], v[228:231], v[196:199], v[242:249]
        v_dual_add_f32 v120, v120, v234 :: v_dual_add_f32 v121, v121, v235
        v_dual_add_f32 v122, v122, v236 :: v_dual_add_f32 v123, v123, v237
        v_dual_add_f32 v124, v124, v238 :: v_dual_add_f32 v125, v125, v239
        v_dual_add_f32 v126, v126, v240 :: v_dual_add_f32 v127, v127, v241
        v_dual_add_f32 v128, v128, v242 :: v_dual_add_f32 v129, v129, v243
        v_dual_add_f32 v130, v130, v244 :: v_dual_add_f32 v131, v131, v245
        v_dual_add_f32 v132, v132, v246 :: v_dual_add_f32 v133, v133, v247
        v_dual_add_f32 v134, v134, v248 :: v_dual_add_f32 v135, v135, v249
.Lspan1:
        s_wait_loadcnt 4
        s_wait_dscnt 0
        v_maximum3_f32 v200, |v136|, |v137|, |v138|
        v_maximum3_f32 v201, |v139|, |v140|, |v141|
        v_maximum3_f32 v202, |v142|, |v143|, v232
        v_maximum3_f32 v232, v200, v201, v202
        v_bfe_u32 v200, v136, 16, 1
        v_bfe_u32 v201, v137, 16, 1
        v_bfe_u32 v202, v138, 16, 1
        v_bfe_u32 v203, v139, 16, 1
        v_bfe_u32 v204, v140, 16, 1
        v_bfe_u32 v205, v141, 16, 1
        v_bfe_u32 v206, v142, 16, 1
        v_bfe_u32 v207, v143, 16, 1
        v_add3_u32 v136, v136, v200, s61
        v_add3_u32 v137, v137, v201, s61
        v_add3_u32 v138, v138, v202, s61
        v_add3_u32 v139, v139, v203, s61
        v_add3_u32 v140, v140, v204, s61
        v_add3_u32 v141, v141, v205, s61
        v_add3_u32 v142, v142, v206, s61
        v_add3_u32 v143, v143, v207, s61
        v_perm_b32 v136, v137, v136, s60
        v_perm_b32 v137, v139, v138, s60
        v_perm_b32 v138, v141, v140, s60
        v_perm_b32 v139, v143, v142, s60
        ds_store_b128 v4, v[136:139] offset:0
        v_maximum3_f32 v208, |v144|, |v145|, |v146|
        v_maximum3_f32 v209, |v147|, |v148|, |v149|
        v_maximum3_f32 v210, |v150|, |v151|, v232
        v_maximum3_f32 v232, v208, v209, v210
        v_bfe_u32 v208, v144, 16, 1
        v_bfe_u32 v209, v145, 16, 1
        v_bfe_u32 v210, v146, 16, 1
        v_bfe_u32 v211, v147, 16, 1
        v_bfe_u32 v212, v148, 16, 1
        v_bfe_u32 v213, v149, 16, 1
        v_bfe_u32 v214, v150, 16, 1
        v_bfe_u32 v215, v151, 16, 1
        v_add3_u32 v144, v144, v208, s61
        v_add3_u32 v145, v145, v209, s61
        v_add3_u32 v146, v146, v210, s61
        v_add3_u32 v147, v147, v211, s61
        v_add3_u32 v148, v148, v212, s61
        v_add3_u32 v149, v149, v213, s61
        v_add3_u32 v150, v150, v214, s61
        v_add3_u32 v151, v151, v215, s61
        v_perm_b32 v144, v145, v144, s60
        v_perm_b32 v145, v147, v146, s60
        v_perm_b32 v146, v149, v148, s60
        v_perm_b32 v147, v151, v150, s60
        ds_store_b128 v4, v[144:147] offset:512
        v_maximum3_f32 v216, |v152|, |v153|, |v154|
        v_maximum3_f32 v217, |v155|, |v156|, |v157|
        v_maximum3_f32 v218, |v158|, |v159|, v233
        v_maximum3_f32 v233, v216, v217, v218
        v_bfe_u32 v216, v152, 16, 1
        v_bfe_u32 v217, v153, 16, 1
        v_bfe_u32 v218, v154, 16, 1
        v_bfe_u32 v219, v155, 16, 1
        v_bfe_u32 v220, v156, 16, 1
        v_bfe_u32 v221, v157, 16, 1
        v_bfe_u32 v222, v158, 16, 1
        v_bfe_u32 v223, v159, 16, 1
        v_add3_u32 v152, v152, v216, s61
        v_add3_u32 v153, v153, v217, s61
        v_add3_u32 v154, v154, v218, s61
        v_add3_u32 v155, v155, v219, s61
        v_add3_u32 v156, v156, v220, s61
        v_add3_u32 v157, v157, v221, s61
        v_add3_u32 v158, v158, v222, s61
        v_add3_u32 v159, v159, v223, s61
        v_perm_b32 v152, v153, v152, s60
        v_perm_b32 v153, v155, v154, s60
        v_perm_b32 v154, v157, v156, s60
        v_perm_b32 v155, v159, v158, s60
        ds_store_b128 v4, v[152:155] offset:4096
        v_maximum3_f32 v224, |v160|, |v161|, |v162|
        v_maximum3_f32 v225, |v163|, |v164|, |v165|
        v_maximum3_f32 v226, |v166|, |v167|, v233
        v_maximum3_f32 v233, v224, v225, v226
        v_bfe_u32 v224, v160, 16, 1
        v_bfe_u32 v225, v161, 16, 1
        v_bfe_u32 v226, v162, 16, 1
        v_bfe_u32 v227, v163, 16, 1
        v_bfe_u32 v228, v164, 16, 1
        v_bfe_u32 v229, v165, 16, 1
        v_bfe_u32 v230, v166, 16, 1
        v_bfe_u32 v231, v167, 16, 1
        v_add3_u32 v160, v160, v224, s61
        v_add3_u32 v161, v161, v225, s61
        v_add3_u32 v162, v162, v226, s61
        v_add3_u32 v163, v163, v227, s61
        v_add3_u32 v164, v164, v228, s61
        v_add3_u32 v165, v165, v229, s61
        v_add3_u32 v166, v166, v230, s61
        v_add3_u32 v167, v167, v231, s61
        v_perm_b32 v160, v161, v160, s60
        v_perm_b32 v161, v163, v162, s60
        v_perm_b32 v162, v165, v164, s60
        v_perm_b32 v163, v167, v166, s60
        ds_store_b128 v4, v[160:163] offset:4608
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
        s_sub_u32 s24, s24, 1
        s_cmp_eq_u32 s24, 0
        s_cbranch_scc0 .Lturn
        // a one in the fault word of a token row with a value that BF16 does not hold
        s_lshl_b32 s23, s46, 4
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 0
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s23, v6
        v_min_u32 v4, s22, v4
        v_lshlrev_b32 v4, 2, v4
        v_mov_b32 v5, 1
        v_cmpx_ngt_f32 s62, v232
        global_store_dword v4, v5, s[48:49]
        s_mov_b32 exec_lo, -1
        s_lshl_b32 s23, s46, 4
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, 64
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s23, v6
        v_min_u32 v4, s22, v4
        v_lshlrev_b32 v4, 2, v4
        v_mov_b32 v5, 1
        v_cmpx_ngt_f32 s62, v233
        global_store_dword v4, v5, s[48:49]
        s_mov_b32 exec_lo, -1
        // v5 the lane's place in its token's row, v4 the token
        s_wait_loadcnt 0
        v_lshlrev_b32 v4, 3, v7
        v_mul_u32_u24 v5, s15, v4
        v_lshl_add_u32 v5, v6, 2, v5
        v_maximum3_f32 v136, |v8|, |v9|, |v10|
        v_maximum3_f32 v137, |v11|, |v12|, |v13|
        v_maximum3_f32 v138, |v14|, |v15|, |v16|
        v_maximum3_f32 v139, |v17|, |v18|, |v19|
        v_maximum3_f32 v140, |v20|, |v21|, |v22|
        v_maximum3_f32 v136, v136, v137, v138
        v_maximum3_f32 v139, v139, v140, |v23|
        v_maximum_f32 v136, v136, v139
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v136
        s_cbranch_vccz .Lfinite0
        v_add_nc_u32 v136, 0, v4
        v_maximum_f32 v137, |v8|, |v16|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 1, v4
        v_maximum_f32 v137, |v9|, |v17|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 2, v4
        v_maximum_f32 v137, |v10|, |v18|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 3, v4
        v_maximum_f32 v137, |v11|, |v19|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 4, v4
        v_maximum_f32 v137, |v12|, |v20|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 5, v4
        v_maximum_f32 v137, |v13|, |v21|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 6, v4
        v_maximum_f32 v137, |v14|, |v22|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 7, v4
        v_maximum_f32 v137, |v15|, |v23|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
.Lfinite0:
        v_mov_b32 v136, 0
        v_maximum_f32 v8, v8, v136
        v_mul_f32 v137, 0x3d800000, v8
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        v_cndmask_b32 v8, v143, v139, vcc_lo
        v_mul_f32 v8, 0x41800000, v8
        v_mul_f32 v8, v8, v8
        v_mov_b32 v136, 0
        v_maximum_f32 v9, v9, v136
        v_mul_f32 v137, 0x3d800000, v9
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v143, v139, vcc_lo
        v_mul_f32 v9, 0x41800000, v9
        v_mul_f32 v9, v9, v9
        v_mov_b32 v136, 0
        v_maximum_f32 v10, v10, v136
        v_mul_f32 v137, 0x3d800000, v10
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, v143, v139, vcc_lo
        v_mul_f32 v10, 0x41800000, v10
        v_mul_f32 v10, v10, v10
        v_mov_b32 v136, 0
        v_maximum_f32 v11, v11, v136
        v_mul_f32 v137, 0x3d800000, v11
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v11, v143, v139, vcc_lo
        v_mul_f32 v11, 0x41800000, v11
        v_mul_f32 v11, v11, v11
        v_mov_b32 v136, 0
        v_maximum_f32 v12, v12, v136
        v_mul_f32 v137, 0x3d800000, v12
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, v143, v139, vcc_lo
        v_mul_f32 v12, 0x41800000, v12
        v_mul_f32 v12, v12, v12
        v_mov_b32 v136, 0
        v_maximum_f32 v13, v13, v136
        v_mul_f32 v137, 0x3d800000, v13
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v13, v143, v139, vcc_lo
        v_mul_f32 v13, 0x41800000, v13
        v_mul_f32 v13, v13, v13
        v_mov_b32 v136, 0
        v_maximum_f32 v14, v14, v136
        v_mul_f32 v137, 0x3d800000, v14
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v14, v143, v139, vcc_lo
        v_mul_f32 v14, 0x41800000, v14
        v_mul_f32 v14, v14, v14
        v_mov_b32 v136, 0
        v_maximum_f32 v15, v15, v136
        v_mul_f32 v137, 0x3d800000, v15
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v15, v143, v139, vcc_lo
        v_mul_f32 v15, 0x41800000, v15
        v_mul_f32 v15, v15, v15
        v_mov_b32 v136, 0
        v_maximum_f32 v16, v16, v136
        v_mul_f32 v137, 0x3d800000, v16
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v16, v143, v139, vcc_lo
        v_mul_f32 v16, 0x41800000, v16
        v_mul_f32 v16, v16, v16
        v_mov_b32 v136, 0
        v_maximum_f32 v17, v17, v136
        v_mul_f32 v137, 0x3d800000, v17
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v143, v139, vcc_lo
        v_mul_f32 v17, 0x41800000, v17
        v_mul_f32 v17, v17, v17
        v_mov_b32 v136, 0
        v_maximum_f32 v18, v18, v136
        v_mul_f32 v137, 0x3d800000, v18
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v18, v143, v139, vcc_lo
        v_mul_f32 v18, 0x41800000, v18
        v_mul_f32 v18, v18, v18
        v_mov_b32 v136, 0
        v_maximum_f32 v19, v19, v136
        v_mul_f32 v137, 0x3d800000, v19
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v143, v139, vcc_lo
        v_mul_f32 v19, 0x41800000, v19
        v_mul_f32 v19, v19, v19
        v_mov_b32 v136, 0
        v_maximum_f32 v20, v20, v136
        v_mul_f32 v137, 0x3d800000, v20
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v143, v139, vcc_lo
        v_mul_f32 v20, 0x41800000, v20
        v_mul_f32 v20, v20, v20
        v_mov_b32 v136, 0
        v_maximum_f32 v21, v21, v136
        v_mul_f32 v137, 0x3d800000, v21
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v21, v143, v139, vcc_lo
        v_mul_f32 v21, 0x41800000, v21
        v_mul_f32 v21, v21, v21
        v_mov_b32 v136, 0
        v_maximum_f32 v22, v22, v136
        v_mul_f32 v137, 0x3d800000, v22
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v143, v139, vcc_lo
        v_mul_f32 v22, 0x41800000, v22
        v_mul_f32 v22, v22, v22
        v_mov_b32 v136, 0
        v_maximum_f32 v23, v23, v136
        v_mul_f32 v137, 0x3d800000, v23
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, v143, v139, vcc_lo
        v_mul_f32 v23, 0x41800000, v23
        v_mul_f32 v23, v23, v23
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v8, s[8:9] offset:0
        global_store_dword v5, v16, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v9, s[8:9] offset:0
        global_store_dword v5, v17, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v10, s[8:9] offset:0
        global_store_dword v5, v18, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v11, s[8:9] offset:0
        global_store_dword v5, v19, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v12, s[8:9] offset:0
        global_store_dword v5, v20, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v13, s[8:9] offset:0
        global_store_dword v5, v21, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v14, s[8:9] offset:0
        global_store_dword v5, v22, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v15, s[8:9] offset:0
        global_store_dword v5, v23, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s20, 16
        s_cbranch_scc1 .Ldone
        s_mul_i32 s22, s15, 9
        v_add_nc_u32 v4, 9, v4
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s22, v5
        v_maximum3_f32 v136, |v24|, |v25|, |v26|
        v_maximum3_f32 v137, |v27|, |v28|, |v29|
        v_maximum3_f32 v138, |v30|, |v31|, |v32|
        v_maximum3_f32 v139, |v33|, |v34|, |v35|
        v_maximum3_f32 v140, |v36|, |v37|, |v38|
        v_maximum3_f32 v136, v136, v137, v138
        v_maximum3_f32 v139, v139, v140, |v39|
        v_maximum_f32 v136, v136, v139
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v136
        s_cbranch_vccz .Lfinite1
        v_add_nc_u32 v136, 0, v4
        v_maximum_f32 v137, |v24|, |v32|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 1, v4
        v_maximum_f32 v137, |v25|, |v33|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 2, v4
        v_maximum_f32 v137, |v26|, |v34|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 3, v4
        v_maximum_f32 v137, |v27|, |v35|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 4, v4
        v_maximum_f32 v137, |v28|, |v36|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 5, v4
        v_maximum_f32 v137, |v29|, |v37|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 6, v4
        v_maximum_f32 v137, |v30|, |v38|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 7, v4
        v_maximum_f32 v137, |v31|, |v39|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
.Lfinite1:
        v_mov_b32 v136, 0
        v_maximum_f32 v24, v24, v136
        v_mul_f32 v137, 0x3d800000, v24
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v24, v143, v139, vcc_lo
        v_mul_f32 v24, 0x41800000, v24
        v_mul_f32 v24, v24, v24
        v_mov_b32 v136, 0
        v_maximum_f32 v25, v25, v136
        v_mul_f32 v137, 0x3d800000, v25
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, v143, v139, vcc_lo
        v_mul_f32 v25, 0x41800000, v25
        v_mul_f32 v25, v25, v25
        v_mov_b32 v136, 0
        v_maximum_f32 v26, v26, v136
        v_mul_f32 v137, 0x3d800000, v26
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v26, v143, v139, vcc_lo
        v_mul_f32 v26, 0x41800000, v26
        v_mul_f32 v26, v26, v26
        v_mov_b32 v136, 0
        v_maximum_f32 v27, v27, v136
        v_mul_f32 v137, 0x3d800000, v27
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v27, v143, v139, vcc_lo
        v_mul_f32 v27, 0x41800000, v27
        v_mul_f32 v27, v27, v27
        v_mov_b32 v136, 0
        v_maximum_f32 v28, v28, v136
        v_mul_f32 v137, 0x3d800000, v28
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v28, v143, v139, vcc_lo
        v_mul_f32 v28, 0x41800000, v28
        v_mul_f32 v28, v28, v28
        v_mov_b32 v136, 0
        v_maximum_f32 v29, v29, v136
        v_mul_f32 v137, 0x3d800000, v29
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v29, v143, v139, vcc_lo
        v_mul_f32 v29, 0x41800000, v29
        v_mul_f32 v29, v29, v29
        v_mov_b32 v136, 0
        v_maximum_f32 v30, v30, v136
        v_mul_f32 v137, 0x3d800000, v30
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v30, v143, v139, vcc_lo
        v_mul_f32 v30, 0x41800000, v30
        v_mul_f32 v30, v30, v30
        v_mov_b32 v136, 0
        v_maximum_f32 v31, v31, v136
        v_mul_f32 v137, 0x3d800000, v31
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v143, v139, vcc_lo
        v_mul_f32 v31, 0x41800000, v31
        v_mul_f32 v31, v31, v31
        v_mov_b32 v136, 0
        v_maximum_f32 v32, v32, v136
        v_mul_f32 v137, 0x3d800000, v32
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v143, v139, vcc_lo
        v_mul_f32 v32, 0x41800000, v32
        v_mul_f32 v32, v32, v32
        v_mov_b32 v136, 0
        v_maximum_f32 v33, v33, v136
        v_mul_f32 v137, 0x3d800000, v33
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v33, v143, v139, vcc_lo
        v_mul_f32 v33, 0x41800000, v33
        v_mul_f32 v33, v33, v33
        v_mov_b32 v136, 0
        v_maximum_f32 v34, v34, v136
        v_mul_f32 v137, 0x3d800000, v34
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v34, v143, v139, vcc_lo
        v_mul_f32 v34, 0x41800000, v34
        v_mul_f32 v34, v34, v34
        v_mov_b32 v136, 0
        v_maximum_f32 v35, v35, v136
        v_mul_f32 v137, 0x3d800000, v35
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v35, v143, v139, vcc_lo
        v_mul_f32 v35, 0x41800000, v35
        v_mul_f32 v35, v35, v35
        v_mov_b32 v136, 0
        v_maximum_f32 v36, v36, v136
        v_mul_f32 v137, 0x3d800000, v36
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v143, v139, vcc_lo
        v_mul_f32 v36, 0x41800000, v36
        v_mul_f32 v36, v36, v36
        v_mov_b32 v136, 0
        v_maximum_f32 v37, v37, v136
        v_mul_f32 v137, 0x3d800000, v37
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v37, v143, v139, vcc_lo
        v_mul_f32 v37, 0x41800000, v37
        v_mul_f32 v37, v37, v37
        v_mov_b32 v136, 0
        v_maximum_f32 v38, v38, v136
        v_mul_f32 v137, 0x3d800000, v38
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v143, v139, vcc_lo
        v_mul_f32 v38, 0x41800000, v38
        v_mul_f32 v38, v38, v38
        v_mov_b32 v136, 0
        v_maximum_f32 v39, v39, v136
        v_mul_f32 v137, 0x3d800000, v39
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, v143, v139, vcc_lo
        v_mul_f32 v39, 0x41800000, v39
        v_mul_f32 v39, v39, v39
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v24, s[8:9] offset:0
        global_store_dword v5, v32, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v25, s[8:9] offset:0
        global_store_dword v5, v33, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v26, s[8:9] offset:0
        global_store_dword v5, v34, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v27, s[8:9] offset:0
        global_store_dword v5, v35, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v28, s[8:9] offset:0
        global_store_dword v5, v36, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v29, s[8:9] offset:0
        global_store_dword v5, v37, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v30, s[8:9] offset:0
        global_store_dword v5, v38, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v31, s[8:9] offset:0
        global_store_dword v5, v39, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s20, 32
        s_cbranch_scc1 .Ldone
        s_mul_i32 s22, s15, 9
        v_add_nc_u32 v4, 9, v4
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s22, v5
        v_maximum3_f32 v136, |v40|, |v41|, |v42|
        v_maximum3_f32 v137, |v43|, |v44|, |v45|
        v_maximum3_f32 v138, |v46|, |v47|, |v48|
        v_maximum3_f32 v139, |v49|, |v50|, |v51|
        v_maximum3_f32 v140, |v52|, |v53|, |v54|
        v_maximum3_f32 v136, v136, v137, v138
        v_maximum3_f32 v139, v139, v140, |v55|
        v_maximum_f32 v136, v136, v139
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v136
        s_cbranch_vccz .Lfinite2
        v_add_nc_u32 v136, 0, v4
        v_maximum_f32 v137, |v40|, |v48|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 1, v4
        v_maximum_f32 v137, |v41|, |v49|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 2, v4
        v_maximum_f32 v137, |v42|, |v50|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 3, v4
        v_maximum_f32 v137, |v43|, |v51|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 4, v4
        v_maximum_f32 v137, |v44|, |v52|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 5, v4
        v_maximum_f32 v137, |v45|, |v53|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 6, v4
        v_maximum_f32 v137, |v46|, |v54|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 7, v4
        v_maximum_f32 v137, |v47|, |v55|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
.Lfinite2:
        v_mov_b32 v136, 0
        v_maximum_f32 v40, v40, v136
        v_mul_f32 v137, 0x3d800000, v40
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v40, v143, v139, vcc_lo
        v_mul_f32 v40, 0x41800000, v40
        v_mul_f32 v40, v40, v40
        v_mov_b32 v136, 0
        v_maximum_f32 v41, v41, v136
        v_mul_f32 v137, 0x3d800000, v41
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v41, v143, v139, vcc_lo
        v_mul_f32 v41, 0x41800000, v41
        v_mul_f32 v41, v41, v41
        v_mov_b32 v136, 0
        v_maximum_f32 v42, v42, v136
        v_mul_f32 v137, 0x3d800000, v42
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v42, v143, v139, vcc_lo
        v_mul_f32 v42, 0x41800000, v42
        v_mul_f32 v42, v42, v42
        v_mov_b32 v136, 0
        v_maximum_f32 v43, v43, v136
        v_mul_f32 v137, 0x3d800000, v43
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v143, v139, vcc_lo
        v_mul_f32 v43, 0x41800000, v43
        v_mul_f32 v43, v43, v43
        v_mov_b32 v136, 0
        v_maximum_f32 v44, v44, v136
        v_mul_f32 v137, 0x3d800000, v44
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v44, v143, v139, vcc_lo
        v_mul_f32 v44, 0x41800000, v44
        v_mul_f32 v44, v44, v44
        v_mov_b32 v136, 0
        v_maximum_f32 v45, v45, v136
        v_mul_f32 v137, 0x3d800000, v45
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, v143, v139, vcc_lo
        v_mul_f32 v45, 0x41800000, v45
        v_mul_f32 v45, v45, v45
        v_mov_b32 v136, 0
        v_maximum_f32 v46, v46, v136
        v_mul_f32 v137, 0x3d800000, v46
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v143, v139, vcc_lo
        v_mul_f32 v46, 0x41800000, v46
        v_mul_f32 v46, v46, v46
        v_mov_b32 v136, 0
        v_maximum_f32 v47, v47, v136
        v_mul_f32 v137, 0x3d800000, v47
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, v143, v139, vcc_lo
        v_mul_f32 v47, 0x41800000, v47
        v_mul_f32 v47, v47, v47
        v_mov_b32 v136, 0
        v_maximum_f32 v48, v48, v136
        v_mul_f32 v137, 0x3d800000, v48
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v48, v143, v139, vcc_lo
        v_mul_f32 v48, 0x41800000, v48
        v_mul_f32 v48, v48, v48
        v_mov_b32 v136, 0
        v_maximum_f32 v49, v49, v136
        v_mul_f32 v137, 0x3d800000, v49
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v49, v143, v139, vcc_lo
        v_mul_f32 v49, 0x41800000, v49
        v_mul_f32 v49, v49, v49
        v_mov_b32 v136, 0
        v_maximum_f32 v50, v50, v136
        v_mul_f32 v137, 0x3d800000, v50
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v50, v143, v139, vcc_lo
        v_mul_f32 v50, 0x41800000, v50
        v_mul_f32 v50, v50, v50
        v_mov_b32 v136, 0
        v_maximum_f32 v51, v51, v136
        v_mul_f32 v137, 0x3d800000, v51
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v51, v143, v139, vcc_lo
        v_mul_f32 v51, 0x41800000, v51
        v_mul_f32 v51, v51, v51
        v_mov_b32 v136, 0
        v_maximum_f32 v52, v52, v136
        v_mul_f32 v137, 0x3d800000, v52
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v52, v143, v139, vcc_lo
        v_mul_f32 v52, 0x41800000, v52
        v_mul_f32 v52, v52, v52
        v_mov_b32 v136, 0
        v_maximum_f32 v53, v53, v136
        v_mul_f32 v137, 0x3d800000, v53
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v53, v143, v139, vcc_lo
        v_mul_f32 v53, 0x41800000, v53
        v_mul_f32 v53, v53, v53
        v_mov_b32 v136, 0
        v_maximum_f32 v54, v54, v136
        v_mul_f32 v137, 0x3d800000, v54
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v54, v143, v139, vcc_lo
        v_mul_f32 v54, 0x41800000, v54
        v_mul_f32 v54, v54, v54
        v_mov_b32 v136, 0
        v_maximum_f32 v55, v55, v136
        v_mul_f32 v137, 0x3d800000, v55
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v55, v143, v139, vcc_lo
        v_mul_f32 v55, 0x41800000, v55
        v_mul_f32 v55, v55, v55
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v40, s[8:9] offset:0
        global_store_dword v5, v48, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v41, s[8:9] offset:0
        global_store_dword v5, v49, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v42, s[8:9] offset:0
        global_store_dword v5, v50, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v43, s[8:9] offset:0
        global_store_dword v5, v51, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v44, s[8:9] offset:0
        global_store_dword v5, v52, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v45, s[8:9] offset:0
        global_store_dword v5, v53, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v46, s[8:9] offset:0
        global_store_dword v5, v54, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v47, s[8:9] offset:0
        global_store_dword v5, v55, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s20, 48
        s_cbranch_scc1 .Ldone
        s_mul_i32 s22, s15, 9
        v_add_nc_u32 v4, 9, v4
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s22, v5
        v_maximum3_f32 v136, |v56|, |v57|, |v58|
        v_maximum3_f32 v137, |v59|, |v60|, |v61|
        v_maximum3_f32 v138, |v62|, |v63|, |v64|
        v_maximum3_f32 v139, |v65|, |v66|, |v67|
        v_maximum3_f32 v140, |v68|, |v69|, |v70|
        v_maximum3_f32 v136, v136, v137, v138
        v_maximum3_f32 v139, v139, v140, |v71|
        v_maximum_f32 v136, v136, v139
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v136
        s_cbranch_vccz .Lfinite3
        v_add_nc_u32 v136, 0, v4
        v_maximum_f32 v137, |v56|, |v64|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 1, v4
        v_maximum_f32 v137, |v57|, |v65|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 2, v4
        v_maximum_f32 v137, |v58|, |v66|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 3, v4
        v_maximum_f32 v137, |v59|, |v67|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 4, v4
        v_maximum_f32 v137, |v60|, |v68|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 5, v4
        v_maximum_f32 v137, |v61|, |v69|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 6, v4
        v_maximum_f32 v137, |v62|, |v70|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 7, v4
        v_maximum_f32 v137, |v63|, |v71|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
.Lfinite3:
        v_mov_b32 v136, 0
        v_maximum_f32 v56, v56, v136
        v_mul_f32 v137, 0x3d800000, v56
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v56, v143, v139, vcc_lo
        v_mul_f32 v56, 0x41800000, v56
        v_mul_f32 v56, v56, v56
        v_mov_b32 v136, 0
        v_maximum_f32 v57, v57, v136
        v_mul_f32 v137, 0x3d800000, v57
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v57, v143, v139, vcc_lo
        v_mul_f32 v57, 0x41800000, v57
        v_mul_f32 v57, v57, v57
        v_mov_b32 v136, 0
        v_maximum_f32 v58, v58, v136
        v_mul_f32 v137, 0x3d800000, v58
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v58, v143, v139, vcc_lo
        v_mul_f32 v58, 0x41800000, v58
        v_mul_f32 v58, v58, v58
        v_mov_b32 v136, 0
        v_maximum_f32 v59, v59, v136
        v_mul_f32 v137, 0x3d800000, v59
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, v143, v139, vcc_lo
        v_mul_f32 v59, 0x41800000, v59
        v_mul_f32 v59, v59, v59
        v_mov_b32 v136, 0
        v_maximum_f32 v60, v60, v136
        v_mul_f32 v137, 0x3d800000, v60
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v60, v143, v139, vcc_lo
        v_mul_f32 v60, 0x41800000, v60
        v_mul_f32 v60, v60, v60
        v_mov_b32 v136, 0
        v_maximum_f32 v61, v61, v136
        v_mul_f32 v137, 0x3d800000, v61
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v61, v143, v139, vcc_lo
        v_mul_f32 v61, 0x41800000, v61
        v_mul_f32 v61, v61, v61
        v_mov_b32 v136, 0
        v_maximum_f32 v62, v62, v136
        v_mul_f32 v137, 0x3d800000, v62
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v62, v143, v139, vcc_lo
        v_mul_f32 v62, 0x41800000, v62
        v_mul_f32 v62, v62, v62
        v_mov_b32 v136, 0
        v_maximum_f32 v63, v63, v136
        v_mul_f32 v137, 0x3d800000, v63
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v63, v143, v139, vcc_lo
        v_mul_f32 v63, 0x41800000, v63
        v_mul_f32 v63, v63, v63
        v_mov_b32 v136, 0
        v_maximum_f32 v64, v64, v136
        v_mul_f32 v137, 0x3d800000, v64
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v64, v143, v139, vcc_lo
        v_mul_f32 v64, 0x41800000, v64
        v_mul_f32 v64, v64, v64
        v_mov_b32 v136, 0
        v_maximum_f32 v65, v65, v136
        v_mul_f32 v137, 0x3d800000, v65
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v65, v143, v139, vcc_lo
        v_mul_f32 v65, 0x41800000, v65
        v_mul_f32 v65, v65, v65
        v_mov_b32 v136, 0
        v_maximum_f32 v66, v66, v136
        v_mul_f32 v137, 0x3d800000, v66
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v143, v139, vcc_lo
        v_mul_f32 v66, 0x41800000, v66
        v_mul_f32 v66, v66, v66
        v_mov_b32 v136, 0
        v_maximum_f32 v67, v67, v136
        v_mul_f32 v137, 0x3d800000, v67
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, v143, v139, vcc_lo
        v_mul_f32 v67, 0x41800000, v67
        v_mul_f32 v67, v67, v67
        v_mov_b32 v136, 0
        v_maximum_f32 v68, v68, v136
        v_mul_f32 v137, 0x3d800000, v68
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v68, v143, v139, vcc_lo
        v_mul_f32 v68, 0x41800000, v68
        v_mul_f32 v68, v68, v68
        v_mov_b32 v136, 0
        v_maximum_f32 v69, v69, v136
        v_mul_f32 v137, 0x3d800000, v69
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v69, v143, v139, vcc_lo
        v_mul_f32 v69, 0x41800000, v69
        v_mul_f32 v69, v69, v69
        v_mov_b32 v136, 0
        v_maximum_f32 v70, v70, v136
        v_mul_f32 v137, 0x3d800000, v70
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v70, v143, v139, vcc_lo
        v_mul_f32 v70, 0x41800000, v70
        v_mul_f32 v70, v70, v70
        v_mov_b32 v136, 0
        v_maximum_f32 v71, v71, v136
        v_mul_f32 v137, 0x3d800000, v71
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, v143, v139, vcc_lo
        v_mul_f32 v71, 0x41800000, v71
        v_mul_f32 v71, v71, v71
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v56, s[8:9] offset:0
        global_store_dword v5, v64, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v57, s[8:9] offset:0
        global_store_dword v5, v65, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v58, s[8:9] offset:0
        global_store_dword v5, v66, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v59, s[8:9] offset:0
        global_store_dword v5, v67, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v60, s[8:9] offset:0
        global_store_dword v5, v68, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v61, s[8:9] offset:0
        global_store_dword v5, v69, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v62, s[8:9] offset:0
        global_store_dword v5, v70, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v63, s[8:9] offset:0
        global_store_dword v5, v71, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s20, 64
        s_cbranch_scc1 .Ldone
        s_mul_i32 s22, s15, 9
        v_add_nc_u32 v4, 9, v4
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s22, v5
        v_maximum3_f32 v136, |v72|, |v73|, |v74|
        v_maximum3_f32 v137, |v75|, |v76|, |v77|
        v_maximum3_f32 v138, |v78|, |v79|, |v80|
        v_maximum3_f32 v139, |v81|, |v82|, |v83|
        v_maximum3_f32 v140, |v84|, |v85|, |v86|
        v_maximum3_f32 v136, v136, v137, v138
        v_maximum3_f32 v139, v139, v140, |v87|
        v_maximum_f32 v136, v136, v139
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v136
        s_cbranch_vccz .Lfinite4
        v_add_nc_u32 v136, 0, v4
        v_maximum_f32 v137, |v72|, |v80|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 1, v4
        v_maximum_f32 v137, |v73|, |v81|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 2, v4
        v_maximum_f32 v137, |v74|, |v82|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 3, v4
        v_maximum_f32 v137, |v75|, |v83|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 4, v4
        v_maximum_f32 v137, |v76|, |v84|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 5, v4
        v_maximum_f32 v137, |v77|, |v85|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 6, v4
        v_maximum_f32 v137, |v78|, |v86|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 7, v4
        v_maximum_f32 v137, |v79|, |v87|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
.Lfinite4:
        v_mov_b32 v136, 0
        v_maximum_f32 v72, v72, v136
        v_mul_f32 v137, 0x3d800000, v72
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v72, v143, v139, vcc_lo
        v_mul_f32 v72, 0x41800000, v72
        v_mul_f32 v72, v72, v72
        v_mov_b32 v136, 0
        v_maximum_f32 v73, v73, v136
        v_mul_f32 v137, 0x3d800000, v73
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v73, v143, v139, vcc_lo
        v_mul_f32 v73, 0x41800000, v73
        v_mul_f32 v73, v73, v73
        v_mov_b32 v136, 0
        v_maximum_f32 v74, v74, v136
        v_mul_f32 v137, 0x3d800000, v74
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v143, v139, vcc_lo
        v_mul_f32 v74, 0x41800000, v74
        v_mul_f32 v74, v74, v74
        v_mov_b32 v136, 0
        v_maximum_f32 v75, v75, v136
        v_mul_f32 v137, 0x3d800000, v75
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, v143, v139, vcc_lo
        v_mul_f32 v75, 0x41800000, v75
        v_mul_f32 v75, v75, v75
        v_mov_b32 v136, 0
        v_maximum_f32 v76, v76, v136
        v_mul_f32 v137, 0x3d800000, v76
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v76, v143, v139, vcc_lo
        v_mul_f32 v76, 0x41800000, v76
        v_mul_f32 v76, v76, v76
        v_mov_b32 v136, 0
        v_maximum_f32 v77, v77, v136
        v_mul_f32 v137, 0x3d800000, v77
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v77, v143, v139, vcc_lo
        v_mul_f32 v77, 0x41800000, v77
        v_mul_f32 v77, v77, v77
        v_mov_b32 v136, 0
        v_maximum_f32 v78, v78, v136
        v_mul_f32 v137, 0x3d800000, v78
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v78, v143, v139, vcc_lo
        v_mul_f32 v78, 0x41800000, v78
        v_mul_f32 v78, v78, v78
        v_mov_b32 v136, 0
        v_maximum_f32 v79, v79, v136
        v_mul_f32 v137, 0x3d800000, v79
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, v143, v139, vcc_lo
        v_mul_f32 v79, 0x41800000, v79
        v_mul_f32 v79, v79, v79
        v_mov_b32 v136, 0
        v_maximum_f32 v80, v80, v136
        v_mul_f32 v137, 0x3d800000, v80
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v80, v143, v139, vcc_lo
        v_mul_f32 v80, 0x41800000, v80
        v_mul_f32 v80, v80, v80
        v_mov_b32 v136, 0
        v_maximum_f32 v81, v81, v136
        v_mul_f32 v137, 0x3d800000, v81
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v81, v143, v139, vcc_lo
        v_mul_f32 v81, 0x41800000, v81
        v_mul_f32 v81, v81, v81
        v_mov_b32 v136, 0
        v_maximum_f32 v82, v82, v136
        v_mul_f32 v137, 0x3d800000, v82
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v82, v143, v139, vcc_lo
        v_mul_f32 v82, 0x41800000, v82
        v_mul_f32 v82, v82, v82
        v_mov_b32 v136, 0
        v_maximum_f32 v83, v83, v136
        v_mul_f32 v137, 0x3d800000, v83
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v83, v143, v139, vcc_lo
        v_mul_f32 v83, 0x41800000, v83
        v_mul_f32 v83, v83, v83
        v_mov_b32 v136, 0
        v_maximum_f32 v84, v84, v136
        v_mul_f32 v137, 0x3d800000, v84
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v84, v143, v139, vcc_lo
        v_mul_f32 v84, 0x41800000, v84
        v_mul_f32 v84, v84, v84
        v_mov_b32 v136, 0
        v_maximum_f32 v85, v85, v136
        v_mul_f32 v137, 0x3d800000, v85
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v85, v143, v139, vcc_lo
        v_mul_f32 v85, 0x41800000, v85
        v_mul_f32 v85, v85, v85
        v_mov_b32 v136, 0
        v_maximum_f32 v86, v86, v136
        v_mul_f32 v137, 0x3d800000, v86
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v86, v143, v139, vcc_lo
        v_mul_f32 v86, 0x41800000, v86
        v_mul_f32 v86, v86, v86
        v_mov_b32 v136, 0
        v_maximum_f32 v87, v87, v136
        v_mul_f32 v137, 0x3d800000, v87
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v87, v143, v139, vcc_lo
        v_mul_f32 v87, 0x41800000, v87
        v_mul_f32 v87, v87, v87
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v72, s[8:9] offset:0
        global_store_dword v5, v80, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v73, s[8:9] offset:0
        global_store_dword v5, v81, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v74, s[8:9] offset:0
        global_store_dword v5, v82, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v75, s[8:9] offset:0
        global_store_dword v5, v83, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v76, s[8:9] offset:0
        global_store_dword v5, v84, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v77, s[8:9] offset:0
        global_store_dword v5, v85, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v78, s[8:9] offset:0
        global_store_dword v5, v86, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v79, s[8:9] offset:0
        global_store_dword v5, v87, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s20, 80
        s_cbranch_scc1 .Ldone
        s_mul_i32 s22, s15, 9
        v_add_nc_u32 v4, 9, v4
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s22, v5
        v_maximum3_f32 v136, |v88|, |v89|, |v90|
        v_maximum3_f32 v137, |v91|, |v92|, |v93|
        v_maximum3_f32 v138, |v94|, |v95|, |v96|
        v_maximum3_f32 v139, |v97|, |v98|, |v99|
        v_maximum3_f32 v140, |v100|, |v101|, |v102|
        v_maximum3_f32 v136, v136, v137, v138
        v_maximum3_f32 v139, v139, v140, |v103|
        v_maximum_f32 v136, v136, v139
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v136
        s_cbranch_vccz .Lfinite5
        v_add_nc_u32 v136, 0, v4
        v_maximum_f32 v137, |v88|, |v96|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 1, v4
        v_maximum_f32 v137, |v89|, |v97|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 2, v4
        v_maximum_f32 v137, |v90|, |v98|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 3, v4
        v_maximum_f32 v137, |v91|, |v99|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 4, v4
        v_maximum_f32 v137, |v92|, |v100|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 5, v4
        v_maximum_f32 v137, |v93|, |v101|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 6, v4
        v_maximum_f32 v137, |v94|, |v102|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 7, v4
        v_maximum_f32 v137, |v95|, |v103|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
.Lfinite5:
        v_mov_b32 v136, 0
        v_maximum_f32 v88, v88, v136
        v_mul_f32 v137, 0x3d800000, v88
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v88, v143, v139, vcc_lo
        v_mul_f32 v88, 0x41800000, v88
        v_mul_f32 v88, v88, v88
        v_mov_b32 v136, 0
        v_maximum_f32 v89, v89, v136
        v_mul_f32 v137, 0x3d800000, v89
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v89, v143, v139, vcc_lo
        v_mul_f32 v89, 0x41800000, v89
        v_mul_f32 v89, v89, v89
        v_mov_b32 v136, 0
        v_maximum_f32 v90, v90, v136
        v_mul_f32 v137, 0x3d800000, v90
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v90, v143, v139, vcc_lo
        v_mul_f32 v90, 0x41800000, v90
        v_mul_f32 v90, v90, v90
        v_mov_b32 v136, 0
        v_maximum_f32 v91, v91, v136
        v_mul_f32 v137, 0x3d800000, v91
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v91, v143, v139, vcc_lo
        v_mul_f32 v91, 0x41800000, v91
        v_mul_f32 v91, v91, v91
        v_mov_b32 v136, 0
        v_maximum_f32 v92, v92, v136
        v_mul_f32 v137, 0x3d800000, v92
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v92, v143, v139, vcc_lo
        v_mul_f32 v92, 0x41800000, v92
        v_mul_f32 v92, v92, v92
        v_mov_b32 v136, 0
        v_maximum_f32 v93, v93, v136
        v_mul_f32 v137, 0x3d800000, v93
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v93, v143, v139, vcc_lo
        v_mul_f32 v93, 0x41800000, v93
        v_mul_f32 v93, v93, v93
        v_mov_b32 v136, 0
        v_maximum_f32 v94, v94, v136
        v_mul_f32 v137, 0x3d800000, v94
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v94, v143, v139, vcc_lo
        v_mul_f32 v94, 0x41800000, v94
        v_mul_f32 v94, v94, v94
        v_mov_b32 v136, 0
        v_maximum_f32 v95, v95, v136
        v_mul_f32 v137, 0x3d800000, v95
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v95, v143, v139, vcc_lo
        v_mul_f32 v95, 0x41800000, v95
        v_mul_f32 v95, v95, v95
        v_mov_b32 v136, 0
        v_maximum_f32 v96, v96, v136
        v_mul_f32 v137, 0x3d800000, v96
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, v143, v139, vcc_lo
        v_mul_f32 v96, 0x41800000, v96
        v_mul_f32 v96, v96, v96
        v_mov_b32 v136, 0
        v_maximum_f32 v97, v97, v136
        v_mul_f32 v137, 0x3d800000, v97
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v97, v143, v139, vcc_lo
        v_mul_f32 v97, 0x41800000, v97
        v_mul_f32 v97, v97, v97
        v_mov_b32 v136, 0
        v_maximum_f32 v98, v98, v136
        v_mul_f32 v137, 0x3d800000, v98
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, v143, v139, vcc_lo
        v_mul_f32 v98, 0x41800000, v98
        v_mul_f32 v98, v98, v98
        v_mov_b32 v136, 0
        v_maximum_f32 v99, v99, v136
        v_mul_f32 v137, 0x3d800000, v99
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, v143, v139, vcc_lo
        v_mul_f32 v99, 0x41800000, v99
        v_mul_f32 v99, v99, v99
        v_mov_b32 v136, 0
        v_maximum_f32 v100, v100, v136
        v_mul_f32 v137, 0x3d800000, v100
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v143, v139, vcc_lo
        v_mul_f32 v100, 0x41800000, v100
        v_mul_f32 v100, v100, v100
        v_mov_b32 v136, 0
        v_maximum_f32 v101, v101, v136
        v_mul_f32 v137, 0x3d800000, v101
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v101, v143, v139, vcc_lo
        v_mul_f32 v101, 0x41800000, v101
        v_mul_f32 v101, v101, v101
        v_mov_b32 v136, 0
        v_maximum_f32 v102, v102, v136
        v_mul_f32 v137, 0x3d800000, v102
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v102, v143, v139, vcc_lo
        v_mul_f32 v102, 0x41800000, v102
        v_mul_f32 v102, v102, v102
        v_mov_b32 v136, 0
        v_maximum_f32 v103, v103, v136
        v_mul_f32 v137, 0x3d800000, v103
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, v143, v139, vcc_lo
        v_mul_f32 v103, 0x41800000, v103
        v_mul_f32 v103, v103, v103
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v88, s[8:9] offset:0
        global_store_dword v5, v96, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v89, s[8:9] offset:0
        global_store_dword v5, v97, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v90, s[8:9] offset:0
        global_store_dword v5, v98, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v91, s[8:9] offset:0
        global_store_dword v5, v99, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v92, s[8:9] offset:0
        global_store_dword v5, v100, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v93, s[8:9] offset:0
        global_store_dword v5, v101, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v94, s[8:9] offset:0
        global_store_dword v5, v102, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v95, s[8:9] offset:0
        global_store_dword v5, v103, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s20, 96
        s_cbranch_scc1 .Ldone
        s_mul_i32 s22, s15, 9
        v_add_nc_u32 v4, 9, v4
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s22, v5
        v_maximum3_f32 v136, |v104|, |v105|, |v106|
        v_maximum3_f32 v137, |v107|, |v108|, |v109|
        v_maximum3_f32 v138, |v110|, |v111|, |v112|
        v_maximum3_f32 v139, |v113|, |v114|, |v115|
        v_maximum3_f32 v140, |v116|, |v117|, |v118|
        v_maximum3_f32 v136, v136, v137, v138
        v_maximum3_f32 v139, v139, v140, |v119|
        v_maximum_f32 v136, v136, v139
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v136
        s_cbranch_vccz .Lfinite6
        v_add_nc_u32 v136, 0, v4
        v_maximum_f32 v137, |v104|, |v112|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 1, v4
        v_maximum_f32 v137, |v105|, |v113|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 2, v4
        v_maximum_f32 v137, |v106|, |v114|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 3, v4
        v_maximum_f32 v137, |v107|, |v115|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 4, v4
        v_maximum_f32 v137, |v108|, |v116|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 5, v4
        v_maximum_f32 v137, |v109|, |v117|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 6, v4
        v_maximum_f32 v137, |v110|, |v118|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 7, v4
        v_maximum_f32 v137, |v111|, |v119|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
.Lfinite6:
        v_mov_b32 v136, 0
        v_maximum_f32 v104, v104, v136
        v_mul_f32 v137, 0x3d800000, v104
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v104, v143, v139, vcc_lo
        v_mul_f32 v104, 0x41800000, v104
        v_mul_f32 v104, v104, v104
        v_mov_b32 v136, 0
        v_maximum_f32 v105, v105, v136
        v_mul_f32 v137, 0x3d800000, v105
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, v143, v139, vcc_lo
        v_mul_f32 v105, 0x41800000, v105
        v_mul_f32 v105, v105, v105
        v_mov_b32 v136, 0
        v_maximum_f32 v106, v106, v136
        v_mul_f32 v137, 0x3d800000, v106
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v106, v143, v139, vcc_lo
        v_mul_f32 v106, 0x41800000, v106
        v_mul_f32 v106, v106, v106
        v_mov_b32 v136, 0
        v_maximum_f32 v107, v107, v136
        v_mul_f32 v137, 0x3d800000, v107
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, v143, v139, vcc_lo
        v_mul_f32 v107, 0x41800000, v107
        v_mul_f32 v107, v107, v107
        v_mov_b32 v136, 0
        v_maximum_f32 v108, v108, v136
        v_mul_f32 v137, 0x3d800000, v108
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v108, v143, v139, vcc_lo
        v_mul_f32 v108, 0x41800000, v108
        v_mul_f32 v108, v108, v108
        v_mov_b32 v136, 0
        v_maximum_f32 v109, v109, v136
        v_mul_f32 v137, 0x3d800000, v109
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v109, v143, v139, vcc_lo
        v_mul_f32 v109, 0x41800000, v109
        v_mul_f32 v109, v109, v109
        v_mov_b32 v136, 0
        v_maximum_f32 v110, v110, v136
        v_mul_f32 v137, 0x3d800000, v110
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v110, v143, v139, vcc_lo
        v_mul_f32 v110, 0x41800000, v110
        v_mul_f32 v110, v110, v110
        v_mov_b32 v136, 0
        v_maximum_f32 v111, v111, v136
        v_mul_f32 v137, 0x3d800000, v111
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, v143, v139, vcc_lo
        v_mul_f32 v111, 0x41800000, v111
        v_mul_f32 v111, v111, v111
        v_mov_b32 v136, 0
        v_maximum_f32 v112, v112, v136
        v_mul_f32 v137, 0x3d800000, v112
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v112, v143, v139, vcc_lo
        v_mul_f32 v112, 0x41800000, v112
        v_mul_f32 v112, v112, v112
        v_mov_b32 v136, 0
        v_maximum_f32 v113, v113, v136
        v_mul_f32 v137, 0x3d800000, v113
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v113, v143, v139, vcc_lo
        v_mul_f32 v113, 0x41800000, v113
        v_mul_f32 v113, v113, v113
        v_mov_b32 v136, 0
        v_maximum_f32 v114, v114, v136
        v_mul_f32 v137, 0x3d800000, v114
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v114, v143, v139, vcc_lo
        v_mul_f32 v114, 0x41800000, v114
        v_mul_f32 v114, v114, v114
        v_mov_b32 v136, 0
        v_maximum_f32 v115, v115, v136
        v_mul_f32 v137, 0x3d800000, v115
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v115, v143, v139, vcc_lo
        v_mul_f32 v115, 0x41800000, v115
        v_mul_f32 v115, v115, v115
        v_mov_b32 v136, 0
        v_maximum_f32 v116, v116, v136
        v_mul_f32 v137, 0x3d800000, v116
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v116, v143, v139, vcc_lo
        v_mul_f32 v116, 0x41800000, v116
        v_mul_f32 v116, v116, v116
        v_mov_b32 v136, 0
        v_maximum_f32 v117, v117, v136
        v_mul_f32 v137, 0x3d800000, v117
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v117, v143, v139, vcc_lo
        v_mul_f32 v117, 0x41800000, v117
        v_mul_f32 v117, v117, v117
        v_mov_b32 v136, 0
        v_maximum_f32 v118, v118, v136
        v_mul_f32 v137, 0x3d800000, v118
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v118, v143, v139, vcc_lo
        v_mul_f32 v118, 0x41800000, v118
        v_mul_f32 v118, v118, v118
        v_mov_b32 v136, 0
        v_maximum_f32 v119, v119, v136
        v_mul_f32 v137, 0x3d800000, v119
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v119, v143, v139, vcc_lo
        v_mul_f32 v119, 0x41800000, v119
        v_mul_f32 v119, v119, v119
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v104, s[8:9] offset:0
        global_store_dword v5, v112, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v105, s[8:9] offset:0
        global_store_dword v5, v113, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v106, s[8:9] offset:0
        global_store_dword v5, v114, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v107, s[8:9] offset:0
        global_store_dword v5, v115, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v108, s[8:9] offset:0
        global_store_dword v5, v116, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v109, s[8:9] offset:0
        global_store_dword v5, v117, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v110, s[8:9] offset:0
        global_store_dword v5, v118, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v111, s[8:9] offset:0
        global_store_dword v5, v119, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s20, 112
        s_cbranch_scc1 .Ldone
        s_mul_i32 s22, s15, 9
        v_add_nc_u32 v4, 9, v4
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s22, v5
        v_maximum3_f32 v136, |v120|, |v121|, |v122|
        v_maximum3_f32 v137, |v123|, |v124|, |v125|
        v_maximum3_f32 v138, |v126|, |v127|, |v128|
        v_maximum3_f32 v139, |v129|, |v130|, |v131|
        v_maximum3_f32 v140, |v132|, |v133|, |v134|
        v_maximum3_f32 v136, v136, v137, v138
        v_maximum3_f32 v139, v139, v140, |v135|
        v_maximum_f32 v136, v136, v139
        v_cmp_ngt_f32 vcc_lo, 0x7f800000, v136
        s_cbranch_vccz .Lfinite7
        v_add_nc_u32 v136, 0, v4
        v_maximum_f32 v137, |v120|, |v128|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 1, v4
        v_maximum_f32 v137, |v121|, |v129|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 2, v4
        v_maximum_f32 v137, |v122|, |v130|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 3, v4
        v_maximum_f32 v137, |v123|, |v131|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 4, v4
        v_maximum_f32 v137, |v124|, |v132|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 5, v4
        v_maximum_f32 v137, |v125|, |v133|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 6, v4
        v_maximum_f32 v137, |v126|, |v134|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v136, 7, v4
        v_maximum_f32 v137, |v127|, |v135|
        v_mov_b32 v138, 1
        v_cmpx_gt_u32 s20, v136
        v_cmpx_ngt_f32 0x7f800000, v137
        v_lshlrev_b32 v136, 2, v136
        global_store_dword v136, v138, s[48:49]
        s_mov_b32 exec_lo, -1
.Lfinite7:
        v_mov_b32 v136, 0
        v_maximum_f32 v120, v120, v136
        v_mul_f32 v137, 0x3d800000, v120
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v120, v143, v139, vcc_lo
        v_mul_f32 v120, 0x41800000, v120
        v_mul_f32 v120, v120, v120
        v_mov_b32 v136, 0
        v_maximum_f32 v121, v121, v136
        v_mul_f32 v137, 0x3d800000, v121
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v121, v143, v139, vcc_lo
        v_mul_f32 v121, 0x41800000, v121
        v_mul_f32 v121, v121, v121
        v_mov_b32 v136, 0
        v_maximum_f32 v122, v122, v136
        v_mul_f32 v137, 0x3d800000, v122
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v122, v143, v139, vcc_lo
        v_mul_f32 v122, 0x41800000, v122
        v_mul_f32 v122, v122, v122
        v_mov_b32 v136, 0
        v_maximum_f32 v123, v123, v136
        v_mul_f32 v137, 0x3d800000, v123
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v123, v143, v139, vcc_lo
        v_mul_f32 v123, 0x41800000, v123
        v_mul_f32 v123, v123, v123
        v_mov_b32 v136, 0
        v_maximum_f32 v124, v124, v136
        v_mul_f32 v137, 0x3d800000, v124
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v124, v143, v139, vcc_lo
        v_mul_f32 v124, 0x41800000, v124
        v_mul_f32 v124, v124, v124
        v_mov_b32 v136, 0
        v_maximum_f32 v125, v125, v136
        v_mul_f32 v137, 0x3d800000, v125
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v125, v143, v139, vcc_lo
        v_mul_f32 v125, 0x41800000, v125
        v_mul_f32 v125, v125, v125
        v_mov_b32 v136, 0
        v_maximum_f32 v126, v126, v136
        v_mul_f32 v137, 0x3d800000, v126
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v126, v143, v139, vcc_lo
        v_mul_f32 v126, 0x41800000, v126
        v_mul_f32 v126, v126, v126
        v_mov_b32 v136, 0
        v_maximum_f32 v127, v127, v136
        v_mul_f32 v137, 0x3d800000, v127
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v127, v143, v139, vcc_lo
        v_mul_f32 v127, 0x41800000, v127
        v_mul_f32 v127, v127, v127
        v_mov_b32 v136, 0
        v_maximum_f32 v128, v128, v136
        v_mul_f32 v137, 0x3d800000, v128
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v143, v139, vcc_lo
        v_mul_f32 v128, 0x41800000, v128
        v_mul_f32 v128, v128, v128
        v_mov_b32 v136, 0
        v_maximum_f32 v129, v129, v136
        v_mul_f32 v137, 0x3d800000, v129
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, v143, v139, vcc_lo
        v_mul_f32 v129, 0x41800000, v129
        v_mul_f32 v129, v129, v129
        v_mov_b32 v136, 0
        v_maximum_f32 v130, v130, v136
        v_mul_f32 v137, 0x3d800000, v130
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v130, v143, v139, vcc_lo
        v_mul_f32 v130, 0x41800000, v130
        v_mul_f32 v130, v130, v130
        v_mov_b32 v136, 0
        v_maximum_f32 v131, v131, v136
        v_mul_f32 v137, 0x3d800000, v131
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v131, v143, v139, vcc_lo
        v_mul_f32 v131, 0x41800000, v131
        v_mul_f32 v131, v131, v131
        v_mov_b32 v136, 0
        v_maximum_f32 v132, v132, v136
        v_mul_f32 v137, 0x3d800000, v132
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, v143, v139, vcc_lo
        v_mul_f32 v132, 0x41800000, v132
        v_mul_f32 v132, v132, v132
        v_mov_b32 v136, 0
        v_maximum_f32 v133, v133, v136
        v_mul_f32 v137, 0x3d800000, v133
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v133, v143, v139, vcc_lo
        v_mul_f32 v133, 0x41800000, v133
        v_mul_f32 v133, v133, v133
        v_mov_b32 v136, 0
        v_maximum_f32 v134, v134, v136
        v_mul_f32 v137, 0x3d800000, v134
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v134, v143, v139, vcc_lo
        v_mul_f32 v134, 0x41800000, v134
        v_mul_f32 v134, v134, v134
        v_mov_b32 v136, 0
        v_maximum_f32 v135, v135, v136
        v_mul_f32 v137, 0x3d800000, v135
        v_mul_f32 v140, 0xc038aa3b, v137
        v_exp_f32 v140, v140
        v_mul_f32 v138, v137, v137
        v_mov_b32 v139, 0x3cb327a4
        v_fma_f32 v139, v139, v138, 0xbd5d0dd1
        v_sub_f32 v141, 1.0, v140
        v_add_f32 v142, 1.0, v140
        v_rcp_f32 v142, v142
        v_fma_f32 v139, v139, v138, 0x3e088889
        v_fma_f32 v139, v139, v138, 0xbeaaaaab
        v_fma_f32 v139, v139, v138, 1.0
        v_mul_f32 v139, v139, v137
        v_mul_f32 v143, v141, v142
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v135, v143, v139, vcc_lo
        v_mul_f32 v135, 0x41800000, v135
        v_mul_f32 v135, v135, v135
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v120, s[8:9] offset:0
        global_store_dword v5, v128, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v121, s[8:9] offset:0
        global_store_dword v5, v129, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v122, s[8:9] offset:0
        global_store_dword v5, v130, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v123, s[8:9] offset:0
        global_store_dword v5, v131, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v124, s[8:9] offset:0
        global_store_dword v5, v132, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v125, s[8:9] offset:0
        global_store_dword v5, v133, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v126, s[8:9] offset:0
        global_store_dword v5, v134, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v4, 1, v4
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v4
        global_store_dword v5, v127, s[8:9] offset:0
        global_store_dword v5, v135, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
.Ldone:
        s_endpgm
