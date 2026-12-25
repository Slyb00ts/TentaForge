// =============================================================================
// File: nano_coarse_ranks_gfx1201_v1.s
// Description: The best of 128 rows of the output matrix's coarse copy for each readout, on the matrix unit.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_coarse_ranks_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        v_and_b32 v0, 31, v0
        v_and_b32 v7, 15, v0
        v_lshlrev_b32 v1, 2, v7
        v_lshlrev_b32 v2, 4, v0
        v_lshrrev_b32 v4, 4, v0
        v_lshlrev_b32 v3, 3, v4
        v_mov_b32 v5, 0x204081
        v_mov_b32 v6, 0x1010101
        s_mul_i32 s12, ttmp9, 49664
        s_lshl_b32 s13, ttmp9, 3
        s_lshl_b32 s14, ttmp9, 7
        s_wait_kmcnt 0x0
        s_add_u32 s4, s4, s12
        s_addc_u32 s5, s5, 0
        s_add_u32 s8, s8, s13
        s_addc_u32 s9, s9, 0
        s_add_u32 s16, s6, 49216
        s_addc_u32 s17, s7, 0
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
        v_mov_b32 v192, 0
        v_mov_b32 v193, 0
        v_mov_b32 v194, 0
        v_mov_b32 v195, 0
        v_mov_b32 v196, 0
        v_mov_b32 v197, 0
        v_mov_b32 v198, 0
        v_mov_b32 v199, 0
        s_cmp_gt_u32 s10, 16
        s_cbranch_scc1 .Lboth
        s_mov_b32 s58, 0
        global_load_dword v8, v1, s[4:5] offset:0
        global_load_dword v9, v1, s[4:5] offset:64
        global_load_dword v10, v1, s[4:5] offset:12416
        global_load_dword v11, v1, s[4:5] offset:12480
        global_load_dword v12, v1, s[4:5] offset:24832
        global_load_dword v13, v1, s[4:5] offset:24896
        global_load_dword v14, v1, s[4:5] offset:37248
        global_load_dword v15, v1, s[4:5] offset:37312
        global_load_dwordx4 v[16:19], v2, s[6:7] offset:0
        global_load_dword v24, v1, s[4:5] offset:128
        global_load_dword v25, v1, s[4:5] offset:192
        global_load_dword v26, v1, s[4:5] offset:12544
        global_load_dword v27, v1, s[4:5] offset:12608
        global_load_dword v28, v1, s[4:5] offset:24960
        global_load_dword v29, v1, s[4:5] offset:25024
        global_load_dword v30, v1, s[4:5] offset:37376
        global_load_dword v31, v1, s[4:5] offset:37440
        global_load_dwordx4 v[32:35], v2, s[6:7] offset:512
        global_load_dword v40, v1, s[4:5] offset:256
        global_load_dword v41, v1, s[4:5] offset:320
        global_load_dword v42, v1, s[4:5] offset:12672
        global_load_dword v43, v1, s[4:5] offset:12736
        global_load_dword v44, v1, s[4:5] offset:25088
        global_load_dword v45, v1, s[4:5] offset:25152
        global_load_dword v46, v1, s[4:5] offset:37504
        global_load_dword v47, v1, s[4:5] offset:37568
        global_load_dwordx4 v[48:51], v2, s[6:7] offset:1024
        global_load_dword v56, v1, s[4:5] offset:384
        global_load_dword v57, v1, s[4:5] offset:448
        global_load_dword v58, v1, s[4:5] offset:12800
        global_load_dword v59, v1, s[4:5] offset:12864
        global_load_dword v60, v1, s[4:5] offset:25216
        global_load_dword v61, v1, s[4:5] offset:25280
        global_load_dword v62, v1, s[4:5] offset:37632
        global_load_dword v63, v1, s[4:5] offset:37696
        global_load_dwordx4 v[64:67], v2, s[6:7] offset:1536
.Lover1:
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover1_last0
        s_wait_loadcnt 27
        s_wait_dscnt 27
        s_branch .Lover1_there0
.Lover1_last0:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lover1_there0:
        v_lshrrev_b32 v8, v3, v8
        v_lshrrev_b32 v9, v3, v9
        v_bfe_u32 v200, v8, 0, 4
        v_bfe_u32 v204, v9, 0, 4
        v_bfe_u32 v201, v8, 4, 4
        v_bfe_u32 v205, v9, 4, 4
        v_bfe_u32 v202, v8, 16, 4
        v_bfe_u32 v206, v9, 16, 4
        v_bfe_u32 v203, v8, 20, 4
        v_bfe_u32 v207, v9, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[72:79], v[16:17], v[200:201], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[16:17], v[204:205], v[80:87] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[18:19], v[202:203], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[18:19], v[206:207], v[80:87] neg_lo:[1,0,0]
        v_lshrrev_b32 v10, v3, v10
        v_lshrrev_b32 v11, v3, v11
        v_bfe_u32 v200, v10, 0, 4
        v_bfe_u32 v204, v11, 0, 4
        v_bfe_u32 v201, v10, 4, 4
        v_bfe_u32 v205, v11, 4, 4
        v_bfe_u32 v202, v10, 16, 4
        v_bfe_u32 v206, v11, 16, 4
        v_bfe_u32 v203, v10, 20, 4
        v_bfe_u32 v207, v11, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[88:95], v[16:17], v[200:201], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[16:17], v[204:205], v[96:103] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[18:19], v[202:203], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[18:19], v[206:207], v[96:103] neg_lo:[1,0,0]
        v_lshrrev_b32 v12, v3, v12
        v_lshrrev_b32 v13, v3, v13
        v_bfe_u32 v200, v12, 0, 4
        v_bfe_u32 v204, v13, 0, 4
        v_bfe_u32 v201, v12, 4, 4
        v_bfe_u32 v205, v13, 4, 4
        v_bfe_u32 v202, v12, 16, 4
        v_bfe_u32 v206, v13, 16, 4
        v_bfe_u32 v203, v12, 20, 4
        v_bfe_u32 v207, v13, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[104:111], v[16:17], v[200:201], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[16:17], v[204:205], v[112:119] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[18:19], v[202:203], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[18:19], v[206:207], v[112:119] neg_lo:[1,0,0]
        v_lshrrev_b32 v14, v3, v14
        v_lshrrev_b32 v15, v3, v15
        v_bfe_u32 v200, v14, 0, 4
        v_bfe_u32 v204, v15, 0, 4
        v_bfe_u32 v201, v14, 4, 4
        v_bfe_u32 v205, v15, 4, 4
        v_bfe_u32 v202, v14, 16, 4
        v_bfe_u32 v206, v15, 16, 4
        v_bfe_u32 v203, v14, 20, 4
        v_bfe_u32 v207, v15, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[120:127], v[16:17], v[200:201], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[16:17], v[204:205], v[128:135] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[18:19], v[202:203], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[18:19], v[206:207], v[128:135] neg_lo:[1,0,0]
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover1_past0
        global_load_dword v8, v1, s[4:5] offset:512
        global_load_dword v9, v1, s[4:5] offset:576
        global_load_dword v10, v1, s[4:5] offset:12928
        global_load_dword v11, v1, s[4:5] offset:12992
        global_load_dword v12, v1, s[4:5] offset:25344
        global_load_dword v13, v1, s[4:5] offset:25408
        global_load_dword v14, v1, s[4:5] offset:37760
        global_load_dword v15, v1, s[4:5] offset:37824
        global_load_dwordx4 v[16:19], v2, s[6:7] offset:2048
.Lover1_past0:
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover1_last1
        s_wait_loadcnt 27
        s_wait_dscnt 27
        s_branch .Lover1_there1
.Lover1_last1:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lover1_there1:
        v_lshrrev_b32 v24, v3, v24
        v_lshrrev_b32 v25, v3, v25
        v_bfe_u32 v200, v24, 0, 4
        v_bfe_u32 v204, v25, 0, 4
        v_bfe_u32 v201, v24, 4, 4
        v_bfe_u32 v205, v25, 4, 4
        v_bfe_u32 v202, v24, 16, 4
        v_bfe_u32 v206, v25, 16, 4
        v_bfe_u32 v203, v24, 20, 4
        v_bfe_u32 v207, v25, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[72:79], v[32:33], v[200:201], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[32:33], v[204:205], v[80:87] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[34:35], v[202:203], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[34:35], v[206:207], v[80:87] neg_lo:[1,0,0]
        v_lshrrev_b32 v26, v3, v26
        v_lshrrev_b32 v27, v3, v27
        v_bfe_u32 v200, v26, 0, 4
        v_bfe_u32 v204, v27, 0, 4
        v_bfe_u32 v201, v26, 4, 4
        v_bfe_u32 v205, v27, 4, 4
        v_bfe_u32 v202, v26, 16, 4
        v_bfe_u32 v206, v27, 16, 4
        v_bfe_u32 v203, v26, 20, 4
        v_bfe_u32 v207, v27, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[88:95], v[32:33], v[200:201], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[32:33], v[204:205], v[96:103] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[34:35], v[202:203], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[34:35], v[206:207], v[96:103] neg_lo:[1,0,0]
        v_lshrrev_b32 v28, v3, v28
        v_lshrrev_b32 v29, v3, v29
        v_bfe_u32 v200, v28, 0, 4
        v_bfe_u32 v204, v29, 0, 4
        v_bfe_u32 v201, v28, 4, 4
        v_bfe_u32 v205, v29, 4, 4
        v_bfe_u32 v202, v28, 16, 4
        v_bfe_u32 v206, v29, 16, 4
        v_bfe_u32 v203, v28, 20, 4
        v_bfe_u32 v207, v29, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[104:111], v[32:33], v[200:201], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[32:33], v[204:205], v[112:119] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[34:35], v[202:203], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[34:35], v[206:207], v[112:119] neg_lo:[1,0,0]
        v_lshrrev_b32 v30, v3, v30
        v_lshrrev_b32 v31, v3, v31
        v_bfe_u32 v200, v30, 0, 4
        v_bfe_u32 v204, v31, 0, 4
        v_bfe_u32 v201, v30, 4, 4
        v_bfe_u32 v205, v31, 4, 4
        v_bfe_u32 v202, v30, 16, 4
        v_bfe_u32 v206, v31, 16, 4
        v_bfe_u32 v203, v30, 20, 4
        v_bfe_u32 v207, v31, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[120:127], v[32:33], v[200:201], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[32:33], v[204:205], v[128:135] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[34:35], v[202:203], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[34:35], v[206:207], v[128:135] neg_lo:[1,0,0]
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover1_past1
        global_load_dword v24, v1, s[4:5] offset:640
        global_load_dword v25, v1, s[4:5] offset:704
        global_load_dword v26, v1, s[4:5] offset:13056
        global_load_dword v27, v1, s[4:5] offset:13120
        global_load_dword v28, v1, s[4:5] offset:25472
        global_load_dword v29, v1, s[4:5] offset:25536
        global_load_dword v30, v1, s[4:5] offset:37888
        global_load_dword v31, v1, s[4:5] offset:37952
        global_load_dwordx4 v[32:35], v2, s[6:7] offset:2560
.Lover1_past1:
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover1_last2
        s_wait_loadcnt 27
        s_wait_dscnt 27
        s_branch .Lover1_there2
.Lover1_last2:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lover1_there2:
        v_lshrrev_b32 v40, v3, v40
        v_lshrrev_b32 v41, v3, v41
        v_bfe_u32 v200, v40, 0, 4
        v_bfe_u32 v204, v41, 0, 4
        v_bfe_u32 v201, v40, 4, 4
        v_bfe_u32 v205, v41, 4, 4
        v_bfe_u32 v202, v40, 16, 4
        v_bfe_u32 v206, v41, 16, 4
        v_bfe_u32 v203, v40, 20, 4
        v_bfe_u32 v207, v41, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[72:79], v[48:49], v[200:201], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[48:49], v[204:205], v[80:87] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[50:51], v[202:203], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[50:51], v[206:207], v[80:87] neg_lo:[1,0,0]
        v_lshrrev_b32 v42, v3, v42
        v_lshrrev_b32 v43, v3, v43
        v_bfe_u32 v200, v42, 0, 4
        v_bfe_u32 v204, v43, 0, 4
        v_bfe_u32 v201, v42, 4, 4
        v_bfe_u32 v205, v43, 4, 4
        v_bfe_u32 v202, v42, 16, 4
        v_bfe_u32 v206, v43, 16, 4
        v_bfe_u32 v203, v42, 20, 4
        v_bfe_u32 v207, v43, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[88:95], v[48:49], v[200:201], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[48:49], v[204:205], v[96:103] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[50:51], v[202:203], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[50:51], v[206:207], v[96:103] neg_lo:[1,0,0]
        v_lshrrev_b32 v44, v3, v44
        v_lshrrev_b32 v45, v3, v45
        v_bfe_u32 v200, v44, 0, 4
        v_bfe_u32 v204, v45, 0, 4
        v_bfe_u32 v201, v44, 4, 4
        v_bfe_u32 v205, v45, 4, 4
        v_bfe_u32 v202, v44, 16, 4
        v_bfe_u32 v206, v45, 16, 4
        v_bfe_u32 v203, v44, 20, 4
        v_bfe_u32 v207, v45, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[104:111], v[48:49], v[200:201], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[48:49], v[204:205], v[112:119] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[50:51], v[202:203], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[50:51], v[206:207], v[112:119] neg_lo:[1,0,0]
        v_lshrrev_b32 v46, v3, v46
        v_lshrrev_b32 v47, v3, v47
        v_bfe_u32 v200, v46, 0, 4
        v_bfe_u32 v204, v47, 0, 4
        v_bfe_u32 v201, v46, 4, 4
        v_bfe_u32 v205, v47, 4, 4
        v_bfe_u32 v202, v46, 16, 4
        v_bfe_u32 v206, v47, 16, 4
        v_bfe_u32 v203, v46, 20, 4
        v_bfe_u32 v207, v47, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[120:127], v[48:49], v[200:201], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[48:49], v[204:205], v[128:135] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[50:51], v[202:203], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[50:51], v[206:207], v[128:135] neg_lo:[1,0,0]
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover1_past2
        global_load_dword v40, v1, s[4:5] offset:768
        global_load_dword v41, v1, s[4:5] offset:832
        global_load_dword v42, v1, s[4:5] offset:13184
        global_load_dword v43, v1, s[4:5] offset:13248
        global_load_dword v44, v1, s[4:5] offset:25600
        global_load_dword v45, v1, s[4:5] offset:25664
        global_load_dword v46, v1, s[4:5] offset:38016
        global_load_dword v47, v1, s[4:5] offset:38080
        global_load_dwordx4 v[48:51], v2, s[6:7] offset:3072
.Lover1_past2:
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover1_last3
        s_wait_loadcnt 27
        s_wait_dscnt 27
        s_branch .Lover1_there3
.Lover1_last3:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lover1_there3:
        v_lshrrev_b32 v56, v3, v56
        v_lshrrev_b32 v57, v3, v57
        v_bfe_u32 v200, v56, 0, 4
        v_bfe_u32 v204, v57, 0, 4
        v_bfe_u32 v201, v56, 4, 4
        v_bfe_u32 v205, v57, 4, 4
        v_bfe_u32 v202, v56, 16, 4
        v_bfe_u32 v206, v57, 16, 4
        v_bfe_u32 v203, v56, 20, 4
        v_bfe_u32 v207, v57, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[72:79], v[64:65], v[200:201], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[64:65], v[204:205], v[80:87] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[66:67], v[202:203], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[66:67], v[206:207], v[80:87] neg_lo:[1,0,0]
        v_lshrrev_b32 v58, v3, v58
        v_lshrrev_b32 v59, v3, v59
        v_bfe_u32 v200, v58, 0, 4
        v_bfe_u32 v204, v59, 0, 4
        v_bfe_u32 v201, v58, 4, 4
        v_bfe_u32 v205, v59, 4, 4
        v_bfe_u32 v202, v58, 16, 4
        v_bfe_u32 v206, v59, 16, 4
        v_bfe_u32 v203, v58, 20, 4
        v_bfe_u32 v207, v59, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[88:95], v[64:65], v[200:201], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[64:65], v[204:205], v[96:103] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[66:67], v[202:203], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[66:67], v[206:207], v[96:103] neg_lo:[1,0,0]
        v_lshrrev_b32 v60, v3, v60
        v_lshrrev_b32 v61, v3, v61
        v_bfe_u32 v200, v60, 0, 4
        v_bfe_u32 v204, v61, 0, 4
        v_bfe_u32 v201, v60, 4, 4
        v_bfe_u32 v205, v61, 4, 4
        v_bfe_u32 v202, v60, 16, 4
        v_bfe_u32 v206, v61, 16, 4
        v_bfe_u32 v203, v60, 20, 4
        v_bfe_u32 v207, v61, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[104:111], v[64:65], v[200:201], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[64:65], v[204:205], v[112:119] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[66:67], v[202:203], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[66:67], v[206:207], v[112:119] neg_lo:[1,0,0]
        v_lshrrev_b32 v62, v3, v62
        v_lshrrev_b32 v63, v3, v63
        v_bfe_u32 v200, v62, 0, 4
        v_bfe_u32 v204, v63, 0, 4
        v_bfe_u32 v201, v62, 4, 4
        v_bfe_u32 v205, v63, 4, 4
        v_bfe_u32 v202, v62, 16, 4
        v_bfe_u32 v206, v63, 16, 4
        v_bfe_u32 v203, v62, 20, 4
        v_bfe_u32 v207, v63, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[120:127], v[64:65], v[200:201], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[64:65], v[204:205], v[128:135] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[66:67], v[202:203], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[66:67], v[206:207], v[128:135] neg_lo:[1,0,0]
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover1_past3
        global_load_dword v56, v1, s[4:5] offset:896
        global_load_dword v57, v1, s[4:5] offset:960
        global_load_dword v58, v1, s[4:5] offset:13312
        global_load_dword v59, v1, s[4:5] offset:13376
        global_load_dword v60, v1, s[4:5] offset:25728
        global_load_dword v61, v1, s[4:5] offset:25792
        global_load_dword v62, v1, s[4:5] offset:38144
        global_load_dword v63, v1, s[4:5] offset:38208
        global_load_dwordx4 v[64:67], v2, s[6:7] offset:3584
.Lover1_past3:
        v_add_nc_u32 v1, 512, v1
        v_add_nc_u32 v2, 2048, v2
        s_add_u32 s58, s58, 1
        s_cmp_lt_u32 s58, 24
        s_cbranch_scc1 .Lover1
        v_subrev_nc_u32 v1, 12288, v1
        v_subrev_nc_u32 v2, 49152, v2
        s_branch .Lwalked
.Lboth:
        s_mov_b32 s58, 0
        global_load_dword v8, v1, s[4:5] offset:0
        global_load_dword v9, v1, s[4:5] offset:64
        global_load_dword v10, v1, s[4:5] offset:12416
        global_load_dword v11, v1, s[4:5] offset:12480
        global_load_dword v12, v1, s[4:5] offset:24832
        global_load_dword v13, v1, s[4:5] offset:24896
        global_load_dword v14, v1, s[4:5] offset:37248
        global_load_dword v15, v1, s[4:5] offset:37312
        global_load_dwordx4 v[16:19], v2, s[6:7] offset:0
        global_load_dwordx4 v[20:23], v2, s[16:17] offset:0
        global_load_dword v24, v1, s[4:5] offset:128
        global_load_dword v25, v1, s[4:5] offset:192
        global_load_dword v26, v1, s[4:5] offset:12544
        global_load_dword v27, v1, s[4:5] offset:12608
        global_load_dword v28, v1, s[4:5] offset:24960
        global_load_dword v29, v1, s[4:5] offset:25024
        global_load_dword v30, v1, s[4:5] offset:37376
        global_load_dword v31, v1, s[4:5] offset:37440
        global_load_dwordx4 v[32:35], v2, s[6:7] offset:512
        global_load_dwordx4 v[36:39], v2, s[16:17] offset:512
        global_load_dword v40, v1, s[4:5] offset:256
        global_load_dword v41, v1, s[4:5] offset:320
        global_load_dword v42, v1, s[4:5] offset:12672
        global_load_dword v43, v1, s[4:5] offset:12736
        global_load_dword v44, v1, s[4:5] offset:25088
        global_load_dword v45, v1, s[4:5] offset:25152
        global_load_dword v46, v1, s[4:5] offset:37504
        global_load_dword v47, v1, s[4:5] offset:37568
        global_load_dwordx4 v[48:51], v2, s[6:7] offset:1024
        global_load_dwordx4 v[52:55], v2, s[16:17] offset:1024
        global_load_dword v56, v1, s[4:5] offset:384
        global_load_dword v57, v1, s[4:5] offset:448
        global_load_dword v58, v1, s[4:5] offset:12800
        global_load_dword v59, v1, s[4:5] offset:12864
        global_load_dword v60, v1, s[4:5] offset:25216
        global_load_dword v61, v1, s[4:5] offset:25280
        global_load_dword v62, v1, s[4:5] offset:37632
        global_load_dword v63, v1, s[4:5] offset:37696
        global_load_dwordx4 v[64:67], v2, s[6:7] offset:1536
        global_load_dwordx4 v[68:71], v2, s[16:17] offset:1536
.Lover2:
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover2_last0
        s_wait_loadcnt 30
        s_wait_dscnt 30
        s_branch .Lover2_there0
.Lover2_last0:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lover2_there0:
        v_lshrrev_b32 v8, v3, v8
        v_lshrrev_b32 v9, v3, v9
        v_bfe_u32 v200, v8, 0, 4
        v_bfe_u32 v204, v9, 0, 4
        v_bfe_u32 v201, v8, 4, 4
        v_bfe_u32 v205, v9, 4, 4
        v_bfe_u32 v202, v8, 16, 4
        v_bfe_u32 v206, v9, 16, 4
        v_bfe_u32 v203, v8, 20, 4
        v_bfe_u32 v207, v9, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[72:79], v[16:17], v[200:201], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[16:17], v[204:205], v[80:87] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[136:143], v[20:21], v[200:201], v[136:143] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[20:21], v[204:205], v[144:151] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[18:19], v[202:203], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[18:19], v[206:207], v[80:87] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[136:143], v[22:23], v[202:203], v[136:143] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[22:23], v[206:207], v[144:151] neg_lo:[1,0,0]
        v_lshrrev_b32 v10, v3, v10
        v_lshrrev_b32 v11, v3, v11
        v_bfe_u32 v200, v10, 0, 4
        v_bfe_u32 v204, v11, 0, 4
        v_bfe_u32 v201, v10, 4, 4
        v_bfe_u32 v205, v11, 4, 4
        v_bfe_u32 v202, v10, 16, 4
        v_bfe_u32 v206, v11, 16, 4
        v_bfe_u32 v203, v10, 20, 4
        v_bfe_u32 v207, v11, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[88:95], v[16:17], v[200:201], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[16:17], v[204:205], v[96:103] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[152:159], v[20:21], v[200:201], v[152:159] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[160:167], v[20:21], v[204:205], v[160:167] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[18:19], v[202:203], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[18:19], v[206:207], v[96:103] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[152:159], v[22:23], v[202:203], v[152:159] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[160:167], v[22:23], v[206:207], v[160:167] neg_lo:[1,0,0]
        v_lshrrev_b32 v12, v3, v12
        v_lshrrev_b32 v13, v3, v13
        v_bfe_u32 v200, v12, 0, 4
        v_bfe_u32 v204, v13, 0, 4
        v_bfe_u32 v201, v12, 4, 4
        v_bfe_u32 v205, v13, 4, 4
        v_bfe_u32 v202, v12, 16, 4
        v_bfe_u32 v206, v13, 16, 4
        v_bfe_u32 v203, v12, 20, 4
        v_bfe_u32 v207, v13, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[104:111], v[16:17], v[200:201], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[16:17], v[204:205], v[112:119] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[168:175], v[20:21], v[200:201], v[168:175] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[176:183], v[20:21], v[204:205], v[176:183] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[18:19], v[202:203], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[18:19], v[206:207], v[112:119] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[168:175], v[22:23], v[202:203], v[168:175] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[176:183], v[22:23], v[206:207], v[176:183] neg_lo:[1,0,0]
        v_lshrrev_b32 v14, v3, v14
        v_lshrrev_b32 v15, v3, v15
        v_bfe_u32 v200, v14, 0, 4
        v_bfe_u32 v204, v15, 0, 4
        v_bfe_u32 v201, v14, 4, 4
        v_bfe_u32 v205, v15, 4, 4
        v_bfe_u32 v202, v14, 16, 4
        v_bfe_u32 v206, v15, 16, 4
        v_bfe_u32 v203, v14, 20, 4
        v_bfe_u32 v207, v15, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[120:127], v[16:17], v[200:201], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[16:17], v[204:205], v[128:135] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[184:191], v[20:21], v[200:201], v[184:191] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[192:199], v[20:21], v[204:205], v[192:199] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[18:19], v[202:203], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[18:19], v[206:207], v[128:135] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[184:191], v[22:23], v[202:203], v[184:191] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[192:199], v[22:23], v[206:207], v[192:199] neg_lo:[1,0,0]
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover2_past0
        global_load_dword v8, v1, s[4:5] offset:512
        global_load_dword v9, v1, s[4:5] offset:576
        global_load_dword v10, v1, s[4:5] offset:12928
        global_load_dword v11, v1, s[4:5] offset:12992
        global_load_dword v12, v1, s[4:5] offset:25344
        global_load_dword v13, v1, s[4:5] offset:25408
        global_load_dword v14, v1, s[4:5] offset:37760
        global_load_dword v15, v1, s[4:5] offset:37824
        global_load_dwordx4 v[16:19], v2, s[6:7] offset:2048
        global_load_dwordx4 v[20:23], v2, s[16:17] offset:2048
.Lover2_past0:
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover2_last1
        s_wait_loadcnt 30
        s_wait_dscnt 30
        s_branch .Lover2_there1
.Lover2_last1:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lover2_there1:
        v_lshrrev_b32 v24, v3, v24
        v_lshrrev_b32 v25, v3, v25
        v_bfe_u32 v200, v24, 0, 4
        v_bfe_u32 v204, v25, 0, 4
        v_bfe_u32 v201, v24, 4, 4
        v_bfe_u32 v205, v25, 4, 4
        v_bfe_u32 v202, v24, 16, 4
        v_bfe_u32 v206, v25, 16, 4
        v_bfe_u32 v203, v24, 20, 4
        v_bfe_u32 v207, v25, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[72:79], v[32:33], v[200:201], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[32:33], v[204:205], v[80:87] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[136:143], v[36:37], v[200:201], v[136:143] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[36:37], v[204:205], v[144:151] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[34:35], v[202:203], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[34:35], v[206:207], v[80:87] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[136:143], v[38:39], v[202:203], v[136:143] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[38:39], v[206:207], v[144:151] neg_lo:[1,0,0]
        v_lshrrev_b32 v26, v3, v26
        v_lshrrev_b32 v27, v3, v27
        v_bfe_u32 v200, v26, 0, 4
        v_bfe_u32 v204, v27, 0, 4
        v_bfe_u32 v201, v26, 4, 4
        v_bfe_u32 v205, v27, 4, 4
        v_bfe_u32 v202, v26, 16, 4
        v_bfe_u32 v206, v27, 16, 4
        v_bfe_u32 v203, v26, 20, 4
        v_bfe_u32 v207, v27, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[88:95], v[32:33], v[200:201], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[32:33], v[204:205], v[96:103] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[152:159], v[36:37], v[200:201], v[152:159] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[160:167], v[36:37], v[204:205], v[160:167] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[34:35], v[202:203], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[34:35], v[206:207], v[96:103] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[152:159], v[38:39], v[202:203], v[152:159] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[160:167], v[38:39], v[206:207], v[160:167] neg_lo:[1,0,0]
        v_lshrrev_b32 v28, v3, v28
        v_lshrrev_b32 v29, v3, v29
        v_bfe_u32 v200, v28, 0, 4
        v_bfe_u32 v204, v29, 0, 4
        v_bfe_u32 v201, v28, 4, 4
        v_bfe_u32 v205, v29, 4, 4
        v_bfe_u32 v202, v28, 16, 4
        v_bfe_u32 v206, v29, 16, 4
        v_bfe_u32 v203, v28, 20, 4
        v_bfe_u32 v207, v29, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[104:111], v[32:33], v[200:201], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[32:33], v[204:205], v[112:119] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[168:175], v[36:37], v[200:201], v[168:175] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[176:183], v[36:37], v[204:205], v[176:183] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[34:35], v[202:203], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[34:35], v[206:207], v[112:119] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[168:175], v[38:39], v[202:203], v[168:175] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[176:183], v[38:39], v[206:207], v[176:183] neg_lo:[1,0,0]
        v_lshrrev_b32 v30, v3, v30
        v_lshrrev_b32 v31, v3, v31
        v_bfe_u32 v200, v30, 0, 4
        v_bfe_u32 v204, v31, 0, 4
        v_bfe_u32 v201, v30, 4, 4
        v_bfe_u32 v205, v31, 4, 4
        v_bfe_u32 v202, v30, 16, 4
        v_bfe_u32 v206, v31, 16, 4
        v_bfe_u32 v203, v30, 20, 4
        v_bfe_u32 v207, v31, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[120:127], v[32:33], v[200:201], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[32:33], v[204:205], v[128:135] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[184:191], v[36:37], v[200:201], v[184:191] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[192:199], v[36:37], v[204:205], v[192:199] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[34:35], v[202:203], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[34:35], v[206:207], v[128:135] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[184:191], v[38:39], v[202:203], v[184:191] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[192:199], v[38:39], v[206:207], v[192:199] neg_lo:[1,0,0]
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover2_past1
        global_load_dword v24, v1, s[4:5] offset:640
        global_load_dword v25, v1, s[4:5] offset:704
        global_load_dword v26, v1, s[4:5] offset:13056
        global_load_dword v27, v1, s[4:5] offset:13120
        global_load_dword v28, v1, s[4:5] offset:25472
        global_load_dword v29, v1, s[4:5] offset:25536
        global_load_dword v30, v1, s[4:5] offset:37888
        global_load_dword v31, v1, s[4:5] offset:37952
        global_load_dwordx4 v[32:35], v2, s[6:7] offset:2560
        global_load_dwordx4 v[36:39], v2, s[16:17] offset:2560
.Lover2_past1:
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover2_last2
        s_wait_loadcnt 30
        s_wait_dscnt 30
        s_branch .Lover2_there2
.Lover2_last2:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lover2_there2:
        v_lshrrev_b32 v40, v3, v40
        v_lshrrev_b32 v41, v3, v41
        v_bfe_u32 v200, v40, 0, 4
        v_bfe_u32 v204, v41, 0, 4
        v_bfe_u32 v201, v40, 4, 4
        v_bfe_u32 v205, v41, 4, 4
        v_bfe_u32 v202, v40, 16, 4
        v_bfe_u32 v206, v41, 16, 4
        v_bfe_u32 v203, v40, 20, 4
        v_bfe_u32 v207, v41, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[72:79], v[48:49], v[200:201], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[48:49], v[204:205], v[80:87] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[136:143], v[52:53], v[200:201], v[136:143] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[52:53], v[204:205], v[144:151] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[50:51], v[202:203], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[50:51], v[206:207], v[80:87] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[136:143], v[54:55], v[202:203], v[136:143] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[54:55], v[206:207], v[144:151] neg_lo:[1,0,0]
        v_lshrrev_b32 v42, v3, v42
        v_lshrrev_b32 v43, v3, v43
        v_bfe_u32 v200, v42, 0, 4
        v_bfe_u32 v204, v43, 0, 4
        v_bfe_u32 v201, v42, 4, 4
        v_bfe_u32 v205, v43, 4, 4
        v_bfe_u32 v202, v42, 16, 4
        v_bfe_u32 v206, v43, 16, 4
        v_bfe_u32 v203, v42, 20, 4
        v_bfe_u32 v207, v43, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[88:95], v[48:49], v[200:201], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[48:49], v[204:205], v[96:103] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[152:159], v[52:53], v[200:201], v[152:159] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[160:167], v[52:53], v[204:205], v[160:167] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[50:51], v[202:203], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[50:51], v[206:207], v[96:103] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[152:159], v[54:55], v[202:203], v[152:159] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[160:167], v[54:55], v[206:207], v[160:167] neg_lo:[1,0,0]
        v_lshrrev_b32 v44, v3, v44
        v_lshrrev_b32 v45, v3, v45
        v_bfe_u32 v200, v44, 0, 4
        v_bfe_u32 v204, v45, 0, 4
        v_bfe_u32 v201, v44, 4, 4
        v_bfe_u32 v205, v45, 4, 4
        v_bfe_u32 v202, v44, 16, 4
        v_bfe_u32 v206, v45, 16, 4
        v_bfe_u32 v203, v44, 20, 4
        v_bfe_u32 v207, v45, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[104:111], v[48:49], v[200:201], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[48:49], v[204:205], v[112:119] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[168:175], v[52:53], v[200:201], v[168:175] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[176:183], v[52:53], v[204:205], v[176:183] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[50:51], v[202:203], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[50:51], v[206:207], v[112:119] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[168:175], v[54:55], v[202:203], v[168:175] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[176:183], v[54:55], v[206:207], v[176:183] neg_lo:[1,0,0]
        v_lshrrev_b32 v46, v3, v46
        v_lshrrev_b32 v47, v3, v47
        v_bfe_u32 v200, v46, 0, 4
        v_bfe_u32 v204, v47, 0, 4
        v_bfe_u32 v201, v46, 4, 4
        v_bfe_u32 v205, v47, 4, 4
        v_bfe_u32 v202, v46, 16, 4
        v_bfe_u32 v206, v47, 16, 4
        v_bfe_u32 v203, v46, 20, 4
        v_bfe_u32 v207, v47, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[120:127], v[48:49], v[200:201], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[48:49], v[204:205], v[128:135] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[184:191], v[52:53], v[200:201], v[184:191] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[192:199], v[52:53], v[204:205], v[192:199] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[50:51], v[202:203], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[50:51], v[206:207], v[128:135] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[184:191], v[54:55], v[202:203], v[184:191] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[192:199], v[54:55], v[206:207], v[192:199] neg_lo:[1,0,0]
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover2_past2
        global_load_dword v40, v1, s[4:5] offset:768
        global_load_dword v41, v1, s[4:5] offset:832
        global_load_dword v42, v1, s[4:5] offset:13184
        global_load_dword v43, v1, s[4:5] offset:13248
        global_load_dword v44, v1, s[4:5] offset:25600
        global_load_dword v45, v1, s[4:5] offset:25664
        global_load_dword v46, v1, s[4:5] offset:38016
        global_load_dword v47, v1, s[4:5] offset:38080
        global_load_dwordx4 v[48:51], v2, s[6:7] offset:3072
        global_load_dwordx4 v[52:55], v2, s[16:17] offset:3072
.Lover2_past2:
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover2_last3
        s_wait_loadcnt 30
        s_wait_dscnt 30
        s_branch .Lover2_there3
.Lover2_last3:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lover2_there3:
        v_lshrrev_b32 v56, v3, v56
        v_lshrrev_b32 v57, v3, v57
        v_bfe_u32 v200, v56, 0, 4
        v_bfe_u32 v204, v57, 0, 4
        v_bfe_u32 v201, v56, 4, 4
        v_bfe_u32 v205, v57, 4, 4
        v_bfe_u32 v202, v56, 16, 4
        v_bfe_u32 v206, v57, 16, 4
        v_bfe_u32 v203, v56, 20, 4
        v_bfe_u32 v207, v57, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[72:79], v[64:65], v[200:201], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[64:65], v[204:205], v[80:87] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[136:143], v[68:69], v[200:201], v[136:143] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[68:69], v[204:205], v[144:151] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[66:67], v[202:203], v[72:79] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[66:67], v[206:207], v[80:87] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[136:143], v[70:71], v[202:203], v[136:143] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[70:71], v[206:207], v[144:151] neg_lo:[1,0,0]
        v_lshrrev_b32 v58, v3, v58
        v_lshrrev_b32 v59, v3, v59
        v_bfe_u32 v200, v58, 0, 4
        v_bfe_u32 v204, v59, 0, 4
        v_bfe_u32 v201, v58, 4, 4
        v_bfe_u32 v205, v59, 4, 4
        v_bfe_u32 v202, v58, 16, 4
        v_bfe_u32 v206, v59, 16, 4
        v_bfe_u32 v203, v58, 20, 4
        v_bfe_u32 v207, v59, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[88:95], v[64:65], v[200:201], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[64:65], v[204:205], v[96:103] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[152:159], v[68:69], v[200:201], v[152:159] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[160:167], v[68:69], v[204:205], v[160:167] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[66:67], v[202:203], v[88:95] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[66:67], v[206:207], v[96:103] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[152:159], v[70:71], v[202:203], v[152:159] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[160:167], v[70:71], v[206:207], v[160:167] neg_lo:[1,0,0]
        v_lshrrev_b32 v60, v3, v60
        v_lshrrev_b32 v61, v3, v61
        v_bfe_u32 v200, v60, 0, 4
        v_bfe_u32 v204, v61, 0, 4
        v_bfe_u32 v201, v60, 4, 4
        v_bfe_u32 v205, v61, 4, 4
        v_bfe_u32 v202, v60, 16, 4
        v_bfe_u32 v206, v61, 16, 4
        v_bfe_u32 v203, v60, 20, 4
        v_bfe_u32 v207, v61, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[104:111], v[64:65], v[200:201], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[64:65], v[204:205], v[112:119] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[168:175], v[68:69], v[200:201], v[168:175] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[176:183], v[68:69], v[204:205], v[176:183] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[66:67], v[202:203], v[104:111] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[66:67], v[206:207], v[112:119] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[168:175], v[70:71], v[202:203], v[168:175] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[176:183], v[70:71], v[206:207], v[176:183] neg_lo:[1,0,0]
        v_lshrrev_b32 v62, v3, v62
        v_lshrrev_b32 v63, v3, v63
        v_bfe_u32 v200, v62, 0, 4
        v_bfe_u32 v204, v63, 0, 4
        v_bfe_u32 v201, v62, 4, 4
        v_bfe_u32 v205, v63, 4, 4
        v_bfe_u32 v202, v62, 16, 4
        v_bfe_u32 v206, v63, 16, 4
        v_bfe_u32 v203, v62, 20, 4
        v_bfe_u32 v207, v63, 20, 4
        v_mul_u32_u24 v200, v200, v5
        v_mul_u32_u24 v201, v201, v5
        v_mul_u32_u24 v202, v202, v5
        v_mul_u32_u24 v203, v203, v5
        v_mul_u32_u24 v204, v204, v5
        v_mul_u32_u24 v205, v205, v5
        v_mul_u32_u24 v206, v206, v5
        v_mul_u32_u24 v207, v207, v5
        v_and_b32 v200, v200, v6
        v_and_b32 v201, v201, v6
        v_and_b32 v202, v202, v6
        v_and_b32 v203, v203, v6
        v_and_b32 v204, v204, v6
        v_and_b32 v205, v205, v6
        v_and_b32 v206, v206, v6
        v_and_b32 v207, v207, v6
        v_wmma_i32_16x16x16_iu8 v[120:127], v[64:65], v[200:201], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[64:65], v[204:205], v[128:135] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[184:191], v[68:69], v[200:201], v[184:191] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[192:199], v[68:69], v[204:205], v[192:199] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[66:67], v[202:203], v[120:127] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[66:67], v[206:207], v[128:135] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[184:191], v[70:71], v[202:203], v[184:191] neg_lo:[1,0,0]
        v_wmma_i32_16x16x16_iu8 v[192:199], v[70:71], v[206:207], v[192:199] neg_lo:[1,0,0]
        s_cmp_eq_u32 s58, 23
        s_cbranch_scc1 .Lover2_past3
        global_load_dword v56, v1, s[4:5] offset:896
        global_load_dword v57, v1, s[4:5] offset:960
        global_load_dword v58, v1, s[4:5] offset:13312
        global_load_dword v59, v1, s[4:5] offset:13376
        global_load_dword v60, v1, s[4:5] offset:25728
        global_load_dword v61, v1, s[4:5] offset:25792
        global_load_dword v62, v1, s[4:5] offset:38144
        global_load_dword v63, v1, s[4:5] offset:38208
        global_load_dwordx4 v[64:67], v2, s[6:7] offset:3584
        global_load_dwordx4 v[68:71], v2, s[16:17] offset:3584
.Lover2_past3:
        v_add_nc_u32 v1, 512, v1
        v_add_nc_u32 v2, 2048, v2
        s_add_u32 s58, s58, 1
        s_cmp_lt_u32 s58, 24
        s_cbranch_scc1 .Lover2
        v_subrev_nc_u32 v1, 12288, v1
        v_subrev_nc_u32 v2, 49152, v2
.Lwalked:
        // register i of a tile has readout 8 h + i by the sixteen rows
        global_load_dword v8, v1, s[4:5] offset:12288
        global_load_dword v9, v1, s[4:5] offset:12352
        global_load_dword v10, v1, s[4:5] offset:24704
        global_load_dword v11, v1, s[4:5] offset:24768
        global_load_dword v12, v1, s[4:5] offset:37120
        global_load_dword v13, v1, s[4:5] offset:37184
        global_load_dword v14, v1, s[4:5] offset:49536
        global_load_dword v15, v1, s[4:5] offset:49600
        v_lshlrev_b32 v2, 5, v4
        global_load_dword v16, v2, s[6:7] offset:49152
        global_load_dword v17, v2, s[6:7] offset:49156
        global_load_dword v18, v2, s[6:7] offset:49160
        global_load_dword v19, v2, s[6:7] offset:49164
        global_load_dword v20, v2, s[6:7] offset:49168
        global_load_dword v21, v2, s[6:7] offset:49172
        global_load_dword v22, v2, s[6:7] offset:49176
        global_load_dword v23, v2, s[6:7] offset:49180
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v72, 1, v72
        v_sub_nc_u32 v72, v16, v72
        v_cvt_f32_i32 v72, v72
        v_mul_f32 v72, v8, v72
        v_ashrrev_i32 v26, 31, v72
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v72, v72, v26
        v_lshlrev_b32 v80, 1, v80
        v_sub_nc_u32 v80, v16, v80
        v_cvt_f32_i32 v80, v80
        v_mul_f32 v80, v9, v80
        v_ashrrev_i32 v27, 31, v80
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v80, v80, v27
        v_lshlrev_b32 v88, 1, v88
        v_sub_nc_u32 v88, v16, v88
        v_cvt_f32_i32 v88, v88
        v_mul_f32 v88, v10, v88
        v_ashrrev_i32 v28, 31, v88
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v88, v88, v28
        v_lshlrev_b32 v96, 1, v96
        v_sub_nc_u32 v96, v16, v96
        v_cvt_f32_i32 v96, v96
        v_mul_f32 v96, v11, v96
        v_ashrrev_i32 v29, 31, v96
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v96, v96, v29
        v_lshlrev_b32 v104, 1, v104
        v_sub_nc_u32 v104, v16, v104
        v_cvt_f32_i32 v104, v104
        v_mul_f32 v104, v12, v104
        v_ashrrev_i32 v26, 31, v104
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v104, v104, v26
        v_lshlrev_b32 v112, 1, v112
        v_sub_nc_u32 v112, v16, v112
        v_cvt_f32_i32 v112, v112
        v_mul_f32 v112, v13, v112
        v_ashrrev_i32 v27, 31, v112
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v112, v112, v27
        v_lshlrev_b32 v120, 1, v120
        v_sub_nc_u32 v120, v16, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v120, v14, v120
        v_ashrrev_i32 v28, 31, v120
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v120, v120, v28
        v_lshlrev_b32 v128, 1, v128
        v_sub_nc_u32 v128, v16, v128
        v_cvt_f32_i32 v128, v128
        v_mul_f32 v128, v15, v128
        v_ashrrev_i32 v29, 31, v128
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v128, v128, v29
        v_mov_b32 v24, v72
        v_max_i32 v24, v24, v80
        v_max_i32 v24, v24, v88
        v_max_i32 v24, v24, v96
        v_max_i32 v24, v24, v104
        v_max_i32 v24, v24, v112
        v_max_i32 v24, v24, v120
        v_max_i32 v24, v24, v128
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v128
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v120
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v112
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v104
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v88
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v72
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 0
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        v_lshlrev_b32 v73, 1, v73
        v_sub_nc_u32 v73, v17, v73
        v_cvt_f32_i32 v73, v73
        v_mul_f32 v73, v8, v73
        v_ashrrev_i32 v26, 31, v73
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v73, v73, v26
        v_lshlrev_b32 v81, 1, v81
        v_sub_nc_u32 v81, v17, v81
        v_cvt_f32_i32 v81, v81
        v_mul_f32 v81, v9, v81
        v_ashrrev_i32 v27, 31, v81
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v81, v81, v27
        v_lshlrev_b32 v89, 1, v89
        v_sub_nc_u32 v89, v17, v89
        v_cvt_f32_i32 v89, v89
        v_mul_f32 v89, v10, v89
        v_ashrrev_i32 v28, 31, v89
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v89, v89, v28
        v_lshlrev_b32 v97, 1, v97
        v_sub_nc_u32 v97, v17, v97
        v_cvt_f32_i32 v97, v97
        v_mul_f32 v97, v11, v97
        v_ashrrev_i32 v29, 31, v97
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v97, v97, v29
        v_lshlrev_b32 v105, 1, v105
        v_sub_nc_u32 v105, v17, v105
        v_cvt_f32_i32 v105, v105
        v_mul_f32 v105, v12, v105
        v_ashrrev_i32 v26, 31, v105
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v105, v105, v26
        v_lshlrev_b32 v113, 1, v113
        v_sub_nc_u32 v113, v17, v113
        v_cvt_f32_i32 v113, v113
        v_mul_f32 v113, v13, v113
        v_ashrrev_i32 v27, 31, v113
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v113, v113, v27
        v_lshlrev_b32 v121, 1, v121
        v_sub_nc_u32 v121, v17, v121
        v_cvt_f32_i32 v121, v121
        v_mul_f32 v121, v14, v121
        v_ashrrev_i32 v28, 31, v121
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v121, v121, v28
        v_lshlrev_b32 v129, 1, v129
        v_sub_nc_u32 v129, v17, v129
        v_cvt_f32_i32 v129, v129
        v_mul_f32 v129, v15, v129
        v_ashrrev_i32 v29, 31, v129
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v129, v129, v29
        v_mov_b32 v24, v73
        v_max_i32 v24, v24, v81
        v_max_i32 v24, v24, v89
        v_max_i32 v24, v24, v97
        v_max_i32 v24, v24, v105
        v_max_i32 v24, v24, v113
        v_max_i32 v24, v24, v121
        v_max_i32 v24, v24, v129
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v121
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v113
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v105
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v97
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v89
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v81
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v73
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 1
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        v_lshlrev_b32 v74, 1, v74
        v_sub_nc_u32 v74, v18, v74
        v_cvt_f32_i32 v74, v74
        v_mul_f32 v74, v8, v74
        v_ashrrev_i32 v26, 31, v74
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v74, v74, v26
        v_lshlrev_b32 v82, 1, v82
        v_sub_nc_u32 v82, v18, v82
        v_cvt_f32_i32 v82, v82
        v_mul_f32 v82, v9, v82
        v_ashrrev_i32 v27, 31, v82
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v82, v82, v27
        v_lshlrev_b32 v90, 1, v90
        v_sub_nc_u32 v90, v18, v90
        v_cvt_f32_i32 v90, v90
        v_mul_f32 v90, v10, v90
        v_ashrrev_i32 v28, 31, v90
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v90, v90, v28
        v_lshlrev_b32 v98, 1, v98
        v_sub_nc_u32 v98, v18, v98
        v_cvt_f32_i32 v98, v98
        v_mul_f32 v98, v11, v98
        v_ashrrev_i32 v29, 31, v98
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v98, v98, v29
        v_lshlrev_b32 v106, 1, v106
        v_sub_nc_u32 v106, v18, v106
        v_cvt_f32_i32 v106, v106
        v_mul_f32 v106, v12, v106
        v_ashrrev_i32 v26, 31, v106
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v106, v106, v26
        v_lshlrev_b32 v114, 1, v114
        v_sub_nc_u32 v114, v18, v114
        v_cvt_f32_i32 v114, v114
        v_mul_f32 v114, v13, v114
        v_ashrrev_i32 v27, 31, v114
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v114, v114, v27
        v_lshlrev_b32 v122, 1, v122
        v_sub_nc_u32 v122, v18, v122
        v_cvt_f32_i32 v122, v122
        v_mul_f32 v122, v14, v122
        v_ashrrev_i32 v28, 31, v122
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v122, v122, v28
        v_lshlrev_b32 v130, 1, v130
        v_sub_nc_u32 v130, v18, v130
        v_cvt_f32_i32 v130, v130
        v_mul_f32 v130, v15, v130
        v_ashrrev_i32 v29, 31, v130
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v130, v130, v29
        v_mov_b32 v24, v74
        v_max_i32 v24, v24, v82
        v_max_i32 v24, v24, v90
        v_max_i32 v24, v24, v98
        v_max_i32 v24, v24, v106
        v_max_i32 v24, v24, v114
        v_max_i32 v24, v24, v122
        v_max_i32 v24, v24, v130
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v130
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v122
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v114
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v106
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v98
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v90
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v82
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v74
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 2
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        v_lshlrev_b32 v75, 1, v75
        v_sub_nc_u32 v75, v19, v75
        v_cvt_f32_i32 v75, v75
        v_mul_f32 v75, v8, v75
        v_ashrrev_i32 v26, 31, v75
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v75, v75, v26
        v_lshlrev_b32 v83, 1, v83
        v_sub_nc_u32 v83, v19, v83
        v_cvt_f32_i32 v83, v83
        v_mul_f32 v83, v9, v83
        v_ashrrev_i32 v27, 31, v83
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v83, v83, v27
        v_lshlrev_b32 v91, 1, v91
        v_sub_nc_u32 v91, v19, v91
        v_cvt_f32_i32 v91, v91
        v_mul_f32 v91, v10, v91
        v_ashrrev_i32 v28, 31, v91
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v91, v91, v28
        v_lshlrev_b32 v99, 1, v99
        v_sub_nc_u32 v99, v19, v99
        v_cvt_f32_i32 v99, v99
        v_mul_f32 v99, v11, v99
        v_ashrrev_i32 v29, 31, v99
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v99, v99, v29
        v_lshlrev_b32 v107, 1, v107
        v_sub_nc_u32 v107, v19, v107
        v_cvt_f32_i32 v107, v107
        v_mul_f32 v107, v12, v107
        v_ashrrev_i32 v26, 31, v107
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v107, v107, v26
        v_lshlrev_b32 v115, 1, v115
        v_sub_nc_u32 v115, v19, v115
        v_cvt_f32_i32 v115, v115
        v_mul_f32 v115, v13, v115
        v_ashrrev_i32 v27, 31, v115
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v115, v115, v27
        v_lshlrev_b32 v123, 1, v123
        v_sub_nc_u32 v123, v19, v123
        v_cvt_f32_i32 v123, v123
        v_mul_f32 v123, v14, v123
        v_ashrrev_i32 v28, 31, v123
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v123, v123, v28
        v_lshlrev_b32 v131, 1, v131
        v_sub_nc_u32 v131, v19, v131
        v_cvt_f32_i32 v131, v131
        v_mul_f32 v131, v15, v131
        v_ashrrev_i32 v29, 31, v131
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v131, v131, v29
        v_mov_b32 v24, v75
        v_max_i32 v24, v24, v83
        v_max_i32 v24, v24, v91
        v_max_i32 v24, v24, v99
        v_max_i32 v24, v24, v107
        v_max_i32 v24, v24, v115
        v_max_i32 v24, v24, v123
        v_max_i32 v24, v24, v131
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v131
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v123
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v115
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v107
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v99
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v91
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v83
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v75
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 3
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        v_lshlrev_b32 v76, 1, v76
        v_sub_nc_u32 v76, v20, v76
        v_cvt_f32_i32 v76, v76
        v_mul_f32 v76, v8, v76
        v_ashrrev_i32 v26, 31, v76
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v76, v76, v26
        v_lshlrev_b32 v84, 1, v84
        v_sub_nc_u32 v84, v20, v84
        v_cvt_f32_i32 v84, v84
        v_mul_f32 v84, v9, v84
        v_ashrrev_i32 v27, 31, v84
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v84, v84, v27
        v_lshlrev_b32 v92, 1, v92
        v_sub_nc_u32 v92, v20, v92
        v_cvt_f32_i32 v92, v92
        v_mul_f32 v92, v10, v92
        v_ashrrev_i32 v28, 31, v92
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v92, v92, v28
        v_lshlrev_b32 v100, 1, v100
        v_sub_nc_u32 v100, v20, v100
        v_cvt_f32_i32 v100, v100
        v_mul_f32 v100, v11, v100
        v_ashrrev_i32 v29, 31, v100
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v100, v100, v29
        v_lshlrev_b32 v108, 1, v108
        v_sub_nc_u32 v108, v20, v108
        v_cvt_f32_i32 v108, v108
        v_mul_f32 v108, v12, v108
        v_ashrrev_i32 v26, 31, v108
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v108, v108, v26
        v_lshlrev_b32 v116, 1, v116
        v_sub_nc_u32 v116, v20, v116
        v_cvt_f32_i32 v116, v116
        v_mul_f32 v116, v13, v116
        v_ashrrev_i32 v27, 31, v116
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v116, v116, v27
        v_lshlrev_b32 v124, 1, v124
        v_sub_nc_u32 v124, v20, v124
        v_cvt_f32_i32 v124, v124
        v_mul_f32 v124, v14, v124
        v_ashrrev_i32 v28, 31, v124
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v124, v124, v28
        v_lshlrev_b32 v132, 1, v132
        v_sub_nc_u32 v132, v20, v132
        v_cvt_f32_i32 v132, v132
        v_mul_f32 v132, v15, v132
        v_ashrrev_i32 v29, 31, v132
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v132, v132, v29
        v_mov_b32 v24, v76
        v_max_i32 v24, v24, v84
        v_max_i32 v24, v24, v92
        v_max_i32 v24, v24, v100
        v_max_i32 v24, v24, v108
        v_max_i32 v24, v24, v116
        v_max_i32 v24, v24, v124
        v_max_i32 v24, v24, v132
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v132
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v124
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v116
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v108
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v100
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v92
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v84
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v76
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 4
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        v_lshlrev_b32 v77, 1, v77
        v_sub_nc_u32 v77, v21, v77
        v_cvt_f32_i32 v77, v77
        v_mul_f32 v77, v8, v77
        v_ashrrev_i32 v26, 31, v77
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v77, v77, v26
        v_lshlrev_b32 v85, 1, v85
        v_sub_nc_u32 v85, v21, v85
        v_cvt_f32_i32 v85, v85
        v_mul_f32 v85, v9, v85
        v_ashrrev_i32 v27, 31, v85
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v85, v85, v27
        v_lshlrev_b32 v93, 1, v93
        v_sub_nc_u32 v93, v21, v93
        v_cvt_f32_i32 v93, v93
        v_mul_f32 v93, v10, v93
        v_ashrrev_i32 v28, 31, v93
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v93, v93, v28
        v_lshlrev_b32 v101, 1, v101
        v_sub_nc_u32 v101, v21, v101
        v_cvt_f32_i32 v101, v101
        v_mul_f32 v101, v11, v101
        v_ashrrev_i32 v29, 31, v101
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v101, v101, v29
        v_lshlrev_b32 v109, 1, v109
        v_sub_nc_u32 v109, v21, v109
        v_cvt_f32_i32 v109, v109
        v_mul_f32 v109, v12, v109
        v_ashrrev_i32 v26, 31, v109
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v109, v109, v26
        v_lshlrev_b32 v117, 1, v117
        v_sub_nc_u32 v117, v21, v117
        v_cvt_f32_i32 v117, v117
        v_mul_f32 v117, v13, v117
        v_ashrrev_i32 v27, 31, v117
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v117, v117, v27
        v_lshlrev_b32 v125, 1, v125
        v_sub_nc_u32 v125, v21, v125
        v_cvt_f32_i32 v125, v125
        v_mul_f32 v125, v14, v125
        v_ashrrev_i32 v28, 31, v125
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v125, v125, v28
        v_lshlrev_b32 v133, 1, v133
        v_sub_nc_u32 v133, v21, v133
        v_cvt_f32_i32 v133, v133
        v_mul_f32 v133, v15, v133
        v_ashrrev_i32 v29, 31, v133
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v133, v133, v29
        v_mov_b32 v24, v77
        v_max_i32 v24, v24, v85
        v_max_i32 v24, v24, v93
        v_max_i32 v24, v24, v101
        v_max_i32 v24, v24, v109
        v_max_i32 v24, v24, v117
        v_max_i32 v24, v24, v125
        v_max_i32 v24, v24, v133
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v133
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v125
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v117
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v109
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v101
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v93
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v85
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v77
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 5
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        v_lshlrev_b32 v78, 1, v78
        v_sub_nc_u32 v78, v22, v78
        v_cvt_f32_i32 v78, v78
        v_mul_f32 v78, v8, v78
        v_ashrrev_i32 v26, 31, v78
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v78, v78, v26
        v_lshlrev_b32 v86, 1, v86
        v_sub_nc_u32 v86, v22, v86
        v_cvt_f32_i32 v86, v86
        v_mul_f32 v86, v9, v86
        v_ashrrev_i32 v27, 31, v86
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v86, v86, v27
        v_lshlrev_b32 v94, 1, v94
        v_sub_nc_u32 v94, v22, v94
        v_cvt_f32_i32 v94, v94
        v_mul_f32 v94, v10, v94
        v_ashrrev_i32 v28, 31, v94
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v94, v94, v28
        v_lshlrev_b32 v102, 1, v102
        v_sub_nc_u32 v102, v22, v102
        v_cvt_f32_i32 v102, v102
        v_mul_f32 v102, v11, v102
        v_ashrrev_i32 v29, 31, v102
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v102, v102, v29
        v_lshlrev_b32 v110, 1, v110
        v_sub_nc_u32 v110, v22, v110
        v_cvt_f32_i32 v110, v110
        v_mul_f32 v110, v12, v110
        v_ashrrev_i32 v26, 31, v110
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v110, v110, v26
        v_lshlrev_b32 v118, 1, v118
        v_sub_nc_u32 v118, v22, v118
        v_cvt_f32_i32 v118, v118
        v_mul_f32 v118, v13, v118
        v_ashrrev_i32 v27, 31, v118
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v118, v118, v27
        v_lshlrev_b32 v126, 1, v126
        v_sub_nc_u32 v126, v22, v126
        v_cvt_f32_i32 v126, v126
        v_mul_f32 v126, v14, v126
        v_ashrrev_i32 v28, 31, v126
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v126, v126, v28
        v_lshlrev_b32 v134, 1, v134
        v_sub_nc_u32 v134, v22, v134
        v_cvt_f32_i32 v134, v134
        v_mul_f32 v134, v15, v134
        v_ashrrev_i32 v29, 31, v134
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v134, v134, v29
        v_mov_b32 v24, v78
        v_max_i32 v24, v24, v86
        v_max_i32 v24, v24, v94
        v_max_i32 v24, v24, v102
        v_max_i32 v24, v24, v110
        v_max_i32 v24, v24, v118
        v_max_i32 v24, v24, v126
        v_max_i32 v24, v24, v134
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v126
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v118
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v110
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v94
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v86
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v78
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 6
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        v_lshlrev_b32 v79, 1, v79
        v_sub_nc_u32 v79, v23, v79
        v_cvt_f32_i32 v79, v79
        v_mul_f32 v79, v8, v79
        v_ashrrev_i32 v26, 31, v79
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v79, v79, v26
        v_lshlrev_b32 v87, 1, v87
        v_sub_nc_u32 v87, v23, v87
        v_cvt_f32_i32 v87, v87
        v_mul_f32 v87, v9, v87
        v_ashrrev_i32 v27, 31, v87
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v87, v87, v27
        v_lshlrev_b32 v95, 1, v95
        v_sub_nc_u32 v95, v23, v95
        v_cvt_f32_i32 v95, v95
        v_mul_f32 v95, v10, v95
        v_ashrrev_i32 v28, 31, v95
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v95, v95, v28
        v_lshlrev_b32 v103, 1, v103
        v_sub_nc_u32 v103, v23, v103
        v_cvt_f32_i32 v103, v103
        v_mul_f32 v103, v11, v103
        v_ashrrev_i32 v29, 31, v103
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v103, v103, v29
        v_lshlrev_b32 v111, 1, v111
        v_sub_nc_u32 v111, v23, v111
        v_cvt_f32_i32 v111, v111
        v_mul_f32 v111, v12, v111
        v_ashrrev_i32 v26, 31, v111
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v111, v111, v26
        v_lshlrev_b32 v119, 1, v119
        v_sub_nc_u32 v119, v23, v119
        v_cvt_f32_i32 v119, v119
        v_mul_f32 v119, v13, v119
        v_ashrrev_i32 v27, 31, v119
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v119, v119, v27
        v_lshlrev_b32 v127, 1, v127
        v_sub_nc_u32 v127, v23, v127
        v_cvt_f32_i32 v127, v127
        v_mul_f32 v127, v14, v127
        v_ashrrev_i32 v28, 31, v127
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v127, v127, v28
        v_lshlrev_b32 v135, 1, v135
        v_sub_nc_u32 v135, v23, v135
        v_cvt_f32_i32 v135, v135
        v_mul_f32 v135, v15, v135
        v_ashrrev_i32 v29, 31, v135
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v135, v135, v29
        v_mov_b32 v24, v79
        v_max_i32 v24, v24, v87
        v_max_i32 v24, v24, v95
        v_max_i32 v24, v24, v103
        v_max_i32 v24, v24, v111
        v_max_i32 v24, v24, v119
        v_max_i32 v24, v24, v127
        v_max_i32 v24, v24, v135
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v135
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v127
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v119
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v111
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v103
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v95
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v87
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v79
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 7
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s10, 16
        s_cbranch_scc1 .Lranked1
        global_load_dword v16, v2, s[16:17] offset:49152
        global_load_dword v17, v2, s[16:17] offset:49156
        global_load_dword v18, v2, s[16:17] offset:49160
        global_load_dword v19, v2, s[16:17] offset:49164
        global_load_dword v20, v2, s[16:17] offset:49168
        global_load_dword v21, v2, s[16:17] offset:49172
        global_load_dword v22, v2, s[16:17] offset:49176
        global_load_dword v23, v2, s[16:17] offset:49180
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v136, 1, v136
        v_sub_nc_u32 v136, v16, v136
        v_cvt_f32_i32 v136, v136
        v_mul_f32 v136, v8, v136
        v_ashrrev_i32 v26, 31, v136
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v136, v136, v26
        v_lshlrev_b32 v144, 1, v144
        v_sub_nc_u32 v144, v16, v144
        v_cvt_f32_i32 v144, v144
        v_mul_f32 v144, v9, v144
        v_ashrrev_i32 v27, 31, v144
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v144, v144, v27
        v_lshlrev_b32 v152, 1, v152
        v_sub_nc_u32 v152, v16, v152
        v_cvt_f32_i32 v152, v152
        v_mul_f32 v152, v10, v152
        v_ashrrev_i32 v28, 31, v152
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v152, v152, v28
        v_lshlrev_b32 v160, 1, v160
        v_sub_nc_u32 v160, v16, v160
        v_cvt_f32_i32 v160, v160
        v_mul_f32 v160, v11, v160
        v_ashrrev_i32 v29, 31, v160
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v160, v160, v29
        v_lshlrev_b32 v168, 1, v168
        v_sub_nc_u32 v168, v16, v168
        v_cvt_f32_i32 v168, v168
        v_mul_f32 v168, v12, v168
        v_ashrrev_i32 v26, 31, v168
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v168, v168, v26
        v_lshlrev_b32 v176, 1, v176
        v_sub_nc_u32 v176, v16, v176
        v_cvt_f32_i32 v176, v176
        v_mul_f32 v176, v13, v176
        v_ashrrev_i32 v27, 31, v176
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v176, v176, v27
        v_lshlrev_b32 v184, 1, v184
        v_sub_nc_u32 v184, v16, v184
        v_cvt_f32_i32 v184, v184
        v_mul_f32 v184, v14, v184
        v_ashrrev_i32 v28, 31, v184
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v184, v184, v28
        v_lshlrev_b32 v192, 1, v192
        v_sub_nc_u32 v192, v16, v192
        v_cvt_f32_i32 v192, v192
        v_mul_f32 v192, v15, v192
        v_ashrrev_i32 v29, 31, v192
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v192, v192, v29
        v_mov_b32 v24, v136
        v_max_i32 v24, v24, v144
        v_max_i32 v24, v24, v152
        v_max_i32 v24, v24, v160
        v_max_i32 v24, v24, v168
        v_max_i32 v24, v24, v176
        v_max_i32 v24, v24, v184
        v_max_i32 v24, v24, v192
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v192
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v184
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v176
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v168
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v152
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v144
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v136
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 16
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        v_lshlrev_b32 v137, 1, v137
        v_sub_nc_u32 v137, v17, v137
        v_cvt_f32_i32 v137, v137
        v_mul_f32 v137, v8, v137
        v_ashrrev_i32 v26, 31, v137
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v137, v137, v26
        v_lshlrev_b32 v145, 1, v145
        v_sub_nc_u32 v145, v17, v145
        v_cvt_f32_i32 v145, v145
        v_mul_f32 v145, v9, v145
        v_ashrrev_i32 v27, 31, v145
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v145, v145, v27
        v_lshlrev_b32 v153, 1, v153
        v_sub_nc_u32 v153, v17, v153
        v_cvt_f32_i32 v153, v153
        v_mul_f32 v153, v10, v153
        v_ashrrev_i32 v28, 31, v153
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v153, v153, v28
        v_lshlrev_b32 v161, 1, v161
        v_sub_nc_u32 v161, v17, v161
        v_cvt_f32_i32 v161, v161
        v_mul_f32 v161, v11, v161
        v_ashrrev_i32 v29, 31, v161
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v161, v161, v29
        v_lshlrev_b32 v169, 1, v169
        v_sub_nc_u32 v169, v17, v169
        v_cvt_f32_i32 v169, v169
        v_mul_f32 v169, v12, v169
        v_ashrrev_i32 v26, 31, v169
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v169, v169, v26
        v_lshlrev_b32 v177, 1, v177
        v_sub_nc_u32 v177, v17, v177
        v_cvt_f32_i32 v177, v177
        v_mul_f32 v177, v13, v177
        v_ashrrev_i32 v27, 31, v177
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v177, v177, v27
        v_lshlrev_b32 v185, 1, v185
        v_sub_nc_u32 v185, v17, v185
        v_cvt_f32_i32 v185, v185
        v_mul_f32 v185, v14, v185
        v_ashrrev_i32 v28, 31, v185
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v185, v185, v28
        v_lshlrev_b32 v193, 1, v193
        v_sub_nc_u32 v193, v17, v193
        v_cvt_f32_i32 v193, v193
        v_mul_f32 v193, v15, v193
        v_ashrrev_i32 v29, 31, v193
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v193, v193, v29
        v_mov_b32 v24, v137
        v_max_i32 v24, v24, v145
        v_max_i32 v24, v24, v153
        v_max_i32 v24, v24, v161
        v_max_i32 v24, v24, v169
        v_max_i32 v24, v24, v177
        v_max_i32 v24, v24, v185
        v_max_i32 v24, v24, v193
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v193
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v185
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v177
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v169
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v161
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v153
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v145
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v137
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 17
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        v_lshlrev_b32 v138, 1, v138
        v_sub_nc_u32 v138, v18, v138
        v_cvt_f32_i32 v138, v138
        v_mul_f32 v138, v8, v138
        v_ashrrev_i32 v26, 31, v138
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v138, v138, v26
        v_lshlrev_b32 v146, 1, v146
        v_sub_nc_u32 v146, v18, v146
        v_cvt_f32_i32 v146, v146
        v_mul_f32 v146, v9, v146
        v_ashrrev_i32 v27, 31, v146
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v146, v146, v27
        v_lshlrev_b32 v154, 1, v154
        v_sub_nc_u32 v154, v18, v154
        v_cvt_f32_i32 v154, v154
        v_mul_f32 v154, v10, v154
        v_ashrrev_i32 v28, 31, v154
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v154, v154, v28
        v_lshlrev_b32 v162, 1, v162
        v_sub_nc_u32 v162, v18, v162
        v_cvt_f32_i32 v162, v162
        v_mul_f32 v162, v11, v162
        v_ashrrev_i32 v29, 31, v162
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v162, v162, v29
        v_lshlrev_b32 v170, 1, v170
        v_sub_nc_u32 v170, v18, v170
        v_cvt_f32_i32 v170, v170
        v_mul_f32 v170, v12, v170
        v_ashrrev_i32 v26, 31, v170
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v170, v170, v26
        v_lshlrev_b32 v178, 1, v178
        v_sub_nc_u32 v178, v18, v178
        v_cvt_f32_i32 v178, v178
        v_mul_f32 v178, v13, v178
        v_ashrrev_i32 v27, 31, v178
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v178, v178, v27
        v_lshlrev_b32 v186, 1, v186
        v_sub_nc_u32 v186, v18, v186
        v_cvt_f32_i32 v186, v186
        v_mul_f32 v186, v14, v186
        v_ashrrev_i32 v28, 31, v186
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v186, v186, v28
        v_lshlrev_b32 v194, 1, v194
        v_sub_nc_u32 v194, v18, v194
        v_cvt_f32_i32 v194, v194
        v_mul_f32 v194, v15, v194
        v_ashrrev_i32 v29, 31, v194
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v194, v194, v29
        v_mov_b32 v24, v138
        v_max_i32 v24, v24, v146
        v_max_i32 v24, v24, v154
        v_max_i32 v24, v24, v162
        v_max_i32 v24, v24, v170
        v_max_i32 v24, v24, v178
        v_max_i32 v24, v24, v186
        v_max_i32 v24, v24, v194
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v194
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v186
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v178
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v170
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v162
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v154
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v146
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v138
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 18
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        v_lshlrev_b32 v139, 1, v139
        v_sub_nc_u32 v139, v19, v139
        v_cvt_f32_i32 v139, v139
        v_mul_f32 v139, v8, v139
        v_ashrrev_i32 v26, 31, v139
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v139, v139, v26
        v_lshlrev_b32 v147, 1, v147
        v_sub_nc_u32 v147, v19, v147
        v_cvt_f32_i32 v147, v147
        v_mul_f32 v147, v9, v147
        v_ashrrev_i32 v27, 31, v147
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v147, v147, v27
        v_lshlrev_b32 v155, 1, v155
        v_sub_nc_u32 v155, v19, v155
        v_cvt_f32_i32 v155, v155
        v_mul_f32 v155, v10, v155
        v_ashrrev_i32 v28, 31, v155
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v155, v155, v28
        v_lshlrev_b32 v163, 1, v163
        v_sub_nc_u32 v163, v19, v163
        v_cvt_f32_i32 v163, v163
        v_mul_f32 v163, v11, v163
        v_ashrrev_i32 v29, 31, v163
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v163, v163, v29
        v_lshlrev_b32 v171, 1, v171
        v_sub_nc_u32 v171, v19, v171
        v_cvt_f32_i32 v171, v171
        v_mul_f32 v171, v12, v171
        v_ashrrev_i32 v26, 31, v171
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v171, v171, v26
        v_lshlrev_b32 v179, 1, v179
        v_sub_nc_u32 v179, v19, v179
        v_cvt_f32_i32 v179, v179
        v_mul_f32 v179, v13, v179
        v_ashrrev_i32 v27, 31, v179
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v179, v179, v27
        v_lshlrev_b32 v187, 1, v187
        v_sub_nc_u32 v187, v19, v187
        v_cvt_f32_i32 v187, v187
        v_mul_f32 v187, v14, v187
        v_ashrrev_i32 v28, 31, v187
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v187, v187, v28
        v_lshlrev_b32 v195, 1, v195
        v_sub_nc_u32 v195, v19, v195
        v_cvt_f32_i32 v195, v195
        v_mul_f32 v195, v15, v195
        v_ashrrev_i32 v29, 31, v195
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v195, v195, v29
        v_mov_b32 v24, v139
        v_max_i32 v24, v24, v147
        v_max_i32 v24, v24, v155
        v_max_i32 v24, v24, v163
        v_max_i32 v24, v24, v171
        v_max_i32 v24, v24, v179
        v_max_i32 v24, v24, v187
        v_max_i32 v24, v24, v195
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v195
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v187
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v179
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v171
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v163
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v155
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v147
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v139
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 19
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        v_lshlrev_b32 v140, 1, v140
        v_sub_nc_u32 v140, v20, v140
        v_cvt_f32_i32 v140, v140
        v_mul_f32 v140, v8, v140
        v_ashrrev_i32 v26, 31, v140
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v140, v140, v26
        v_lshlrev_b32 v148, 1, v148
        v_sub_nc_u32 v148, v20, v148
        v_cvt_f32_i32 v148, v148
        v_mul_f32 v148, v9, v148
        v_ashrrev_i32 v27, 31, v148
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v148, v148, v27
        v_lshlrev_b32 v156, 1, v156
        v_sub_nc_u32 v156, v20, v156
        v_cvt_f32_i32 v156, v156
        v_mul_f32 v156, v10, v156
        v_ashrrev_i32 v28, 31, v156
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v156, v156, v28
        v_lshlrev_b32 v164, 1, v164
        v_sub_nc_u32 v164, v20, v164
        v_cvt_f32_i32 v164, v164
        v_mul_f32 v164, v11, v164
        v_ashrrev_i32 v29, 31, v164
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v164, v164, v29
        v_lshlrev_b32 v172, 1, v172
        v_sub_nc_u32 v172, v20, v172
        v_cvt_f32_i32 v172, v172
        v_mul_f32 v172, v12, v172
        v_ashrrev_i32 v26, 31, v172
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v172, v172, v26
        v_lshlrev_b32 v180, 1, v180
        v_sub_nc_u32 v180, v20, v180
        v_cvt_f32_i32 v180, v180
        v_mul_f32 v180, v13, v180
        v_ashrrev_i32 v27, 31, v180
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v180, v180, v27
        v_lshlrev_b32 v188, 1, v188
        v_sub_nc_u32 v188, v20, v188
        v_cvt_f32_i32 v188, v188
        v_mul_f32 v188, v14, v188
        v_ashrrev_i32 v28, 31, v188
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v188, v188, v28
        v_lshlrev_b32 v196, 1, v196
        v_sub_nc_u32 v196, v20, v196
        v_cvt_f32_i32 v196, v196
        v_mul_f32 v196, v15, v196
        v_ashrrev_i32 v29, 31, v196
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v196, v196, v29
        v_mov_b32 v24, v140
        v_max_i32 v24, v24, v148
        v_max_i32 v24, v24, v156
        v_max_i32 v24, v24, v164
        v_max_i32 v24, v24, v172
        v_max_i32 v24, v24, v180
        v_max_i32 v24, v24, v188
        v_max_i32 v24, v24, v196
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v196
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v188
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v180
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v172
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v164
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v156
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v148
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v140
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 20
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        v_lshlrev_b32 v141, 1, v141
        v_sub_nc_u32 v141, v21, v141
        v_cvt_f32_i32 v141, v141
        v_mul_f32 v141, v8, v141
        v_ashrrev_i32 v26, 31, v141
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v141, v141, v26
        v_lshlrev_b32 v149, 1, v149
        v_sub_nc_u32 v149, v21, v149
        v_cvt_f32_i32 v149, v149
        v_mul_f32 v149, v9, v149
        v_ashrrev_i32 v27, 31, v149
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v149, v149, v27
        v_lshlrev_b32 v157, 1, v157
        v_sub_nc_u32 v157, v21, v157
        v_cvt_f32_i32 v157, v157
        v_mul_f32 v157, v10, v157
        v_ashrrev_i32 v28, 31, v157
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v157, v157, v28
        v_lshlrev_b32 v165, 1, v165
        v_sub_nc_u32 v165, v21, v165
        v_cvt_f32_i32 v165, v165
        v_mul_f32 v165, v11, v165
        v_ashrrev_i32 v29, 31, v165
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v165, v165, v29
        v_lshlrev_b32 v173, 1, v173
        v_sub_nc_u32 v173, v21, v173
        v_cvt_f32_i32 v173, v173
        v_mul_f32 v173, v12, v173
        v_ashrrev_i32 v26, 31, v173
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v173, v173, v26
        v_lshlrev_b32 v181, 1, v181
        v_sub_nc_u32 v181, v21, v181
        v_cvt_f32_i32 v181, v181
        v_mul_f32 v181, v13, v181
        v_ashrrev_i32 v27, 31, v181
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v181, v181, v27
        v_lshlrev_b32 v189, 1, v189
        v_sub_nc_u32 v189, v21, v189
        v_cvt_f32_i32 v189, v189
        v_mul_f32 v189, v14, v189
        v_ashrrev_i32 v28, 31, v189
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v189, v189, v28
        v_lshlrev_b32 v197, 1, v197
        v_sub_nc_u32 v197, v21, v197
        v_cvt_f32_i32 v197, v197
        v_mul_f32 v197, v15, v197
        v_ashrrev_i32 v29, 31, v197
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v197, v197, v29
        v_mov_b32 v24, v141
        v_max_i32 v24, v24, v149
        v_max_i32 v24, v24, v157
        v_max_i32 v24, v24, v165
        v_max_i32 v24, v24, v173
        v_max_i32 v24, v24, v181
        v_max_i32 v24, v24, v189
        v_max_i32 v24, v24, v197
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v197
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v189
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v181
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v173
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v165
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v149
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v141
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 21
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        v_lshlrev_b32 v142, 1, v142
        v_sub_nc_u32 v142, v22, v142
        v_cvt_f32_i32 v142, v142
        v_mul_f32 v142, v8, v142
        v_ashrrev_i32 v26, 31, v142
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v142, v142, v26
        v_lshlrev_b32 v150, 1, v150
        v_sub_nc_u32 v150, v22, v150
        v_cvt_f32_i32 v150, v150
        v_mul_f32 v150, v9, v150
        v_ashrrev_i32 v27, 31, v150
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v150, v150, v27
        v_lshlrev_b32 v158, 1, v158
        v_sub_nc_u32 v158, v22, v158
        v_cvt_f32_i32 v158, v158
        v_mul_f32 v158, v10, v158
        v_ashrrev_i32 v28, 31, v158
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v158, v158, v28
        v_lshlrev_b32 v166, 1, v166
        v_sub_nc_u32 v166, v22, v166
        v_cvt_f32_i32 v166, v166
        v_mul_f32 v166, v11, v166
        v_ashrrev_i32 v29, 31, v166
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v166, v166, v29
        v_lshlrev_b32 v174, 1, v174
        v_sub_nc_u32 v174, v22, v174
        v_cvt_f32_i32 v174, v174
        v_mul_f32 v174, v12, v174
        v_ashrrev_i32 v26, 31, v174
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v174, v174, v26
        v_lshlrev_b32 v182, 1, v182
        v_sub_nc_u32 v182, v22, v182
        v_cvt_f32_i32 v182, v182
        v_mul_f32 v182, v13, v182
        v_ashrrev_i32 v27, 31, v182
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v182, v182, v27
        v_lshlrev_b32 v190, 1, v190
        v_sub_nc_u32 v190, v22, v190
        v_cvt_f32_i32 v190, v190
        v_mul_f32 v190, v14, v190
        v_ashrrev_i32 v28, 31, v190
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v190, v190, v28
        v_lshlrev_b32 v198, 1, v198
        v_sub_nc_u32 v198, v22, v198
        v_cvt_f32_i32 v198, v198
        v_mul_f32 v198, v15, v198
        v_ashrrev_i32 v29, 31, v198
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v198, v198, v29
        v_mov_b32 v24, v142
        v_max_i32 v24, v24, v150
        v_max_i32 v24, v24, v158
        v_max_i32 v24, v24, v166
        v_max_i32 v24, v24, v174
        v_max_i32 v24, v24, v182
        v_max_i32 v24, v24, v190
        v_max_i32 v24, v24, v198
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v198
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v190
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v182
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v174
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v166
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v158
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v150
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v142
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 22
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
        v_lshlrev_b32 v143, 1, v143
        v_sub_nc_u32 v143, v23, v143
        v_cvt_f32_i32 v143, v143
        v_mul_f32 v143, v8, v143
        v_ashrrev_i32 v26, 31, v143
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v143, v143, v26
        v_lshlrev_b32 v151, 1, v151
        v_sub_nc_u32 v151, v23, v151
        v_cvt_f32_i32 v151, v151
        v_mul_f32 v151, v9, v151
        v_ashrrev_i32 v27, 31, v151
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v151, v151, v27
        v_lshlrev_b32 v159, 1, v159
        v_sub_nc_u32 v159, v23, v159
        v_cvt_f32_i32 v159, v159
        v_mul_f32 v159, v10, v159
        v_ashrrev_i32 v28, 31, v159
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v159, v159, v28
        v_lshlrev_b32 v167, 1, v167
        v_sub_nc_u32 v167, v23, v167
        v_cvt_f32_i32 v167, v167
        v_mul_f32 v167, v11, v167
        v_ashrrev_i32 v29, 31, v167
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v167, v167, v29
        v_lshlrev_b32 v175, 1, v175
        v_sub_nc_u32 v175, v23, v175
        v_cvt_f32_i32 v175, v175
        v_mul_f32 v175, v12, v175
        v_ashrrev_i32 v26, 31, v175
        v_lshrrev_b32 v26, 1, v26
        v_xor_b32 v175, v175, v26
        v_lshlrev_b32 v183, 1, v183
        v_sub_nc_u32 v183, v23, v183
        v_cvt_f32_i32 v183, v183
        v_mul_f32 v183, v13, v183
        v_ashrrev_i32 v27, 31, v183
        v_lshrrev_b32 v27, 1, v27
        v_xor_b32 v183, v183, v27
        v_lshlrev_b32 v191, 1, v191
        v_sub_nc_u32 v191, v23, v191
        v_cvt_f32_i32 v191, v191
        v_mul_f32 v191, v14, v191
        v_ashrrev_i32 v28, 31, v191
        v_lshrrev_b32 v28, 1, v28
        v_xor_b32 v191, v191, v28
        v_lshlrev_b32 v199, 1, v199
        v_sub_nc_u32 v199, v23, v199
        v_cvt_f32_i32 v199, v199
        v_mul_f32 v199, v15, v199
        v_ashrrev_i32 v29, 31, v199
        v_lshrrev_b32 v29, 1, v29
        v_xor_b32 v199, v199, v29
        v_mov_b32 v24, v143
        v_max_i32 v24, v24, v151
        v_max_i32 v24, v24, v159
        v_max_i32 v24, v24, v167
        v_max_i32 v24, v24, v175
        v_max_i32 v24, v24, v183
        v_max_i32 v24, v24, v191
        v_max_i32 v24, v24, v199
        v_mov_b32_dpp v26, v24 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32_dpp v26, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_i32 v24, v26, v24
        v_mov_b32 v25, -1
        v_cmp_ne_i32 vcc_lo, v24, v199
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 112, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v191
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 96, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v183
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 80, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v175
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 64, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v167
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 48, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v159
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 32, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v151
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 16, v25, vcc_lo
        v_cmp_ne_i32 vcc_lo, v24, v143
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, 0, v25, vcc_lo
        v_or_b32 v25, v25, v7
        v_mov_b32_dpp v26, v25 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_mov_b32_dpp v26, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v25, v26, v25
        v_add_nc_u32 v25, s14, v25
        v_lshl_add_u32 v26, v4, 3, 23
        s_mov_b32 exec_lo, 0x10001
        v_cmpx_gt_u32 s10, v26
        v_lshlrev_b32 v26, 14, v26
        global_store_dwordx2 v26, v[24:25], s[8:9]
        s_mov_b32 exec_lo, -1
.Lranked1:
        s_endpgm
