// =============================================================================
// File: q4_gemm_wmma_sq_gfx1201_v1.s
// Description: gfx1201 Q4_K by Q8_1 matrix product on INT8 WMMA with a square 32 by 32 block per wave. A square block moves 36 percent fewer operand bytes than the same work shaped 16 by 64, because the weight and activation edges are balanced.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_gemm_wmma_sq_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_waitcnt lgkmcnt(0)
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 64
        s_lshl_b32 s19, s15, 7
        s_mul_i32 s18, s10, 144
        s_mul_i32 s20, s10, 384
        v_and_b32 v178, 1, v2
        v_mul_u32_u24 v177, 32, v178
        v_add_u32 v177, s17, v177
        v_lshrrev_b32 v189, 1, v2
        v_mul_u32_u24 v189, 32, v189
        v_add_u32 v189, s19, v189
        v_add_u32 v178, v177, v1
        v_mul_lo_u32 v168, s18, v178
        v_lshlrev_b32 v179, 3, v4
        v_add_u32 v178, 0, v3
        v_add_u32 v178, v177, v178
        v_mul_lo_u32 v169, s18, v178
        v_add_u32 v169, v179, v169
        v_add_u32 v169, 16, v169
        v_add_u32 v178, 16, v3
        v_add_u32 v178, v177, v178
        v_mul_lo_u32 v170, s18, v178
        v_add_u32 v170, v179, v170
        v_add_u32 v170, 16, v170
        v_add_u32 v178, 0, v3
        v_add_u32 v178, v189, v178
        v_mul_lo_u32 v173, s20, v178
        v_add_u32 v171, v179, v173
        v_add_u32 v171, 16, v171
        v_add_u32 v178, 16, v3
        v_add_u32 v178, v189, v178
        v_mul_lo_u32 v174, s20, v178
        v_add_u32 v172, v179, v174
        v_add_u32 v172, 16, v172
        v_mul_u32_u24 v175, 2048, v2
        v_mov_b32 v176, v175
        v_lshlrev_b32 v178, 2, v1
        v_add_u32 v176, v178, v176
        v_lshlrev_b32 v178, 5, v4
        v_add_u32 v175, v178, v175
        v_mov_b32 v160, 0
        v_mov_b32 v161, 0
        v_mov_b32 v162, 0
        v_mov_b32 v163, 0
        v_mov_b32 v164, 0
        v_mov_b32 v165, 0
        v_mov_b32 v166, 0
        v_mov_b32 v167, 0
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
        s_mov_b32 s21, 0
.Lsuperblock:
        global_load_dwordx4 v[178:181], v168, s[6:7]
        s_waitcnt vmcnt(0)
        v_cvt_f32_f16 v182, v178
        v_lshrrev_b32 v183, 16, v178
        v_cvt_f32_f16 v183, v183
        v_xor_b32 v183, 0x80000000, v183
        v_bfe_u32 v184, v179, 0, 6
        v_bfe_u32 v185, v180, 0, 6
        v_cvt_f32_u32 v120, v184
        v_cvt_f32_u32 v136, v185
        v_mul_f32 v120, v182, v120
        v_mul_f32 v136, v183, v136
        v_bfe_u32 v184, v179, 8, 6
        v_bfe_u32 v185, v180, 8, 6
        v_cvt_f32_u32 v121, v184
        v_cvt_f32_u32 v137, v185
        v_mul_f32 v121, v182, v121
        v_mul_f32 v137, v183, v137
        v_bfe_u32 v184, v179, 16, 6
        v_bfe_u32 v185, v180, 16, 6
        v_cvt_f32_u32 v122, v184
        v_cvt_f32_u32 v138, v185
        v_mul_f32 v122, v182, v122
        v_mul_f32 v138, v183, v138
        v_bfe_u32 v184, v179, 24, 6
        v_bfe_u32 v185, v180, 24, 6
        v_cvt_f32_u32 v123, v184
        v_cvt_f32_u32 v139, v185
        v_mul_f32 v123, v182, v123
        v_mul_f32 v139, v183, v139
        v_bfe_u32 v184, v181, 0, 4
        v_bfe_u32 v186, v179, 6, 2
        v_lshl_or_b32 v184, v186, 4, v184
        v_bfe_u32 v185, v181, 4, 4
        v_bfe_u32 v186, v180, 6, 2
        v_lshl_or_b32 v185, v186, 4, v185
        v_cvt_f32_u32 v124, v184
        v_cvt_f32_u32 v140, v185
        v_mul_f32 v124, v182, v124
        v_mul_f32 v140, v183, v140
        v_bfe_u32 v184, v181, 8, 4
        v_bfe_u32 v186, v179, 14, 2
        v_lshl_or_b32 v184, v186, 4, v184
        v_bfe_u32 v185, v181, 12, 4
        v_bfe_u32 v186, v180, 14, 2
        v_lshl_or_b32 v185, v186, 4, v185
        v_cvt_f32_u32 v125, v184
        v_cvt_f32_u32 v141, v185
        v_mul_f32 v125, v182, v125
        v_mul_f32 v141, v183, v141
        v_bfe_u32 v184, v181, 16, 4
        v_bfe_u32 v186, v179, 22, 2
        v_lshl_or_b32 v184, v186, 4, v184
        v_bfe_u32 v185, v181, 20, 4
        v_bfe_u32 v186, v180, 22, 2
        v_lshl_or_b32 v185, v186, 4, v185
        v_cvt_f32_u32 v126, v184
        v_cvt_f32_u32 v142, v185
        v_mul_f32 v126, v182, v126
        v_mul_f32 v142, v183, v142
        v_bfe_u32 v184, v181, 24, 4
        v_bfe_u32 v186, v179, 30, 2
        v_lshl_or_b32 v184, v186, 4, v184
        v_bfe_u32 v185, v181, 28, 4
        v_bfe_u32 v186, v180, 30, 2
        v_lshl_or_b32 v185, v186, 4, v185
        v_cvt_f32_u32 v127, v184
        v_cvt_f32_u32 v143, v185
        v_mul_f32 v127, v182, v127
        v_mul_f32 v143, v183, v143
        ds_store_b32 v176, v120 offset:0
        ds_store_b32 v176, v136 offset:1024
        ds_store_b32 v176, v121 offset:128
        ds_store_b32 v176, v137 offset:1152
        ds_store_b32 v176, v122 offset:256
        ds_store_b32 v176, v138 offset:1280
        ds_store_b32 v176, v123 offset:384
        ds_store_b32 v176, v139 offset:1408
        ds_store_b32 v176, v124 offset:512
        ds_store_b32 v176, v140 offset:1536
        ds_store_b32 v176, v125 offset:640
        ds_store_b32 v176, v141 offset:1664
        ds_store_b32 v176, v126 offset:768
        ds_store_b32 v176, v142 offset:1792
        ds_store_b32 v176, v127 offset:896
        ds_store_b32 v176, v143 offset:1920
        s_waitcnt lgkmcnt(0)
        global_load_dwordx2 v[8:9], v169, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v169, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v170, s[6:7] offset:0
        global_load_dwordx2 v[14:15], v170, s[6:7] offset:16
        global_load_dwordx2 v[24:25], v171, s[8:9] offset:0
        global_load_dwordx2 v[26:27], v171, s[8:9] offset:16
        global_load_dwordx2 v[28:29], v172, s[8:9] offset:0
        global_load_dwordx2 v[30:31], v172, s[8:9] offset:16
        global_load_dwordx2 v[32:33], v171, s[8:9] offset:48
        global_load_dwordx2 v[34:35], v171, s[8:9] offset:64
        global_load_dwordx2 v[36:37], v172, s[8:9] offset:48
        global_load_dwordx2 v[38:39], v172, s[8:9] offset:64
        global_load_dwordx4 v[40:43], v173, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v173, s[8:9] offset:48
        global_load_dwordx4 v[48:51], v174, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v174, s[8:9] offset:48
        ds_load_b128 v[120:123], v175 offset:0
        ds_load_b128 v[124:127], v175 offset:16
        ds_load_b128 v[136:139], v175 offset:1024
        ds_load_b128 v[140:143], v175 offset:1040
        ds_load_b128 v[128:131], v175 offset:64
        ds_load_b128 v[132:135], v175 offset:80
        ds_load_b128 v[144:147], v175 offset:1088
        ds_load_b128 v[148:151], v175 offset:1104
        s_waitcnt vmcnt(0)
        s_waitcnt lgkmcnt(0)
        v_add_f32 v41, v41, v42
        v_mul_f32 v41, v40, v41
        v_mov_b32 v42, v41
        v_mov_b32 v43, v40
        v_add_f32 v49, v49, v50
        v_mul_f32 v49, v48, v49
        v_mov_b32 v50, v49
        v_mov_b32 v51, v48
        v_and_b32 v16, 0x0f0f0f0f, v8
        v_and_b32 v17, 0x0f0f0f0f, v9
        v_and_b32 v18, 0x0f0f0f0f, v10
        v_and_b32 v19, 0x0f0f0f0f, v11
        v_and_b32 v20, 0x0f0f0f0f, v12
        v_and_b32 v21, 0x0f0f0f0f, v13
        v_and_b32 v22, 0x0f0f0f0f, v14
        v_and_b32 v23, 0x0f0f0f0f, v15
        v_wmma_i32_16x16x16_iu8 v[56:63], v[16:17], v[24:25], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[16:17], v[28:29], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[20:21], v[24:25], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[20:21], v[28:29], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[18:19], v[26:27], v[56:63] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[18:19], v[30:31], v[64:71] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[22:23], v[26:27], v[72:79] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[22:23], v[30:31], v[80:87] neg_lo:[0,1,0]
        v_dual_mul_f32 v152, v120, v40 :: v_dual_mul_f32 v153, v121, v43
        v_dual_mul_f32 v154, v122, v40 :: v_dual_mul_f32 v155, v123, v43
        v_dual_mul_f32 v156, v124, v40 :: v_dual_mul_f32 v157, v125, v43
        v_dual_mul_f32 v158, v126, v40 :: v_dual_mul_f32 v159, v127, v43
        v_cvt_f32_i32 v56, v56
        v_cvt_f32_i32 v57, v57
        v_cvt_f32_i32 v58, v58
        v_cvt_f32_i32 v59, v59
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_dual_fmac_f32 v88, v152, v56 :: v_dual_fmac_f32 v89, v153, v57
        v_dual_fmac_f32 v90, v154, v58 :: v_dual_fmac_f32 v91, v155, v59
        v_dual_fmac_f32 v92, v156, v60 :: v_dual_fmac_f32 v93, v157, v61
        v_dual_fmac_f32 v94, v158, v62 :: v_dual_fmac_f32 v95, v159, v63
        v_dual_fmac_f32 v88, v136, v41 :: v_dual_fmac_f32 v89, v137, v42
        v_dual_fmac_f32 v90, v138, v41 :: v_dual_fmac_f32 v91, v139, v42
        v_dual_fmac_f32 v92, v140, v41 :: v_dual_fmac_f32 v93, v141, v42
        v_dual_fmac_f32 v94, v142, v41 :: v_dual_fmac_f32 v95, v143, v42
        v_dual_mul_f32 v152, v120, v48 :: v_dual_mul_f32 v153, v121, v51
        v_dual_mul_f32 v154, v122, v48 :: v_dual_mul_f32 v155, v123, v51
        v_dual_mul_f32 v156, v124, v48 :: v_dual_mul_f32 v157, v125, v51
        v_dual_mul_f32 v158, v126, v48 :: v_dual_mul_f32 v159, v127, v51
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_dual_fmac_f32 v96, v152, v64 :: v_dual_fmac_f32 v97, v153, v65
        v_dual_fmac_f32 v98, v154, v66 :: v_dual_fmac_f32 v99, v155, v67
        v_dual_fmac_f32 v100, v156, v68 :: v_dual_fmac_f32 v101, v157, v69
        v_dual_fmac_f32 v102, v158, v70 :: v_dual_fmac_f32 v103, v159, v71
        v_dual_fmac_f32 v96, v136, v49 :: v_dual_fmac_f32 v97, v137, v50
        v_dual_fmac_f32 v98, v138, v49 :: v_dual_fmac_f32 v99, v139, v50
        v_dual_fmac_f32 v100, v140, v49 :: v_dual_fmac_f32 v101, v141, v50
        v_dual_fmac_f32 v102, v142, v49 :: v_dual_fmac_f32 v103, v143, v50
        v_dual_mul_f32 v152, v128, v40 :: v_dual_mul_f32 v153, v129, v43
        v_dual_mul_f32 v154, v130, v40 :: v_dual_mul_f32 v155, v131, v43
        v_dual_mul_f32 v156, v132, v40 :: v_dual_mul_f32 v157, v133, v43
        v_dual_mul_f32 v158, v134, v40 :: v_dual_mul_f32 v159, v135, v43
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_dual_fmac_f32 v104, v152, v72 :: v_dual_fmac_f32 v105, v153, v73
        v_dual_fmac_f32 v106, v154, v74 :: v_dual_fmac_f32 v107, v155, v75
        v_dual_fmac_f32 v108, v156, v76 :: v_dual_fmac_f32 v109, v157, v77
        v_dual_fmac_f32 v110, v158, v78 :: v_dual_fmac_f32 v111, v159, v79
        v_dual_fmac_f32 v104, v144, v41 :: v_dual_fmac_f32 v105, v145, v42
        v_dual_fmac_f32 v106, v146, v41 :: v_dual_fmac_f32 v107, v147, v42
        v_dual_fmac_f32 v108, v148, v41 :: v_dual_fmac_f32 v109, v149, v42
        v_dual_fmac_f32 v110, v150, v41 :: v_dual_fmac_f32 v111, v151, v42
        v_dual_mul_f32 v152, v128, v48 :: v_dual_mul_f32 v153, v129, v51
        v_dual_mul_f32 v154, v130, v48 :: v_dual_mul_f32 v155, v131, v51
        v_dual_mul_f32 v156, v132, v48 :: v_dual_mul_f32 v157, v133, v51
        v_dual_mul_f32 v158, v134, v48 :: v_dual_mul_f32 v159, v135, v51
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_dual_fmac_f32 v112, v152, v80 :: v_dual_fmac_f32 v113, v153, v81
        v_dual_fmac_f32 v114, v154, v82 :: v_dual_fmac_f32 v115, v155, v83
        v_dual_fmac_f32 v116, v156, v84 :: v_dual_fmac_f32 v117, v157, v85
        v_dual_fmac_f32 v118, v158, v86 :: v_dual_fmac_f32 v119, v159, v87
        v_dual_fmac_f32 v112, v144, v49 :: v_dual_fmac_f32 v113, v145, v50
        v_dual_fmac_f32 v114, v146, v49 :: v_dual_fmac_f32 v115, v147, v50
        v_dual_fmac_f32 v116, v148, v49 :: v_dual_fmac_f32 v117, v149, v50
        v_dual_fmac_f32 v118, v150, v49 :: v_dual_fmac_f32 v119, v151, v50
        ds_load_b128 v[120:123], v175 offset:128
        ds_load_b128 v[124:127], v175 offset:144
        ds_load_b128 v[136:139], v175 offset:1152
        ds_load_b128 v[140:143], v175 offset:1168
        ds_load_b128 v[128:131], v175 offset:192
        ds_load_b128 v[132:135], v175 offset:208
        ds_load_b128 v[144:147], v175 offset:1216
        ds_load_b128 v[148:151], v175 offset:1232
        s_waitcnt lgkmcnt(0)
        v_add_f32 v45, v45, v46
        v_mul_f32 v45, v44, v45
        v_mov_b32 v46, v45
        v_mov_b32 v47, v44
        v_add_f32 v53, v53, v54
        v_mul_f32 v53, v52, v53
        v_mov_b32 v54, v53
        v_mov_b32 v55, v52
        v_lshrrev_b32 v16, 4, v8
        v_and_b32 v16, 0x0f0f0f0f, v16
        v_lshrrev_b32 v17, 4, v9
        v_and_b32 v17, 0x0f0f0f0f, v17
        v_lshrrev_b32 v18, 4, v10
        v_and_b32 v18, 0x0f0f0f0f, v18
        v_lshrrev_b32 v19, 4, v11
        v_and_b32 v19, 0x0f0f0f0f, v19
        v_lshrrev_b32 v20, 4, v12
        v_and_b32 v20, 0x0f0f0f0f, v20
        v_lshrrev_b32 v21, 4, v13
        v_and_b32 v21, 0x0f0f0f0f, v21
        v_lshrrev_b32 v22, 4, v14
        v_and_b32 v22, 0x0f0f0f0f, v22
        v_lshrrev_b32 v23, 4, v15
        v_and_b32 v23, 0x0f0f0f0f, v23
        v_wmma_i32_16x16x16_iu8 v[56:63], v[16:17], v[32:33], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[16:17], v[36:37], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[20:21], v[32:33], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[20:21], v[36:37], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[18:19], v[34:35], v[56:63] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[18:19], v[38:39], v[64:71] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[22:23], v[34:35], v[72:79] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[22:23], v[38:39], v[80:87] neg_lo:[0,1,0]
        v_dual_mul_f32 v152, v120, v44 :: v_dual_mul_f32 v153, v121, v47
        v_dual_mul_f32 v154, v122, v44 :: v_dual_mul_f32 v155, v123, v47
        v_dual_mul_f32 v156, v124, v44 :: v_dual_mul_f32 v157, v125, v47
        v_dual_mul_f32 v158, v126, v44 :: v_dual_mul_f32 v159, v127, v47
        v_cvt_f32_i32 v56, v56
        v_cvt_f32_i32 v57, v57
        v_cvt_f32_i32 v58, v58
        v_cvt_f32_i32 v59, v59
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_dual_fmac_f32 v88, v152, v56 :: v_dual_fmac_f32 v89, v153, v57
        v_dual_fmac_f32 v90, v154, v58 :: v_dual_fmac_f32 v91, v155, v59
        v_dual_fmac_f32 v92, v156, v60 :: v_dual_fmac_f32 v93, v157, v61
        v_dual_fmac_f32 v94, v158, v62 :: v_dual_fmac_f32 v95, v159, v63
        v_dual_fmac_f32 v88, v136, v45 :: v_dual_fmac_f32 v89, v137, v46
        v_dual_fmac_f32 v90, v138, v45 :: v_dual_fmac_f32 v91, v139, v46
        v_dual_fmac_f32 v92, v140, v45 :: v_dual_fmac_f32 v93, v141, v46
        v_dual_fmac_f32 v94, v142, v45 :: v_dual_fmac_f32 v95, v143, v46
        v_dual_mul_f32 v152, v120, v52 :: v_dual_mul_f32 v153, v121, v55
        v_dual_mul_f32 v154, v122, v52 :: v_dual_mul_f32 v155, v123, v55
        v_dual_mul_f32 v156, v124, v52 :: v_dual_mul_f32 v157, v125, v55
        v_dual_mul_f32 v158, v126, v52 :: v_dual_mul_f32 v159, v127, v55
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_dual_fmac_f32 v96, v152, v64 :: v_dual_fmac_f32 v97, v153, v65
        v_dual_fmac_f32 v98, v154, v66 :: v_dual_fmac_f32 v99, v155, v67
        v_dual_fmac_f32 v100, v156, v68 :: v_dual_fmac_f32 v101, v157, v69
        v_dual_fmac_f32 v102, v158, v70 :: v_dual_fmac_f32 v103, v159, v71
        v_dual_fmac_f32 v96, v136, v53 :: v_dual_fmac_f32 v97, v137, v54
        v_dual_fmac_f32 v98, v138, v53 :: v_dual_fmac_f32 v99, v139, v54
        v_dual_fmac_f32 v100, v140, v53 :: v_dual_fmac_f32 v101, v141, v54
        v_dual_fmac_f32 v102, v142, v53 :: v_dual_fmac_f32 v103, v143, v54
        v_dual_mul_f32 v152, v128, v44 :: v_dual_mul_f32 v153, v129, v47
        v_dual_mul_f32 v154, v130, v44 :: v_dual_mul_f32 v155, v131, v47
        v_dual_mul_f32 v156, v132, v44 :: v_dual_mul_f32 v157, v133, v47
        v_dual_mul_f32 v158, v134, v44 :: v_dual_mul_f32 v159, v135, v47
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_dual_fmac_f32 v104, v152, v72 :: v_dual_fmac_f32 v105, v153, v73
        v_dual_fmac_f32 v106, v154, v74 :: v_dual_fmac_f32 v107, v155, v75
        v_dual_fmac_f32 v108, v156, v76 :: v_dual_fmac_f32 v109, v157, v77
        v_dual_fmac_f32 v110, v158, v78 :: v_dual_fmac_f32 v111, v159, v79
        v_dual_fmac_f32 v104, v144, v45 :: v_dual_fmac_f32 v105, v145, v46
        v_dual_fmac_f32 v106, v146, v45 :: v_dual_fmac_f32 v107, v147, v46
        v_dual_fmac_f32 v108, v148, v45 :: v_dual_fmac_f32 v109, v149, v46
        v_dual_fmac_f32 v110, v150, v45 :: v_dual_fmac_f32 v111, v151, v46
        v_dual_mul_f32 v152, v128, v52 :: v_dual_mul_f32 v153, v129, v55
        v_dual_mul_f32 v154, v130, v52 :: v_dual_mul_f32 v155, v131, v55
        v_dual_mul_f32 v156, v132, v52 :: v_dual_mul_f32 v157, v133, v55
        v_dual_mul_f32 v158, v134, v52 :: v_dual_mul_f32 v159, v135, v55
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_dual_fmac_f32 v112, v152, v80 :: v_dual_fmac_f32 v113, v153, v81
        v_dual_fmac_f32 v114, v154, v82 :: v_dual_fmac_f32 v115, v155, v83
        v_dual_fmac_f32 v116, v156, v84 :: v_dual_fmac_f32 v117, v157, v85
        v_dual_fmac_f32 v118, v158, v86 :: v_dual_fmac_f32 v119, v159, v87
        v_dual_fmac_f32 v112, v144, v53 :: v_dual_fmac_f32 v113, v145, v54
        v_dual_fmac_f32 v114, v146, v53 :: v_dual_fmac_f32 v115, v147, v54
        v_dual_fmac_f32 v116, v148, v53 :: v_dual_fmac_f32 v117, v149, v54
        v_dual_fmac_f32 v118, v150, v53 :: v_dual_fmac_f32 v119, v151, v54
        global_load_dwordx2 v[8:9], v169, s[6:7] offset:32
        global_load_dwordx2 v[10:11], v169, s[6:7] offset:48
        global_load_dwordx2 v[12:13], v170, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v170, s[6:7] offset:48
        global_load_dwordx2 v[24:25], v171, s[8:9] offset:96
        global_load_dwordx2 v[26:27], v171, s[8:9] offset:112
        global_load_dwordx2 v[28:29], v172, s[8:9] offset:96
        global_load_dwordx2 v[30:31], v172, s[8:9] offset:112
        global_load_dwordx2 v[32:33], v171, s[8:9] offset:144
        global_load_dwordx2 v[34:35], v171, s[8:9] offset:160
        global_load_dwordx2 v[36:37], v172, s[8:9] offset:144
        global_load_dwordx2 v[38:39], v172, s[8:9] offset:160
        global_load_dwordx4 v[40:43], v173, s[8:9] offset:96
        global_load_dwordx4 v[44:47], v173, s[8:9] offset:144
        global_load_dwordx4 v[48:51], v174, s[8:9] offset:96
        global_load_dwordx4 v[52:55], v174, s[8:9] offset:144
        ds_load_b128 v[120:123], v175 offset:256
        ds_load_b128 v[124:127], v175 offset:272
        ds_load_b128 v[136:139], v175 offset:1280
        ds_load_b128 v[140:143], v175 offset:1296
        ds_load_b128 v[128:131], v175 offset:320
        ds_load_b128 v[132:135], v175 offset:336
        ds_load_b128 v[144:147], v175 offset:1344
        ds_load_b128 v[148:151], v175 offset:1360
        s_waitcnt vmcnt(0)
        s_waitcnt lgkmcnt(0)
        v_add_f32 v41, v41, v42
        v_mul_f32 v41, v40, v41
        v_mov_b32 v42, v41
        v_mov_b32 v43, v40
        v_add_f32 v49, v49, v50
        v_mul_f32 v49, v48, v49
        v_mov_b32 v50, v49
        v_mov_b32 v51, v48
        v_and_b32 v16, 0x0f0f0f0f, v8
        v_and_b32 v17, 0x0f0f0f0f, v9
        v_and_b32 v18, 0x0f0f0f0f, v10
        v_and_b32 v19, 0x0f0f0f0f, v11
        v_and_b32 v20, 0x0f0f0f0f, v12
        v_and_b32 v21, 0x0f0f0f0f, v13
        v_and_b32 v22, 0x0f0f0f0f, v14
        v_and_b32 v23, 0x0f0f0f0f, v15
        v_wmma_i32_16x16x16_iu8 v[56:63], v[16:17], v[24:25], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[16:17], v[28:29], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[20:21], v[24:25], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[20:21], v[28:29], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[18:19], v[26:27], v[56:63] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[18:19], v[30:31], v[64:71] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[22:23], v[26:27], v[72:79] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[22:23], v[30:31], v[80:87] neg_lo:[0,1,0]
        v_dual_mul_f32 v152, v120, v40 :: v_dual_mul_f32 v153, v121, v43
        v_dual_mul_f32 v154, v122, v40 :: v_dual_mul_f32 v155, v123, v43
        v_dual_mul_f32 v156, v124, v40 :: v_dual_mul_f32 v157, v125, v43
        v_dual_mul_f32 v158, v126, v40 :: v_dual_mul_f32 v159, v127, v43
        v_cvt_f32_i32 v56, v56
        v_cvt_f32_i32 v57, v57
        v_cvt_f32_i32 v58, v58
        v_cvt_f32_i32 v59, v59
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_dual_fmac_f32 v88, v152, v56 :: v_dual_fmac_f32 v89, v153, v57
        v_dual_fmac_f32 v90, v154, v58 :: v_dual_fmac_f32 v91, v155, v59
        v_dual_fmac_f32 v92, v156, v60 :: v_dual_fmac_f32 v93, v157, v61
        v_dual_fmac_f32 v94, v158, v62 :: v_dual_fmac_f32 v95, v159, v63
        v_dual_fmac_f32 v88, v136, v41 :: v_dual_fmac_f32 v89, v137, v42
        v_dual_fmac_f32 v90, v138, v41 :: v_dual_fmac_f32 v91, v139, v42
        v_dual_fmac_f32 v92, v140, v41 :: v_dual_fmac_f32 v93, v141, v42
        v_dual_fmac_f32 v94, v142, v41 :: v_dual_fmac_f32 v95, v143, v42
        v_dual_mul_f32 v152, v120, v48 :: v_dual_mul_f32 v153, v121, v51
        v_dual_mul_f32 v154, v122, v48 :: v_dual_mul_f32 v155, v123, v51
        v_dual_mul_f32 v156, v124, v48 :: v_dual_mul_f32 v157, v125, v51
        v_dual_mul_f32 v158, v126, v48 :: v_dual_mul_f32 v159, v127, v51
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_dual_fmac_f32 v96, v152, v64 :: v_dual_fmac_f32 v97, v153, v65
        v_dual_fmac_f32 v98, v154, v66 :: v_dual_fmac_f32 v99, v155, v67
        v_dual_fmac_f32 v100, v156, v68 :: v_dual_fmac_f32 v101, v157, v69
        v_dual_fmac_f32 v102, v158, v70 :: v_dual_fmac_f32 v103, v159, v71
        v_dual_fmac_f32 v96, v136, v49 :: v_dual_fmac_f32 v97, v137, v50
        v_dual_fmac_f32 v98, v138, v49 :: v_dual_fmac_f32 v99, v139, v50
        v_dual_fmac_f32 v100, v140, v49 :: v_dual_fmac_f32 v101, v141, v50
        v_dual_fmac_f32 v102, v142, v49 :: v_dual_fmac_f32 v103, v143, v50
        v_dual_mul_f32 v152, v128, v40 :: v_dual_mul_f32 v153, v129, v43
        v_dual_mul_f32 v154, v130, v40 :: v_dual_mul_f32 v155, v131, v43
        v_dual_mul_f32 v156, v132, v40 :: v_dual_mul_f32 v157, v133, v43
        v_dual_mul_f32 v158, v134, v40 :: v_dual_mul_f32 v159, v135, v43
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_dual_fmac_f32 v104, v152, v72 :: v_dual_fmac_f32 v105, v153, v73
        v_dual_fmac_f32 v106, v154, v74 :: v_dual_fmac_f32 v107, v155, v75
        v_dual_fmac_f32 v108, v156, v76 :: v_dual_fmac_f32 v109, v157, v77
        v_dual_fmac_f32 v110, v158, v78 :: v_dual_fmac_f32 v111, v159, v79
        v_dual_fmac_f32 v104, v144, v41 :: v_dual_fmac_f32 v105, v145, v42
        v_dual_fmac_f32 v106, v146, v41 :: v_dual_fmac_f32 v107, v147, v42
        v_dual_fmac_f32 v108, v148, v41 :: v_dual_fmac_f32 v109, v149, v42
        v_dual_fmac_f32 v110, v150, v41 :: v_dual_fmac_f32 v111, v151, v42
        v_dual_mul_f32 v152, v128, v48 :: v_dual_mul_f32 v153, v129, v51
        v_dual_mul_f32 v154, v130, v48 :: v_dual_mul_f32 v155, v131, v51
        v_dual_mul_f32 v156, v132, v48 :: v_dual_mul_f32 v157, v133, v51
        v_dual_mul_f32 v158, v134, v48 :: v_dual_mul_f32 v159, v135, v51
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_dual_fmac_f32 v112, v152, v80 :: v_dual_fmac_f32 v113, v153, v81
        v_dual_fmac_f32 v114, v154, v82 :: v_dual_fmac_f32 v115, v155, v83
        v_dual_fmac_f32 v116, v156, v84 :: v_dual_fmac_f32 v117, v157, v85
        v_dual_fmac_f32 v118, v158, v86 :: v_dual_fmac_f32 v119, v159, v87
        v_dual_fmac_f32 v112, v144, v49 :: v_dual_fmac_f32 v113, v145, v50
        v_dual_fmac_f32 v114, v146, v49 :: v_dual_fmac_f32 v115, v147, v50
        v_dual_fmac_f32 v116, v148, v49 :: v_dual_fmac_f32 v117, v149, v50
        v_dual_fmac_f32 v118, v150, v49 :: v_dual_fmac_f32 v119, v151, v50
        ds_load_b128 v[120:123], v175 offset:384
        ds_load_b128 v[124:127], v175 offset:400
        ds_load_b128 v[136:139], v175 offset:1408
        ds_load_b128 v[140:143], v175 offset:1424
        ds_load_b128 v[128:131], v175 offset:448
        ds_load_b128 v[132:135], v175 offset:464
        ds_load_b128 v[144:147], v175 offset:1472
        ds_load_b128 v[148:151], v175 offset:1488
        s_waitcnt lgkmcnt(0)
        v_add_f32 v45, v45, v46
        v_mul_f32 v45, v44, v45
        v_mov_b32 v46, v45
        v_mov_b32 v47, v44
        v_add_f32 v53, v53, v54
        v_mul_f32 v53, v52, v53
        v_mov_b32 v54, v53
        v_mov_b32 v55, v52
        v_lshrrev_b32 v16, 4, v8
        v_and_b32 v16, 0x0f0f0f0f, v16
        v_lshrrev_b32 v17, 4, v9
        v_and_b32 v17, 0x0f0f0f0f, v17
        v_lshrrev_b32 v18, 4, v10
        v_and_b32 v18, 0x0f0f0f0f, v18
        v_lshrrev_b32 v19, 4, v11
        v_and_b32 v19, 0x0f0f0f0f, v19
        v_lshrrev_b32 v20, 4, v12
        v_and_b32 v20, 0x0f0f0f0f, v20
        v_lshrrev_b32 v21, 4, v13
        v_and_b32 v21, 0x0f0f0f0f, v21
        v_lshrrev_b32 v22, 4, v14
        v_and_b32 v22, 0x0f0f0f0f, v22
        v_lshrrev_b32 v23, 4, v15
        v_and_b32 v23, 0x0f0f0f0f, v23
        v_wmma_i32_16x16x16_iu8 v[56:63], v[16:17], v[32:33], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[16:17], v[36:37], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[20:21], v[32:33], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[20:21], v[36:37], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[18:19], v[34:35], v[56:63] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[18:19], v[38:39], v[64:71] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[22:23], v[34:35], v[72:79] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[22:23], v[38:39], v[80:87] neg_lo:[0,1,0]
        v_dual_mul_f32 v152, v120, v44 :: v_dual_mul_f32 v153, v121, v47
        v_dual_mul_f32 v154, v122, v44 :: v_dual_mul_f32 v155, v123, v47
        v_dual_mul_f32 v156, v124, v44 :: v_dual_mul_f32 v157, v125, v47
        v_dual_mul_f32 v158, v126, v44 :: v_dual_mul_f32 v159, v127, v47
        v_cvt_f32_i32 v56, v56
        v_cvt_f32_i32 v57, v57
        v_cvt_f32_i32 v58, v58
        v_cvt_f32_i32 v59, v59
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_dual_fmac_f32 v88, v152, v56 :: v_dual_fmac_f32 v89, v153, v57
        v_dual_fmac_f32 v90, v154, v58 :: v_dual_fmac_f32 v91, v155, v59
        v_dual_fmac_f32 v92, v156, v60 :: v_dual_fmac_f32 v93, v157, v61
        v_dual_fmac_f32 v94, v158, v62 :: v_dual_fmac_f32 v95, v159, v63
        v_dual_fmac_f32 v88, v136, v45 :: v_dual_fmac_f32 v89, v137, v46
        v_dual_fmac_f32 v90, v138, v45 :: v_dual_fmac_f32 v91, v139, v46
        v_dual_fmac_f32 v92, v140, v45 :: v_dual_fmac_f32 v93, v141, v46
        v_dual_fmac_f32 v94, v142, v45 :: v_dual_fmac_f32 v95, v143, v46
        v_dual_mul_f32 v152, v120, v52 :: v_dual_mul_f32 v153, v121, v55
        v_dual_mul_f32 v154, v122, v52 :: v_dual_mul_f32 v155, v123, v55
        v_dual_mul_f32 v156, v124, v52 :: v_dual_mul_f32 v157, v125, v55
        v_dual_mul_f32 v158, v126, v52 :: v_dual_mul_f32 v159, v127, v55
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_dual_fmac_f32 v96, v152, v64 :: v_dual_fmac_f32 v97, v153, v65
        v_dual_fmac_f32 v98, v154, v66 :: v_dual_fmac_f32 v99, v155, v67
        v_dual_fmac_f32 v100, v156, v68 :: v_dual_fmac_f32 v101, v157, v69
        v_dual_fmac_f32 v102, v158, v70 :: v_dual_fmac_f32 v103, v159, v71
        v_dual_fmac_f32 v96, v136, v53 :: v_dual_fmac_f32 v97, v137, v54
        v_dual_fmac_f32 v98, v138, v53 :: v_dual_fmac_f32 v99, v139, v54
        v_dual_fmac_f32 v100, v140, v53 :: v_dual_fmac_f32 v101, v141, v54
        v_dual_fmac_f32 v102, v142, v53 :: v_dual_fmac_f32 v103, v143, v54
        v_dual_mul_f32 v152, v128, v44 :: v_dual_mul_f32 v153, v129, v47
        v_dual_mul_f32 v154, v130, v44 :: v_dual_mul_f32 v155, v131, v47
        v_dual_mul_f32 v156, v132, v44 :: v_dual_mul_f32 v157, v133, v47
        v_dual_mul_f32 v158, v134, v44 :: v_dual_mul_f32 v159, v135, v47
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_dual_fmac_f32 v104, v152, v72 :: v_dual_fmac_f32 v105, v153, v73
        v_dual_fmac_f32 v106, v154, v74 :: v_dual_fmac_f32 v107, v155, v75
        v_dual_fmac_f32 v108, v156, v76 :: v_dual_fmac_f32 v109, v157, v77
        v_dual_fmac_f32 v110, v158, v78 :: v_dual_fmac_f32 v111, v159, v79
        v_dual_fmac_f32 v104, v144, v45 :: v_dual_fmac_f32 v105, v145, v46
        v_dual_fmac_f32 v106, v146, v45 :: v_dual_fmac_f32 v107, v147, v46
        v_dual_fmac_f32 v108, v148, v45 :: v_dual_fmac_f32 v109, v149, v46
        v_dual_fmac_f32 v110, v150, v45 :: v_dual_fmac_f32 v111, v151, v46
        v_dual_mul_f32 v152, v128, v52 :: v_dual_mul_f32 v153, v129, v55
        v_dual_mul_f32 v154, v130, v52 :: v_dual_mul_f32 v155, v131, v55
        v_dual_mul_f32 v156, v132, v52 :: v_dual_mul_f32 v157, v133, v55
        v_dual_mul_f32 v158, v134, v52 :: v_dual_mul_f32 v159, v135, v55
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_dual_fmac_f32 v112, v152, v80 :: v_dual_fmac_f32 v113, v153, v81
        v_dual_fmac_f32 v114, v154, v82 :: v_dual_fmac_f32 v115, v155, v83
        v_dual_fmac_f32 v116, v156, v84 :: v_dual_fmac_f32 v117, v157, v85
        v_dual_fmac_f32 v118, v158, v86 :: v_dual_fmac_f32 v119, v159, v87
        v_dual_fmac_f32 v112, v144, v53 :: v_dual_fmac_f32 v113, v145, v54
        v_dual_fmac_f32 v114, v146, v53 :: v_dual_fmac_f32 v115, v147, v54
        v_dual_fmac_f32 v116, v148, v53 :: v_dual_fmac_f32 v117, v149, v54
        v_dual_fmac_f32 v118, v150, v53 :: v_dual_fmac_f32 v119, v151, v54
        global_load_dwordx2 v[8:9], v169, s[6:7] offset:64
        global_load_dwordx2 v[10:11], v169, s[6:7] offset:80
        global_load_dwordx2 v[12:13], v170, s[6:7] offset:64
        global_load_dwordx2 v[14:15], v170, s[6:7] offset:80
        global_load_dwordx2 v[24:25], v171, s[8:9] offset:192
        global_load_dwordx2 v[26:27], v171, s[8:9] offset:208
        global_load_dwordx2 v[28:29], v172, s[8:9] offset:192
        global_load_dwordx2 v[30:31], v172, s[8:9] offset:208
        global_load_dwordx2 v[32:33], v171, s[8:9] offset:240
        global_load_dwordx2 v[34:35], v171, s[8:9] offset:256
        global_load_dwordx2 v[36:37], v172, s[8:9] offset:240
        global_load_dwordx2 v[38:39], v172, s[8:9] offset:256
        global_load_dwordx4 v[40:43], v173, s[8:9] offset:192
        global_load_dwordx4 v[44:47], v173, s[8:9] offset:240
        global_load_dwordx4 v[48:51], v174, s[8:9] offset:192
        global_load_dwordx4 v[52:55], v174, s[8:9] offset:240
        ds_load_b128 v[120:123], v175 offset:512
        ds_load_b128 v[124:127], v175 offset:528
        ds_load_b128 v[136:139], v175 offset:1536
        ds_load_b128 v[140:143], v175 offset:1552
        ds_load_b128 v[128:131], v175 offset:576
        ds_load_b128 v[132:135], v175 offset:592
        ds_load_b128 v[144:147], v175 offset:1600
        ds_load_b128 v[148:151], v175 offset:1616
        s_waitcnt vmcnt(0)
        s_waitcnt lgkmcnt(0)
        v_add_f32 v41, v41, v42
        v_mul_f32 v41, v40, v41
        v_mov_b32 v42, v41
        v_mov_b32 v43, v40
        v_add_f32 v49, v49, v50
        v_mul_f32 v49, v48, v49
        v_mov_b32 v50, v49
        v_mov_b32 v51, v48
        v_and_b32 v16, 0x0f0f0f0f, v8
        v_and_b32 v17, 0x0f0f0f0f, v9
        v_and_b32 v18, 0x0f0f0f0f, v10
        v_and_b32 v19, 0x0f0f0f0f, v11
        v_and_b32 v20, 0x0f0f0f0f, v12
        v_and_b32 v21, 0x0f0f0f0f, v13
        v_and_b32 v22, 0x0f0f0f0f, v14
        v_and_b32 v23, 0x0f0f0f0f, v15
        v_wmma_i32_16x16x16_iu8 v[56:63], v[16:17], v[24:25], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[16:17], v[28:29], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[20:21], v[24:25], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[20:21], v[28:29], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[18:19], v[26:27], v[56:63] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[18:19], v[30:31], v[64:71] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[22:23], v[26:27], v[72:79] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[22:23], v[30:31], v[80:87] neg_lo:[0,1,0]
        v_dual_mul_f32 v152, v120, v40 :: v_dual_mul_f32 v153, v121, v43
        v_dual_mul_f32 v154, v122, v40 :: v_dual_mul_f32 v155, v123, v43
        v_dual_mul_f32 v156, v124, v40 :: v_dual_mul_f32 v157, v125, v43
        v_dual_mul_f32 v158, v126, v40 :: v_dual_mul_f32 v159, v127, v43
        v_cvt_f32_i32 v56, v56
        v_cvt_f32_i32 v57, v57
        v_cvt_f32_i32 v58, v58
        v_cvt_f32_i32 v59, v59
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_dual_fmac_f32 v88, v152, v56 :: v_dual_fmac_f32 v89, v153, v57
        v_dual_fmac_f32 v90, v154, v58 :: v_dual_fmac_f32 v91, v155, v59
        v_dual_fmac_f32 v92, v156, v60 :: v_dual_fmac_f32 v93, v157, v61
        v_dual_fmac_f32 v94, v158, v62 :: v_dual_fmac_f32 v95, v159, v63
        v_dual_fmac_f32 v88, v136, v41 :: v_dual_fmac_f32 v89, v137, v42
        v_dual_fmac_f32 v90, v138, v41 :: v_dual_fmac_f32 v91, v139, v42
        v_dual_fmac_f32 v92, v140, v41 :: v_dual_fmac_f32 v93, v141, v42
        v_dual_fmac_f32 v94, v142, v41 :: v_dual_fmac_f32 v95, v143, v42
        v_dual_mul_f32 v152, v120, v48 :: v_dual_mul_f32 v153, v121, v51
        v_dual_mul_f32 v154, v122, v48 :: v_dual_mul_f32 v155, v123, v51
        v_dual_mul_f32 v156, v124, v48 :: v_dual_mul_f32 v157, v125, v51
        v_dual_mul_f32 v158, v126, v48 :: v_dual_mul_f32 v159, v127, v51
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_dual_fmac_f32 v96, v152, v64 :: v_dual_fmac_f32 v97, v153, v65
        v_dual_fmac_f32 v98, v154, v66 :: v_dual_fmac_f32 v99, v155, v67
        v_dual_fmac_f32 v100, v156, v68 :: v_dual_fmac_f32 v101, v157, v69
        v_dual_fmac_f32 v102, v158, v70 :: v_dual_fmac_f32 v103, v159, v71
        v_dual_fmac_f32 v96, v136, v49 :: v_dual_fmac_f32 v97, v137, v50
        v_dual_fmac_f32 v98, v138, v49 :: v_dual_fmac_f32 v99, v139, v50
        v_dual_fmac_f32 v100, v140, v49 :: v_dual_fmac_f32 v101, v141, v50
        v_dual_fmac_f32 v102, v142, v49 :: v_dual_fmac_f32 v103, v143, v50
        v_dual_mul_f32 v152, v128, v40 :: v_dual_mul_f32 v153, v129, v43
        v_dual_mul_f32 v154, v130, v40 :: v_dual_mul_f32 v155, v131, v43
        v_dual_mul_f32 v156, v132, v40 :: v_dual_mul_f32 v157, v133, v43
        v_dual_mul_f32 v158, v134, v40 :: v_dual_mul_f32 v159, v135, v43
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_dual_fmac_f32 v104, v152, v72 :: v_dual_fmac_f32 v105, v153, v73
        v_dual_fmac_f32 v106, v154, v74 :: v_dual_fmac_f32 v107, v155, v75
        v_dual_fmac_f32 v108, v156, v76 :: v_dual_fmac_f32 v109, v157, v77
        v_dual_fmac_f32 v110, v158, v78 :: v_dual_fmac_f32 v111, v159, v79
        v_dual_fmac_f32 v104, v144, v41 :: v_dual_fmac_f32 v105, v145, v42
        v_dual_fmac_f32 v106, v146, v41 :: v_dual_fmac_f32 v107, v147, v42
        v_dual_fmac_f32 v108, v148, v41 :: v_dual_fmac_f32 v109, v149, v42
        v_dual_fmac_f32 v110, v150, v41 :: v_dual_fmac_f32 v111, v151, v42
        v_dual_mul_f32 v152, v128, v48 :: v_dual_mul_f32 v153, v129, v51
        v_dual_mul_f32 v154, v130, v48 :: v_dual_mul_f32 v155, v131, v51
        v_dual_mul_f32 v156, v132, v48 :: v_dual_mul_f32 v157, v133, v51
        v_dual_mul_f32 v158, v134, v48 :: v_dual_mul_f32 v159, v135, v51
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_dual_fmac_f32 v112, v152, v80 :: v_dual_fmac_f32 v113, v153, v81
        v_dual_fmac_f32 v114, v154, v82 :: v_dual_fmac_f32 v115, v155, v83
        v_dual_fmac_f32 v116, v156, v84 :: v_dual_fmac_f32 v117, v157, v85
        v_dual_fmac_f32 v118, v158, v86 :: v_dual_fmac_f32 v119, v159, v87
        v_dual_fmac_f32 v112, v144, v49 :: v_dual_fmac_f32 v113, v145, v50
        v_dual_fmac_f32 v114, v146, v49 :: v_dual_fmac_f32 v115, v147, v50
        v_dual_fmac_f32 v116, v148, v49 :: v_dual_fmac_f32 v117, v149, v50
        v_dual_fmac_f32 v118, v150, v49 :: v_dual_fmac_f32 v119, v151, v50
        ds_load_b128 v[120:123], v175 offset:640
        ds_load_b128 v[124:127], v175 offset:656
        ds_load_b128 v[136:139], v175 offset:1664
        ds_load_b128 v[140:143], v175 offset:1680
        ds_load_b128 v[128:131], v175 offset:704
        ds_load_b128 v[132:135], v175 offset:720
        ds_load_b128 v[144:147], v175 offset:1728
        ds_load_b128 v[148:151], v175 offset:1744
        s_waitcnt lgkmcnt(0)
        v_add_f32 v45, v45, v46
        v_mul_f32 v45, v44, v45
        v_mov_b32 v46, v45
        v_mov_b32 v47, v44
        v_add_f32 v53, v53, v54
        v_mul_f32 v53, v52, v53
        v_mov_b32 v54, v53
        v_mov_b32 v55, v52
        v_lshrrev_b32 v16, 4, v8
        v_and_b32 v16, 0x0f0f0f0f, v16
        v_lshrrev_b32 v17, 4, v9
        v_and_b32 v17, 0x0f0f0f0f, v17
        v_lshrrev_b32 v18, 4, v10
        v_and_b32 v18, 0x0f0f0f0f, v18
        v_lshrrev_b32 v19, 4, v11
        v_and_b32 v19, 0x0f0f0f0f, v19
        v_lshrrev_b32 v20, 4, v12
        v_and_b32 v20, 0x0f0f0f0f, v20
        v_lshrrev_b32 v21, 4, v13
        v_and_b32 v21, 0x0f0f0f0f, v21
        v_lshrrev_b32 v22, 4, v14
        v_and_b32 v22, 0x0f0f0f0f, v22
        v_lshrrev_b32 v23, 4, v15
        v_and_b32 v23, 0x0f0f0f0f, v23
        v_wmma_i32_16x16x16_iu8 v[56:63], v[16:17], v[32:33], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[16:17], v[36:37], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[20:21], v[32:33], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[20:21], v[36:37], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[18:19], v[34:35], v[56:63] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[18:19], v[38:39], v[64:71] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[22:23], v[34:35], v[72:79] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[22:23], v[38:39], v[80:87] neg_lo:[0,1,0]
        v_dual_mul_f32 v152, v120, v44 :: v_dual_mul_f32 v153, v121, v47
        v_dual_mul_f32 v154, v122, v44 :: v_dual_mul_f32 v155, v123, v47
        v_dual_mul_f32 v156, v124, v44 :: v_dual_mul_f32 v157, v125, v47
        v_dual_mul_f32 v158, v126, v44 :: v_dual_mul_f32 v159, v127, v47
        v_cvt_f32_i32 v56, v56
        v_cvt_f32_i32 v57, v57
        v_cvt_f32_i32 v58, v58
        v_cvt_f32_i32 v59, v59
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_dual_fmac_f32 v88, v152, v56 :: v_dual_fmac_f32 v89, v153, v57
        v_dual_fmac_f32 v90, v154, v58 :: v_dual_fmac_f32 v91, v155, v59
        v_dual_fmac_f32 v92, v156, v60 :: v_dual_fmac_f32 v93, v157, v61
        v_dual_fmac_f32 v94, v158, v62 :: v_dual_fmac_f32 v95, v159, v63
        v_dual_fmac_f32 v88, v136, v45 :: v_dual_fmac_f32 v89, v137, v46
        v_dual_fmac_f32 v90, v138, v45 :: v_dual_fmac_f32 v91, v139, v46
        v_dual_fmac_f32 v92, v140, v45 :: v_dual_fmac_f32 v93, v141, v46
        v_dual_fmac_f32 v94, v142, v45 :: v_dual_fmac_f32 v95, v143, v46
        v_dual_mul_f32 v152, v120, v52 :: v_dual_mul_f32 v153, v121, v55
        v_dual_mul_f32 v154, v122, v52 :: v_dual_mul_f32 v155, v123, v55
        v_dual_mul_f32 v156, v124, v52 :: v_dual_mul_f32 v157, v125, v55
        v_dual_mul_f32 v158, v126, v52 :: v_dual_mul_f32 v159, v127, v55
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_dual_fmac_f32 v96, v152, v64 :: v_dual_fmac_f32 v97, v153, v65
        v_dual_fmac_f32 v98, v154, v66 :: v_dual_fmac_f32 v99, v155, v67
        v_dual_fmac_f32 v100, v156, v68 :: v_dual_fmac_f32 v101, v157, v69
        v_dual_fmac_f32 v102, v158, v70 :: v_dual_fmac_f32 v103, v159, v71
        v_dual_fmac_f32 v96, v136, v53 :: v_dual_fmac_f32 v97, v137, v54
        v_dual_fmac_f32 v98, v138, v53 :: v_dual_fmac_f32 v99, v139, v54
        v_dual_fmac_f32 v100, v140, v53 :: v_dual_fmac_f32 v101, v141, v54
        v_dual_fmac_f32 v102, v142, v53 :: v_dual_fmac_f32 v103, v143, v54
        v_dual_mul_f32 v152, v128, v44 :: v_dual_mul_f32 v153, v129, v47
        v_dual_mul_f32 v154, v130, v44 :: v_dual_mul_f32 v155, v131, v47
        v_dual_mul_f32 v156, v132, v44 :: v_dual_mul_f32 v157, v133, v47
        v_dual_mul_f32 v158, v134, v44 :: v_dual_mul_f32 v159, v135, v47
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_dual_fmac_f32 v104, v152, v72 :: v_dual_fmac_f32 v105, v153, v73
        v_dual_fmac_f32 v106, v154, v74 :: v_dual_fmac_f32 v107, v155, v75
        v_dual_fmac_f32 v108, v156, v76 :: v_dual_fmac_f32 v109, v157, v77
        v_dual_fmac_f32 v110, v158, v78 :: v_dual_fmac_f32 v111, v159, v79
        v_dual_fmac_f32 v104, v144, v45 :: v_dual_fmac_f32 v105, v145, v46
        v_dual_fmac_f32 v106, v146, v45 :: v_dual_fmac_f32 v107, v147, v46
        v_dual_fmac_f32 v108, v148, v45 :: v_dual_fmac_f32 v109, v149, v46
        v_dual_fmac_f32 v110, v150, v45 :: v_dual_fmac_f32 v111, v151, v46
        v_dual_mul_f32 v152, v128, v52 :: v_dual_mul_f32 v153, v129, v55
        v_dual_mul_f32 v154, v130, v52 :: v_dual_mul_f32 v155, v131, v55
        v_dual_mul_f32 v156, v132, v52 :: v_dual_mul_f32 v157, v133, v55
        v_dual_mul_f32 v158, v134, v52 :: v_dual_mul_f32 v159, v135, v55
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_dual_fmac_f32 v112, v152, v80 :: v_dual_fmac_f32 v113, v153, v81
        v_dual_fmac_f32 v114, v154, v82 :: v_dual_fmac_f32 v115, v155, v83
        v_dual_fmac_f32 v116, v156, v84 :: v_dual_fmac_f32 v117, v157, v85
        v_dual_fmac_f32 v118, v158, v86 :: v_dual_fmac_f32 v119, v159, v87
        v_dual_fmac_f32 v112, v144, v53 :: v_dual_fmac_f32 v113, v145, v54
        v_dual_fmac_f32 v114, v146, v53 :: v_dual_fmac_f32 v115, v147, v54
        v_dual_fmac_f32 v116, v148, v53 :: v_dual_fmac_f32 v117, v149, v54
        v_dual_fmac_f32 v118, v150, v53 :: v_dual_fmac_f32 v119, v151, v54
        global_load_dwordx2 v[8:9], v169, s[6:7] offset:96
        global_load_dwordx2 v[10:11], v169, s[6:7] offset:112
        global_load_dwordx2 v[12:13], v170, s[6:7] offset:96
        global_load_dwordx2 v[14:15], v170, s[6:7] offset:112
        global_load_dwordx2 v[24:25], v171, s[8:9] offset:288
        global_load_dwordx2 v[26:27], v171, s[8:9] offset:304
        global_load_dwordx2 v[28:29], v172, s[8:9] offset:288
        global_load_dwordx2 v[30:31], v172, s[8:9] offset:304
        global_load_dwordx2 v[32:33], v171, s[8:9] offset:336
        global_load_dwordx2 v[34:35], v171, s[8:9] offset:352
        global_load_dwordx2 v[36:37], v172, s[8:9] offset:336
        global_load_dwordx2 v[38:39], v172, s[8:9] offset:352
        global_load_dwordx4 v[40:43], v173, s[8:9] offset:288
        global_load_dwordx4 v[44:47], v173, s[8:9] offset:336
        global_load_dwordx4 v[48:51], v174, s[8:9] offset:288
        global_load_dwordx4 v[52:55], v174, s[8:9] offset:336
        ds_load_b128 v[120:123], v175 offset:768
        ds_load_b128 v[124:127], v175 offset:784
        ds_load_b128 v[136:139], v175 offset:1792
        ds_load_b128 v[140:143], v175 offset:1808
        ds_load_b128 v[128:131], v175 offset:832
        ds_load_b128 v[132:135], v175 offset:848
        ds_load_b128 v[144:147], v175 offset:1856
        ds_load_b128 v[148:151], v175 offset:1872
        s_waitcnt vmcnt(0)
        s_waitcnt lgkmcnt(0)
        v_add_f32 v41, v41, v42
        v_mul_f32 v41, v40, v41
        v_mov_b32 v42, v41
        v_mov_b32 v43, v40
        v_add_f32 v49, v49, v50
        v_mul_f32 v49, v48, v49
        v_mov_b32 v50, v49
        v_mov_b32 v51, v48
        v_and_b32 v16, 0x0f0f0f0f, v8
        v_and_b32 v17, 0x0f0f0f0f, v9
        v_and_b32 v18, 0x0f0f0f0f, v10
        v_and_b32 v19, 0x0f0f0f0f, v11
        v_and_b32 v20, 0x0f0f0f0f, v12
        v_and_b32 v21, 0x0f0f0f0f, v13
        v_and_b32 v22, 0x0f0f0f0f, v14
        v_and_b32 v23, 0x0f0f0f0f, v15
        v_wmma_i32_16x16x16_iu8 v[56:63], v[16:17], v[24:25], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[16:17], v[28:29], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[20:21], v[24:25], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[20:21], v[28:29], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[18:19], v[26:27], v[56:63] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[18:19], v[30:31], v[64:71] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[22:23], v[26:27], v[72:79] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[22:23], v[30:31], v[80:87] neg_lo:[0,1,0]
        v_dual_mul_f32 v152, v120, v40 :: v_dual_mul_f32 v153, v121, v43
        v_dual_mul_f32 v154, v122, v40 :: v_dual_mul_f32 v155, v123, v43
        v_dual_mul_f32 v156, v124, v40 :: v_dual_mul_f32 v157, v125, v43
        v_dual_mul_f32 v158, v126, v40 :: v_dual_mul_f32 v159, v127, v43
        v_cvt_f32_i32 v56, v56
        v_cvt_f32_i32 v57, v57
        v_cvt_f32_i32 v58, v58
        v_cvt_f32_i32 v59, v59
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_dual_fmac_f32 v88, v152, v56 :: v_dual_fmac_f32 v89, v153, v57
        v_dual_fmac_f32 v90, v154, v58 :: v_dual_fmac_f32 v91, v155, v59
        v_dual_fmac_f32 v92, v156, v60 :: v_dual_fmac_f32 v93, v157, v61
        v_dual_fmac_f32 v94, v158, v62 :: v_dual_fmac_f32 v95, v159, v63
        v_dual_fmac_f32 v88, v136, v41 :: v_dual_fmac_f32 v89, v137, v42
        v_dual_fmac_f32 v90, v138, v41 :: v_dual_fmac_f32 v91, v139, v42
        v_dual_fmac_f32 v92, v140, v41 :: v_dual_fmac_f32 v93, v141, v42
        v_dual_fmac_f32 v94, v142, v41 :: v_dual_fmac_f32 v95, v143, v42
        v_dual_mul_f32 v152, v120, v48 :: v_dual_mul_f32 v153, v121, v51
        v_dual_mul_f32 v154, v122, v48 :: v_dual_mul_f32 v155, v123, v51
        v_dual_mul_f32 v156, v124, v48 :: v_dual_mul_f32 v157, v125, v51
        v_dual_mul_f32 v158, v126, v48 :: v_dual_mul_f32 v159, v127, v51
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_dual_fmac_f32 v96, v152, v64 :: v_dual_fmac_f32 v97, v153, v65
        v_dual_fmac_f32 v98, v154, v66 :: v_dual_fmac_f32 v99, v155, v67
        v_dual_fmac_f32 v100, v156, v68 :: v_dual_fmac_f32 v101, v157, v69
        v_dual_fmac_f32 v102, v158, v70 :: v_dual_fmac_f32 v103, v159, v71
        v_dual_fmac_f32 v96, v136, v49 :: v_dual_fmac_f32 v97, v137, v50
        v_dual_fmac_f32 v98, v138, v49 :: v_dual_fmac_f32 v99, v139, v50
        v_dual_fmac_f32 v100, v140, v49 :: v_dual_fmac_f32 v101, v141, v50
        v_dual_fmac_f32 v102, v142, v49 :: v_dual_fmac_f32 v103, v143, v50
        v_dual_mul_f32 v152, v128, v40 :: v_dual_mul_f32 v153, v129, v43
        v_dual_mul_f32 v154, v130, v40 :: v_dual_mul_f32 v155, v131, v43
        v_dual_mul_f32 v156, v132, v40 :: v_dual_mul_f32 v157, v133, v43
        v_dual_mul_f32 v158, v134, v40 :: v_dual_mul_f32 v159, v135, v43
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_dual_fmac_f32 v104, v152, v72 :: v_dual_fmac_f32 v105, v153, v73
        v_dual_fmac_f32 v106, v154, v74 :: v_dual_fmac_f32 v107, v155, v75
        v_dual_fmac_f32 v108, v156, v76 :: v_dual_fmac_f32 v109, v157, v77
        v_dual_fmac_f32 v110, v158, v78 :: v_dual_fmac_f32 v111, v159, v79
        v_dual_fmac_f32 v104, v144, v41 :: v_dual_fmac_f32 v105, v145, v42
        v_dual_fmac_f32 v106, v146, v41 :: v_dual_fmac_f32 v107, v147, v42
        v_dual_fmac_f32 v108, v148, v41 :: v_dual_fmac_f32 v109, v149, v42
        v_dual_fmac_f32 v110, v150, v41 :: v_dual_fmac_f32 v111, v151, v42
        v_dual_mul_f32 v152, v128, v48 :: v_dual_mul_f32 v153, v129, v51
        v_dual_mul_f32 v154, v130, v48 :: v_dual_mul_f32 v155, v131, v51
        v_dual_mul_f32 v156, v132, v48 :: v_dual_mul_f32 v157, v133, v51
        v_dual_mul_f32 v158, v134, v48 :: v_dual_mul_f32 v159, v135, v51
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_dual_fmac_f32 v112, v152, v80 :: v_dual_fmac_f32 v113, v153, v81
        v_dual_fmac_f32 v114, v154, v82 :: v_dual_fmac_f32 v115, v155, v83
        v_dual_fmac_f32 v116, v156, v84 :: v_dual_fmac_f32 v117, v157, v85
        v_dual_fmac_f32 v118, v158, v86 :: v_dual_fmac_f32 v119, v159, v87
        v_dual_fmac_f32 v112, v144, v49 :: v_dual_fmac_f32 v113, v145, v50
        v_dual_fmac_f32 v114, v146, v49 :: v_dual_fmac_f32 v115, v147, v50
        v_dual_fmac_f32 v116, v148, v49 :: v_dual_fmac_f32 v117, v149, v50
        v_dual_fmac_f32 v118, v150, v49 :: v_dual_fmac_f32 v119, v151, v50
        ds_load_b128 v[120:123], v175 offset:896
        ds_load_b128 v[124:127], v175 offset:912
        ds_load_b128 v[136:139], v175 offset:1920
        ds_load_b128 v[140:143], v175 offset:1936
        ds_load_b128 v[128:131], v175 offset:960
        ds_load_b128 v[132:135], v175 offset:976
        ds_load_b128 v[144:147], v175 offset:1984
        ds_load_b128 v[148:151], v175 offset:2000
        s_waitcnt lgkmcnt(0)
        v_add_f32 v45, v45, v46
        v_mul_f32 v45, v44, v45
        v_mov_b32 v46, v45
        v_mov_b32 v47, v44
        v_add_f32 v53, v53, v54
        v_mul_f32 v53, v52, v53
        v_mov_b32 v54, v53
        v_mov_b32 v55, v52
        v_lshrrev_b32 v16, 4, v8
        v_and_b32 v16, 0x0f0f0f0f, v16
        v_lshrrev_b32 v17, 4, v9
        v_and_b32 v17, 0x0f0f0f0f, v17
        v_lshrrev_b32 v18, 4, v10
        v_and_b32 v18, 0x0f0f0f0f, v18
        v_lshrrev_b32 v19, 4, v11
        v_and_b32 v19, 0x0f0f0f0f, v19
        v_lshrrev_b32 v20, 4, v12
        v_and_b32 v20, 0x0f0f0f0f, v20
        v_lshrrev_b32 v21, 4, v13
        v_and_b32 v21, 0x0f0f0f0f, v21
        v_lshrrev_b32 v22, 4, v14
        v_and_b32 v22, 0x0f0f0f0f, v22
        v_lshrrev_b32 v23, 4, v15
        v_and_b32 v23, 0x0f0f0f0f, v23
        v_wmma_i32_16x16x16_iu8 v[56:63], v[16:17], v[32:33], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[16:17], v[36:37], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[20:21], v[32:33], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[20:21], v[36:37], v[160:167] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[18:19], v[34:35], v[56:63] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[18:19], v[38:39], v[64:71] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[22:23], v[34:35], v[72:79] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[22:23], v[38:39], v[80:87] neg_lo:[0,1,0]
        v_dual_mul_f32 v152, v120, v44 :: v_dual_mul_f32 v153, v121, v47
        v_dual_mul_f32 v154, v122, v44 :: v_dual_mul_f32 v155, v123, v47
        v_dual_mul_f32 v156, v124, v44 :: v_dual_mul_f32 v157, v125, v47
        v_dual_mul_f32 v158, v126, v44 :: v_dual_mul_f32 v159, v127, v47
        v_cvt_f32_i32 v56, v56
        v_cvt_f32_i32 v57, v57
        v_cvt_f32_i32 v58, v58
        v_cvt_f32_i32 v59, v59
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_dual_fmac_f32 v88, v152, v56 :: v_dual_fmac_f32 v89, v153, v57
        v_dual_fmac_f32 v90, v154, v58 :: v_dual_fmac_f32 v91, v155, v59
        v_dual_fmac_f32 v92, v156, v60 :: v_dual_fmac_f32 v93, v157, v61
        v_dual_fmac_f32 v94, v158, v62 :: v_dual_fmac_f32 v95, v159, v63
        v_dual_fmac_f32 v88, v136, v45 :: v_dual_fmac_f32 v89, v137, v46
        v_dual_fmac_f32 v90, v138, v45 :: v_dual_fmac_f32 v91, v139, v46
        v_dual_fmac_f32 v92, v140, v45 :: v_dual_fmac_f32 v93, v141, v46
        v_dual_fmac_f32 v94, v142, v45 :: v_dual_fmac_f32 v95, v143, v46
        v_dual_mul_f32 v152, v120, v52 :: v_dual_mul_f32 v153, v121, v55
        v_dual_mul_f32 v154, v122, v52 :: v_dual_mul_f32 v155, v123, v55
        v_dual_mul_f32 v156, v124, v52 :: v_dual_mul_f32 v157, v125, v55
        v_dual_mul_f32 v158, v126, v52 :: v_dual_mul_f32 v159, v127, v55
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_dual_fmac_f32 v96, v152, v64 :: v_dual_fmac_f32 v97, v153, v65
        v_dual_fmac_f32 v98, v154, v66 :: v_dual_fmac_f32 v99, v155, v67
        v_dual_fmac_f32 v100, v156, v68 :: v_dual_fmac_f32 v101, v157, v69
        v_dual_fmac_f32 v102, v158, v70 :: v_dual_fmac_f32 v103, v159, v71
        v_dual_fmac_f32 v96, v136, v53 :: v_dual_fmac_f32 v97, v137, v54
        v_dual_fmac_f32 v98, v138, v53 :: v_dual_fmac_f32 v99, v139, v54
        v_dual_fmac_f32 v100, v140, v53 :: v_dual_fmac_f32 v101, v141, v54
        v_dual_fmac_f32 v102, v142, v53 :: v_dual_fmac_f32 v103, v143, v54
        v_dual_mul_f32 v152, v128, v44 :: v_dual_mul_f32 v153, v129, v47
        v_dual_mul_f32 v154, v130, v44 :: v_dual_mul_f32 v155, v131, v47
        v_dual_mul_f32 v156, v132, v44 :: v_dual_mul_f32 v157, v133, v47
        v_dual_mul_f32 v158, v134, v44 :: v_dual_mul_f32 v159, v135, v47
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_dual_fmac_f32 v104, v152, v72 :: v_dual_fmac_f32 v105, v153, v73
        v_dual_fmac_f32 v106, v154, v74 :: v_dual_fmac_f32 v107, v155, v75
        v_dual_fmac_f32 v108, v156, v76 :: v_dual_fmac_f32 v109, v157, v77
        v_dual_fmac_f32 v110, v158, v78 :: v_dual_fmac_f32 v111, v159, v79
        v_dual_fmac_f32 v104, v144, v45 :: v_dual_fmac_f32 v105, v145, v46
        v_dual_fmac_f32 v106, v146, v45 :: v_dual_fmac_f32 v107, v147, v46
        v_dual_fmac_f32 v108, v148, v45 :: v_dual_fmac_f32 v109, v149, v46
        v_dual_fmac_f32 v110, v150, v45 :: v_dual_fmac_f32 v111, v151, v46
        v_dual_mul_f32 v152, v128, v52 :: v_dual_mul_f32 v153, v129, v55
        v_dual_mul_f32 v154, v130, v52 :: v_dual_mul_f32 v155, v131, v55
        v_dual_mul_f32 v156, v132, v52 :: v_dual_mul_f32 v157, v133, v55
        v_dual_mul_f32 v158, v134, v52 :: v_dual_mul_f32 v159, v135, v55
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_dual_fmac_f32 v112, v152, v80 :: v_dual_fmac_f32 v113, v153, v81
        v_dual_fmac_f32 v114, v154, v82 :: v_dual_fmac_f32 v115, v155, v83
        v_dual_fmac_f32 v116, v156, v84 :: v_dual_fmac_f32 v117, v157, v85
        v_dual_fmac_f32 v118, v158, v86 :: v_dual_fmac_f32 v119, v159, v87
        v_dual_fmac_f32 v112, v144, v53 :: v_dual_fmac_f32 v113, v145, v54
        v_dual_fmac_f32 v114, v146, v53 :: v_dual_fmac_f32 v115, v147, v54
        v_dual_fmac_f32 v116, v148, v53 :: v_dual_fmac_f32 v117, v149, v54
        v_dual_fmac_f32 v118, v150, v53 :: v_dual_fmac_f32 v119, v151, v54
        v_add_u32 v168, 144, v168
        v_add_u32 v169, 144, v169
        v_add_u32 v170, 144, v170
        v_add_u32 v171, 384, v171
        v_add_u32 v173, 384, v173
        v_add_u32 v172, 384, v172
        v_add_u32 v174, 384, v174
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        v_lshlrev_b32 v180, 3, v4
        v_add_u32 v178, v189, v3
        v_mul_lo_u32 v178, s11, v178
        v_add_u32 v179, v177, v180
        v_add_u32 v178, v179, v178
        v_lshlrev_b32 v178, 2, v178
        global_store_dwordx4 v178, v[88:91], s[4:5]
        global_store_dwordx4 v178, v[92:95], s[4:5] offset:16
        v_add_u32 v178, v189, v3
        v_add_u32 v178, 16, v178
        v_mul_lo_u32 v178, s11, v178
        v_add_u32 v179, v177, v180
        v_add_u32 v178, v179, v178
        v_lshlrev_b32 v178, 2, v178
        global_store_dwordx4 v178, v[96:99], s[4:5]
        global_store_dwordx4 v178, v[100:103], s[4:5] offset:16
        v_add_u32 v178, v189, v3
        v_mul_lo_u32 v178, s11, v178
        v_add_u32 v179, v177, v180
        v_add_u32 v179, 16, v179
        v_add_u32 v178, v179, v178
        v_lshlrev_b32 v178, 2, v178
        global_store_dwordx4 v178, v[104:107], s[4:5]
        global_store_dwordx4 v178, v[108:111], s[4:5] offset:16
        v_add_u32 v178, v189, v3
        v_add_u32 v178, 16, v178
        v_mul_lo_u32 v178, s11, v178
        v_add_u32 v179, v177, v180
        v_add_u32 v179, 16, v179
        v_add_u32 v178, v179, v178
        v_lshlrev_b32 v178, 2, v178
        global_store_dwordx4 v178, v[112:115], s[4:5]
        global_store_dwordx4 v178, v[116:119], s[4:5] offset:16
        s_waitcnt vmcnt(0)
        s_endpgm
