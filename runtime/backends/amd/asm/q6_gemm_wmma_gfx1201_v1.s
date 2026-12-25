// =============================================================================
// File: q6_gemm_wmma_gfx1201_v1.s
// Description: gfx1201 Q6_K by Q8_1 matrix product on INT8 WMMA. A Q6_K scale covers sixteen elements, so one scale group is exactly one matrix instruction and the sixth bit pair is folded into the operand before the multiply rather than corrected afterwards.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q6_gemm_wmma_gfx1201_v1.s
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
        s_mul_i32 s18, s10, 210
        s_mul_i32 s20, s10, 384
        v_and_b32 v169, 1, v2
        v_mul_u32_u24 v167, 32, v169
        v_add_u32 v167, s17, v167
        v_lshrrev_b32 v168, 1, v2
        v_mul_u32_u24 v168, 32, v168
        v_add_u32 v168, s19, v168
        v_add_u32 v169, v167, v1
        v_mul_lo_u32 v156, s18, v169
        v_lshlrev_b32 v170, 3, v4
        v_add_u32 v169, 0, v3
        v_add_u32 v169, v167, v169
        v_mul_lo_u32 v157, s18, v169
        v_add_u32 v157, v170, v157
        v_add_u32 v159, 128, v157
        v_add_u32 v169, 16, v3
        v_add_u32 v169, v167, v169
        v_mul_lo_u32 v158, s18, v169
        v_add_u32 v158, v170, v158
        v_add_u32 v160, 128, v158
        v_add_u32 v169, 0, v3
        v_add_u32 v169, v168, v169
        v_mul_lo_u32 v163, s20, v169
        v_add_u32 v161, v170, v163
        v_add_u32 v161, 16, v161
        v_add_u32 v169, 16, v3
        v_add_u32 v169, v168, v169
        v_mul_lo_u32 v164, s20, v169
        v_add_u32 v162, v170, v164
        v_add_u32 v162, 16, v162
        v_mul_u32_u24 v165, 2048, v2
        v_mov_b32 v166, v165
        v_lshlrev_b32 v169, 2, v1
        v_add_u32 v166, v169, v166
        v_lshlrev_b32 v169, 5, v4
        v_add_u32 v165, v169, v165
        v_mov_b32 v148, 0
        v_mov_b32 v149, 0
        v_mov_b32 v150, 0
        v_mov_b32 v151, 0
        v_mov_b32 v152, 0
        v_mov_b32 v153, 0
        v_mov_b32 v154, 0
        v_mov_b32 v155, 0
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
        s_mov_b32 s21, 0
.Lsuperblock:
        global_load_dwordx4 v[169:172], v156, s[6:7] offset:192
        global_load_u16 v173, v156, s[6:7] offset:208
        s_waitcnt vmcnt(0)
        v_cvt_f32_f16 v173, v173
        v_bfe_i32 v174, v169, 0, 8
        v_cvt_f32_i32 v124, v174
        v_mul_f32 v124, v173, v124
        v_bfe_i32 v174, v169, 8, 8
        v_cvt_f32_i32 v125, v174
        v_mul_f32 v125, v173, v125
        v_bfe_i32 v174, v169, 16, 8
        v_cvt_f32_i32 v126, v174
        v_mul_f32 v126, v173, v126
        v_bfe_i32 v174, v169, 24, 8
        v_cvt_f32_i32 v127, v174
        v_mul_f32 v127, v173, v127
        v_bfe_i32 v174, v170, 0, 8
        v_cvt_f32_i32 v128, v174
        v_mul_f32 v128, v173, v128
        v_bfe_i32 v174, v170, 8, 8
        v_cvt_f32_i32 v129, v174
        v_mul_f32 v129, v173, v129
        v_bfe_i32 v174, v170, 16, 8
        v_cvt_f32_i32 v130, v174
        v_mul_f32 v130, v173, v130
        v_bfe_i32 v174, v170, 24, 8
        v_cvt_f32_i32 v131, v174
        v_mul_f32 v131, v173, v131
        v_bfe_i32 v174, v171, 0, 8
        v_cvt_f32_i32 v132, v174
        v_mul_f32 v132, v173, v132
        v_bfe_i32 v174, v171, 8, 8
        v_cvt_f32_i32 v133, v174
        v_mul_f32 v133, v173, v133
        v_bfe_i32 v174, v171, 16, 8
        v_cvt_f32_i32 v134, v174
        v_mul_f32 v134, v173, v134
        v_bfe_i32 v174, v171, 24, 8
        v_cvt_f32_i32 v135, v174
        v_mul_f32 v135, v173, v135
        v_bfe_i32 v174, v172, 0, 8
        v_cvt_f32_i32 v136, v174
        v_mul_f32 v136, v173, v136
        v_bfe_i32 v174, v172, 8, 8
        v_cvt_f32_i32 v137, v174
        v_mul_f32 v137, v173, v137
        v_bfe_i32 v174, v172, 16, 8
        v_cvt_f32_i32 v138, v174
        v_mul_f32 v138, v173, v138
        v_bfe_i32 v174, v172, 24, 8
        v_cvt_f32_i32 v139, v174
        v_mul_f32 v139, v173, v139
        ds_store_b32 v166, v124 offset:0
        ds_store_b32 v166, v125 offset:128
        ds_store_b32 v166, v126 offset:256
        ds_store_b32 v166, v127 offset:384
        ds_store_b32 v166, v128 offset:512
        ds_store_b32 v166, v129 offset:640
        ds_store_b32 v166, v130 offset:768
        ds_store_b32 v166, v131 offset:896
        ds_store_b32 v166, v132 offset:1024
        ds_store_b32 v166, v133 offset:1152
        ds_store_b32 v166, v134 offset:1280
        ds_store_b32 v166, v135 offset:1408
        ds_store_b32 v166, v136 offset:1536
        ds_store_b32 v166, v137 offset:1664
        ds_store_b32 v166, v138 offset:1792
        ds_store_b32 v166, v139 offset:1920
        s_waitcnt lgkmcnt(0)
        s_mov_b32 s22, 0
.Lhalf:
        global_load_dwordx2 v[8:9], v157, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v157, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v157, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v157, s[6:7] offset:48
        global_load_dwordx2 v[24:25], v159, s[6:7] offset:0
        global_load_dwordx2 v[26:27], v159, s[6:7] offset:16
        global_load_dwordx2 v[16:17], v158, s[6:7] offset:0
        global_load_dwordx2 v[18:19], v158, s[6:7] offset:16
        global_load_dwordx2 v[20:21], v158, s[6:7] offset:32
        global_load_dwordx2 v[22:23], v158, s[6:7] offset:48
        global_load_dwordx2 v[28:29], v160, s[6:7] offset:0
        global_load_dwordx2 v[30:31], v160, s[6:7] offset:16
        global_load_dwordx2 v[36:37], v161, s[8:9] offset:0
        global_load_dwordx2 v[38:39], v161, s[8:9] offset:16
        global_load_dwordx4 v[44:47], v163, s[8:9] offset:0
        global_load_dwordx2 v[40:41], v162, s[8:9] offset:0
        global_load_dwordx2 v[42:43], v162, s[8:9] offset:16
        global_load_dwordx4 v[48:51], v164, s[8:9] offset:0
        s_waitcnt vmcnt(0)
        v_mov_b32 v47, v44
        v_mov_b32 v51, v48
        v_mul_f32 v53, 0x42000000, v45
        v_mov_b32 v54, v53
        v_mul_f32 v57, 0x42000000, v49
        v_mov_b32 v58, v57
        ds_load_b128 v[124:127], v165 offset:0
        ds_load_b128 v[128:131], v165 offset:16
        ds_load_b128 v[132:135], v165 offset:64
        ds_load_b128 v[136:139], v165 offset:80
        s_waitcnt lgkmcnt(0)
        v_and_b32 v32, 0x0f0f0f0f, v8
        v_and_b32 v169, 0x03030303, v24
        v_lshl_or_b32 v32, v169, 4, v32
        v_and_b32 v33, 0x0f0f0f0f, v9
        v_and_b32 v170, 0x03030303, v25
        v_lshl_or_b32 v33, v170, 4, v33
        v_and_b32 v34, 0x0f0f0f0f, v16
        v_and_b32 v169, 0x03030303, v28
        v_lshl_or_b32 v34, v169, 4, v34
        v_and_b32 v35, 0x0f0f0f0f, v17
        v_and_b32 v170, 0x03030303, v29
        v_lshl_or_b32 v35, v170, 4, v35
        v_wmma_i32_16x16x16_iu8 v[60:67], v[32:33], v[36:37], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[68:75], v[32:33], v[40:41], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[76:83], v[34:35], v[36:37], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[84:91], v[34:35], v[40:41], v[148:155] neg_lo:[0,1,0]
        v_dual_mul_f32 v140, v124, v44 :: v_dual_mul_f32 v141, v125, v47
        v_dual_mul_f32 v142, v126, v44 :: v_dual_mul_f32 v143, v127, v47
        v_dual_mul_f32 v144, v128, v44 :: v_dual_mul_f32 v145, v129, v47
        v_dual_mul_f32 v146, v130, v44 :: v_dual_mul_f32 v147, v131, v47
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_dual_sub_f32 v60, v60, v53 :: v_dual_sub_f32 v61, v61, v54
        v_dual_sub_f32 v62, v62, v53 :: v_dual_sub_f32 v63, v63, v54
        v_dual_sub_f32 v64, v64, v53 :: v_dual_sub_f32 v65, v65, v54
        v_dual_sub_f32 v66, v66, v53 :: v_dual_sub_f32 v67, v67, v54
        v_dual_fmac_f32 v92, v140, v60 :: v_dual_fmac_f32 v93, v141, v61
        v_dual_fmac_f32 v94, v142, v62 :: v_dual_fmac_f32 v95, v143, v63
        v_dual_fmac_f32 v96, v144, v64 :: v_dual_fmac_f32 v97, v145, v65
        v_dual_fmac_f32 v98, v146, v66 :: v_dual_fmac_f32 v99, v147, v67
        v_dual_mul_f32 v140, v124, v48 :: v_dual_mul_f32 v141, v125, v51
        v_dual_mul_f32 v142, v126, v48 :: v_dual_mul_f32 v143, v127, v51
        v_dual_mul_f32 v144, v128, v48 :: v_dual_mul_f32 v145, v129, v51
        v_dual_mul_f32 v146, v130, v48 :: v_dual_mul_f32 v147, v131, v51
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_dual_sub_f32 v68, v68, v57 :: v_dual_sub_f32 v69, v69, v58
        v_dual_sub_f32 v70, v70, v57 :: v_dual_sub_f32 v71, v71, v58
        v_dual_sub_f32 v72, v72, v57 :: v_dual_sub_f32 v73, v73, v58
        v_dual_sub_f32 v74, v74, v57 :: v_dual_sub_f32 v75, v75, v58
        v_dual_fmac_f32 v100, v140, v68 :: v_dual_fmac_f32 v101, v141, v69
        v_dual_fmac_f32 v102, v142, v70 :: v_dual_fmac_f32 v103, v143, v71
        v_dual_fmac_f32 v104, v144, v72 :: v_dual_fmac_f32 v105, v145, v73
        v_dual_fmac_f32 v106, v146, v74 :: v_dual_fmac_f32 v107, v147, v75
        v_dual_mul_f32 v140, v132, v44 :: v_dual_mul_f32 v141, v133, v47
        v_dual_mul_f32 v142, v134, v44 :: v_dual_mul_f32 v143, v135, v47
        v_dual_mul_f32 v144, v136, v44 :: v_dual_mul_f32 v145, v137, v47
        v_dual_mul_f32 v146, v138, v44 :: v_dual_mul_f32 v147, v139, v47
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_dual_sub_f32 v76, v76, v53 :: v_dual_sub_f32 v77, v77, v54
        v_dual_sub_f32 v78, v78, v53 :: v_dual_sub_f32 v79, v79, v54
        v_dual_sub_f32 v80, v80, v53 :: v_dual_sub_f32 v81, v81, v54
        v_dual_sub_f32 v82, v82, v53 :: v_dual_sub_f32 v83, v83, v54
        v_dual_fmac_f32 v108, v140, v76 :: v_dual_fmac_f32 v109, v141, v77
        v_dual_fmac_f32 v110, v142, v78 :: v_dual_fmac_f32 v111, v143, v79
        v_dual_fmac_f32 v112, v144, v80 :: v_dual_fmac_f32 v113, v145, v81
        v_dual_fmac_f32 v114, v146, v82 :: v_dual_fmac_f32 v115, v147, v83
        v_dual_mul_f32 v140, v132, v48 :: v_dual_mul_f32 v141, v133, v51
        v_dual_mul_f32 v142, v134, v48 :: v_dual_mul_f32 v143, v135, v51
        v_dual_mul_f32 v144, v136, v48 :: v_dual_mul_f32 v145, v137, v51
        v_dual_mul_f32 v146, v138, v48 :: v_dual_mul_f32 v147, v139, v51
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_cvt_f32_i32 v88, v88
        v_cvt_f32_i32 v89, v89
        v_cvt_f32_i32 v90, v90
        v_cvt_f32_i32 v91, v91
        v_dual_sub_f32 v84, v84, v57 :: v_dual_sub_f32 v85, v85, v58
        v_dual_sub_f32 v86, v86, v57 :: v_dual_sub_f32 v87, v87, v58
        v_dual_sub_f32 v88, v88, v57 :: v_dual_sub_f32 v89, v89, v58
        v_dual_sub_f32 v90, v90, v57 :: v_dual_sub_f32 v91, v91, v58
        v_dual_fmac_f32 v116, v140, v84 :: v_dual_fmac_f32 v117, v141, v85
        v_dual_fmac_f32 v118, v142, v86 :: v_dual_fmac_f32 v119, v143, v87
        v_dual_fmac_f32 v120, v144, v88 :: v_dual_fmac_f32 v121, v145, v89
        v_dual_fmac_f32 v122, v146, v90 :: v_dual_fmac_f32 v123, v147, v91
        v_mul_f32 v53, 0x42000000, v46
        v_mov_b32 v54, v53
        v_mul_f32 v57, 0x42000000, v50
        v_mov_b32 v58, v57
        ds_load_b128 v[124:127], v165 offset:128
        ds_load_b128 v[128:131], v165 offset:144
        ds_load_b128 v[132:135], v165 offset:192
        ds_load_b128 v[136:139], v165 offset:208
        s_waitcnt lgkmcnt(0)
        v_and_b32 v32, 0x0f0f0f0f, v10
        v_and_b32 v169, 0x03030303, v26
        v_lshl_or_b32 v32, v169, 4, v32
        v_and_b32 v33, 0x0f0f0f0f, v11
        v_and_b32 v170, 0x03030303, v27
        v_lshl_or_b32 v33, v170, 4, v33
        v_and_b32 v34, 0x0f0f0f0f, v18
        v_and_b32 v169, 0x03030303, v30
        v_lshl_or_b32 v34, v169, 4, v34
        v_and_b32 v35, 0x0f0f0f0f, v19
        v_and_b32 v170, 0x03030303, v31
        v_lshl_or_b32 v35, v170, 4, v35
        v_wmma_i32_16x16x16_iu8 v[60:67], v[32:33], v[38:39], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[68:75], v[32:33], v[42:43], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[76:83], v[34:35], v[38:39], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[84:91], v[34:35], v[42:43], v[148:155] neg_lo:[0,1,0]
        v_dual_mul_f32 v140, v124, v44 :: v_dual_mul_f32 v141, v125, v47
        v_dual_mul_f32 v142, v126, v44 :: v_dual_mul_f32 v143, v127, v47
        v_dual_mul_f32 v144, v128, v44 :: v_dual_mul_f32 v145, v129, v47
        v_dual_mul_f32 v146, v130, v44 :: v_dual_mul_f32 v147, v131, v47
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_dual_sub_f32 v60, v60, v53 :: v_dual_sub_f32 v61, v61, v54
        v_dual_sub_f32 v62, v62, v53 :: v_dual_sub_f32 v63, v63, v54
        v_dual_sub_f32 v64, v64, v53 :: v_dual_sub_f32 v65, v65, v54
        v_dual_sub_f32 v66, v66, v53 :: v_dual_sub_f32 v67, v67, v54
        v_dual_fmac_f32 v92, v140, v60 :: v_dual_fmac_f32 v93, v141, v61
        v_dual_fmac_f32 v94, v142, v62 :: v_dual_fmac_f32 v95, v143, v63
        v_dual_fmac_f32 v96, v144, v64 :: v_dual_fmac_f32 v97, v145, v65
        v_dual_fmac_f32 v98, v146, v66 :: v_dual_fmac_f32 v99, v147, v67
        v_dual_mul_f32 v140, v124, v48 :: v_dual_mul_f32 v141, v125, v51
        v_dual_mul_f32 v142, v126, v48 :: v_dual_mul_f32 v143, v127, v51
        v_dual_mul_f32 v144, v128, v48 :: v_dual_mul_f32 v145, v129, v51
        v_dual_mul_f32 v146, v130, v48 :: v_dual_mul_f32 v147, v131, v51
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_dual_sub_f32 v68, v68, v57 :: v_dual_sub_f32 v69, v69, v58
        v_dual_sub_f32 v70, v70, v57 :: v_dual_sub_f32 v71, v71, v58
        v_dual_sub_f32 v72, v72, v57 :: v_dual_sub_f32 v73, v73, v58
        v_dual_sub_f32 v74, v74, v57 :: v_dual_sub_f32 v75, v75, v58
        v_dual_fmac_f32 v100, v140, v68 :: v_dual_fmac_f32 v101, v141, v69
        v_dual_fmac_f32 v102, v142, v70 :: v_dual_fmac_f32 v103, v143, v71
        v_dual_fmac_f32 v104, v144, v72 :: v_dual_fmac_f32 v105, v145, v73
        v_dual_fmac_f32 v106, v146, v74 :: v_dual_fmac_f32 v107, v147, v75
        v_dual_mul_f32 v140, v132, v44 :: v_dual_mul_f32 v141, v133, v47
        v_dual_mul_f32 v142, v134, v44 :: v_dual_mul_f32 v143, v135, v47
        v_dual_mul_f32 v144, v136, v44 :: v_dual_mul_f32 v145, v137, v47
        v_dual_mul_f32 v146, v138, v44 :: v_dual_mul_f32 v147, v139, v47
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_dual_sub_f32 v76, v76, v53 :: v_dual_sub_f32 v77, v77, v54
        v_dual_sub_f32 v78, v78, v53 :: v_dual_sub_f32 v79, v79, v54
        v_dual_sub_f32 v80, v80, v53 :: v_dual_sub_f32 v81, v81, v54
        v_dual_sub_f32 v82, v82, v53 :: v_dual_sub_f32 v83, v83, v54
        v_dual_fmac_f32 v108, v140, v76 :: v_dual_fmac_f32 v109, v141, v77
        v_dual_fmac_f32 v110, v142, v78 :: v_dual_fmac_f32 v111, v143, v79
        v_dual_fmac_f32 v112, v144, v80 :: v_dual_fmac_f32 v113, v145, v81
        v_dual_fmac_f32 v114, v146, v82 :: v_dual_fmac_f32 v115, v147, v83
        v_dual_mul_f32 v140, v132, v48 :: v_dual_mul_f32 v141, v133, v51
        v_dual_mul_f32 v142, v134, v48 :: v_dual_mul_f32 v143, v135, v51
        v_dual_mul_f32 v144, v136, v48 :: v_dual_mul_f32 v145, v137, v51
        v_dual_mul_f32 v146, v138, v48 :: v_dual_mul_f32 v147, v139, v51
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_cvt_f32_i32 v88, v88
        v_cvt_f32_i32 v89, v89
        v_cvt_f32_i32 v90, v90
        v_cvt_f32_i32 v91, v91
        v_dual_sub_f32 v84, v84, v57 :: v_dual_sub_f32 v85, v85, v58
        v_dual_sub_f32 v86, v86, v57 :: v_dual_sub_f32 v87, v87, v58
        v_dual_sub_f32 v88, v88, v57 :: v_dual_sub_f32 v89, v89, v58
        v_dual_sub_f32 v90, v90, v57 :: v_dual_sub_f32 v91, v91, v58
        v_dual_fmac_f32 v116, v140, v84 :: v_dual_fmac_f32 v117, v141, v85
        v_dual_fmac_f32 v118, v142, v86 :: v_dual_fmac_f32 v119, v143, v87
        v_dual_fmac_f32 v120, v144, v88 :: v_dual_fmac_f32 v121, v145, v89
        v_dual_fmac_f32 v122, v146, v90 :: v_dual_fmac_f32 v123, v147, v91
        global_load_dwordx2 v[36:37], v161, s[8:9] offset:48
        global_load_dwordx2 v[38:39], v161, s[8:9] offset:64
        global_load_dwordx4 v[44:47], v163, s[8:9] offset:48
        global_load_dwordx2 v[40:41], v162, s[8:9] offset:48
        global_load_dwordx2 v[42:43], v162, s[8:9] offset:64
        global_load_dwordx4 v[48:51], v164, s[8:9] offset:48
        s_waitcnt vmcnt(0)
        v_mov_b32 v47, v44
        v_mov_b32 v51, v48
        v_mul_f32 v53, 0x42000000, v45
        v_mov_b32 v54, v53
        v_mul_f32 v57, 0x42000000, v49
        v_mov_b32 v58, v57
        ds_load_b128 v[124:127], v165 offset:256
        ds_load_b128 v[128:131], v165 offset:272
        ds_load_b128 v[132:135], v165 offset:320
        ds_load_b128 v[136:139], v165 offset:336
        s_waitcnt lgkmcnt(0)
        v_and_b32 v32, 0x0f0f0f0f, v12
        v_lshrrev_b32 v169, 2, v24
        v_and_b32 v169, 0x03030303, v169
        v_lshl_or_b32 v32, v169, 4, v32
        v_and_b32 v33, 0x0f0f0f0f, v13
        v_lshrrev_b32 v170, 2, v25
        v_and_b32 v170, 0x03030303, v170
        v_lshl_or_b32 v33, v170, 4, v33
        v_and_b32 v34, 0x0f0f0f0f, v20
        v_lshrrev_b32 v169, 2, v28
        v_and_b32 v169, 0x03030303, v169
        v_lshl_or_b32 v34, v169, 4, v34
        v_and_b32 v35, 0x0f0f0f0f, v21
        v_lshrrev_b32 v170, 2, v29
        v_and_b32 v170, 0x03030303, v170
        v_lshl_or_b32 v35, v170, 4, v35
        v_wmma_i32_16x16x16_iu8 v[60:67], v[32:33], v[36:37], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[68:75], v[32:33], v[40:41], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[76:83], v[34:35], v[36:37], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[84:91], v[34:35], v[40:41], v[148:155] neg_lo:[0,1,0]
        v_dual_mul_f32 v140, v124, v44 :: v_dual_mul_f32 v141, v125, v47
        v_dual_mul_f32 v142, v126, v44 :: v_dual_mul_f32 v143, v127, v47
        v_dual_mul_f32 v144, v128, v44 :: v_dual_mul_f32 v145, v129, v47
        v_dual_mul_f32 v146, v130, v44 :: v_dual_mul_f32 v147, v131, v47
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_dual_sub_f32 v60, v60, v53 :: v_dual_sub_f32 v61, v61, v54
        v_dual_sub_f32 v62, v62, v53 :: v_dual_sub_f32 v63, v63, v54
        v_dual_sub_f32 v64, v64, v53 :: v_dual_sub_f32 v65, v65, v54
        v_dual_sub_f32 v66, v66, v53 :: v_dual_sub_f32 v67, v67, v54
        v_dual_fmac_f32 v92, v140, v60 :: v_dual_fmac_f32 v93, v141, v61
        v_dual_fmac_f32 v94, v142, v62 :: v_dual_fmac_f32 v95, v143, v63
        v_dual_fmac_f32 v96, v144, v64 :: v_dual_fmac_f32 v97, v145, v65
        v_dual_fmac_f32 v98, v146, v66 :: v_dual_fmac_f32 v99, v147, v67
        v_dual_mul_f32 v140, v124, v48 :: v_dual_mul_f32 v141, v125, v51
        v_dual_mul_f32 v142, v126, v48 :: v_dual_mul_f32 v143, v127, v51
        v_dual_mul_f32 v144, v128, v48 :: v_dual_mul_f32 v145, v129, v51
        v_dual_mul_f32 v146, v130, v48 :: v_dual_mul_f32 v147, v131, v51
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_dual_sub_f32 v68, v68, v57 :: v_dual_sub_f32 v69, v69, v58
        v_dual_sub_f32 v70, v70, v57 :: v_dual_sub_f32 v71, v71, v58
        v_dual_sub_f32 v72, v72, v57 :: v_dual_sub_f32 v73, v73, v58
        v_dual_sub_f32 v74, v74, v57 :: v_dual_sub_f32 v75, v75, v58
        v_dual_fmac_f32 v100, v140, v68 :: v_dual_fmac_f32 v101, v141, v69
        v_dual_fmac_f32 v102, v142, v70 :: v_dual_fmac_f32 v103, v143, v71
        v_dual_fmac_f32 v104, v144, v72 :: v_dual_fmac_f32 v105, v145, v73
        v_dual_fmac_f32 v106, v146, v74 :: v_dual_fmac_f32 v107, v147, v75
        v_dual_mul_f32 v140, v132, v44 :: v_dual_mul_f32 v141, v133, v47
        v_dual_mul_f32 v142, v134, v44 :: v_dual_mul_f32 v143, v135, v47
        v_dual_mul_f32 v144, v136, v44 :: v_dual_mul_f32 v145, v137, v47
        v_dual_mul_f32 v146, v138, v44 :: v_dual_mul_f32 v147, v139, v47
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_dual_sub_f32 v76, v76, v53 :: v_dual_sub_f32 v77, v77, v54
        v_dual_sub_f32 v78, v78, v53 :: v_dual_sub_f32 v79, v79, v54
        v_dual_sub_f32 v80, v80, v53 :: v_dual_sub_f32 v81, v81, v54
        v_dual_sub_f32 v82, v82, v53 :: v_dual_sub_f32 v83, v83, v54
        v_dual_fmac_f32 v108, v140, v76 :: v_dual_fmac_f32 v109, v141, v77
        v_dual_fmac_f32 v110, v142, v78 :: v_dual_fmac_f32 v111, v143, v79
        v_dual_fmac_f32 v112, v144, v80 :: v_dual_fmac_f32 v113, v145, v81
        v_dual_fmac_f32 v114, v146, v82 :: v_dual_fmac_f32 v115, v147, v83
        v_dual_mul_f32 v140, v132, v48 :: v_dual_mul_f32 v141, v133, v51
        v_dual_mul_f32 v142, v134, v48 :: v_dual_mul_f32 v143, v135, v51
        v_dual_mul_f32 v144, v136, v48 :: v_dual_mul_f32 v145, v137, v51
        v_dual_mul_f32 v146, v138, v48 :: v_dual_mul_f32 v147, v139, v51
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_cvt_f32_i32 v88, v88
        v_cvt_f32_i32 v89, v89
        v_cvt_f32_i32 v90, v90
        v_cvt_f32_i32 v91, v91
        v_dual_sub_f32 v84, v84, v57 :: v_dual_sub_f32 v85, v85, v58
        v_dual_sub_f32 v86, v86, v57 :: v_dual_sub_f32 v87, v87, v58
        v_dual_sub_f32 v88, v88, v57 :: v_dual_sub_f32 v89, v89, v58
        v_dual_sub_f32 v90, v90, v57 :: v_dual_sub_f32 v91, v91, v58
        v_dual_fmac_f32 v116, v140, v84 :: v_dual_fmac_f32 v117, v141, v85
        v_dual_fmac_f32 v118, v142, v86 :: v_dual_fmac_f32 v119, v143, v87
        v_dual_fmac_f32 v120, v144, v88 :: v_dual_fmac_f32 v121, v145, v89
        v_dual_fmac_f32 v122, v146, v90 :: v_dual_fmac_f32 v123, v147, v91
        v_mul_f32 v53, 0x42000000, v46
        v_mov_b32 v54, v53
        v_mul_f32 v57, 0x42000000, v50
        v_mov_b32 v58, v57
        ds_load_b128 v[124:127], v165 offset:384
        ds_load_b128 v[128:131], v165 offset:400
        ds_load_b128 v[132:135], v165 offset:448
        ds_load_b128 v[136:139], v165 offset:464
        s_waitcnt lgkmcnt(0)
        v_and_b32 v32, 0x0f0f0f0f, v14
        v_lshrrev_b32 v169, 2, v26
        v_and_b32 v169, 0x03030303, v169
        v_lshl_or_b32 v32, v169, 4, v32
        v_and_b32 v33, 0x0f0f0f0f, v15
        v_lshrrev_b32 v170, 2, v27
        v_and_b32 v170, 0x03030303, v170
        v_lshl_or_b32 v33, v170, 4, v33
        v_and_b32 v34, 0x0f0f0f0f, v22
        v_lshrrev_b32 v169, 2, v30
        v_and_b32 v169, 0x03030303, v169
        v_lshl_or_b32 v34, v169, 4, v34
        v_and_b32 v35, 0x0f0f0f0f, v23
        v_lshrrev_b32 v170, 2, v31
        v_and_b32 v170, 0x03030303, v170
        v_lshl_or_b32 v35, v170, 4, v35
        v_wmma_i32_16x16x16_iu8 v[60:67], v[32:33], v[38:39], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[68:75], v[32:33], v[42:43], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[76:83], v[34:35], v[38:39], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[84:91], v[34:35], v[42:43], v[148:155] neg_lo:[0,1,0]
        v_dual_mul_f32 v140, v124, v44 :: v_dual_mul_f32 v141, v125, v47
        v_dual_mul_f32 v142, v126, v44 :: v_dual_mul_f32 v143, v127, v47
        v_dual_mul_f32 v144, v128, v44 :: v_dual_mul_f32 v145, v129, v47
        v_dual_mul_f32 v146, v130, v44 :: v_dual_mul_f32 v147, v131, v47
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_dual_sub_f32 v60, v60, v53 :: v_dual_sub_f32 v61, v61, v54
        v_dual_sub_f32 v62, v62, v53 :: v_dual_sub_f32 v63, v63, v54
        v_dual_sub_f32 v64, v64, v53 :: v_dual_sub_f32 v65, v65, v54
        v_dual_sub_f32 v66, v66, v53 :: v_dual_sub_f32 v67, v67, v54
        v_dual_fmac_f32 v92, v140, v60 :: v_dual_fmac_f32 v93, v141, v61
        v_dual_fmac_f32 v94, v142, v62 :: v_dual_fmac_f32 v95, v143, v63
        v_dual_fmac_f32 v96, v144, v64 :: v_dual_fmac_f32 v97, v145, v65
        v_dual_fmac_f32 v98, v146, v66 :: v_dual_fmac_f32 v99, v147, v67
        v_dual_mul_f32 v140, v124, v48 :: v_dual_mul_f32 v141, v125, v51
        v_dual_mul_f32 v142, v126, v48 :: v_dual_mul_f32 v143, v127, v51
        v_dual_mul_f32 v144, v128, v48 :: v_dual_mul_f32 v145, v129, v51
        v_dual_mul_f32 v146, v130, v48 :: v_dual_mul_f32 v147, v131, v51
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_dual_sub_f32 v68, v68, v57 :: v_dual_sub_f32 v69, v69, v58
        v_dual_sub_f32 v70, v70, v57 :: v_dual_sub_f32 v71, v71, v58
        v_dual_sub_f32 v72, v72, v57 :: v_dual_sub_f32 v73, v73, v58
        v_dual_sub_f32 v74, v74, v57 :: v_dual_sub_f32 v75, v75, v58
        v_dual_fmac_f32 v100, v140, v68 :: v_dual_fmac_f32 v101, v141, v69
        v_dual_fmac_f32 v102, v142, v70 :: v_dual_fmac_f32 v103, v143, v71
        v_dual_fmac_f32 v104, v144, v72 :: v_dual_fmac_f32 v105, v145, v73
        v_dual_fmac_f32 v106, v146, v74 :: v_dual_fmac_f32 v107, v147, v75
        v_dual_mul_f32 v140, v132, v44 :: v_dual_mul_f32 v141, v133, v47
        v_dual_mul_f32 v142, v134, v44 :: v_dual_mul_f32 v143, v135, v47
        v_dual_mul_f32 v144, v136, v44 :: v_dual_mul_f32 v145, v137, v47
        v_dual_mul_f32 v146, v138, v44 :: v_dual_mul_f32 v147, v139, v47
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_dual_sub_f32 v76, v76, v53 :: v_dual_sub_f32 v77, v77, v54
        v_dual_sub_f32 v78, v78, v53 :: v_dual_sub_f32 v79, v79, v54
        v_dual_sub_f32 v80, v80, v53 :: v_dual_sub_f32 v81, v81, v54
        v_dual_sub_f32 v82, v82, v53 :: v_dual_sub_f32 v83, v83, v54
        v_dual_fmac_f32 v108, v140, v76 :: v_dual_fmac_f32 v109, v141, v77
        v_dual_fmac_f32 v110, v142, v78 :: v_dual_fmac_f32 v111, v143, v79
        v_dual_fmac_f32 v112, v144, v80 :: v_dual_fmac_f32 v113, v145, v81
        v_dual_fmac_f32 v114, v146, v82 :: v_dual_fmac_f32 v115, v147, v83
        v_dual_mul_f32 v140, v132, v48 :: v_dual_mul_f32 v141, v133, v51
        v_dual_mul_f32 v142, v134, v48 :: v_dual_mul_f32 v143, v135, v51
        v_dual_mul_f32 v144, v136, v48 :: v_dual_mul_f32 v145, v137, v51
        v_dual_mul_f32 v146, v138, v48 :: v_dual_mul_f32 v147, v139, v51
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_cvt_f32_i32 v88, v88
        v_cvt_f32_i32 v89, v89
        v_cvt_f32_i32 v90, v90
        v_cvt_f32_i32 v91, v91
        v_dual_sub_f32 v84, v84, v57 :: v_dual_sub_f32 v85, v85, v58
        v_dual_sub_f32 v86, v86, v57 :: v_dual_sub_f32 v87, v87, v58
        v_dual_sub_f32 v88, v88, v57 :: v_dual_sub_f32 v89, v89, v58
        v_dual_sub_f32 v90, v90, v57 :: v_dual_sub_f32 v91, v91, v58
        v_dual_fmac_f32 v116, v140, v84 :: v_dual_fmac_f32 v117, v141, v85
        v_dual_fmac_f32 v118, v142, v86 :: v_dual_fmac_f32 v119, v143, v87
        v_dual_fmac_f32 v120, v144, v88 :: v_dual_fmac_f32 v121, v145, v89
        v_dual_fmac_f32 v122, v146, v90 :: v_dual_fmac_f32 v123, v147, v91
        global_load_dwordx2 v[36:37], v161, s[8:9] offset:96
        global_load_dwordx2 v[38:39], v161, s[8:9] offset:112
        global_load_dwordx4 v[44:47], v163, s[8:9] offset:96
        global_load_dwordx2 v[40:41], v162, s[8:9] offset:96
        global_load_dwordx2 v[42:43], v162, s[8:9] offset:112
        global_load_dwordx4 v[48:51], v164, s[8:9] offset:96
        s_waitcnt vmcnt(0)
        v_mov_b32 v47, v44
        v_mov_b32 v51, v48
        v_mul_f32 v53, 0x42000000, v45
        v_mov_b32 v54, v53
        v_mul_f32 v57, 0x42000000, v49
        v_mov_b32 v58, v57
        ds_load_b128 v[124:127], v165 offset:512
        ds_load_b128 v[128:131], v165 offset:528
        ds_load_b128 v[132:135], v165 offset:576
        ds_load_b128 v[136:139], v165 offset:592
        s_waitcnt lgkmcnt(0)
        v_lshrrev_b32 v32, 4, v8
        v_and_b32 v32, 0x0f0f0f0f, v32
        v_lshrrev_b32 v169, 4, v24
        v_and_b32 v169, 0x03030303, v169
        v_lshl_or_b32 v32, v169, 4, v32
        v_lshrrev_b32 v33, 4, v9
        v_and_b32 v33, 0x0f0f0f0f, v33
        v_lshrrev_b32 v170, 4, v25
        v_and_b32 v170, 0x03030303, v170
        v_lshl_or_b32 v33, v170, 4, v33
        v_lshrrev_b32 v34, 4, v16
        v_and_b32 v34, 0x0f0f0f0f, v34
        v_lshrrev_b32 v169, 4, v28
        v_and_b32 v169, 0x03030303, v169
        v_lshl_or_b32 v34, v169, 4, v34
        v_lshrrev_b32 v35, 4, v17
        v_and_b32 v35, 0x0f0f0f0f, v35
        v_lshrrev_b32 v170, 4, v29
        v_and_b32 v170, 0x03030303, v170
        v_lshl_or_b32 v35, v170, 4, v35
        v_wmma_i32_16x16x16_iu8 v[60:67], v[32:33], v[36:37], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[68:75], v[32:33], v[40:41], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[76:83], v[34:35], v[36:37], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[84:91], v[34:35], v[40:41], v[148:155] neg_lo:[0,1,0]
        v_dual_mul_f32 v140, v124, v44 :: v_dual_mul_f32 v141, v125, v47
        v_dual_mul_f32 v142, v126, v44 :: v_dual_mul_f32 v143, v127, v47
        v_dual_mul_f32 v144, v128, v44 :: v_dual_mul_f32 v145, v129, v47
        v_dual_mul_f32 v146, v130, v44 :: v_dual_mul_f32 v147, v131, v47
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_dual_sub_f32 v60, v60, v53 :: v_dual_sub_f32 v61, v61, v54
        v_dual_sub_f32 v62, v62, v53 :: v_dual_sub_f32 v63, v63, v54
        v_dual_sub_f32 v64, v64, v53 :: v_dual_sub_f32 v65, v65, v54
        v_dual_sub_f32 v66, v66, v53 :: v_dual_sub_f32 v67, v67, v54
        v_dual_fmac_f32 v92, v140, v60 :: v_dual_fmac_f32 v93, v141, v61
        v_dual_fmac_f32 v94, v142, v62 :: v_dual_fmac_f32 v95, v143, v63
        v_dual_fmac_f32 v96, v144, v64 :: v_dual_fmac_f32 v97, v145, v65
        v_dual_fmac_f32 v98, v146, v66 :: v_dual_fmac_f32 v99, v147, v67
        v_dual_mul_f32 v140, v124, v48 :: v_dual_mul_f32 v141, v125, v51
        v_dual_mul_f32 v142, v126, v48 :: v_dual_mul_f32 v143, v127, v51
        v_dual_mul_f32 v144, v128, v48 :: v_dual_mul_f32 v145, v129, v51
        v_dual_mul_f32 v146, v130, v48 :: v_dual_mul_f32 v147, v131, v51
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_dual_sub_f32 v68, v68, v57 :: v_dual_sub_f32 v69, v69, v58
        v_dual_sub_f32 v70, v70, v57 :: v_dual_sub_f32 v71, v71, v58
        v_dual_sub_f32 v72, v72, v57 :: v_dual_sub_f32 v73, v73, v58
        v_dual_sub_f32 v74, v74, v57 :: v_dual_sub_f32 v75, v75, v58
        v_dual_fmac_f32 v100, v140, v68 :: v_dual_fmac_f32 v101, v141, v69
        v_dual_fmac_f32 v102, v142, v70 :: v_dual_fmac_f32 v103, v143, v71
        v_dual_fmac_f32 v104, v144, v72 :: v_dual_fmac_f32 v105, v145, v73
        v_dual_fmac_f32 v106, v146, v74 :: v_dual_fmac_f32 v107, v147, v75
        v_dual_mul_f32 v140, v132, v44 :: v_dual_mul_f32 v141, v133, v47
        v_dual_mul_f32 v142, v134, v44 :: v_dual_mul_f32 v143, v135, v47
        v_dual_mul_f32 v144, v136, v44 :: v_dual_mul_f32 v145, v137, v47
        v_dual_mul_f32 v146, v138, v44 :: v_dual_mul_f32 v147, v139, v47
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_dual_sub_f32 v76, v76, v53 :: v_dual_sub_f32 v77, v77, v54
        v_dual_sub_f32 v78, v78, v53 :: v_dual_sub_f32 v79, v79, v54
        v_dual_sub_f32 v80, v80, v53 :: v_dual_sub_f32 v81, v81, v54
        v_dual_sub_f32 v82, v82, v53 :: v_dual_sub_f32 v83, v83, v54
        v_dual_fmac_f32 v108, v140, v76 :: v_dual_fmac_f32 v109, v141, v77
        v_dual_fmac_f32 v110, v142, v78 :: v_dual_fmac_f32 v111, v143, v79
        v_dual_fmac_f32 v112, v144, v80 :: v_dual_fmac_f32 v113, v145, v81
        v_dual_fmac_f32 v114, v146, v82 :: v_dual_fmac_f32 v115, v147, v83
        v_dual_mul_f32 v140, v132, v48 :: v_dual_mul_f32 v141, v133, v51
        v_dual_mul_f32 v142, v134, v48 :: v_dual_mul_f32 v143, v135, v51
        v_dual_mul_f32 v144, v136, v48 :: v_dual_mul_f32 v145, v137, v51
        v_dual_mul_f32 v146, v138, v48 :: v_dual_mul_f32 v147, v139, v51
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_cvt_f32_i32 v88, v88
        v_cvt_f32_i32 v89, v89
        v_cvt_f32_i32 v90, v90
        v_cvt_f32_i32 v91, v91
        v_dual_sub_f32 v84, v84, v57 :: v_dual_sub_f32 v85, v85, v58
        v_dual_sub_f32 v86, v86, v57 :: v_dual_sub_f32 v87, v87, v58
        v_dual_sub_f32 v88, v88, v57 :: v_dual_sub_f32 v89, v89, v58
        v_dual_sub_f32 v90, v90, v57 :: v_dual_sub_f32 v91, v91, v58
        v_dual_fmac_f32 v116, v140, v84 :: v_dual_fmac_f32 v117, v141, v85
        v_dual_fmac_f32 v118, v142, v86 :: v_dual_fmac_f32 v119, v143, v87
        v_dual_fmac_f32 v120, v144, v88 :: v_dual_fmac_f32 v121, v145, v89
        v_dual_fmac_f32 v122, v146, v90 :: v_dual_fmac_f32 v123, v147, v91
        v_mul_f32 v53, 0x42000000, v46
        v_mov_b32 v54, v53
        v_mul_f32 v57, 0x42000000, v50
        v_mov_b32 v58, v57
        ds_load_b128 v[124:127], v165 offset:640
        ds_load_b128 v[128:131], v165 offset:656
        ds_load_b128 v[132:135], v165 offset:704
        ds_load_b128 v[136:139], v165 offset:720
        s_waitcnt lgkmcnt(0)
        v_lshrrev_b32 v32, 4, v10
        v_and_b32 v32, 0x0f0f0f0f, v32
        v_lshrrev_b32 v169, 4, v26
        v_and_b32 v169, 0x03030303, v169
        v_lshl_or_b32 v32, v169, 4, v32
        v_lshrrev_b32 v33, 4, v11
        v_and_b32 v33, 0x0f0f0f0f, v33
        v_lshrrev_b32 v170, 4, v27
        v_and_b32 v170, 0x03030303, v170
        v_lshl_or_b32 v33, v170, 4, v33
        v_lshrrev_b32 v34, 4, v18
        v_and_b32 v34, 0x0f0f0f0f, v34
        v_lshrrev_b32 v169, 4, v30
        v_and_b32 v169, 0x03030303, v169
        v_lshl_or_b32 v34, v169, 4, v34
        v_lshrrev_b32 v35, 4, v19
        v_and_b32 v35, 0x0f0f0f0f, v35
        v_lshrrev_b32 v170, 4, v31
        v_and_b32 v170, 0x03030303, v170
        v_lshl_or_b32 v35, v170, 4, v35
        v_wmma_i32_16x16x16_iu8 v[60:67], v[32:33], v[38:39], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[68:75], v[32:33], v[42:43], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[76:83], v[34:35], v[38:39], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[84:91], v[34:35], v[42:43], v[148:155] neg_lo:[0,1,0]
        v_dual_mul_f32 v140, v124, v44 :: v_dual_mul_f32 v141, v125, v47
        v_dual_mul_f32 v142, v126, v44 :: v_dual_mul_f32 v143, v127, v47
        v_dual_mul_f32 v144, v128, v44 :: v_dual_mul_f32 v145, v129, v47
        v_dual_mul_f32 v146, v130, v44 :: v_dual_mul_f32 v147, v131, v47
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_dual_sub_f32 v60, v60, v53 :: v_dual_sub_f32 v61, v61, v54
        v_dual_sub_f32 v62, v62, v53 :: v_dual_sub_f32 v63, v63, v54
        v_dual_sub_f32 v64, v64, v53 :: v_dual_sub_f32 v65, v65, v54
        v_dual_sub_f32 v66, v66, v53 :: v_dual_sub_f32 v67, v67, v54
        v_dual_fmac_f32 v92, v140, v60 :: v_dual_fmac_f32 v93, v141, v61
        v_dual_fmac_f32 v94, v142, v62 :: v_dual_fmac_f32 v95, v143, v63
        v_dual_fmac_f32 v96, v144, v64 :: v_dual_fmac_f32 v97, v145, v65
        v_dual_fmac_f32 v98, v146, v66 :: v_dual_fmac_f32 v99, v147, v67
        v_dual_mul_f32 v140, v124, v48 :: v_dual_mul_f32 v141, v125, v51
        v_dual_mul_f32 v142, v126, v48 :: v_dual_mul_f32 v143, v127, v51
        v_dual_mul_f32 v144, v128, v48 :: v_dual_mul_f32 v145, v129, v51
        v_dual_mul_f32 v146, v130, v48 :: v_dual_mul_f32 v147, v131, v51
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_dual_sub_f32 v68, v68, v57 :: v_dual_sub_f32 v69, v69, v58
        v_dual_sub_f32 v70, v70, v57 :: v_dual_sub_f32 v71, v71, v58
        v_dual_sub_f32 v72, v72, v57 :: v_dual_sub_f32 v73, v73, v58
        v_dual_sub_f32 v74, v74, v57 :: v_dual_sub_f32 v75, v75, v58
        v_dual_fmac_f32 v100, v140, v68 :: v_dual_fmac_f32 v101, v141, v69
        v_dual_fmac_f32 v102, v142, v70 :: v_dual_fmac_f32 v103, v143, v71
        v_dual_fmac_f32 v104, v144, v72 :: v_dual_fmac_f32 v105, v145, v73
        v_dual_fmac_f32 v106, v146, v74 :: v_dual_fmac_f32 v107, v147, v75
        v_dual_mul_f32 v140, v132, v44 :: v_dual_mul_f32 v141, v133, v47
        v_dual_mul_f32 v142, v134, v44 :: v_dual_mul_f32 v143, v135, v47
        v_dual_mul_f32 v144, v136, v44 :: v_dual_mul_f32 v145, v137, v47
        v_dual_mul_f32 v146, v138, v44 :: v_dual_mul_f32 v147, v139, v47
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_dual_sub_f32 v76, v76, v53 :: v_dual_sub_f32 v77, v77, v54
        v_dual_sub_f32 v78, v78, v53 :: v_dual_sub_f32 v79, v79, v54
        v_dual_sub_f32 v80, v80, v53 :: v_dual_sub_f32 v81, v81, v54
        v_dual_sub_f32 v82, v82, v53 :: v_dual_sub_f32 v83, v83, v54
        v_dual_fmac_f32 v108, v140, v76 :: v_dual_fmac_f32 v109, v141, v77
        v_dual_fmac_f32 v110, v142, v78 :: v_dual_fmac_f32 v111, v143, v79
        v_dual_fmac_f32 v112, v144, v80 :: v_dual_fmac_f32 v113, v145, v81
        v_dual_fmac_f32 v114, v146, v82 :: v_dual_fmac_f32 v115, v147, v83
        v_dual_mul_f32 v140, v132, v48 :: v_dual_mul_f32 v141, v133, v51
        v_dual_mul_f32 v142, v134, v48 :: v_dual_mul_f32 v143, v135, v51
        v_dual_mul_f32 v144, v136, v48 :: v_dual_mul_f32 v145, v137, v51
        v_dual_mul_f32 v146, v138, v48 :: v_dual_mul_f32 v147, v139, v51
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_cvt_f32_i32 v88, v88
        v_cvt_f32_i32 v89, v89
        v_cvt_f32_i32 v90, v90
        v_cvt_f32_i32 v91, v91
        v_dual_sub_f32 v84, v84, v57 :: v_dual_sub_f32 v85, v85, v58
        v_dual_sub_f32 v86, v86, v57 :: v_dual_sub_f32 v87, v87, v58
        v_dual_sub_f32 v88, v88, v57 :: v_dual_sub_f32 v89, v89, v58
        v_dual_sub_f32 v90, v90, v57 :: v_dual_sub_f32 v91, v91, v58
        v_dual_fmac_f32 v116, v140, v84 :: v_dual_fmac_f32 v117, v141, v85
        v_dual_fmac_f32 v118, v142, v86 :: v_dual_fmac_f32 v119, v143, v87
        v_dual_fmac_f32 v120, v144, v88 :: v_dual_fmac_f32 v121, v145, v89
        v_dual_fmac_f32 v122, v146, v90 :: v_dual_fmac_f32 v123, v147, v91
        global_load_dwordx2 v[36:37], v161, s[8:9] offset:144
        global_load_dwordx2 v[38:39], v161, s[8:9] offset:160
        global_load_dwordx4 v[44:47], v163, s[8:9] offset:144
        global_load_dwordx2 v[40:41], v162, s[8:9] offset:144
        global_load_dwordx2 v[42:43], v162, s[8:9] offset:160
        global_load_dwordx4 v[48:51], v164, s[8:9] offset:144
        s_waitcnt vmcnt(0)
        v_mov_b32 v47, v44
        v_mov_b32 v51, v48
        v_mul_f32 v53, 0x42000000, v45
        v_mov_b32 v54, v53
        v_mul_f32 v57, 0x42000000, v49
        v_mov_b32 v58, v57
        ds_load_b128 v[124:127], v165 offset:768
        ds_load_b128 v[128:131], v165 offset:784
        ds_load_b128 v[132:135], v165 offset:832
        ds_load_b128 v[136:139], v165 offset:848
        s_waitcnt lgkmcnt(0)
        v_lshrrev_b32 v32, 4, v12
        v_and_b32 v32, 0x0f0f0f0f, v32
        v_lshrrev_b32 v169, 6, v24
        v_and_b32 v169, 0x03030303, v169
        v_lshl_or_b32 v32, v169, 4, v32
        v_lshrrev_b32 v33, 4, v13
        v_and_b32 v33, 0x0f0f0f0f, v33
        v_lshrrev_b32 v170, 6, v25
        v_and_b32 v170, 0x03030303, v170
        v_lshl_or_b32 v33, v170, 4, v33
        v_lshrrev_b32 v34, 4, v20
        v_and_b32 v34, 0x0f0f0f0f, v34
        v_lshrrev_b32 v169, 6, v28
        v_and_b32 v169, 0x03030303, v169
        v_lshl_or_b32 v34, v169, 4, v34
        v_lshrrev_b32 v35, 4, v21
        v_and_b32 v35, 0x0f0f0f0f, v35
        v_lshrrev_b32 v170, 6, v29
        v_and_b32 v170, 0x03030303, v170
        v_lshl_or_b32 v35, v170, 4, v35
        v_wmma_i32_16x16x16_iu8 v[60:67], v[32:33], v[36:37], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[68:75], v[32:33], v[40:41], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[76:83], v[34:35], v[36:37], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[84:91], v[34:35], v[40:41], v[148:155] neg_lo:[0,1,0]
        v_dual_mul_f32 v140, v124, v44 :: v_dual_mul_f32 v141, v125, v47
        v_dual_mul_f32 v142, v126, v44 :: v_dual_mul_f32 v143, v127, v47
        v_dual_mul_f32 v144, v128, v44 :: v_dual_mul_f32 v145, v129, v47
        v_dual_mul_f32 v146, v130, v44 :: v_dual_mul_f32 v147, v131, v47
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_dual_sub_f32 v60, v60, v53 :: v_dual_sub_f32 v61, v61, v54
        v_dual_sub_f32 v62, v62, v53 :: v_dual_sub_f32 v63, v63, v54
        v_dual_sub_f32 v64, v64, v53 :: v_dual_sub_f32 v65, v65, v54
        v_dual_sub_f32 v66, v66, v53 :: v_dual_sub_f32 v67, v67, v54
        v_dual_fmac_f32 v92, v140, v60 :: v_dual_fmac_f32 v93, v141, v61
        v_dual_fmac_f32 v94, v142, v62 :: v_dual_fmac_f32 v95, v143, v63
        v_dual_fmac_f32 v96, v144, v64 :: v_dual_fmac_f32 v97, v145, v65
        v_dual_fmac_f32 v98, v146, v66 :: v_dual_fmac_f32 v99, v147, v67
        v_dual_mul_f32 v140, v124, v48 :: v_dual_mul_f32 v141, v125, v51
        v_dual_mul_f32 v142, v126, v48 :: v_dual_mul_f32 v143, v127, v51
        v_dual_mul_f32 v144, v128, v48 :: v_dual_mul_f32 v145, v129, v51
        v_dual_mul_f32 v146, v130, v48 :: v_dual_mul_f32 v147, v131, v51
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_dual_sub_f32 v68, v68, v57 :: v_dual_sub_f32 v69, v69, v58
        v_dual_sub_f32 v70, v70, v57 :: v_dual_sub_f32 v71, v71, v58
        v_dual_sub_f32 v72, v72, v57 :: v_dual_sub_f32 v73, v73, v58
        v_dual_sub_f32 v74, v74, v57 :: v_dual_sub_f32 v75, v75, v58
        v_dual_fmac_f32 v100, v140, v68 :: v_dual_fmac_f32 v101, v141, v69
        v_dual_fmac_f32 v102, v142, v70 :: v_dual_fmac_f32 v103, v143, v71
        v_dual_fmac_f32 v104, v144, v72 :: v_dual_fmac_f32 v105, v145, v73
        v_dual_fmac_f32 v106, v146, v74 :: v_dual_fmac_f32 v107, v147, v75
        v_dual_mul_f32 v140, v132, v44 :: v_dual_mul_f32 v141, v133, v47
        v_dual_mul_f32 v142, v134, v44 :: v_dual_mul_f32 v143, v135, v47
        v_dual_mul_f32 v144, v136, v44 :: v_dual_mul_f32 v145, v137, v47
        v_dual_mul_f32 v146, v138, v44 :: v_dual_mul_f32 v147, v139, v47
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_dual_sub_f32 v76, v76, v53 :: v_dual_sub_f32 v77, v77, v54
        v_dual_sub_f32 v78, v78, v53 :: v_dual_sub_f32 v79, v79, v54
        v_dual_sub_f32 v80, v80, v53 :: v_dual_sub_f32 v81, v81, v54
        v_dual_sub_f32 v82, v82, v53 :: v_dual_sub_f32 v83, v83, v54
        v_dual_fmac_f32 v108, v140, v76 :: v_dual_fmac_f32 v109, v141, v77
        v_dual_fmac_f32 v110, v142, v78 :: v_dual_fmac_f32 v111, v143, v79
        v_dual_fmac_f32 v112, v144, v80 :: v_dual_fmac_f32 v113, v145, v81
        v_dual_fmac_f32 v114, v146, v82 :: v_dual_fmac_f32 v115, v147, v83
        v_dual_mul_f32 v140, v132, v48 :: v_dual_mul_f32 v141, v133, v51
        v_dual_mul_f32 v142, v134, v48 :: v_dual_mul_f32 v143, v135, v51
        v_dual_mul_f32 v144, v136, v48 :: v_dual_mul_f32 v145, v137, v51
        v_dual_mul_f32 v146, v138, v48 :: v_dual_mul_f32 v147, v139, v51
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_cvt_f32_i32 v88, v88
        v_cvt_f32_i32 v89, v89
        v_cvt_f32_i32 v90, v90
        v_cvt_f32_i32 v91, v91
        v_dual_sub_f32 v84, v84, v57 :: v_dual_sub_f32 v85, v85, v58
        v_dual_sub_f32 v86, v86, v57 :: v_dual_sub_f32 v87, v87, v58
        v_dual_sub_f32 v88, v88, v57 :: v_dual_sub_f32 v89, v89, v58
        v_dual_sub_f32 v90, v90, v57 :: v_dual_sub_f32 v91, v91, v58
        v_dual_fmac_f32 v116, v140, v84 :: v_dual_fmac_f32 v117, v141, v85
        v_dual_fmac_f32 v118, v142, v86 :: v_dual_fmac_f32 v119, v143, v87
        v_dual_fmac_f32 v120, v144, v88 :: v_dual_fmac_f32 v121, v145, v89
        v_dual_fmac_f32 v122, v146, v90 :: v_dual_fmac_f32 v123, v147, v91
        v_mul_f32 v53, 0x42000000, v46
        v_mov_b32 v54, v53
        v_mul_f32 v57, 0x42000000, v50
        v_mov_b32 v58, v57
        ds_load_b128 v[124:127], v165 offset:896
        ds_load_b128 v[128:131], v165 offset:912
        ds_load_b128 v[132:135], v165 offset:960
        ds_load_b128 v[136:139], v165 offset:976
        s_waitcnt lgkmcnt(0)
        v_lshrrev_b32 v32, 4, v14
        v_and_b32 v32, 0x0f0f0f0f, v32
        v_lshrrev_b32 v169, 6, v26
        v_and_b32 v169, 0x03030303, v169
        v_lshl_or_b32 v32, v169, 4, v32
        v_lshrrev_b32 v33, 4, v15
        v_and_b32 v33, 0x0f0f0f0f, v33
        v_lshrrev_b32 v170, 6, v27
        v_and_b32 v170, 0x03030303, v170
        v_lshl_or_b32 v33, v170, 4, v33
        v_lshrrev_b32 v34, 4, v22
        v_and_b32 v34, 0x0f0f0f0f, v34
        v_lshrrev_b32 v169, 6, v30
        v_and_b32 v169, 0x03030303, v169
        v_lshl_or_b32 v34, v169, 4, v34
        v_lshrrev_b32 v35, 4, v23
        v_and_b32 v35, 0x0f0f0f0f, v35
        v_lshrrev_b32 v170, 6, v31
        v_and_b32 v170, 0x03030303, v170
        v_lshl_or_b32 v35, v170, 4, v35
        v_wmma_i32_16x16x16_iu8 v[60:67], v[32:33], v[38:39], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[68:75], v[32:33], v[42:43], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[76:83], v[34:35], v[38:39], v[148:155] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[84:91], v[34:35], v[42:43], v[148:155] neg_lo:[0,1,0]
        v_dual_mul_f32 v140, v124, v44 :: v_dual_mul_f32 v141, v125, v47
        v_dual_mul_f32 v142, v126, v44 :: v_dual_mul_f32 v143, v127, v47
        v_dual_mul_f32 v144, v128, v44 :: v_dual_mul_f32 v145, v129, v47
        v_dual_mul_f32 v146, v130, v44 :: v_dual_mul_f32 v147, v131, v47
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v61, v61
        v_cvt_f32_i32 v62, v62
        v_cvt_f32_i32 v63, v63
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_dual_sub_f32 v60, v60, v53 :: v_dual_sub_f32 v61, v61, v54
        v_dual_sub_f32 v62, v62, v53 :: v_dual_sub_f32 v63, v63, v54
        v_dual_sub_f32 v64, v64, v53 :: v_dual_sub_f32 v65, v65, v54
        v_dual_sub_f32 v66, v66, v53 :: v_dual_sub_f32 v67, v67, v54
        v_dual_fmac_f32 v92, v140, v60 :: v_dual_fmac_f32 v93, v141, v61
        v_dual_fmac_f32 v94, v142, v62 :: v_dual_fmac_f32 v95, v143, v63
        v_dual_fmac_f32 v96, v144, v64 :: v_dual_fmac_f32 v97, v145, v65
        v_dual_fmac_f32 v98, v146, v66 :: v_dual_fmac_f32 v99, v147, v67
        v_dual_mul_f32 v140, v124, v48 :: v_dual_mul_f32 v141, v125, v51
        v_dual_mul_f32 v142, v126, v48 :: v_dual_mul_f32 v143, v127, v51
        v_dual_mul_f32 v144, v128, v48 :: v_dual_mul_f32 v145, v129, v51
        v_dual_mul_f32 v146, v130, v48 :: v_dual_mul_f32 v147, v131, v51
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_dual_sub_f32 v68, v68, v57 :: v_dual_sub_f32 v69, v69, v58
        v_dual_sub_f32 v70, v70, v57 :: v_dual_sub_f32 v71, v71, v58
        v_dual_sub_f32 v72, v72, v57 :: v_dual_sub_f32 v73, v73, v58
        v_dual_sub_f32 v74, v74, v57 :: v_dual_sub_f32 v75, v75, v58
        v_dual_fmac_f32 v100, v140, v68 :: v_dual_fmac_f32 v101, v141, v69
        v_dual_fmac_f32 v102, v142, v70 :: v_dual_fmac_f32 v103, v143, v71
        v_dual_fmac_f32 v104, v144, v72 :: v_dual_fmac_f32 v105, v145, v73
        v_dual_fmac_f32 v106, v146, v74 :: v_dual_fmac_f32 v107, v147, v75
        v_dual_mul_f32 v140, v132, v44 :: v_dual_mul_f32 v141, v133, v47
        v_dual_mul_f32 v142, v134, v44 :: v_dual_mul_f32 v143, v135, v47
        v_dual_mul_f32 v144, v136, v44 :: v_dual_mul_f32 v145, v137, v47
        v_dual_mul_f32 v146, v138, v44 :: v_dual_mul_f32 v147, v139, v47
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_cvt_f32_i32 v80, v80
        v_cvt_f32_i32 v81, v81
        v_cvt_f32_i32 v82, v82
        v_cvt_f32_i32 v83, v83
        v_dual_sub_f32 v76, v76, v53 :: v_dual_sub_f32 v77, v77, v54
        v_dual_sub_f32 v78, v78, v53 :: v_dual_sub_f32 v79, v79, v54
        v_dual_sub_f32 v80, v80, v53 :: v_dual_sub_f32 v81, v81, v54
        v_dual_sub_f32 v82, v82, v53 :: v_dual_sub_f32 v83, v83, v54
        v_dual_fmac_f32 v108, v140, v76 :: v_dual_fmac_f32 v109, v141, v77
        v_dual_fmac_f32 v110, v142, v78 :: v_dual_fmac_f32 v111, v143, v79
        v_dual_fmac_f32 v112, v144, v80 :: v_dual_fmac_f32 v113, v145, v81
        v_dual_fmac_f32 v114, v146, v82 :: v_dual_fmac_f32 v115, v147, v83
        v_dual_mul_f32 v140, v132, v48 :: v_dual_mul_f32 v141, v133, v51
        v_dual_mul_f32 v142, v134, v48 :: v_dual_mul_f32 v143, v135, v51
        v_dual_mul_f32 v144, v136, v48 :: v_dual_mul_f32 v145, v137, v51
        v_dual_mul_f32 v146, v138, v48 :: v_dual_mul_f32 v147, v139, v51
        v_cvt_f32_i32 v84, v84
        v_cvt_f32_i32 v85, v85
        v_cvt_f32_i32 v86, v86
        v_cvt_f32_i32 v87, v87
        v_cvt_f32_i32 v88, v88
        v_cvt_f32_i32 v89, v89
        v_cvt_f32_i32 v90, v90
        v_cvt_f32_i32 v91, v91
        v_dual_sub_f32 v84, v84, v57 :: v_dual_sub_f32 v85, v85, v58
        v_dual_sub_f32 v86, v86, v57 :: v_dual_sub_f32 v87, v87, v58
        v_dual_sub_f32 v88, v88, v57 :: v_dual_sub_f32 v89, v89, v58
        v_dual_sub_f32 v90, v90, v57 :: v_dual_sub_f32 v91, v91, v58
        v_dual_fmac_f32 v116, v140, v84 :: v_dual_fmac_f32 v117, v141, v85
        v_dual_fmac_f32 v118, v142, v86 :: v_dual_fmac_f32 v119, v143, v87
        v_dual_fmac_f32 v120, v144, v88 :: v_dual_fmac_f32 v121, v145, v89
        v_dual_fmac_f32 v122, v146, v90 :: v_dual_fmac_f32 v123, v147, v91
        v_add_u32 v157, 64, v157
        v_add_u32 v159, 32, v159
        v_add_u32 v158, 64, v158
        v_add_u32 v160, 32, v160
        v_add_u32 v161, 192, v161
        v_add_u32 v163, 192, v163
        v_add_u32 v162, 192, v162
        v_add_u32 v164, 192, v164
        v_add_u32 v165, 1024, v165
        s_add_u32 s22, s22, 1
        s_cmp_lt_u32 s22, 2
        s_cbranch_scc1 .Lhalf
        v_add_u32 v156, 210, v156
        v_add_u32 v157, 82, v157
        v_add_u32 v159, 146, v159
        v_add_u32 v158, 82, v158
        v_add_u32 v160, 146, v160
        v_sub_u32 v165, v165, 2048
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        v_lshlrev_b32 v171, 3, v4
        v_add_u32 v169, v168, v3
        v_mul_lo_u32 v169, s11, v169
        v_add_u32 v170, v167, v171
        v_add_u32 v169, v170, v169
        v_lshlrev_b32 v169, 2, v169
        global_store_dwordx4 v169, v[92:95], s[4:5]
        global_store_dwordx4 v169, v[96:99], s[4:5] offset:16
        v_add_u32 v169, v168, v3
        v_add_u32 v169, 16, v169
        v_mul_lo_u32 v169, s11, v169
        v_add_u32 v170, v167, v171
        v_add_u32 v169, v170, v169
        v_lshlrev_b32 v169, 2, v169
        global_store_dwordx4 v169, v[100:103], s[4:5]
        global_store_dwordx4 v169, v[104:107], s[4:5] offset:16
        v_add_u32 v169, v168, v3
        v_mul_lo_u32 v169, s11, v169
        v_add_u32 v170, v167, v171
        v_add_u32 v170, 16, v170
        v_add_u32 v169, v170, v169
        v_lshlrev_b32 v169, 2, v169
        global_store_dwordx4 v169, v[108:111], s[4:5]
        global_store_dwordx4 v169, v[112:115], s[4:5] offset:16
        v_add_u32 v169, v168, v3
        v_add_u32 v169, 16, v169
        v_mul_lo_u32 v169, s11, v169
        v_add_u32 v170, v167, v171
        v_add_u32 v170, 16, v170
        v_add_u32 v169, v170, v169
        v_lshlrev_b32 v169, 2, v169
        global_store_dwordx4 v169, v[116:119], s[4:5]
        global_store_dwordx4 v169, v[120:123], s[4:5] offset:16
        s_waitcnt vmcnt(0)
        s_endpgm
