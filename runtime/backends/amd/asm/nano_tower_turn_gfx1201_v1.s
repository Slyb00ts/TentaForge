// =============================================================================
// File: nano_tower_turn_gfx1201_v1.s
// Description: NemoChonk Nano's vision tower: sixteen rows of one head of query, key and value from FP32 sums to FP16 panels, query and key turned by the patch's row and column.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_tower_turn_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x30
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        s_and_b32 s24, ttmp9, 15
        s_lshr_b32 s25, ttmp9, 4
        // s24 the head, s25 the tile of the slice; v5 the patch, v6 the lane's place in the sums
        s_lshl_b32 s26, s25, 4
        v_or_b32 v5, s26, v1
        v_mul_lo_u32 v6, 24576, v5
        s_wait_kmcnt 0x0
        v_add_nc_u32 v5, s15, v5
        s_lshl_b32 s27, s24, 9
        s_wait_alu 0xfffe
        v_add_nc_u32 v6, s27, v6
        v_lshlrev_b32 v7, 5, v2
        v_add_nc_u32 v6, v6, v7
        v_cmp_gt_u32 s20, s14, v5
        // v8 the patch's row, v9 its column, then the lane's places in the two halves of the turns
        v_mov_b32 v10, v5
        v_cvt_f32_u32 v8, s16
        v_rcp_iflag_f32 v8, v8
        s_nop 1
        v_mul_f32 v8, 0x3f7ffffc, v8
        v_cvt_f32_u32 v9, v10
        v_mul_f32 v8, v9, v8
        v_trunc_f32 v8, v8
        v_cvt_u32_f32 v8, v8
        v_mul_lo_u32 v9, s16, v8
        v_sub_u32 v9, v10, v9
        v_cmp_ge_u32 vcc_lo, v9, s16
        v_mov_b32 v10, s16
        v_cndmask_b32 v10, 0, v10, vcc_lo
        v_sub_u32 v9, v9, v10
        v_mov_b32 v10, 1
        v_cndmask_b32 v10, 0, v10, vcc_lo
        v_add_u32 v8, v8, v10
        v_add_nc_u32 v9, s17, v9
        v_lshlrev_b32 v8, 8, v8
        v_lshlrev_b32 v9, 8, v9
        v_add_nc_u32 v8, v8, v7
        v_add_nc_u32 v9, v9, v7
        global_load_dwordx4 v[64:67], v8, s[12:13] offset:0
        global_load_dwordx4 v[68:71], v8, s[12:13] offset:16
        global_load_dwordx4 v[72:75], v8, s[12:13] offset:64
        global_load_dwordx4 v[76:79], v8, s[12:13] offset:80
        global_load_dwordx4 v[80:83], v8, s[12:13] offset:128
        global_load_dwordx4 v[84:87], v8, s[12:13] offset:144
        global_load_dwordx4 v[88:91], v8, s[12:13] offset:192
        global_load_dwordx4 v[92:95], v8, s[12:13] offset:208
        global_load_dwordx4 v[96:99], v9, s[12:13] offset:0
        global_load_dwordx4 v[100:103], v9, s[12:13] offset:16
        global_load_dwordx4 v[104:107], v9, s[12:13] offset:64
        global_load_dwordx4 v[108:111], v9, s[12:13] offset:80
        global_load_dwordx4 v[112:115], v9, s[12:13] offset:128
        global_load_dwordx4 v[116:119], v9, s[12:13] offset:144
        global_load_dwordx4 v[120:123], v9, s[12:13] offset:192
        global_load_dwordx4 v[124:127], v9, s[12:13] offset:208
        global_load_dwordx4 v[128:131], v6, s[4:5] offset:0
        global_load_dwordx4 v[132:135], v6, s[4:5] offset:16
        global_load_dwordx4 v[136:139], v6, s[4:5] offset:64
        global_load_dwordx4 v[140:143], v6, s[4:5] offset:80
        global_load_dwordx4 v[144:147], v6, s[4:5] offset:128
        global_load_dwordx4 v[148:151], v6, s[4:5] offset:144
        global_load_dwordx4 v[152:155], v6, s[4:5] offset:192
        global_load_dwordx4 v[156:159], v6, s[4:5] offset:208
        global_load_dwordx4 v[160:163], v6, s[4:5] offset:256
        global_load_dwordx4 v[164:167], v6, s[4:5] offset:272
        global_load_dwordx4 v[168:171], v6, s[4:5] offset:320
        global_load_dwordx4 v[172:175], v6, s[4:5] offset:336
        global_load_dwordx4 v[176:179], v6, s[4:5] offset:384
        global_load_dwordx4 v[180:183], v6, s[4:5] offset:400
        global_load_dwordx4 v[184:187], v6, s[4:5] offset:448
        global_load_dwordx4 v[188:191], v6, s[4:5] offset:464
        global_load_dwordx4 v[192:195], v6, s[4:5] offset:8192
        global_load_dwordx4 v[196:199], v6, s[4:5] offset:8208
        global_load_dwordx4 v[200:203], v6, s[4:5] offset:8256
        global_load_dwordx4 v[204:207], v6, s[4:5] offset:8272
        global_load_dwordx4 v[208:211], v6, s[4:5] offset:8320
        global_load_dwordx4 v[212:215], v6, s[4:5] offset:8336
        global_load_dwordx4 v[216:219], v6, s[4:5] offset:8384
        global_load_dwordx4 v[220:223], v6, s[4:5] offset:8400
        global_load_dwordx4 v[224:227], v6, s[4:5] offset:8448
        global_load_dwordx4 v[228:231], v6, s[4:5] offset:8464
        global_load_dwordx4 v[232:235], v6, s[4:5] offset:8512
        global_load_dwordx4 v[236:239], v6, s[4:5] offset:8528
        global_load_dwordx4 v[240:243], v6, s[4:5] offset:8576
        global_load_dwordx4 v[244:247], v6, s[4:5] offset:8592
        global_load_dwordx4 v[248:251], v6, s[4:5] offset:8640
        global_load_dwordx4 v[252:255], v6, s[4:5] offset:8656
        // the lane's place in the tile of the head's panel
        s_mul_i32 s27, s24, s18
        s_lshr_b32 s28, s15, 4
        s_wait_alu 0xfffe
        s_add_u32 s27, s27, s28
        s_wait_alu 0xfffe
        s_add_u32 s27, s27, s25
        v_lshlrev_b32 v7, 4, v0
        s_wait_alu 0xfffe
        s_mul_hi_u32 s29, s27, 4096
        s_mul_i32 s28, s27, 4096
        v_mov_b32 v61, 0
        s_add_u32 s6, s6, s28
        s_addc_u32 s7, s7, s29
        s_add_u32 s8, s8, s28
        s_addc_u32 s9, s9, s29
        s_add_u32 s10, s10, s28
        s_addc_u32 s11, s11, s29
        s_wait_loadcnt 0x10
        v_mul_f32 v12, v129, v65
        v_mul_f32 v13, v129, v64
        v_fma_f32 v13, v128, v65, v13
        v_fma_f32 v128, v128, v64, -v12
        v_mov_b32 v129, v13
        v_mul_f32 v12, v131, v67
        v_mul_f32 v13, v131, v66
        v_fma_f32 v13, v130, v67, v13
        v_fma_f32 v130, v130, v66, -v12
        v_mov_b32 v131, v13
        v_mul_f32 v12, v133, v69
        v_mul_f32 v13, v133, v68
        v_fma_f32 v13, v132, v69, v13
        v_fma_f32 v132, v132, v68, -v12
        v_mov_b32 v133, v13
        v_mul_f32 v12, v135, v71
        v_mul_f32 v13, v135, v70
        v_fma_f32 v13, v134, v71, v13
        v_fma_f32 v134, v134, v70, -v12
        v_mov_b32 v135, v13
        v_mul_f32 v12, v137, v73
        v_mul_f32 v13, v137, v72
        v_fma_f32 v13, v136, v73, v13
        v_fma_f32 v136, v136, v72, -v12
        v_mov_b32 v137, v13
        v_mul_f32 v12, v139, v75
        v_mul_f32 v13, v139, v74
        v_fma_f32 v13, v138, v75, v13
        v_fma_f32 v138, v138, v74, -v12
        v_mov_b32 v139, v13
        v_mul_f32 v12, v141, v77
        v_mul_f32 v13, v141, v76
        v_fma_f32 v13, v140, v77, v13
        v_fma_f32 v140, v140, v76, -v12
        v_mov_b32 v141, v13
        v_mul_f32 v12, v143, v79
        v_mul_f32 v13, v143, v78
        v_fma_f32 v13, v142, v79, v13
        v_fma_f32 v142, v142, v78, -v12
        v_mov_b32 v143, v13
        v_mul_f32 v12, v145, v81
        v_mul_f32 v13, v145, v80
        v_fma_f32 v13, v144, v81, v13
        v_fma_f32 v144, v144, v80, -v12
        v_mov_b32 v145, v13
        v_mul_f32 v12, v147, v83
        v_mul_f32 v13, v147, v82
        v_fma_f32 v13, v146, v83, v13
        v_fma_f32 v146, v146, v82, -v12
        v_mov_b32 v147, v13
        v_mul_f32 v12, v149, v85
        v_mul_f32 v13, v149, v84
        v_fma_f32 v13, v148, v85, v13
        v_fma_f32 v148, v148, v84, -v12
        v_mov_b32 v149, v13
        v_mul_f32 v12, v151, v87
        v_mul_f32 v13, v151, v86
        v_fma_f32 v13, v150, v87, v13
        v_fma_f32 v150, v150, v86, -v12
        v_mov_b32 v151, v13
        v_mul_f32 v12, v153, v89
        v_mul_f32 v13, v153, v88
        v_fma_f32 v13, v152, v89, v13
        v_fma_f32 v152, v152, v88, -v12
        v_mov_b32 v153, v13
        v_mul_f32 v12, v155, v91
        v_mul_f32 v13, v155, v90
        v_fma_f32 v13, v154, v91, v13
        v_fma_f32 v154, v154, v90, -v12
        v_mov_b32 v155, v13
        v_mul_f32 v12, v157, v93
        v_mul_f32 v13, v157, v92
        v_fma_f32 v13, v156, v93, v13
        v_fma_f32 v156, v156, v92, -v12
        v_mov_b32 v157, v13
        v_mul_f32 v12, v159, v95
        v_mul_f32 v13, v159, v94
        v_fma_f32 v13, v158, v95, v13
        v_fma_f32 v158, v158, v94, -v12
        v_mov_b32 v159, v13
        v_mul_f32 v12, v161, v97
        v_mul_f32 v13, v161, v96
        v_fma_f32 v13, v160, v97, v13
        v_fma_f32 v160, v160, v96, -v12
        v_mov_b32 v161, v13
        v_mul_f32 v12, v163, v99
        v_mul_f32 v13, v163, v98
        v_fma_f32 v13, v162, v99, v13
        v_fma_f32 v162, v162, v98, -v12
        v_mov_b32 v163, v13
        v_mul_f32 v12, v165, v101
        v_mul_f32 v13, v165, v100
        v_fma_f32 v13, v164, v101, v13
        v_fma_f32 v164, v164, v100, -v12
        v_mov_b32 v165, v13
        v_mul_f32 v12, v167, v103
        v_mul_f32 v13, v167, v102
        v_fma_f32 v13, v166, v103, v13
        v_fma_f32 v166, v166, v102, -v12
        v_mov_b32 v167, v13
        v_mul_f32 v12, v169, v105
        v_mul_f32 v13, v169, v104
        v_fma_f32 v13, v168, v105, v13
        v_fma_f32 v168, v168, v104, -v12
        v_mov_b32 v169, v13
        v_mul_f32 v12, v171, v107
        v_mul_f32 v13, v171, v106
        v_fma_f32 v13, v170, v107, v13
        v_fma_f32 v170, v170, v106, -v12
        v_mov_b32 v171, v13
        v_mul_f32 v12, v173, v109
        v_mul_f32 v13, v173, v108
        v_fma_f32 v13, v172, v109, v13
        v_fma_f32 v172, v172, v108, -v12
        v_mov_b32 v173, v13
        v_mul_f32 v12, v175, v111
        v_mul_f32 v13, v175, v110
        v_fma_f32 v13, v174, v111, v13
        v_fma_f32 v174, v174, v110, -v12
        v_mov_b32 v175, v13
        v_mul_f32 v12, v177, v113
        v_mul_f32 v13, v177, v112
        v_fma_f32 v13, v176, v113, v13
        v_fma_f32 v176, v176, v112, -v12
        v_mov_b32 v177, v13
        v_mul_f32 v12, v179, v115
        v_mul_f32 v13, v179, v114
        v_fma_f32 v13, v178, v115, v13
        v_fma_f32 v178, v178, v114, -v12
        v_mov_b32 v179, v13
        v_mul_f32 v12, v181, v117
        v_mul_f32 v13, v181, v116
        v_fma_f32 v13, v180, v117, v13
        v_fma_f32 v180, v180, v116, -v12
        v_mov_b32 v181, v13
        v_mul_f32 v12, v183, v119
        v_mul_f32 v13, v183, v118
        v_fma_f32 v13, v182, v119, v13
        v_fma_f32 v182, v182, v118, -v12
        v_mov_b32 v183, v13
        v_mul_f32 v12, v185, v121
        v_mul_f32 v13, v185, v120
        v_fma_f32 v13, v184, v121, v13
        v_fma_f32 v184, v184, v120, -v12
        v_mov_b32 v185, v13
        v_mul_f32 v12, v187, v123
        v_mul_f32 v13, v187, v122
        v_fma_f32 v13, v186, v123, v13
        v_fma_f32 v186, v186, v122, -v12
        v_mov_b32 v187, v13
        v_mul_f32 v12, v189, v125
        v_mul_f32 v13, v189, v124
        v_fma_f32 v13, v188, v125, v13
        v_fma_f32 v188, v188, v124, -v12
        v_mov_b32 v189, v13
        v_mul_f32 v12, v191, v127
        v_mul_f32 v13, v191, v126
        v_fma_f32 v13, v190, v127, v13
        v_fma_f32 v190, v190, v126, -v12
        v_mov_b32 v191, v13
        v_fma_mixlo_f16 v128, v128, 1.0, 0
        v_fma_mixhi_f16 v128, v129, 1.0, 0
        v_cndmask_b32_e64 v128, v61, v128, s20
        v_fma_mixlo_f16 v129, v130, 1.0, 0
        v_fma_mixhi_f16 v129, v131, 1.0, 0
        v_cndmask_b32_e64 v129, v61, v129, s20
        v_fma_mixlo_f16 v130, v132, 1.0, 0
        v_fma_mixhi_f16 v130, v133, 1.0, 0
        v_cndmask_b32_e64 v130, v61, v130, s20
        v_fma_mixlo_f16 v131, v134, 1.0, 0
        v_fma_mixhi_f16 v131, v135, 1.0, 0
        v_cndmask_b32_e64 v131, v61, v131, s20
        global_store_dwordx4 v7, v[128:131], s[6:7] offset:0
        v_fma_mixlo_f16 v136, v136, 1.0, 0
        v_fma_mixhi_f16 v136, v137, 1.0, 0
        v_cndmask_b32_e64 v136, v61, v136, s20
        v_fma_mixlo_f16 v137, v138, 1.0, 0
        v_fma_mixhi_f16 v137, v139, 1.0, 0
        v_cndmask_b32_e64 v137, v61, v137, s20
        v_fma_mixlo_f16 v138, v140, 1.0, 0
        v_fma_mixhi_f16 v138, v141, 1.0, 0
        v_cndmask_b32_e64 v138, v61, v138, s20
        v_fma_mixlo_f16 v139, v142, 1.0, 0
        v_fma_mixhi_f16 v139, v143, 1.0, 0
        v_cndmask_b32_e64 v139, v61, v139, s20
        global_store_dwordx4 v7, v[136:139], s[6:7] offset:512
        v_fma_mixlo_f16 v144, v144, 1.0, 0
        v_fma_mixhi_f16 v144, v145, 1.0, 0
        v_cndmask_b32_e64 v144, v61, v144, s20
        v_fma_mixlo_f16 v145, v146, 1.0, 0
        v_fma_mixhi_f16 v145, v147, 1.0, 0
        v_cndmask_b32_e64 v145, v61, v145, s20
        v_fma_mixlo_f16 v146, v148, 1.0, 0
        v_fma_mixhi_f16 v146, v149, 1.0, 0
        v_cndmask_b32_e64 v146, v61, v146, s20
        v_fma_mixlo_f16 v147, v150, 1.0, 0
        v_fma_mixhi_f16 v147, v151, 1.0, 0
        v_cndmask_b32_e64 v147, v61, v147, s20
        global_store_dwordx4 v7, v[144:147], s[6:7] offset:1024
        v_fma_mixlo_f16 v152, v152, 1.0, 0
        v_fma_mixhi_f16 v152, v153, 1.0, 0
        v_cndmask_b32_e64 v152, v61, v152, s20
        v_fma_mixlo_f16 v153, v154, 1.0, 0
        v_fma_mixhi_f16 v153, v155, 1.0, 0
        v_cndmask_b32_e64 v153, v61, v153, s20
        v_fma_mixlo_f16 v154, v156, 1.0, 0
        v_fma_mixhi_f16 v154, v157, 1.0, 0
        v_cndmask_b32_e64 v154, v61, v154, s20
        v_fma_mixlo_f16 v155, v158, 1.0, 0
        v_fma_mixhi_f16 v155, v159, 1.0, 0
        v_cndmask_b32_e64 v155, v61, v155, s20
        global_store_dwordx4 v7, v[152:155], s[6:7] offset:1536
        v_fma_mixlo_f16 v160, v160, 1.0, 0
        v_fma_mixhi_f16 v160, v161, 1.0, 0
        v_cndmask_b32_e64 v160, v61, v160, s20
        v_fma_mixlo_f16 v161, v162, 1.0, 0
        v_fma_mixhi_f16 v161, v163, 1.0, 0
        v_cndmask_b32_e64 v161, v61, v161, s20
        v_fma_mixlo_f16 v162, v164, 1.0, 0
        v_fma_mixhi_f16 v162, v165, 1.0, 0
        v_cndmask_b32_e64 v162, v61, v162, s20
        v_fma_mixlo_f16 v163, v166, 1.0, 0
        v_fma_mixhi_f16 v163, v167, 1.0, 0
        v_cndmask_b32_e64 v163, v61, v163, s20
        global_store_dwordx4 v7, v[160:163], s[6:7] offset:2048
        v_fma_mixlo_f16 v168, v168, 1.0, 0
        v_fma_mixhi_f16 v168, v169, 1.0, 0
        v_cndmask_b32_e64 v168, v61, v168, s20
        v_fma_mixlo_f16 v169, v170, 1.0, 0
        v_fma_mixhi_f16 v169, v171, 1.0, 0
        v_cndmask_b32_e64 v169, v61, v169, s20
        v_fma_mixlo_f16 v170, v172, 1.0, 0
        v_fma_mixhi_f16 v170, v173, 1.0, 0
        v_cndmask_b32_e64 v170, v61, v170, s20
        v_fma_mixlo_f16 v171, v174, 1.0, 0
        v_fma_mixhi_f16 v171, v175, 1.0, 0
        v_cndmask_b32_e64 v171, v61, v171, s20
        global_store_dwordx4 v7, v[168:171], s[6:7] offset:2560
        v_fma_mixlo_f16 v176, v176, 1.0, 0
        v_fma_mixhi_f16 v176, v177, 1.0, 0
        v_cndmask_b32_e64 v176, v61, v176, s20
        v_fma_mixlo_f16 v177, v178, 1.0, 0
        v_fma_mixhi_f16 v177, v179, 1.0, 0
        v_cndmask_b32_e64 v177, v61, v177, s20
        v_fma_mixlo_f16 v178, v180, 1.0, 0
        v_fma_mixhi_f16 v178, v181, 1.0, 0
        v_cndmask_b32_e64 v178, v61, v178, s20
        v_fma_mixlo_f16 v179, v182, 1.0, 0
        v_fma_mixhi_f16 v179, v183, 1.0, 0
        v_cndmask_b32_e64 v179, v61, v179, s20
        global_store_dwordx4 v7, v[176:179], s[6:7] offset:3072
        v_fma_mixlo_f16 v184, v184, 1.0, 0
        v_fma_mixhi_f16 v184, v185, 1.0, 0
        v_cndmask_b32_e64 v184, v61, v184, s20
        v_fma_mixlo_f16 v185, v186, 1.0, 0
        v_fma_mixhi_f16 v185, v187, 1.0, 0
        v_cndmask_b32_e64 v185, v61, v185, s20
        v_fma_mixlo_f16 v186, v188, 1.0, 0
        v_fma_mixhi_f16 v186, v189, 1.0, 0
        v_cndmask_b32_e64 v186, v61, v186, s20
        v_fma_mixlo_f16 v187, v190, 1.0, 0
        v_fma_mixhi_f16 v187, v191, 1.0, 0
        v_cndmask_b32_e64 v187, v61, v187, s20
        global_store_dwordx4 v7, v[184:187], s[6:7] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_loadcnt 0x0
        v_mul_f32 v12, v193, v65
        v_mul_f32 v13, v193, v64
        v_fma_f32 v13, v192, v65, v13
        v_fma_f32 v192, v192, v64, -v12
        v_mov_b32 v193, v13
        v_mul_f32 v12, v195, v67
        v_mul_f32 v13, v195, v66
        v_fma_f32 v13, v194, v67, v13
        v_fma_f32 v194, v194, v66, -v12
        v_mov_b32 v195, v13
        v_mul_f32 v12, v197, v69
        v_mul_f32 v13, v197, v68
        v_fma_f32 v13, v196, v69, v13
        v_fma_f32 v196, v196, v68, -v12
        v_mov_b32 v197, v13
        v_mul_f32 v12, v199, v71
        v_mul_f32 v13, v199, v70
        v_fma_f32 v13, v198, v71, v13
        v_fma_f32 v198, v198, v70, -v12
        v_mov_b32 v199, v13
        v_mul_f32 v12, v201, v73
        v_mul_f32 v13, v201, v72
        v_fma_f32 v13, v200, v73, v13
        v_fma_f32 v200, v200, v72, -v12
        v_mov_b32 v201, v13
        v_mul_f32 v12, v203, v75
        v_mul_f32 v13, v203, v74
        v_fma_f32 v13, v202, v75, v13
        v_fma_f32 v202, v202, v74, -v12
        v_mov_b32 v203, v13
        v_mul_f32 v12, v205, v77
        v_mul_f32 v13, v205, v76
        v_fma_f32 v13, v204, v77, v13
        v_fma_f32 v204, v204, v76, -v12
        v_mov_b32 v205, v13
        v_mul_f32 v12, v207, v79
        v_mul_f32 v13, v207, v78
        v_fma_f32 v13, v206, v79, v13
        v_fma_f32 v206, v206, v78, -v12
        v_mov_b32 v207, v13
        v_mul_f32 v12, v209, v81
        v_mul_f32 v13, v209, v80
        v_fma_f32 v13, v208, v81, v13
        v_fma_f32 v208, v208, v80, -v12
        v_mov_b32 v209, v13
        v_mul_f32 v12, v211, v83
        v_mul_f32 v13, v211, v82
        v_fma_f32 v13, v210, v83, v13
        v_fma_f32 v210, v210, v82, -v12
        v_mov_b32 v211, v13
        v_mul_f32 v12, v213, v85
        v_mul_f32 v13, v213, v84
        v_fma_f32 v13, v212, v85, v13
        v_fma_f32 v212, v212, v84, -v12
        v_mov_b32 v213, v13
        v_mul_f32 v12, v215, v87
        v_mul_f32 v13, v215, v86
        v_fma_f32 v13, v214, v87, v13
        v_fma_f32 v214, v214, v86, -v12
        v_mov_b32 v215, v13
        v_mul_f32 v12, v217, v89
        v_mul_f32 v13, v217, v88
        v_fma_f32 v13, v216, v89, v13
        v_fma_f32 v216, v216, v88, -v12
        v_mov_b32 v217, v13
        v_mul_f32 v12, v219, v91
        v_mul_f32 v13, v219, v90
        v_fma_f32 v13, v218, v91, v13
        v_fma_f32 v218, v218, v90, -v12
        v_mov_b32 v219, v13
        v_mul_f32 v12, v221, v93
        v_mul_f32 v13, v221, v92
        v_fma_f32 v13, v220, v93, v13
        v_fma_f32 v220, v220, v92, -v12
        v_mov_b32 v221, v13
        v_mul_f32 v12, v223, v95
        v_mul_f32 v13, v223, v94
        v_fma_f32 v13, v222, v95, v13
        v_fma_f32 v222, v222, v94, -v12
        v_mov_b32 v223, v13
        v_mul_f32 v12, v225, v97
        v_mul_f32 v13, v225, v96
        v_fma_f32 v13, v224, v97, v13
        v_fma_f32 v224, v224, v96, -v12
        v_mov_b32 v225, v13
        v_mul_f32 v12, v227, v99
        v_mul_f32 v13, v227, v98
        v_fma_f32 v13, v226, v99, v13
        v_fma_f32 v226, v226, v98, -v12
        v_mov_b32 v227, v13
        v_mul_f32 v12, v229, v101
        v_mul_f32 v13, v229, v100
        v_fma_f32 v13, v228, v101, v13
        v_fma_f32 v228, v228, v100, -v12
        v_mov_b32 v229, v13
        v_mul_f32 v12, v231, v103
        v_mul_f32 v13, v231, v102
        v_fma_f32 v13, v230, v103, v13
        v_fma_f32 v230, v230, v102, -v12
        v_mov_b32 v231, v13
        v_mul_f32 v12, v233, v105
        v_mul_f32 v13, v233, v104
        v_fma_f32 v13, v232, v105, v13
        v_fma_f32 v232, v232, v104, -v12
        v_mov_b32 v233, v13
        v_mul_f32 v12, v235, v107
        v_mul_f32 v13, v235, v106
        v_fma_f32 v13, v234, v107, v13
        v_fma_f32 v234, v234, v106, -v12
        v_mov_b32 v235, v13
        v_mul_f32 v12, v237, v109
        v_mul_f32 v13, v237, v108
        v_fma_f32 v13, v236, v109, v13
        v_fma_f32 v236, v236, v108, -v12
        v_mov_b32 v237, v13
        v_mul_f32 v12, v239, v111
        v_mul_f32 v13, v239, v110
        v_fma_f32 v13, v238, v111, v13
        v_fma_f32 v238, v238, v110, -v12
        v_mov_b32 v239, v13
        v_mul_f32 v12, v241, v113
        v_mul_f32 v13, v241, v112
        v_fma_f32 v13, v240, v113, v13
        v_fma_f32 v240, v240, v112, -v12
        v_mov_b32 v241, v13
        v_mul_f32 v12, v243, v115
        v_mul_f32 v13, v243, v114
        v_fma_f32 v13, v242, v115, v13
        v_fma_f32 v242, v242, v114, -v12
        v_mov_b32 v243, v13
        v_mul_f32 v12, v245, v117
        v_mul_f32 v13, v245, v116
        v_fma_f32 v13, v244, v117, v13
        v_fma_f32 v244, v244, v116, -v12
        v_mov_b32 v245, v13
        v_mul_f32 v12, v247, v119
        v_mul_f32 v13, v247, v118
        v_fma_f32 v13, v246, v119, v13
        v_fma_f32 v246, v246, v118, -v12
        v_mov_b32 v247, v13
        v_mul_f32 v12, v249, v121
        v_mul_f32 v13, v249, v120
        v_fma_f32 v13, v248, v121, v13
        v_fma_f32 v248, v248, v120, -v12
        v_mov_b32 v249, v13
        v_mul_f32 v12, v251, v123
        v_mul_f32 v13, v251, v122
        v_fma_f32 v13, v250, v123, v13
        v_fma_f32 v250, v250, v122, -v12
        v_mov_b32 v251, v13
        v_mul_f32 v12, v253, v125
        v_mul_f32 v13, v253, v124
        v_fma_f32 v13, v252, v125, v13
        v_fma_f32 v252, v252, v124, -v12
        v_mov_b32 v253, v13
        v_mul_f32 v12, v255, v127
        v_mul_f32 v13, v255, v126
        v_fma_f32 v13, v254, v127, v13
        v_fma_f32 v254, v254, v126, -v12
        v_mov_b32 v255, v13
        v_fma_mixlo_f16 v192, v192, 1.0, 0
        v_fma_mixhi_f16 v192, v193, 1.0, 0
        v_cndmask_b32_e64 v192, v61, v192, s20
        v_fma_mixlo_f16 v193, v194, 1.0, 0
        v_fma_mixhi_f16 v193, v195, 1.0, 0
        v_cndmask_b32_e64 v193, v61, v193, s20
        v_fma_mixlo_f16 v194, v196, 1.0, 0
        v_fma_mixhi_f16 v194, v197, 1.0, 0
        v_cndmask_b32_e64 v194, v61, v194, s20
        v_fma_mixlo_f16 v195, v198, 1.0, 0
        v_fma_mixhi_f16 v195, v199, 1.0, 0
        v_cndmask_b32_e64 v195, v61, v195, s20
        global_store_dwordx4 v7, v[192:195], s[8:9] offset:0
        v_fma_mixlo_f16 v200, v200, 1.0, 0
        v_fma_mixhi_f16 v200, v201, 1.0, 0
        v_cndmask_b32_e64 v200, v61, v200, s20
        v_fma_mixlo_f16 v201, v202, 1.0, 0
        v_fma_mixhi_f16 v201, v203, 1.0, 0
        v_cndmask_b32_e64 v201, v61, v201, s20
        v_fma_mixlo_f16 v202, v204, 1.0, 0
        v_fma_mixhi_f16 v202, v205, 1.0, 0
        v_cndmask_b32_e64 v202, v61, v202, s20
        v_fma_mixlo_f16 v203, v206, 1.0, 0
        v_fma_mixhi_f16 v203, v207, 1.0, 0
        v_cndmask_b32_e64 v203, v61, v203, s20
        global_store_dwordx4 v7, v[200:203], s[8:9] offset:512
        v_fma_mixlo_f16 v208, v208, 1.0, 0
        v_fma_mixhi_f16 v208, v209, 1.0, 0
        v_cndmask_b32_e64 v208, v61, v208, s20
        v_fma_mixlo_f16 v209, v210, 1.0, 0
        v_fma_mixhi_f16 v209, v211, 1.0, 0
        v_cndmask_b32_e64 v209, v61, v209, s20
        v_fma_mixlo_f16 v210, v212, 1.0, 0
        v_fma_mixhi_f16 v210, v213, 1.0, 0
        v_cndmask_b32_e64 v210, v61, v210, s20
        v_fma_mixlo_f16 v211, v214, 1.0, 0
        v_fma_mixhi_f16 v211, v215, 1.0, 0
        v_cndmask_b32_e64 v211, v61, v211, s20
        global_store_dwordx4 v7, v[208:211], s[8:9] offset:1024
        v_fma_mixlo_f16 v216, v216, 1.0, 0
        v_fma_mixhi_f16 v216, v217, 1.0, 0
        v_cndmask_b32_e64 v216, v61, v216, s20
        v_fma_mixlo_f16 v217, v218, 1.0, 0
        v_fma_mixhi_f16 v217, v219, 1.0, 0
        v_cndmask_b32_e64 v217, v61, v217, s20
        v_fma_mixlo_f16 v218, v220, 1.0, 0
        v_fma_mixhi_f16 v218, v221, 1.0, 0
        v_cndmask_b32_e64 v218, v61, v218, s20
        v_fma_mixlo_f16 v219, v222, 1.0, 0
        v_fma_mixhi_f16 v219, v223, 1.0, 0
        v_cndmask_b32_e64 v219, v61, v219, s20
        global_store_dwordx4 v7, v[216:219], s[8:9] offset:1536
        v_fma_mixlo_f16 v224, v224, 1.0, 0
        v_fma_mixhi_f16 v224, v225, 1.0, 0
        v_cndmask_b32_e64 v224, v61, v224, s20
        v_fma_mixlo_f16 v225, v226, 1.0, 0
        v_fma_mixhi_f16 v225, v227, 1.0, 0
        v_cndmask_b32_e64 v225, v61, v225, s20
        v_fma_mixlo_f16 v226, v228, 1.0, 0
        v_fma_mixhi_f16 v226, v229, 1.0, 0
        v_cndmask_b32_e64 v226, v61, v226, s20
        v_fma_mixlo_f16 v227, v230, 1.0, 0
        v_fma_mixhi_f16 v227, v231, 1.0, 0
        v_cndmask_b32_e64 v227, v61, v227, s20
        global_store_dwordx4 v7, v[224:227], s[8:9] offset:2048
        v_fma_mixlo_f16 v232, v232, 1.0, 0
        v_fma_mixhi_f16 v232, v233, 1.0, 0
        v_cndmask_b32_e64 v232, v61, v232, s20
        v_fma_mixlo_f16 v233, v234, 1.0, 0
        v_fma_mixhi_f16 v233, v235, 1.0, 0
        v_cndmask_b32_e64 v233, v61, v233, s20
        v_fma_mixlo_f16 v234, v236, 1.0, 0
        v_fma_mixhi_f16 v234, v237, 1.0, 0
        v_cndmask_b32_e64 v234, v61, v234, s20
        v_fma_mixlo_f16 v235, v238, 1.0, 0
        v_fma_mixhi_f16 v235, v239, 1.0, 0
        v_cndmask_b32_e64 v235, v61, v235, s20
        global_store_dwordx4 v7, v[232:235], s[8:9] offset:2560
        v_fma_mixlo_f16 v240, v240, 1.0, 0
        v_fma_mixhi_f16 v240, v241, 1.0, 0
        v_cndmask_b32_e64 v240, v61, v240, s20
        v_fma_mixlo_f16 v241, v242, 1.0, 0
        v_fma_mixhi_f16 v241, v243, 1.0, 0
        v_cndmask_b32_e64 v241, v61, v241, s20
        v_fma_mixlo_f16 v242, v244, 1.0, 0
        v_fma_mixhi_f16 v242, v245, 1.0, 0
        v_cndmask_b32_e64 v242, v61, v242, s20
        v_fma_mixlo_f16 v243, v246, 1.0, 0
        v_fma_mixhi_f16 v243, v247, 1.0, 0
        v_cndmask_b32_e64 v243, v61, v243, s20
        global_store_dwordx4 v7, v[240:243], s[8:9] offset:3072
        v_fma_mixlo_f16 v248, v248, 1.0, 0
        v_fma_mixhi_f16 v248, v249, 1.0, 0
        v_cndmask_b32_e64 v248, v61, v248, s20
        v_fma_mixlo_f16 v249, v250, 1.0, 0
        v_fma_mixhi_f16 v249, v251, 1.0, 0
        v_cndmask_b32_e64 v249, v61, v249, s20
        v_fma_mixlo_f16 v250, v252, 1.0, 0
        v_fma_mixhi_f16 v250, v253, 1.0, 0
        v_cndmask_b32_e64 v250, v61, v250, s20
        v_fma_mixlo_f16 v251, v254, 1.0, 0
        v_fma_mixhi_f16 v251, v255, 1.0, 0
        v_cndmask_b32_e64 v251, v61, v251, s20
        global_store_dwordx4 v7, v[248:251], s[8:9] offset:3584
        global_load_dwordx4 v[128:131], v6, s[4:5] offset:16384
        global_load_dwordx4 v[132:135], v6, s[4:5] offset:16400
        global_load_dwordx4 v[136:139], v6, s[4:5] offset:16448
        global_load_dwordx4 v[140:143], v6, s[4:5] offset:16464
        global_load_dwordx4 v[144:147], v6, s[4:5] offset:16512
        global_load_dwordx4 v[148:151], v6, s[4:5] offset:16528
        global_load_dwordx4 v[152:155], v6, s[4:5] offset:16576
        global_load_dwordx4 v[156:159], v6, s[4:5] offset:16592
        global_load_dwordx4 v[160:163], v6, s[4:5] offset:16640
        global_load_dwordx4 v[164:167], v6, s[4:5] offset:16656
        global_load_dwordx4 v[168:171], v6, s[4:5] offset:16704
        global_load_dwordx4 v[172:175], v6, s[4:5] offset:16720
        global_load_dwordx4 v[176:179], v6, s[4:5] offset:16768
        global_load_dwordx4 v[180:183], v6, s[4:5] offset:16784
        global_load_dwordx4 v[184:187], v6, s[4:5] offset:16832
        global_load_dwordx4 v[188:191], v6, s[4:5] offset:16848
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fma_mixlo_f16 v128, v128, 1.0, 0
        v_fma_mixhi_f16 v128, v129, 1.0, 0
        v_cndmask_b32_e64 v128, v61, v128, s20
        v_fma_mixlo_f16 v129, v130, 1.0, 0
        v_fma_mixhi_f16 v129, v131, 1.0, 0
        v_cndmask_b32_e64 v129, v61, v129, s20
        v_fma_mixlo_f16 v130, v132, 1.0, 0
        v_fma_mixhi_f16 v130, v133, 1.0, 0
        v_cndmask_b32_e64 v130, v61, v130, s20
        v_fma_mixlo_f16 v131, v134, 1.0, 0
        v_fma_mixhi_f16 v131, v135, 1.0, 0
        v_cndmask_b32_e64 v131, v61, v131, s20
        global_store_dwordx4 v7, v[128:131], s[10:11] offset:0
        v_fma_mixlo_f16 v136, v136, 1.0, 0
        v_fma_mixhi_f16 v136, v137, 1.0, 0
        v_cndmask_b32_e64 v136, v61, v136, s20
        v_fma_mixlo_f16 v137, v138, 1.0, 0
        v_fma_mixhi_f16 v137, v139, 1.0, 0
        v_cndmask_b32_e64 v137, v61, v137, s20
        v_fma_mixlo_f16 v138, v140, 1.0, 0
        v_fma_mixhi_f16 v138, v141, 1.0, 0
        v_cndmask_b32_e64 v138, v61, v138, s20
        v_fma_mixlo_f16 v139, v142, 1.0, 0
        v_fma_mixhi_f16 v139, v143, 1.0, 0
        v_cndmask_b32_e64 v139, v61, v139, s20
        global_store_dwordx4 v7, v[136:139], s[10:11] offset:512
        v_fma_mixlo_f16 v144, v144, 1.0, 0
        v_fma_mixhi_f16 v144, v145, 1.0, 0
        v_cndmask_b32_e64 v144, v61, v144, s20
        v_fma_mixlo_f16 v145, v146, 1.0, 0
        v_fma_mixhi_f16 v145, v147, 1.0, 0
        v_cndmask_b32_e64 v145, v61, v145, s20
        v_fma_mixlo_f16 v146, v148, 1.0, 0
        v_fma_mixhi_f16 v146, v149, 1.0, 0
        v_cndmask_b32_e64 v146, v61, v146, s20
        v_fma_mixlo_f16 v147, v150, 1.0, 0
        v_fma_mixhi_f16 v147, v151, 1.0, 0
        v_cndmask_b32_e64 v147, v61, v147, s20
        global_store_dwordx4 v7, v[144:147], s[10:11] offset:1024
        v_fma_mixlo_f16 v152, v152, 1.0, 0
        v_fma_mixhi_f16 v152, v153, 1.0, 0
        v_cndmask_b32_e64 v152, v61, v152, s20
        v_fma_mixlo_f16 v153, v154, 1.0, 0
        v_fma_mixhi_f16 v153, v155, 1.0, 0
        v_cndmask_b32_e64 v153, v61, v153, s20
        v_fma_mixlo_f16 v154, v156, 1.0, 0
        v_fma_mixhi_f16 v154, v157, 1.0, 0
        v_cndmask_b32_e64 v154, v61, v154, s20
        v_fma_mixlo_f16 v155, v158, 1.0, 0
        v_fma_mixhi_f16 v155, v159, 1.0, 0
        v_cndmask_b32_e64 v155, v61, v155, s20
        global_store_dwordx4 v7, v[152:155], s[10:11] offset:1536
        v_fma_mixlo_f16 v160, v160, 1.0, 0
        v_fma_mixhi_f16 v160, v161, 1.0, 0
        v_cndmask_b32_e64 v160, v61, v160, s20
        v_fma_mixlo_f16 v161, v162, 1.0, 0
        v_fma_mixhi_f16 v161, v163, 1.0, 0
        v_cndmask_b32_e64 v161, v61, v161, s20
        v_fma_mixlo_f16 v162, v164, 1.0, 0
        v_fma_mixhi_f16 v162, v165, 1.0, 0
        v_cndmask_b32_e64 v162, v61, v162, s20
        v_fma_mixlo_f16 v163, v166, 1.0, 0
        v_fma_mixhi_f16 v163, v167, 1.0, 0
        v_cndmask_b32_e64 v163, v61, v163, s20
        global_store_dwordx4 v7, v[160:163], s[10:11] offset:2048
        v_fma_mixlo_f16 v168, v168, 1.0, 0
        v_fma_mixhi_f16 v168, v169, 1.0, 0
        v_cndmask_b32_e64 v168, v61, v168, s20
        v_fma_mixlo_f16 v169, v170, 1.0, 0
        v_fma_mixhi_f16 v169, v171, 1.0, 0
        v_cndmask_b32_e64 v169, v61, v169, s20
        v_fma_mixlo_f16 v170, v172, 1.0, 0
        v_fma_mixhi_f16 v170, v173, 1.0, 0
        v_cndmask_b32_e64 v170, v61, v170, s20
        v_fma_mixlo_f16 v171, v174, 1.0, 0
        v_fma_mixhi_f16 v171, v175, 1.0, 0
        v_cndmask_b32_e64 v171, v61, v171, s20
        global_store_dwordx4 v7, v[168:171], s[10:11] offset:2560
        v_fma_mixlo_f16 v176, v176, 1.0, 0
        v_fma_mixhi_f16 v176, v177, 1.0, 0
        v_cndmask_b32_e64 v176, v61, v176, s20
        v_fma_mixlo_f16 v177, v178, 1.0, 0
        v_fma_mixhi_f16 v177, v179, 1.0, 0
        v_cndmask_b32_e64 v177, v61, v177, s20
        v_fma_mixlo_f16 v178, v180, 1.0, 0
        v_fma_mixhi_f16 v178, v181, 1.0, 0
        v_cndmask_b32_e64 v178, v61, v178, s20
        v_fma_mixlo_f16 v179, v182, 1.0, 0
        v_fma_mixhi_f16 v179, v183, 1.0, 0
        v_cndmask_b32_e64 v179, v61, v179, s20
        global_store_dwordx4 v7, v[176:179], s[10:11] offset:3072
        v_fma_mixlo_f16 v184, v184, 1.0, 0
        v_fma_mixhi_f16 v184, v185, 1.0, 0
        v_cndmask_b32_e64 v184, v61, v184, s20
        v_fma_mixlo_f16 v185, v186, 1.0, 0
        v_fma_mixhi_f16 v185, v187, 1.0, 0
        v_cndmask_b32_e64 v185, v61, v185, s20
        v_fma_mixlo_f16 v186, v188, 1.0, 0
        v_fma_mixhi_f16 v186, v189, 1.0, 0
        v_cndmask_b32_e64 v186, v61, v186, s20
        v_fma_mixlo_f16 v187, v190, 1.0, 0
        v_fma_mixhi_f16 v187, v191, 1.0, 0
        v_cndmask_b32_e64 v187, v61, v187, s20
        global_store_dwordx4 v7, v[184:187], s[10:11] offset:3584
        s_endpgm
