// =============================================================================
// File: nano_tower_merge_gfx1201_v1.s
// Description: NemoChonk Nano's vision tower: the four patches of a merged cell as one FP32 row, side by side inside each channel.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_tower_merge_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        s_wait_kmcnt 0x0
        // s16 the cell's line, s17 its place in it, s18 its share of the channels, s19 its first patch
        s_lshr_b32 s29, ttmp9, 2
        s_mov_b32 s28, s29
        v_mov_b32 v4, s28
        v_cvt_f32_u32 v2, s9
        v_rcp_iflag_f32 v2, v2
        s_nop 1
        v_mul_f32 v2, 0x3f7ffffc, v2
        v_cvt_f32_u32 v3, v4
        v_mul_f32 v2, v3, v2
        v_trunc_f32 v2, v2
        v_cvt_u32_f32 v2, v2
        v_mul_lo_u32 v3, s9, v2
        v_sub_u32 v3, v4, v3
        v_cmp_ge_u32 vcc_lo, v3, s9
        v_mov_b32 v4, s9
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v3, v3, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v2, v2, v4
        v_readfirstlane_b32 s16, v2
        v_readfirstlane_b32 s17, v3
        s_and_b32 s18, ttmp9, 3
        s_lshl_b32 s20, s9, 1
        s_mul_i32 s19, s16, s20
        s_add_u32 s19, s19, s17
        s_lshl_b32 s19, s19, 1
        s_lshl_b32 s18, s18, 11
        v_lshlrev_b32 v1, 6, v0
        v_add_nc_u32 v1, s18, v1
        v_lshlrev_b32 v2, 2, v1
        s_mul_hi_u32 s23, s29, 32768
        s_mul_i32 s22, s29, 32768
        s_add_u32 s6, s6, s22
        s_addc_u32 s7, s7, s23
        s_mov_b32 s24, s19
        s_mul_i32 s25, s24, 8192
        v_add_nc_u32 v3, s25, v1
        global_load_dwordx4 v[64:67], v3, s[4:5] offset:0
        global_load_dwordx4 v[68:71], v3, s[4:5] offset:16
        global_load_dwordx4 v[72:75], v3, s[4:5] offset:32
        global_load_dwordx4 v[76:79], v3, s[4:5] offset:48
        s_add_u32 s24, s19, 1
        s_wait_alu 0xfffe
        s_mul_i32 s25, s24, 8192
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s25, v1
        global_load_dwordx4 v[80:83], v3, s[4:5] offset:0
        global_load_dwordx4 v[84:87], v3, s[4:5] offset:16
        global_load_dwordx4 v[88:91], v3, s[4:5] offset:32
        global_load_dwordx4 v[92:95], v3, s[4:5] offset:48
        s_add_u32 s24, s19, s20
        s_wait_alu 0xfffe
        s_mul_i32 s25, s24, 8192
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s25, v1
        global_load_dwordx4 v[96:99], v3, s[4:5] offset:0
        global_load_dwordx4 v[100:103], v3, s[4:5] offset:16
        global_load_dwordx4 v[104:107], v3, s[4:5] offset:32
        global_load_dwordx4 v[108:111], v3, s[4:5] offset:48
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_mul_i32 s25, s24, 8192
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s25, v1
        global_load_dwordx4 v[112:115], v3, s[4:5] offset:0
        global_load_dwordx4 v[116:119], v3, s[4:5] offset:16
        global_load_dwordx4 v[120:123], v3, s[4:5] offset:32
        global_load_dwordx4 v[124:127], v3, s[4:5] offset:48
        s_wait_loadcnt 0x0
        v_mov_b32 v128, v64
        v_mov_b32 v129, v80
        v_mov_b32 v130, v96
        v_mov_b32 v131, v112
        v_mov_b32 v132, v65
        v_mov_b32 v133, v81
        v_mov_b32 v134, v97
        v_mov_b32 v135, v113
        v_mov_b32 v136, v66
        v_mov_b32 v137, v82
        v_mov_b32 v138, v98
        v_mov_b32 v139, v114
        v_mov_b32 v140, v67
        v_mov_b32 v141, v83
        v_mov_b32 v142, v99
        v_mov_b32 v143, v115
        v_mov_b32 v144, v68
        v_mov_b32 v145, v84
        v_mov_b32 v146, v100
        v_mov_b32 v147, v116
        v_mov_b32 v148, v69
        v_mov_b32 v149, v85
        v_mov_b32 v150, v101
        v_mov_b32 v151, v117
        v_mov_b32 v152, v70
        v_mov_b32 v153, v86
        v_mov_b32 v154, v102
        v_mov_b32 v155, v118
        v_mov_b32 v156, v71
        v_mov_b32 v157, v87
        v_mov_b32 v158, v103
        v_mov_b32 v159, v119
        v_mov_b32 v160, v72
        v_mov_b32 v161, v88
        v_mov_b32 v162, v104
        v_mov_b32 v163, v120
        v_mov_b32 v164, v73
        v_mov_b32 v165, v89
        v_mov_b32 v166, v105
        v_mov_b32 v167, v121
        v_mov_b32 v168, v74
        v_mov_b32 v169, v90
        v_mov_b32 v170, v106
        v_mov_b32 v171, v122
        v_mov_b32 v172, v75
        v_mov_b32 v173, v91
        v_mov_b32 v174, v107
        v_mov_b32 v175, v123
        v_mov_b32 v176, v76
        v_mov_b32 v177, v92
        v_mov_b32 v178, v108
        v_mov_b32 v179, v124
        v_mov_b32 v180, v77
        v_mov_b32 v181, v93
        v_mov_b32 v182, v109
        v_mov_b32 v183, v125
        v_mov_b32 v184, v78
        v_mov_b32 v185, v94
        v_mov_b32 v186, v110
        v_mov_b32 v187, v126
        v_mov_b32 v188, v79
        v_mov_b32 v189, v95
        v_mov_b32 v190, v111
        v_mov_b32 v191, v127
        global_store_dwordx4 v2, v[128:131], s[6:7] offset:0
        global_store_dwordx4 v2, v[132:135], s[6:7] offset:16
        global_store_dwordx4 v2, v[136:139], s[6:7] offset:32
        global_store_dwordx4 v2, v[140:143], s[6:7] offset:48
        global_store_dwordx4 v2, v[144:147], s[6:7] offset:64
        global_store_dwordx4 v2, v[148:151], s[6:7] offset:80
        global_store_dwordx4 v2, v[152:155], s[6:7] offset:96
        global_store_dwordx4 v2, v[156:159], s[6:7] offset:112
        global_store_dwordx4 v2, v[160:163], s[6:7] offset:128
        global_store_dwordx4 v2, v[164:167], s[6:7] offset:144
        global_store_dwordx4 v2, v[168:171], s[6:7] offset:160
        global_store_dwordx4 v2, v[172:175], s[6:7] offset:176
        global_store_dwordx4 v2, v[176:179], s[6:7] offset:192
        global_store_dwordx4 v2, v[180:183], s[6:7] offset:208
        global_store_dwordx4 v2, v[184:187], s[6:7] offset:224
        global_store_dwordx4 v2, v[188:191], s[6:7] offset:240
        s_endpgm
