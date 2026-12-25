// =============================================================================
// File: mxfp4_gemm_f16_gfx1201_v1.s
// Description: gfx1201 MXFP4 matrix product on half-precision WMMA, two row tiles a wave so each activation tile read serves two matrix instructions. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E8M0 block scale becomes 2^(e-127) by one shift, is multiplied by 2^14 and applied by one packed multiply, so a single accumulator carries the contraction (two, added at the end, when the host cuts the row's sum).
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mxfp4_gemm_f16_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s24, s[0:1], 0x60
        s_load_dword s25, s[0:1], 0x78
        s_load_dword s32, s[0:1], 0x68
        s_load_dwordx4 s[56:59], s[0:1], 0x88
        s_wait_kmcnt 0x0
        // the pieces the row's sum is cut into (SPLIT_ARGUMENT): the shorter piece, the
        // pieces one step longer, their count as a power of two, and where piece zero ends
        s_and_b32 s48, 0xffff, s32
        s_bfe_u32 s49, s32, 0x80010
        s_bfe_u32 s50, s32, 0x40018
        s_mov_b32 s51, 0
        s_and_b32 s53, 1, s49
        s_add_u32 s52, s48, s53
        s_cmp_eq_u32 s32, 0
        s_cselect_b32 s52, -1, s52
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 128
        s_lshl_b32 s19, s15, 6
        // A shift of zero is row-major and anything else is a group stride with an offset
        // inside it, exactly as for the other resident products.
        s_mul_i32 s18, s10, 136
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 136, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        // the magnitude field and the sign bit of both halves of a register
        s_mov_b32 s22, 0x0e000e00
        s_mov_b32 s23, 0x80008000
        v_and_b32 v190, 3, v2
        v_mul_u32_u24 v188, 32, v190
        v_add_u32 v188, s17, v188
        v_lshrrev_b32 v189, 2, v2
        v_mul_u32_u24 v189, 64, v189
        v_add_u32 v189, s19, v189
        // this lane's half of every group: sixty-four bytes a half, after the scales
        v_lshlrev_b32 v191, 6, v4
        // row tile 0: sixteen rows past the last
        v_add_u32 v190, v188, v3
        v_lshrrev_b32 v194, s25, v190
        v_mul_lo_u32 v176, s18, v194
        v_and_b32 v194, s27, v190
        v_mul_u32_u24 v194, 136, v194
        v_add_u32 v176, v194, v176
        v_add_u32 v177, v191, v176
        // row tile 1: sixteen rows past the last
        v_add_u32 v190, v188, v3
        v_add_u32 v190, 16, v190
        v_lshrrev_b32 v194, s25, v190
        v_mul_lo_u32 v178, s18, v194
        v_and_b32 v194, s27, v190
        v_mul_u32_u24 v194, 136, v194
        v_add_u32 v178, v194, v178
        v_add_u32 v179, v191, v178
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v192, 4, v1
        v_lshrrev_b32 v193, 4, v189
        v_add_u32 v190, 0, v193
        v_mul_lo_u32 v180, s20, v190
        v_add_u32 v180, v192, v180
        v_add_u32 v184, 0x1000, v180
        v_add_u32 v190, 1, v193
        v_mul_lo_u32 v181, s20, v190
        v_add_u32 v181, v192, v181
        v_add_u32 v185, 0x1000, v181
        v_add_u32 v190, 2, v193
        v_mul_lo_u32 v182, s20, v190
        v_add_u32 v182, v192, v182
        v_add_u32 v186, 0x1000, v182
        v_add_u32 v190, 3, v193
        v_mul_lo_u32 v183, s20, v190
        v_add_u32 v183, v192, v183
        v_add_u32 v187, 0x1000, v183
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
        s_mov_b32 s21, 0
.Lsuperblock:
        // a piece ends at this step (SPLIT_ARGUMENT): it joins the levels its number
        // carries through and is kept at the first free one, and the next starts from zero
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s21, s52
        s_cbranch_scc0 .Lstep_body
        s_bitcmp1_b32 s51, 0
        s_cbranch_scc1 .Lcut_carry0
        v_lshlrev_b32 v192, 3, v4
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[96:99], s[4:5]
        global_store_dwordx4 v190, v[100:103], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[104:107], s[4:5]
        global_store_dwordx4 v190, v[108:111], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[112:115], s[4:5]
        global_store_dwordx4 v190, v[116:119], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[120:123], s[4:5]
        global_store_dwordx4 v190, v[124:127], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[128:131], s[4:5]
        global_store_dwordx4 v190, v[132:135], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[136:139], s[4:5]
        global_store_dwordx4 v190, v[140:143], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[144:147], s[4:5]
        global_store_dwordx4 v190, v[148:151], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[152:155], s[4:5]
        global_store_dwordx4 v190, v[156:159], s[4:5] offset:16
        s_branch .Lcut_kept
.Lcut_carry0:
        v_lshlrev_b32 v192, 3, v4
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[32:35], v190, s[4:5]
        global_load_dwordx4 v[36:39], v190, s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[40:43], v190, s[4:5]
        global_load_dwordx4 v[44:47], v190, s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[48:51], v190, s[4:5]
        global_load_dwordx4 v[52:55], v190, s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[56:59], v190, s[4:5]
        global_load_dwordx4 v[60:63], v190, s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[64:67], v190, s[4:5]
        global_load_dwordx4 v[68:71], v190, s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[72:75], v190, s[4:5]
        global_load_dwordx4 v[76:79], v190, s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[80:83], v190, s[4:5]
        global_load_dwordx4 v[84:87], v190, s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[88:91], v190, s[4:5]
        global_load_dwordx4 v[92:95], v190, s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v96, v32, v96
        v_add_f32 v97, v33, v97
        v_add_f32 v98, v34, v98
        v_add_f32 v99, v35, v99
        v_add_f32 v100, v36, v100
        v_add_f32 v101, v37, v101
        v_add_f32 v102, v38, v102
        v_add_f32 v103, v39, v103
        v_add_f32 v104, v40, v104
        v_add_f32 v105, v41, v105
        v_add_f32 v106, v42, v106
        v_add_f32 v107, v43, v107
        v_add_f32 v108, v44, v108
        v_add_f32 v109, v45, v109
        v_add_f32 v110, v46, v110
        v_add_f32 v111, v47, v111
        v_add_f32 v112, v48, v112
        v_add_f32 v113, v49, v113
        v_add_f32 v114, v50, v114
        v_add_f32 v115, v51, v115
        v_add_f32 v116, v52, v116
        v_add_f32 v117, v53, v117
        v_add_f32 v118, v54, v118
        v_add_f32 v119, v55, v119
        v_add_f32 v120, v56, v120
        v_add_f32 v121, v57, v121
        v_add_f32 v122, v58, v122
        v_add_f32 v123, v59, v123
        v_add_f32 v124, v60, v124
        v_add_f32 v125, v61, v125
        v_add_f32 v126, v62, v126
        v_add_f32 v127, v63, v127
        v_add_f32 v128, v64, v128
        v_add_f32 v129, v65, v129
        v_add_f32 v130, v66, v130
        v_add_f32 v131, v67, v131
        v_add_f32 v132, v68, v132
        v_add_f32 v133, v69, v133
        v_add_f32 v134, v70, v134
        v_add_f32 v135, v71, v135
        v_add_f32 v136, v72, v136
        v_add_f32 v137, v73, v137
        v_add_f32 v138, v74, v138
        v_add_f32 v139, v75, v139
        v_add_f32 v140, v76, v140
        v_add_f32 v141, v77, v141
        v_add_f32 v142, v78, v142
        v_add_f32 v143, v79, v143
        v_add_f32 v144, v80, v144
        v_add_f32 v145, v81, v145
        v_add_f32 v146, v82, v146
        v_add_f32 v147, v83, v147
        v_add_f32 v148, v84, v148
        v_add_f32 v149, v85, v149
        v_add_f32 v150, v86, v150
        v_add_f32 v151, v87, v151
        v_add_f32 v152, v88, v152
        v_add_f32 v153, v89, v153
        v_add_f32 v154, v90, v154
        v_add_f32 v155, v91, v155
        v_add_f32 v156, v92, v156
        v_add_f32 v157, v93, v157
        v_add_f32 v158, v94, v158
        v_add_f32 v159, v95, v159
        s_bitcmp1_b32 s51, 1
        s_cbranch_scc1 .Lcut_carry1
        v_lshlrev_b32 v192, 3, v4
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[96:99], s[56:57]
        global_store_dwordx4 v190, v[100:103], s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[104:107], s[56:57]
        global_store_dwordx4 v190, v[108:111], s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[112:115], s[56:57]
        global_store_dwordx4 v190, v[116:119], s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[120:123], s[56:57]
        global_store_dwordx4 v190, v[124:127], s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[128:131], s[56:57]
        global_store_dwordx4 v190, v[132:135], s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[136:139], s[56:57]
        global_store_dwordx4 v190, v[140:143], s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[144:147], s[56:57]
        global_store_dwordx4 v190, v[148:151], s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[152:155], s[56:57]
        global_store_dwordx4 v190, v[156:159], s[56:57] offset:16
        s_branch .Lcut_kept
.Lcut_carry1:
        v_lshlrev_b32 v192, 3, v4
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[32:35], v190, s[56:57]
        global_load_dwordx4 v[36:39], v190, s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[40:43], v190, s[56:57]
        global_load_dwordx4 v[44:47], v190, s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[48:51], v190, s[56:57]
        global_load_dwordx4 v[52:55], v190, s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[56:59], v190, s[56:57]
        global_load_dwordx4 v[60:63], v190, s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[64:67], v190, s[56:57]
        global_load_dwordx4 v[68:71], v190, s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[72:75], v190, s[56:57]
        global_load_dwordx4 v[76:79], v190, s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[80:83], v190, s[56:57]
        global_load_dwordx4 v[84:87], v190, s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[88:91], v190, s[56:57]
        global_load_dwordx4 v[92:95], v190, s[56:57] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v96, v32, v96
        v_add_f32 v97, v33, v97
        v_add_f32 v98, v34, v98
        v_add_f32 v99, v35, v99
        v_add_f32 v100, v36, v100
        v_add_f32 v101, v37, v101
        v_add_f32 v102, v38, v102
        v_add_f32 v103, v39, v103
        v_add_f32 v104, v40, v104
        v_add_f32 v105, v41, v105
        v_add_f32 v106, v42, v106
        v_add_f32 v107, v43, v107
        v_add_f32 v108, v44, v108
        v_add_f32 v109, v45, v109
        v_add_f32 v110, v46, v110
        v_add_f32 v111, v47, v111
        v_add_f32 v112, v48, v112
        v_add_f32 v113, v49, v113
        v_add_f32 v114, v50, v114
        v_add_f32 v115, v51, v115
        v_add_f32 v116, v52, v116
        v_add_f32 v117, v53, v117
        v_add_f32 v118, v54, v118
        v_add_f32 v119, v55, v119
        v_add_f32 v120, v56, v120
        v_add_f32 v121, v57, v121
        v_add_f32 v122, v58, v122
        v_add_f32 v123, v59, v123
        v_add_f32 v124, v60, v124
        v_add_f32 v125, v61, v125
        v_add_f32 v126, v62, v126
        v_add_f32 v127, v63, v127
        v_add_f32 v128, v64, v128
        v_add_f32 v129, v65, v129
        v_add_f32 v130, v66, v130
        v_add_f32 v131, v67, v131
        v_add_f32 v132, v68, v132
        v_add_f32 v133, v69, v133
        v_add_f32 v134, v70, v134
        v_add_f32 v135, v71, v135
        v_add_f32 v136, v72, v136
        v_add_f32 v137, v73, v137
        v_add_f32 v138, v74, v138
        v_add_f32 v139, v75, v139
        v_add_f32 v140, v76, v140
        v_add_f32 v141, v77, v141
        v_add_f32 v142, v78, v142
        v_add_f32 v143, v79, v143
        v_add_f32 v144, v80, v144
        v_add_f32 v145, v81, v145
        v_add_f32 v146, v82, v146
        v_add_f32 v147, v83, v147
        v_add_f32 v148, v84, v148
        v_add_f32 v149, v85, v149
        v_add_f32 v150, v86, v150
        v_add_f32 v151, v87, v151
        v_add_f32 v152, v88, v152
        v_add_f32 v153, v89, v153
        v_add_f32 v154, v90, v154
        v_add_f32 v155, v91, v155
        v_add_f32 v156, v92, v156
        v_add_f32 v157, v93, v157
        v_add_f32 v158, v94, v158
        v_add_f32 v159, v95, v159
        v_lshlrev_b32 v192, 3, v4
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[96:99], s[58:59]
        global_store_dwordx4 v190, v[100:103], s[58:59] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[104:107], s[58:59]
        global_store_dwordx4 v190, v[108:111], s[58:59] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[112:115], s[58:59]
        global_store_dwordx4 v190, v[116:119], s[58:59] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[120:123], s[58:59]
        global_store_dwordx4 v190, v[124:127], s[58:59] offset:16
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[128:131], s[58:59]
        global_store_dwordx4 v190, v[132:135], s[58:59] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[136:139], s[58:59]
        global_store_dwordx4 v190, v[140:143], s[58:59] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[144:147], s[58:59]
        global_store_dwordx4 v190, v[148:151], s[58:59] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[152:155], s[58:59]
        global_store_dwordx4 v190, v[156:159], s[58:59] offset:16
.Lcut_kept:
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
        s_add_u32 s51, s51, 1
        s_lshr_b32 s53, s49, s51
        s_and_b32 s53, 1, s53
        s_add_u32 s52, s52, s48
        s_add_u32 s52, s52, s53
.Lstep_body:
        // the eight E8M0 block scales of this lane's row, issued with the codes and the
        // first activations so that one wait covers all of them
        global_load_dwordx2 v[190:191], v176, s[6:7]
        global_load_dwordx2 v[192:193], v178, s[6:7]
        // two half blocks of eight groups
        global_load_dwordx4 v[8:11], v177, s[6:7] offset:8
        global_load_dwordx4 v[12:15], v177, s[6:7] offset:24
        global_load_dwordx4 v[16:19], v179, s[6:7] offset:8
        global_load_dwordx4 v[20:23], v179, s[6:7] offset:24
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[32:35], v180, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v181, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v182, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v183, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v180, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v181, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v182, s[8:9] offset:512
        global_load_dwordx4 v[60:63], v183, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v180, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v181, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v182, s[8:9] offset:1024
        global_load_dwordx4 v[76:79], v183, s[8:9] offset:1024
        global_load_dwordx4 v[80:83], v180, s[8:9] offset:1536
        global_load_dwordx4 v[84:87], v181, s[8:9] offset:1536
        global_load_dwordx4 v[88:91], v182, s[8:9] offset:1536
        global_load_dwordx4 v[92:95], v183, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // byte e of a scale is the single e << 23, then times 2^14
        v_bfe_u32 v160, v190, 0, 8
        v_lshlrev_b32 v160, 23, v160
        v_mul_f32 v160, s24, v160
        v_bfe_u32 v161, v190, 8, 8
        v_lshlrev_b32 v161, 23, v161
        v_mul_f32 v161, s24, v161
        v_bfe_u32 v162, v190, 16, 8
        v_lshlrev_b32 v162, 23, v162
        v_mul_f32 v162, s24, v162
        v_bfe_u32 v163, v190, 24, 8
        v_lshlrev_b32 v163, 23, v163
        v_mul_f32 v163, s24, v163
        v_bfe_u32 v164, v191, 0, 8
        v_lshlrev_b32 v164, 23, v164
        v_mul_f32 v164, s24, v164
        v_bfe_u32 v165, v191, 8, 8
        v_lshlrev_b32 v165, 23, v165
        v_mul_f32 v165, s24, v165
        v_bfe_u32 v166, v191, 16, 8
        v_lshlrev_b32 v166, 23, v166
        v_mul_f32 v166, s24, v166
        v_bfe_u32 v167, v191, 24, 8
        v_lshlrev_b32 v167, 23, v167
        v_mul_f32 v167, s24, v167
        v_bfe_u32 v168, v192, 0, 8
        v_lshlrev_b32 v168, 23, v168
        v_mul_f32 v168, s24, v168
        v_bfe_u32 v169, v192, 8, 8
        v_lshlrev_b32 v169, 23, v169
        v_mul_f32 v169, s24, v169
        v_bfe_u32 v170, v192, 16, 8
        v_lshlrev_b32 v170, 23, v170
        v_mul_f32 v170, s24, v170
        v_bfe_u32 v171, v192, 24, 8
        v_lshlrev_b32 v171, 23, v171
        v_mul_f32 v171, s24, v171
        v_bfe_u32 v172, v193, 0, 8
        v_lshlrev_b32 v172, 23, v172
        v_mul_f32 v172, s24, v172
        v_bfe_u32 v173, v193, 8, 8
        v_lshlrev_b32 v173, 23, v173
        v_mul_f32 v173, s24, v173
        v_bfe_u32 v174, v193, 16, 8
        v_lshlrev_b32 v174, 23, v174
        v_mul_f32 v174, s24, v174
        v_bfe_u32 v175, v193, 24, 8
        v_lshlrev_b32 v175, 23, v175
        v_mul_f32 v175, s24, v175
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v8
        v_lshlrev_b32 v196, 1, v8
        v_lshlrev_b32 v198, 5, v8
        v_lshrrev_b32 v200, 3, v8
        v_lshlrev_b32 v195, 12, v8
        v_lshlrev_b32 v197, 4, v8
        v_lshlrev_b32 v199, 8, v8
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v8
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v160
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v16
        v_lshlrev_b32 v196, 1, v16
        v_lshlrev_b32 v198, 5, v16
        v_lshrrev_b32 v200, 3, v16
        v_lshlrev_b32 v195, 12, v16
        v_lshlrev_b32 v197, 4, v16
        v_lshlrev_b32 v199, 8, v16
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v16
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v168
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[32:35], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[36:39], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[40:43], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[44:47], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[32:35], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[36:39], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[40:43], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[44:47], v[152:159]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v9
        v_lshlrev_b32 v196, 1, v9
        v_lshlrev_b32 v198, 5, v9
        v_lshrrev_b32 v200, 3, v9
        v_lshlrev_b32 v195, 12, v9
        v_lshlrev_b32 v197, 4, v9
        v_lshlrev_b32 v199, 8, v9
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v9
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v160
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v17
        v_lshlrev_b32 v196, 1, v17
        v_lshlrev_b32 v198, 5, v17
        v_lshrrev_b32 v200, 3, v17
        v_lshlrev_b32 v195, 12, v17
        v_lshlrev_b32 v197, 4, v17
        v_lshlrev_b32 v199, 8, v17
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v17
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v168
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[48:51], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[52:55], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[56:59], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[48:51], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[52:55], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[56:59], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[60:63], v[152:159]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v10
        v_lshlrev_b32 v196, 1, v10
        v_lshlrev_b32 v198, 5, v10
        v_lshrrev_b32 v200, 3, v10
        v_lshlrev_b32 v195, 12, v10
        v_lshlrev_b32 v197, 4, v10
        v_lshlrev_b32 v199, 8, v10
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v10
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v161
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v18
        v_lshlrev_b32 v196, 1, v18
        v_lshlrev_b32 v198, 5, v18
        v_lshrrev_b32 v200, 3, v18
        v_lshlrev_b32 v195, 12, v18
        v_lshlrev_b32 v197, 4, v18
        v_lshlrev_b32 v199, 8, v18
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v18
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v169
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[64:67], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[68:71], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[72:75], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[76:79], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[68:71], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[72:75], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[76:79], v[152:159]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v11
        v_lshlrev_b32 v196, 1, v11
        v_lshlrev_b32 v198, 5, v11
        v_lshrrev_b32 v200, 3, v11
        v_lshlrev_b32 v195, 12, v11
        v_lshlrev_b32 v197, 4, v11
        v_lshlrev_b32 v199, 8, v11
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v11
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v161
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v19
        v_lshlrev_b32 v196, 1, v19
        v_lshlrev_b32 v198, 5, v19
        v_lshrrev_b32 v200, 3, v19
        v_lshlrev_b32 v195, 12, v19
        v_lshlrev_b32 v197, 4, v19
        v_lshlrev_b32 v199, 8, v19
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v19
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v169
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[80:83], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[84:87], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[88:91], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[92:95], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[80:83], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[84:87], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[88:91], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[92:95], v[152:159]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[32:35], v180, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v181, s[8:9] offset:2048
        global_load_dwordx4 v[40:43], v182, s[8:9] offset:2048
        global_load_dwordx4 v[44:47], v183, s[8:9] offset:2048
        global_load_dwordx4 v[48:51], v180, s[8:9] offset:2560
        global_load_dwordx4 v[52:55], v181, s[8:9] offset:2560
        global_load_dwordx4 v[56:59], v182, s[8:9] offset:2560
        global_load_dwordx4 v[60:63], v183, s[8:9] offset:2560
        global_load_dwordx4 v[64:67], v180, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v181, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v182, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v183, s[8:9] offset:3072
        global_load_dwordx4 v[80:83], v180, s[8:9] offset:3584
        global_load_dwordx4 v[84:87], v181, s[8:9] offset:3584
        global_load_dwordx4 v[88:91], v182, s[8:9] offset:3584
        global_load_dwordx4 v[92:95], v183, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v12
        v_lshlrev_b32 v196, 1, v12
        v_lshlrev_b32 v198, 5, v12
        v_lshrrev_b32 v200, 3, v12
        v_lshlrev_b32 v195, 12, v12
        v_lshlrev_b32 v197, 4, v12
        v_lshlrev_b32 v199, 8, v12
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v12
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v162
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v20
        v_lshlrev_b32 v196, 1, v20
        v_lshlrev_b32 v198, 5, v20
        v_lshrrev_b32 v200, 3, v20
        v_lshlrev_b32 v195, 12, v20
        v_lshlrev_b32 v197, 4, v20
        v_lshlrev_b32 v199, 8, v20
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v20
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v170
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[32:35], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[36:39], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[40:43], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[44:47], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[32:35], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[36:39], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[40:43], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[44:47], v[152:159]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v13
        v_lshlrev_b32 v196, 1, v13
        v_lshlrev_b32 v198, 5, v13
        v_lshrrev_b32 v200, 3, v13
        v_lshlrev_b32 v195, 12, v13
        v_lshlrev_b32 v197, 4, v13
        v_lshlrev_b32 v199, 8, v13
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v13
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v162
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v21
        v_lshlrev_b32 v196, 1, v21
        v_lshlrev_b32 v198, 5, v21
        v_lshrrev_b32 v200, 3, v21
        v_lshlrev_b32 v195, 12, v21
        v_lshlrev_b32 v197, 4, v21
        v_lshlrev_b32 v199, 8, v21
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v21
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v170
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[48:51], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[52:55], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[56:59], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[48:51], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[52:55], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[56:59], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[60:63], v[152:159]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v14
        v_lshlrev_b32 v196, 1, v14
        v_lshlrev_b32 v198, 5, v14
        v_lshrrev_b32 v200, 3, v14
        v_lshlrev_b32 v195, 12, v14
        v_lshlrev_b32 v197, 4, v14
        v_lshlrev_b32 v199, 8, v14
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v14
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v163
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v22
        v_lshlrev_b32 v196, 1, v22
        v_lshlrev_b32 v198, 5, v22
        v_lshrrev_b32 v200, 3, v22
        v_lshlrev_b32 v195, 12, v22
        v_lshlrev_b32 v197, 4, v22
        v_lshlrev_b32 v199, 8, v22
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v22
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v171
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[64:67], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[68:71], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[72:75], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[76:79], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[68:71], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[72:75], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[76:79], v[152:159]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v15
        v_lshlrev_b32 v196, 1, v15
        v_lshlrev_b32 v198, 5, v15
        v_lshrrev_b32 v200, 3, v15
        v_lshlrev_b32 v195, 12, v15
        v_lshlrev_b32 v197, 4, v15
        v_lshlrev_b32 v199, 8, v15
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v15
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v163
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v23
        v_lshlrev_b32 v196, 1, v23
        v_lshlrev_b32 v198, 5, v23
        v_lshrrev_b32 v200, 3, v23
        v_lshlrev_b32 v195, 12, v23
        v_lshlrev_b32 v197, 4, v23
        v_lshlrev_b32 v199, 8, v23
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v23
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v171
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[80:83], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[84:87], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[88:91], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[92:95], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[80:83], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[84:87], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[88:91], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[92:95], v[152:159]
        global_load_dwordx4 v[8:11], v177, s[6:7] offset:40
        global_load_dwordx4 v[12:15], v177, s[6:7] offset:56
        global_load_dwordx4 v[16:19], v179, s[6:7] offset:40
        global_load_dwordx4 v[20:23], v179, s[6:7] offset:56
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[32:35], v184, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v185, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v186, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v187, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v184, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v185, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v186, s[8:9] offset:512
        global_load_dwordx4 v[60:63], v187, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v184, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v185, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v186, s[8:9] offset:1024
        global_load_dwordx4 v[76:79], v187, s[8:9] offset:1024
        global_load_dwordx4 v[80:83], v184, s[8:9] offset:1536
        global_load_dwordx4 v[84:87], v185, s[8:9] offset:1536
        global_load_dwordx4 v[88:91], v186, s[8:9] offset:1536
        global_load_dwordx4 v[92:95], v187, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v8
        v_lshlrev_b32 v196, 1, v8
        v_lshlrev_b32 v198, 5, v8
        v_lshrrev_b32 v200, 3, v8
        v_lshlrev_b32 v195, 12, v8
        v_lshlrev_b32 v197, 4, v8
        v_lshlrev_b32 v199, 8, v8
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v8
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v164
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v16
        v_lshlrev_b32 v196, 1, v16
        v_lshlrev_b32 v198, 5, v16
        v_lshrrev_b32 v200, 3, v16
        v_lshlrev_b32 v195, 12, v16
        v_lshlrev_b32 v197, 4, v16
        v_lshlrev_b32 v199, 8, v16
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v16
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v172
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[32:35], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[36:39], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[40:43], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[44:47], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[32:35], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[36:39], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[40:43], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[44:47], v[152:159]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v9
        v_lshlrev_b32 v196, 1, v9
        v_lshlrev_b32 v198, 5, v9
        v_lshrrev_b32 v200, 3, v9
        v_lshlrev_b32 v195, 12, v9
        v_lshlrev_b32 v197, 4, v9
        v_lshlrev_b32 v199, 8, v9
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v9
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v164
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v17
        v_lshlrev_b32 v196, 1, v17
        v_lshlrev_b32 v198, 5, v17
        v_lshrrev_b32 v200, 3, v17
        v_lshlrev_b32 v195, 12, v17
        v_lshlrev_b32 v197, 4, v17
        v_lshlrev_b32 v199, 8, v17
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v17
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v172
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[48:51], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[52:55], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[56:59], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[48:51], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[52:55], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[56:59], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[60:63], v[152:159]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v10
        v_lshlrev_b32 v196, 1, v10
        v_lshlrev_b32 v198, 5, v10
        v_lshrrev_b32 v200, 3, v10
        v_lshlrev_b32 v195, 12, v10
        v_lshlrev_b32 v197, 4, v10
        v_lshlrev_b32 v199, 8, v10
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v10
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v165
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v18
        v_lshlrev_b32 v196, 1, v18
        v_lshlrev_b32 v198, 5, v18
        v_lshrrev_b32 v200, 3, v18
        v_lshlrev_b32 v195, 12, v18
        v_lshlrev_b32 v197, 4, v18
        v_lshlrev_b32 v199, 8, v18
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v18
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v173
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[64:67], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[68:71], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[72:75], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[76:79], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[68:71], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[72:75], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[76:79], v[152:159]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v11
        v_lshlrev_b32 v196, 1, v11
        v_lshlrev_b32 v198, 5, v11
        v_lshrrev_b32 v200, 3, v11
        v_lshlrev_b32 v195, 12, v11
        v_lshlrev_b32 v197, 4, v11
        v_lshlrev_b32 v199, 8, v11
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v11
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v165
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v19
        v_lshlrev_b32 v196, 1, v19
        v_lshlrev_b32 v198, 5, v19
        v_lshrrev_b32 v200, 3, v19
        v_lshlrev_b32 v195, 12, v19
        v_lshlrev_b32 v197, 4, v19
        v_lshlrev_b32 v199, 8, v19
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v19
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v173
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[80:83], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[84:87], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[88:91], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[92:95], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[80:83], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[84:87], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[88:91], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[92:95], v[152:159]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[32:35], v184, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v185, s[8:9] offset:2048
        global_load_dwordx4 v[40:43], v186, s[8:9] offset:2048
        global_load_dwordx4 v[44:47], v187, s[8:9] offset:2048
        global_load_dwordx4 v[48:51], v184, s[8:9] offset:2560
        global_load_dwordx4 v[52:55], v185, s[8:9] offset:2560
        global_load_dwordx4 v[56:59], v186, s[8:9] offset:2560
        global_load_dwordx4 v[60:63], v187, s[8:9] offset:2560
        global_load_dwordx4 v[64:67], v184, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v185, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v186, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v187, s[8:9] offset:3072
        global_load_dwordx4 v[80:83], v184, s[8:9] offset:3584
        global_load_dwordx4 v[84:87], v185, s[8:9] offset:3584
        global_load_dwordx4 v[88:91], v186, s[8:9] offset:3584
        global_load_dwordx4 v[92:95], v187, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v12
        v_lshlrev_b32 v196, 1, v12
        v_lshlrev_b32 v198, 5, v12
        v_lshrrev_b32 v200, 3, v12
        v_lshlrev_b32 v195, 12, v12
        v_lshlrev_b32 v197, 4, v12
        v_lshlrev_b32 v199, 8, v12
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v12
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v166
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v20
        v_lshlrev_b32 v196, 1, v20
        v_lshlrev_b32 v198, 5, v20
        v_lshrrev_b32 v200, 3, v20
        v_lshlrev_b32 v195, 12, v20
        v_lshlrev_b32 v197, 4, v20
        v_lshlrev_b32 v199, 8, v20
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v20
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v174
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[32:35], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[36:39], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[40:43], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[44:47], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[32:35], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[36:39], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[40:43], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[44:47], v[152:159]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v13
        v_lshlrev_b32 v196, 1, v13
        v_lshlrev_b32 v198, 5, v13
        v_lshrrev_b32 v200, 3, v13
        v_lshlrev_b32 v195, 12, v13
        v_lshlrev_b32 v197, 4, v13
        v_lshlrev_b32 v199, 8, v13
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v13
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v166
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v21
        v_lshlrev_b32 v196, 1, v21
        v_lshlrev_b32 v198, 5, v21
        v_lshrrev_b32 v200, 3, v21
        v_lshlrev_b32 v195, 12, v21
        v_lshlrev_b32 v197, 4, v21
        v_lshlrev_b32 v199, 8, v21
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v21
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v174
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[48:51], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[52:55], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[56:59], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[48:51], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[52:55], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[56:59], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[60:63], v[152:159]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v14
        v_lshlrev_b32 v196, 1, v14
        v_lshlrev_b32 v198, 5, v14
        v_lshrrev_b32 v200, 3, v14
        v_lshlrev_b32 v195, 12, v14
        v_lshlrev_b32 v197, 4, v14
        v_lshlrev_b32 v199, 8, v14
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v14
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v167
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v22
        v_lshlrev_b32 v196, 1, v22
        v_lshlrev_b32 v198, 5, v22
        v_lshrrev_b32 v200, 3, v22
        v_lshlrev_b32 v195, 12, v22
        v_lshlrev_b32 v197, 4, v22
        v_lshlrev_b32 v199, 8, v22
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v22
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v175
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[64:67], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[68:71], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[72:75], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[76:79], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[68:71], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[72:75], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[76:79], v[152:159]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v15
        v_lshlrev_b32 v196, 1, v15
        v_lshlrev_b32 v198, 5, v15
        v_lshrrev_b32 v200, 3, v15
        v_lshlrev_b32 v195, 12, v15
        v_lshlrev_b32 v197, 4, v15
        v_lshlrev_b32 v199, 8, v15
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v15
        v_and_or_b32 v24, v194, s22, v195
        v_and_or_b32 v25, v196, s22, v197
        v_and_or_b32 v26, v198, s22, v199
        v_and_or_b32 v27, v200, s22, v201
        v_cvt_f16_f32 v202, v167
        v_pk_mul_f16 v24, v24, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v202 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v194, 9, v23
        v_lshlrev_b32 v196, 1, v23
        v_lshlrev_b32 v198, 5, v23
        v_lshrrev_b32 v200, 3, v23
        v_lshlrev_b32 v195, 12, v23
        v_lshlrev_b32 v197, 4, v23
        v_lshlrev_b32 v199, 8, v23
        v_and_b32 v195, s23, v195
        v_and_b32 v197, s23, v197
        v_and_b32 v199, s23, v199
        v_and_b32 v201, s23, v23
        v_and_or_b32 v28, v194, s22, v195
        v_and_or_b32 v29, v196, s22, v197
        v_and_or_b32 v30, v198, s22, v199
        v_and_or_b32 v31, v200, s22, v201
        v_cvt_f16_f32 v202, v175
        v_pk_mul_f16 v28, v28, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[80:83], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[84:87], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[88:91], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[92:95], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[28:31], v[80:83], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[28:31], v[84:87], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[28:31], v[88:91], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[28:31], v[92:95], v[152:159]
        v_add_u32 v176, s26, v176
        v_add_u32 v177, s26, v177
        v_add_u32 v178, s26, v178
        v_add_u32 v179, s26, v179
        v_add_u32 v180, 8192, v180
        v_add_u32 v184, 8192, v184
        v_add_u32 v181, 8192, v181
        v_add_u32 v185, 8192, v185
        v_add_u32 v182, 8192, v182
        v_add_u32 v186, 8192, v186
        v_add_u32 v183, 8192, v183
        v_add_u32 v187, 8192, v187
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // a cut sum is the last piece added to every level it carries through
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lwhole
        v_lshlrev_b32 v192, 3, v4
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[32:35], v190, s[4:5]
        global_load_dwordx4 v[36:39], v190, s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[40:43], v190, s[4:5]
        global_load_dwordx4 v[44:47], v190, s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[48:51], v190, s[4:5]
        global_load_dwordx4 v[52:55], v190, s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[56:59], v190, s[4:5]
        global_load_dwordx4 v[60:63], v190, s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[64:67], v190, s[4:5]
        global_load_dwordx4 v[68:71], v190, s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[72:75], v190, s[4:5]
        global_load_dwordx4 v[76:79], v190, s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[80:83], v190, s[4:5]
        global_load_dwordx4 v[84:87], v190, s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[88:91], v190, s[4:5]
        global_load_dwordx4 v[92:95], v190, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v96, v32, v96
        v_add_f32 v97, v33, v97
        v_add_f32 v98, v34, v98
        v_add_f32 v99, v35, v99
        v_add_f32 v100, v36, v100
        v_add_f32 v101, v37, v101
        v_add_f32 v102, v38, v102
        v_add_f32 v103, v39, v103
        v_add_f32 v104, v40, v104
        v_add_f32 v105, v41, v105
        v_add_f32 v106, v42, v106
        v_add_f32 v107, v43, v107
        v_add_f32 v108, v44, v108
        v_add_f32 v109, v45, v109
        v_add_f32 v110, v46, v110
        v_add_f32 v111, v47, v111
        v_add_f32 v112, v48, v112
        v_add_f32 v113, v49, v113
        v_add_f32 v114, v50, v114
        v_add_f32 v115, v51, v115
        v_add_f32 v116, v52, v116
        v_add_f32 v117, v53, v117
        v_add_f32 v118, v54, v118
        v_add_f32 v119, v55, v119
        v_add_f32 v120, v56, v120
        v_add_f32 v121, v57, v121
        v_add_f32 v122, v58, v122
        v_add_f32 v123, v59, v123
        v_add_f32 v124, v60, v124
        v_add_f32 v125, v61, v125
        v_add_f32 v126, v62, v126
        v_add_f32 v127, v63, v127
        v_add_f32 v128, v64, v128
        v_add_f32 v129, v65, v129
        v_add_f32 v130, v66, v130
        v_add_f32 v131, v67, v131
        v_add_f32 v132, v68, v132
        v_add_f32 v133, v69, v133
        v_add_f32 v134, v70, v134
        v_add_f32 v135, v71, v135
        v_add_f32 v136, v72, v136
        v_add_f32 v137, v73, v137
        v_add_f32 v138, v74, v138
        v_add_f32 v139, v75, v139
        v_add_f32 v140, v76, v140
        v_add_f32 v141, v77, v141
        v_add_f32 v142, v78, v142
        v_add_f32 v143, v79, v143
        v_add_f32 v144, v80, v144
        v_add_f32 v145, v81, v145
        v_add_f32 v146, v82, v146
        v_add_f32 v147, v83, v147
        v_add_f32 v148, v84, v148
        v_add_f32 v149, v85, v149
        v_add_f32 v150, v86, v150
        v_add_f32 v151, v87, v151
        v_add_f32 v152, v88, v152
        v_add_f32 v153, v89, v153
        v_add_f32 v154, v90, v154
        v_add_f32 v155, v91, v155
        v_add_f32 v156, v92, v156
        v_add_f32 v157, v93, v157
        v_add_f32 v158, v94, v158
        v_add_f32 v159, v95, v159
        s_cmp_lt_u32 s50, 2
        s_cbranch_scc1 .Lwhole
        v_lshlrev_b32 v192, 3, v4
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[32:35], v190, s[56:57]
        global_load_dwordx4 v[36:39], v190, s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[40:43], v190, s[56:57]
        global_load_dwordx4 v[44:47], v190, s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[48:51], v190, s[56:57]
        global_load_dwordx4 v[52:55], v190, s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[56:59], v190, s[56:57]
        global_load_dwordx4 v[60:63], v190, s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[64:67], v190, s[56:57]
        global_load_dwordx4 v[68:71], v190, s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[72:75], v190, s[56:57]
        global_load_dwordx4 v[76:79], v190, s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[80:83], v190, s[56:57]
        global_load_dwordx4 v[84:87], v190, s[56:57] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[88:91], v190, s[56:57]
        global_load_dwordx4 v[92:95], v190, s[56:57] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v96, v32, v96
        v_add_f32 v97, v33, v97
        v_add_f32 v98, v34, v98
        v_add_f32 v99, v35, v99
        v_add_f32 v100, v36, v100
        v_add_f32 v101, v37, v101
        v_add_f32 v102, v38, v102
        v_add_f32 v103, v39, v103
        v_add_f32 v104, v40, v104
        v_add_f32 v105, v41, v105
        v_add_f32 v106, v42, v106
        v_add_f32 v107, v43, v107
        v_add_f32 v108, v44, v108
        v_add_f32 v109, v45, v109
        v_add_f32 v110, v46, v110
        v_add_f32 v111, v47, v111
        v_add_f32 v112, v48, v112
        v_add_f32 v113, v49, v113
        v_add_f32 v114, v50, v114
        v_add_f32 v115, v51, v115
        v_add_f32 v116, v52, v116
        v_add_f32 v117, v53, v117
        v_add_f32 v118, v54, v118
        v_add_f32 v119, v55, v119
        v_add_f32 v120, v56, v120
        v_add_f32 v121, v57, v121
        v_add_f32 v122, v58, v122
        v_add_f32 v123, v59, v123
        v_add_f32 v124, v60, v124
        v_add_f32 v125, v61, v125
        v_add_f32 v126, v62, v126
        v_add_f32 v127, v63, v127
        v_add_f32 v128, v64, v128
        v_add_f32 v129, v65, v129
        v_add_f32 v130, v66, v130
        v_add_f32 v131, v67, v131
        v_add_f32 v132, v68, v132
        v_add_f32 v133, v69, v133
        v_add_f32 v134, v70, v134
        v_add_f32 v135, v71, v135
        v_add_f32 v136, v72, v136
        v_add_f32 v137, v73, v137
        v_add_f32 v138, v74, v138
        v_add_f32 v139, v75, v139
        v_add_f32 v140, v76, v140
        v_add_f32 v141, v77, v141
        v_add_f32 v142, v78, v142
        v_add_f32 v143, v79, v143
        v_add_f32 v144, v80, v144
        v_add_f32 v145, v81, v145
        v_add_f32 v146, v82, v146
        v_add_f32 v147, v83, v147
        v_add_f32 v148, v84, v148
        v_add_f32 v149, v85, v149
        v_add_f32 v150, v86, v150
        v_add_f32 v151, v87, v151
        v_add_f32 v152, v88, v152
        v_add_f32 v153, v89, v153
        v_add_f32 v154, v90, v154
        v_add_f32 v155, v91, v155
        v_add_f32 v156, v92, v156
        v_add_f32 v157, v93, v157
        v_add_f32 v158, v94, v158
        v_add_f32 v159, v95, v159
        s_cmp_lt_u32 s50, 3
        s_cbranch_scc1 .Lwhole
        v_lshlrev_b32 v192, 3, v4
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[32:35], v190, s[58:59]
        global_load_dwordx4 v[36:39], v190, s[58:59] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[40:43], v190, s[58:59]
        global_load_dwordx4 v[44:47], v190, s[58:59] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[48:51], v190, s[58:59]
        global_load_dwordx4 v[52:55], v190, s[58:59] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[56:59], v190, s[58:59]
        global_load_dwordx4 v[60:63], v190, s[58:59] offset:16
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[64:67], v190, s[58:59]
        global_load_dwordx4 v[68:71], v190, s[58:59] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[72:75], v190, s[58:59]
        global_load_dwordx4 v[76:79], v190, s[58:59] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[80:83], v190, s[58:59]
        global_load_dwordx4 v[84:87], v190, s[58:59] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_load_dwordx4 v[88:91], v190, s[58:59]
        global_load_dwordx4 v[92:95], v190, s[58:59] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v96, v32, v96
        v_add_f32 v97, v33, v97
        v_add_f32 v98, v34, v98
        v_add_f32 v99, v35, v99
        v_add_f32 v100, v36, v100
        v_add_f32 v101, v37, v101
        v_add_f32 v102, v38, v102
        v_add_f32 v103, v39, v103
        v_add_f32 v104, v40, v104
        v_add_f32 v105, v41, v105
        v_add_f32 v106, v42, v106
        v_add_f32 v107, v43, v107
        v_add_f32 v108, v44, v108
        v_add_f32 v109, v45, v109
        v_add_f32 v110, v46, v110
        v_add_f32 v111, v47, v111
        v_add_f32 v112, v48, v112
        v_add_f32 v113, v49, v113
        v_add_f32 v114, v50, v114
        v_add_f32 v115, v51, v115
        v_add_f32 v116, v52, v116
        v_add_f32 v117, v53, v117
        v_add_f32 v118, v54, v118
        v_add_f32 v119, v55, v119
        v_add_f32 v120, v56, v120
        v_add_f32 v121, v57, v121
        v_add_f32 v122, v58, v122
        v_add_f32 v123, v59, v123
        v_add_f32 v124, v60, v124
        v_add_f32 v125, v61, v125
        v_add_f32 v126, v62, v126
        v_add_f32 v127, v63, v127
        v_add_f32 v128, v64, v128
        v_add_f32 v129, v65, v129
        v_add_f32 v130, v66, v130
        v_add_f32 v131, v67, v131
        v_add_f32 v132, v68, v132
        v_add_f32 v133, v69, v133
        v_add_f32 v134, v70, v134
        v_add_f32 v135, v71, v135
        v_add_f32 v136, v72, v136
        v_add_f32 v137, v73, v137
        v_add_f32 v138, v74, v138
        v_add_f32 v139, v75, v139
        v_add_f32 v140, v76, v140
        v_add_f32 v141, v77, v141
        v_add_f32 v142, v78, v142
        v_add_f32 v143, v79, v143
        v_add_f32 v144, v80, v144
        v_add_f32 v145, v81, v145
        v_add_f32 v146, v82, v146
        v_add_f32 v147, v83, v147
        v_add_f32 v148, v84, v148
        v_add_f32 v149, v85, v149
        v_add_f32 v150, v86, v150
        v_add_f32 v151, v87, v151
        v_add_f32 v152, v88, v152
        v_add_f32 v153, v89, v153
        v_add_f32 v154, v90, v154
        v_add_f32 v155, v91, v155
        v_add_f32 v156, v92, v156
        v_add_f32 v157, v93, v157
        v_add_f32 v158, v94, v158
        v_add_f32 v159, v95, v159
.Lwhole:
        // the result, token major
        v_lshlrev_b32 v192, 3, v4
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[96:99], s[4:5]
        global_store_dwordx4 v190, v[100:103], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[104:107], s[4:5]
        global_store_dwordx4 v190, v[108:111], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[112:115], s[4:5]
        global_store_dwordx4 v190, v[116:119], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[120:123], s[4:5]
        global_store_dwordx4 v190, v[124:127], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[128:131], s[4:5]
        global_store_dwordx4 v190, v[132:135], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[136:139], s[4:5]
        global_store_dwordx4 v190, v[140:143], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[144:147], s[4:5]
        global_store_dwordx4 v190, v[148:151], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 48, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[152:155], s[4:5]
        global_store_dwordx4 v190, v[156:159], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
