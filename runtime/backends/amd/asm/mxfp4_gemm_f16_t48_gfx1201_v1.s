// =============================================================================
// File: mxfp4_gemm_f16_t48_gfx1201_v1.s
// Description: gfx1201 MXFP4 matrix product on half-precision WMMA, two row tiles a wave so each activation tile read serves two matrix instructions. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E8M0 block scale becomes 2^(e-127) by one shift, is multiplied by 2^14 and applied by one packed multiply, so a single accumulator carries the contraction (two, added at the end, when the host cuts the row's sum).
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mxfp4_gemm_f16_t48_gfx1201_v1.s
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
        v_and_b32 v168, 3, v2
        v_mul_u32_u24 v166, 32, v168
        v_add_u32 v166, s17, v166
        v_lshrrev_b32 v167, 2, v2
        v_mul_u32_u24 v167, 48, v167
        v_add_u32 v167, s19, v167
        // this lane's half of every group: sixty-four bytes a half, after the scales
        v_lshlrev_b32 v169, 6, v4
        // row tile 0: sixteen rows past the last
        v_add_u32 v168, v166, v3
        v_lshrrev_b32 v172, s25, v168
        v_mul_lo_u32 v156, s18, v172
        v_and_b32 v172, s27, v168
        v_mul_u32_u24 v172, 136, v172
        v_add_u32 v156, v172, v156
        v_add_u32 v157, v169, v156
        // row tile 1: sixteen rows past the last
        v_add_u32 v168, v166, v3
        v_add_u32 v168, 16, v168
        v_lshrrev_b32 v172, s25, v168
        v_mul_lo_u32 v158, s18, v172
        v_and_b32 v172, s27, v168
        v_mul_u32_u24 v172, 136, v172
        v_add_u32 v158, v172, v158
        v_add_u32 v159, v169, v158
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v170, 4, v1
        v_lshrrev_b32 v171, 4, v167
        v_add_u32 v168, 0, v171
        v_mul_lo_u32 v160, s20, v168
        v_add_u32 v160, v170, v160
        v_add_u32 v163, 0x1000, v160
        v_add_u32 v168, 1, v171
        v_mul_lo_u32 v161, s20, v168
        v_add_u32 v161, v170, v161
        v_add_u32 v164, 0x1000, v161
        v_add_u32 v168, 2, v171
        v_mul_lo_u32 v162, s20, v168
        v_add_u32 v162, v170, v162
        v_add_u32 v165, 0x1000, v162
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
        s_mov_b32 s21, 0
.Lsuperblock:
        // a piece ends at this step (SPLIT_ARGUMENT): it joins the levels its number
        // carries through and is kept at the first free one, and the next starts from zero
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s21, s52
        s_cbranch_scc0 .Lstep_body
        s_bitcmp1_b32 s51, 0
        s_cbranch_scc1 .Lcut_carry0
        v_lshlrev_b32 v170, 3, v4
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[92:95], s[4:5]
        global_store_dwordx4 v168, v[96:99], s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[100:103], s[4:5]
        global_store_dwordx4 v168, v[104:107], s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[108:111], s[4:5]
        global_store_dwordx4 v168, v[112:115], s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[116:119], s[4:5]
        global_store_dwordx4 v168, v[120:123], s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[124:127], s[4:5]
        global_store_dwordx4 v168, v[128:131], s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[132:135], s[4:5]
        global_store_dwordx4 v168, v[136:139], s[4:5] offset:16
        s_branch .Lcut_kept
.Lcut_carry0:
        v_lshlrev_b32 v170, 3, v4
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[32:35], v168, s[4:5]
        global_load_dwordx4 v[36:39], v168, s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[40:43], v168, s[4:5]
        global_load_dwordx4 v[44:47], v168, s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[48:51], v168, s[4:5]
        global_load_dwordx4 v[52:55], v168, s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[56:59], v168, s[4:5]
        global_load_dwordx4 v[60:63], v168, s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[64:67], v168, s[4:5]
        global_load_dwordx4 v[68:71], v168, s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[72:75], v168, s[4:5]
        global_load_dwordx4 v[76:79], v168, s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v92, v32, v92
        v_add_f32 v93, v33, v93
        v_add_f32 v94, v34, v94
        v_add_f32 v95, v35, v95
        v_add_f32 v96, v36, v96
        v_add_f32 v97, v37, v97
        v_add_f32 v98, v38, v98
        v_add_f32 v99, v39, v99
        v_add_f32 v100, v40, v100
        v_add_f32 v101, v41, v101
        v_add_f32 v102, v42, v102
        v_add_f32 v103, v43, v103
        v_add_f32 v104, v44, v104
        v_add_f32 v105, v45, v105
        v_add_f32 v106, v46, v106
        v_add_f32 v107, v47, v107
        v_add_f32 v108, v48, v108
        v_add_f32 v109, v49, v109
        v_add_f32 v110, v50, v110
        v_add_f32 v111, v51, v111
        v_add_f32 v112, v52, v112
        v_add_f32 v113, v53, v113
        v_add_f32 v114, v54, v114
        v_add_f32 v115, v55, v115
        v_add_f32 v116, v56, v116
        v_add_f32 v117, v57, v117
        v_add_f32 v118, v58, v118
        v_add_f32 v119, v59, v119
        v_add_f32 v120, v60, v120
        v_add_f32 v121, v61, v121
        v_add_f32 v122, v62, v122
        v_add_f32 v123, v63, v123
        v_add_f32 v124, v64, v124
        v_add_f32 v125, v65, v125
        v_add_f32 v126, v66, v126
        v_add_f32 v127, v67, v127
        v_add_f32 v128, v68, v128
        v_add_f32 v129, v69, v129
        v_add_f32 v130, v70, v130
        v_add_f32 v131, v71, v131
        v_add_f32 v132, v72, v132
        v_add_f32 v133, v73, v133
        v_add_f32 v134, v74, v134
        v_add_f32 v135, v75, v135
        v_add_f32 v136, v76, v136
        v_add_f32 v137, v77, v137
        v_add_f32 v138, v78, v138
        v_add_f32 v139, v79, v139
        s_bitcmp1_b32 s51, 1
        s_cbranch_scc1 .Lcut_carry1
        v_lshlrev_b32 v170, 3, v4
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[92:95], s[56:57]
        global_store_dwordx4 v168, v[96:99], s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[100:103], s[56:57]
        global_store_dwordx4 v168, v[104:107], s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[108:111], s[56:57]
        global_store_dwordx4 v168, v[112:115], s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[116:119], s[56:57]
        global_store_dwordx4 v168, v[120:123], s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[124:127], s[56:57]
        global_store_dwordx4 v168, v[128:131], s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[132:135], s[56:57]
        global_store_dwordx4 v168, v[136:139], s[56:57] offset:16
        s_branch .Lcut_kept
.Lcut_carry1:
        v_lshlrev_b32 v170, 3, v4
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[32:35], v168, s[56:57]
        global_load_dwordx4 v[36:39], v168, s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[40:43], v168, s[56:57]
        global_load_dwordx4 v[44:47], v168, s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[48:51], v168, s[56:57]
        global_load_dwordx4 v[52:55], v168, s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[56:59], v168, s[56:57]
        global_load_dwordx4 v[60:63], v168, s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[64:67], v168, s[56:57]
        global_load_dwordx4 v[68:71], v168, s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[72:75], v168, s[56:57]
        global_load_dwordx4 v[76:79], v168, s[56:57] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v92, v32, v92
        v_add_f32 v93, v33, v93
        v_add_f32 v94, v34, v94
        v_add_f32 v95, v35, v95
        v_add_f32 v96, v36, v96
        v_add_f32 v97, v37, v97
        v_add_f32 v98, v38, v98
        v_add_f32 v99, v39, v99
        v_add_f32 v100, v40, v100
        v_add_f32 v101, v41, v101
        v_add_f32 v102, v42, v102
        v_add_f32 v103, v43, v103
        v_add_f32 v104, v44, v104
        v_add_f32 v105, v45, v105
        v_add_f32 v106, v46, v106
        v_add_f32 v107, v47, v107
        v_add_f32 v108, v48, v108
        v_add_f32 v109, v49, v109
        v_add_f32 v110, v50, v110
        v_add_f32 v111, v51, v111
        v_add_f32 v112, v52, v112
        v_add_f32 v113, v53, v113
        v_add_f32 v114, v54, v114
        v_add_f32 v115, v55, v115
        v_add_f32 v116, v56, v116
        v_add_f32 v117, v57, v117
        v_add_f32 v118, v58, v118
        v_add_f32 v119, v59, v119
        v_add_f32 v120, v60, v120
        v_add_f32 v121, v61, v121
        v_add_f32 v122, v62, v122
        v_add_f32 v123, v63, v123
        v_add_f32 v124, v64, v124
        v_add_f32 v125, v65, v125
        v_add_f32 v126, v66, v126
        v_add_f32 v127, v67, v127
        v_add_f32 v128, v68, v128
        v_add_f32 v129, v69, v129
        v_add_f32 v130, v70, v130
        v_add_f32 v131, v71, v131
        v_add_f32 v132, v72, v132
        v_add_f32 v133, v73, v133
        v_add_f32 v134, v74, v134
        v_add_f32 v135, v75, v135
        v_add_f32 v136, v76, v136
        v_add_f32 v137, v77, v137
        v_add_f32 v138, v78, v138
        v_add_f32 v139, v79, v139
        v_lshlrev_b32 v170, 3, v4
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[92:95], s[58:59]
        global_store_dwordx4 v168, v[96:99], s[58:59] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[100:103], s[58:59]
        global_store_dwordx4 v168, v[104:107], s[58:59] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[108:111], s[58:59]
        global_store_dwordx4 v168, v[112:115], s[58:59] offset:16
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[116:119], s[58:59]
        global_store_dwordx4 v168, v[120:123], s[58:59] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[124:127], s[58:59]
        global_store_dwordx4 v168, v[128:131], s[58:59] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[132:135], s[58:59]
        global_store_dwordx4 v168, v[136:139], s[58:59] offset:16
.Lcut_kept:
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
        s_add_u32 s51, s51, 1
        s_lshr_b32 s53, s49, s51
        s_and_b32 s53, 1, s53
        s_add_u32 s52, s52, s48
        s_add_u32 s52, s52, s53
.Lstep_body:
        // the eight E8M0 block scales of this lane's row, issued with the codes and the
        // first activations so that one wait covers all of them
        global_load_dwordx2 v[168:169], v156, s[6:7]
        global_load_dwordx2 v[170:171], v158, s[6:7]
        // two half blocks of eight groups
        global_load_dwordx4 v[8:11], v157, s[6:7] offset:8
        global_load_dwordx4 v[12:15], v157, s[6:7] offset:24
        global_load_dwordx4 v[16:19], v159, s[6:7] offset:8
        global_load_dwordx4 v[20:23], v159, s[6:7] offset:24
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[32:35], v160, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v161, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v162, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v160, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v161, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v162, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v160, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v161, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v162, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v160, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v161, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v162, s[8:9] offset:1536
        global_load_dwordx4 v[80:83], v160, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v161, s[8:9] offset:2048
        global_load_dwordx4 v[88:91], v162, s[8:9] offset:2048
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // byte e of a scale is the single e << 23, then times 2^14
        v_bfe_u32 v140, v168, 0, 8
        v_lshlrev_b32 v140, 23, v140
        v_mul_f32 v140, s24, v140
        v_bfe_u32 v141, v168, 8, 8
        v_lshlrev_b32 v141, 23, v141
        v_mul_f32 v141, s24, v141
        v_bfe_u32 v142, v168, 16, 8
        v_lshlrev_b32 v142, 23, v142
        v_mul_f32 v142, s24, v142
        v_bfe_u32 v143, v168, 24, 8
        v_lshlrev_b32 v143, 23, v143
        v_mul_f32 v143, s24, v143
        v_bfe_u32 v144, v169, 0, 8
        v_lshlrev_b32 v144, 23, v144
        v_mul_f32 v144, s24, v144
        v_bfe_u32 v145, v169, 8, 8
        v_lshlrev_b32 v145, 23, v145
        v_mul_f32 v145, s24, v145
        v_bfe_u32 v146, v169, 16, 8
        v_lshlrev_b32 v146, 23, v146
        v_mul_f32 v146, s24, v146
        v_bfe_u32 v147, v169, 24, 8
        v_lshlrev_b32 v147, 23, v147
        v_mul_f32 v147, s24, v147
        v_bfe_u32 v148, v170, 0, 8
        v_lshlrev_b32 v148, 23, v148
        v_mul_f32 v148, s24, v148
        v_bfe_u32 v149, v170, 8, 8
        v_lshlrev_b32 v149, 23, v149
        v_mul_f32 v149, s24, v149
        v_bfe_u32 v150, v170, 16, 8
        v_lshlrev_b32 v150, 23, v150
        v_mul_f32 v150, s24, v150
        v_bfe_u32 v151, v170, 24, 8
        v_lshlrev_b32 v151, 23, v151
        v_mul_f32 v151, s24, v151
        v_bfe_u32 v152, v171, 0, 8
        v_lshlrev_b32 v152, 23, v152
        v_mul_f32 v152, s24, v152
        v_bfe_u32 v153, v171, 8, 8
        v_lshlrev_b32 v153, 23, v153
        v_mul_f32 v153, s24, v153
        v_bfe_u32 v154, v171, 16, 8
        v_lshlrev_b32 v154, 23, v154
        v_mul_f32 v154, s24, v154
        v_bfe_u32 v155, v171, 24, 8
        v_lshlrev_b32 v155, 23, v155
        v_mul_f32 v155, s24, v155
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v8
        v_lshlrev_b32 v174, 1, v8
        v_lshlrev_b32 v176, 5, v8
        v_lshrrev_b32 v178, 3, v8
        v_lshlrev_b32 v173, 12, v8
        v_lshlrev_b32 v175, 4, v8
        v_lshlrev_b32 v177, 8, v8
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v8
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v140
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v16
        v_lshlrev_b32 v174, 1, v16
        v_lshlrev_b32 v176, 5, v16
        v_lshrrev_b32 v178, 3, v16
        v_lshlrev_b32 v173, 12, v16
        v_lshlrev_b32 v175, 4, v16
        v_lshlrev_b32 v177, 8, v16
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v16
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v148
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[32:35], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[36:39], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[40:43], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[32:35], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[36:39], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[40:43], v[132:139]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v9
        v_lshlrev_b32 v174, 1, v9
        v_lshlrev_b32 v176, 5, v9
        v_lshrrev_b32 v178, 3, v9
        v_lshlrev_b32 v173, 12, v9
        v_lshlrev_b32 v175, 4, v9
        v_lshlrev_b32 v177, 8, v9
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v9
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v140
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v17
        v_lshlrev_b32 v174, 1, v17
        v_lshlrev_b32 v176, 5, v17
        v_lshrrev_b32 v178, 3, v17
        v_lshlrev_b32 v173, 12, v17
        v_lshlrev_b32 v175, 4, v17
        v_lshlrev_b32 v177, 8, v17
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v17
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v148
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[44:47], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[48:51], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[52:55], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[44:47], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[48:51], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[52:55], v[132:139]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v10
        v_lshlrev_b32 v174, 1, v10
        v_lshlrev_b32 v176, 5, v10
        v_lshrrev_b32 v178, 3, v10
        v_lshlrev_b32 v173, 12, v10
        v_lshlrev_b32 v175, 4, v10
        v_lshlrev_b32 v177, 8, v10
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v10
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v141
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v18
        v_lshlrev_b32 v174, 1, v18
        v_lshlrev_b32 v176, 5, v18
        v_lshrrev_b32 v178, 3, v18
        v_lshlrev_b32 v173, 12, v18
        v_lshlrev_b32 v175, 4, v18
        v_lshlrev_b32 v177, 8, v18
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v18
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v149
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[56:59], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[60:63], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[64:67], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[56:59], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[60:63], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[64:67], v[132:139]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v11
        v_lshlrev_b32 v174, 1, v11
        v_lshlrev_b32 v176, 5, v11
        v_lshrrev_b32 v178, 3, v11
        v_lshlrev_b32 v173, 12, v11
        v_lshlrev_b32 v175, 4, v11
        v_lshlrev_b32 v177, 8, v11
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v11
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v141
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v19
        v_lshlrev_b32 v174, 1, v19
        v_lshlrev_b32 v176, 5, v19
        v_lshrrev_b32 v178, 3, v19
        v_lshlrev_b32 v173, 12, v19
        v_lshlrev_b32 v175, 4, v19
        v_lshlrev_b32 v177, 8, v19
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v19
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v149
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[68:71], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[72:75], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[68:71], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[72:75], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[76:79], v[132:139]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v12
        v_lshlrev_b32 v174, 1, v12
        v_lshlrev_b32 v176, 5, v12
        v_lshrrev_b32 v178, 3, v12
        v_lshlrev_b32 v173, 12, v12
        v_lshlrev_b32 v175, 4, v12
        v_lshlrev_b32 v177, 8, v12
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v12
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v142
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v20
        v_lshlrev_b32 v174, 1, v20
        v_lshlrev_b32 v176, 5, v20
        v_lshrrev_b32 v178, 3, v20
        v_lshlrev_b32 v173, 12, v20
        v_lshlrev_b32 v175, 4, v20
        v_lshlrev_b32 v177, 8, v20
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v20
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v150
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[80:83], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[84:87], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[88:91], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[80:83], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[84:87], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[88:91], v[132:139]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[32:35], v160, s[8:9] offset:2560
        global_load_dwordx4 v[36:39], v161, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v162, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v160, s[8:9] offset:3072
        global_load_dwordx4 v[48:51], v161, s[8:9] offset:3072
        global_load_dwordx4 v[52:55], v162, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v160, s[8:9] offset:3584
        global_load_dwordx4 v[60:63], v161, s[8:9] offset:3584
        global_load_dwordx4 v[64:67], v162, s[8:9] offset:3584
        global_load_dwordx4 v[68:71], v163, s[8:9] offset:0
        global_load_dwordx4 v[72:75], v164, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v165, s[8:9] offset:0
        global_load_dwordx4 v[80:83], v163, s[8:9] offset:512
        global_load_dwordx4 v[84:87], v164, s[8:9] offset:512
        global_load_dwordx4 v[88:91], v165, s[8:9] offset:512
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v13
        v_lshlrev_b32 v174, 1, v13
        v_lshlrev_b32 v176, 5, v13
        v_lshrrev_b32 v178, 3, v13
        v_lshlrev_b32 v173, 12, v13
        v_lshlrev_b32 v175, 4, v13
        v_lshlrev_b32 v177, 8, v13
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v13
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v142
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v21
        v_lshlrev_b32 v174, 1, v21
        v_lshlrev_b32 v176, 5, v21
        v_lshrrev_b32 v178, 3, v21
        v_lshlrev_b32 v173, 12, v21
        v_lshlrev_b32 v175, 4, v21
        v_lshlrev_b32 v177, 8, v21
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v21
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v150
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[32:35], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[36:39], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[40:43], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[32:35], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[36:39], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[40:43], v[132:139]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v14
        v_lshlrev_b32 v174, 1, v14
        v_lshlrev_b32 v176, 5, v14
        v_lshrrev_b32 v178, 3, v14
        v_lshlrev_b32 v173, 12, v14
        v_lshlrev_b32 v175, 4, v14
        v_lshlrev_b32 v177, 8, v14
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v14
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v143
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v22
        v_lshlrev_b32 v174, 1, v22
        v_lshlrev_b32 v176, 5, v22
        v_lshrrev_b32 v178, 3, v22
        v_lshlrev_b32 v173, 12, v22
        v_lshlrev_b32 v175, 4, v22
        v_lshlrev_b32 v177, 8, v22
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v22
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v151
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[44:47], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[48:51], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[52:55], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[44:47], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[48:51], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[52:55], v[132:139]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v15
        v_lshlrev_b32 v174, 1, v15
        v_lshlrev_b32 v176, 5, v15
        v_lshrrev_b32 v178, 3, v15
        v_lshlrev_b32 v173, 12, v15
        v_lshlrev_b32 v175, 4, v15
        v_lshlrev_b32 v177, 8, v15
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v15
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v143
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v23
        v_lshlrev_b32 v174, 1, v23
        v_lshlrev_b32 v176, 5, v23
        v_lshrrev_b32 v178, 3, v23
        v_lshlrev_b32 v173, 12, v23
        v_lshlrev_b32 v175, 4, v23
        v_lshlrev_b32 v177, 8, v23
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v23
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v151
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[56:59], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[60:63], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[64:67], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[56:59], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[60:63], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[64:67], v[132:139]
        global_load_dwordx4 v[8:11], v157, s[6:7] offset:40
        global_load_dwordx4 v[12:15], v157, s[6:7] offset:56
        global_load_dwordx4 v[16:19], v159, s[6:7] offset:40
        global_load_dwordx4 v[20:23], v159, s[6:7] offset:56
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[32:35], v163, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v164, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v165, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v163, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v164, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v165, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v163, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v164, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v165, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v163, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v164, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v165, s[8:9] offset:1536
        global_load_dwordx4 v[80:83], v163, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v164, s[8:9] offset:2048
        global_load_dwordx4 v[88:91], v165, s[8:9] offset:2048
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v8
        v_lshlrev_b32 v174, 1, v8
        v_lshlrev_b32 v176, 5, v8
        v_lshrrev_b32 v178, 3, v8
        v_lshlrev_b32 v173, 12, v8
        v_lshlrev_b32 v175, 4, v8
        v_lshlrev_b32 v177, 8, v8
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v8
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v144
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v16
        v_lshlrev_b32 v174, 1, v16
        v_lshlrev_b32 v176, 5, v16
        v_lshrrev_b32 v178, 3, v16
        v_lshlrev_b32 v173, 12, v16
        v_lshlrev_b32 v175, 4, v16
        v_lshlrev_b32 v177, 8, v16
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v16
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v152
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[32:35], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[36:39], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[40:43], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[32:35], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[36:39], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[40:43], v[132:139]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v9
        v_lshlrev_b32 v174, 1, v9
        v_lshlrev_b32 v176, 5, v9
        v_lshrrev_b32 v178, 3, v9
        v_lshlrev_b32 v173, 12, v9
        v_lshlrev_b32 v175, 4, v9
        v_lshlrev_b32 v177, 8, v9
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v9
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v144
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v17
        v_lshlrev_b32 v174, 1, v17
        v_lshlrev_b32 v176, 5, v17
        v_lshrrev_b32 v178, 3, v17
        v_lshlrev_b32 v173, 12, v17
        v_lshlrev_b32 v175, 4, v17
        v_lshlrev_b32 v177, 8, v17
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v17
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v152
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[44:47], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[48:51], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[52:55], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[44:47], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[48:51], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[52:55], v[132:139]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v10
        v_lshlrev_b32 v174, 1, v10
        v_lshlrev_b32 v176, 5, v10
        v_lshrrev_b32 v178, 3, v10
        v_lshlrev_b32 v173, 12, v10
        v_lshlrev_b32 v175, 4, v10
        v_lshlrev_b32 v177, 8, v10
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v10
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v145
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v18
        v_lshlrev_b32 v174, 1, v18
        v_lshlrev_b32 v176, 5, v18
        v_lshrrev_b32 v178, 3, v18
        v_lshlrev_b32 v173, 12, v18
        v_lshlrev_b32 v175, 4, v18
        v_lshlrev_b32 v177, 8, v18
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v18
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v153
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[56:59], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[60:63], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[64:67], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[56:59], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[60:63], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[64:67], v[132:139]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v11
        v_lshlrev_b32 v174, 1, v11
        v_lshlrev_b32 v176, 5, v11
        v_lshrrev_b32 v178, 3, v11
        v_lshlrev_b32 v173, 12, v11
        v_lshlrev_b32 v175, 4, v11
        v_lshlrev_b32 v177, 8, v11
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v11
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v145
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v19
        v_lshlrev_b32 v174, 1, v19
        v_lshlrev_b32 v176, 5, v19
        v_lshrrev_b32 v178, 3, v19
        v_lshlrev_b32 v173, 12, v19
        v_lshlrev_b32 v175, 4, v19
        v_lshlrev_b32 v177, 8, v19
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v19
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v153
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[68:71], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[72:75], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[68:71], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[72:75], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[76:79], v[132:139]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v12
        v_lshlrev_b32 v174, 1, v12
        v_lshlrev_b32 v176, 5, v12
        v_lshrrev_b32 v178, 3, v12
        v_lshlrev_b32 v173, 12, v12
        v_lshlrev_b32 v175, 4, v12
        v_lshlrev_b32 v177, 8, v12
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v12
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v146
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v20
        v_lshlrev_b32 v174, 1, v20
        v_lshlrev_b32 v176, 5, v20
        v_lshrrev_b32 v178, 3, v20
        v_lshlrev_b32 v173, 12, v20
        v_lshlrev_b32 v175, 4, v20
        v_lshlrev_b32 v177, 8, v20
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v20
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v154
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[80:83], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[84:87], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[88:91], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[80:83], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[84:87], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[88:91], v[132:139]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[32:35], v163, s[8:9] offset:2560
        global_load_dwordx4 v[36:39], v164, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v165, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v163, s[8:9] offset:3072
        global_load_dwordx4 v[48:51], v164, s[8:9] offset:3072
        global_load_dwordx4 v[52:55], v165, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v163, s[8:9] offset:3584
        global_load_dwordx4 v[60:63], v164, s[8:9] offset:3584
        global_load_dwordx4 v[64:67], v165, s[8:9] offset:3584
        global_load_dwordx4 v[68:71], v163, s[8:9] offset:0
        global_load_dwordx4 v[72:75], v164, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v165, s[8:9] offset:0
        global_load_dwordx4 v[80:83], v163, s[8:9] offset:512
        global_load_dwordx4 v[84:87], v164, s[8:9] offset:512
        global_load_dwordx4 v[88:91], v165, s[8:9] offset:512
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v13
        v_lshlrev_b32 v174, 1, v13
        v_lshlrev_b32 v176, 5, v13
        v_lshrrev_b32 v178, 3, v13
        v_lshlrev_b32 v173, 12, v13
        v_lshlrev_b32 v175, 4, v13
        v_lshlrev_b32 v177, 8, v13
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v13
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v146
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v21
        v_lshlrev_b32 v174, 1, v21
        v_lshlrev_b32 v176, 5, v21
        v_lshrrev_b32 v178, 3, v21
        v_lshlrev_b32 v173, 12, v21
        v_lshlrev_b32 v175, 4, v21
        v_lshlrev_b32 v177, 8, v21
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v21
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v154
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[32:35], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[36:39], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[40:43], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[32:35], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[36:39], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[40:43], v[132:139]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v14
        v_lshlrev_b32 v174, 1, v14
        v_lshlrev_b32 v176, 5, v14
        v_lshrrev_b32 v178, 3, v14
        v_lshlrev_b32 v173, 12, v14
        v_lshlrev_b32 v175, 4, v14
        v_lshlrev_b32 v177, 8, v14
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v14
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v147
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v22
        v_lshlrev_b32 v174, 1, v22
        v_lshlrev_b32 v176, 5, v22
        v_lshrrev_b32 v178, 3, v22
        v_lshlrev_b32 v173, 12, v22
        v_lshlrev_b32 v175, 4, v22
        v_lshlrev_b32 v177, 8, v22
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v22
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v155
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[44:47], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[48:51], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[52:55], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[44:47], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[48:51], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[52:55], v[132:139]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v15
        v_lshlrev_b32 v174, 1, v15
        v_lshlrev_b32 v176, 5, v15
        v_lshrrev_b32 v178, 3, v15
        v_lshlrev_b32 v173, 12, v15
        v_lshlrev_b32 v175, 4, v15
        v_lshlrev_b32 v177, 8, v15
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v15
        v_and_or_b32 v24, v172, s22, v173
        v_and_or_b32 v25, v174, s22, v175
        v_and_or_b32 v26, v176, s22, v177
        v_and_or_b32 v27, v178, s22, v179
        v_cvt_f16_f32 v180, v147
        v_pk_mul_f16 v24, v24, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v25, v25, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v26, v26, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v27, v27, v180 op_sel_hi:[1,0]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v172, 9, v23
        v_lshlrev_b32 v174, 1, v23
        v_lshlrev_b32 v176, 5, v23
        v_lshrrev_b32 v178, 3, v23
        v_lshlrev_b32 v173, 12, v23
        v_lshlrev_b32 v175, 4, v23
        v_lshlrev_b32 v177, 8, v23
        v_and_b32 v173, s23, v173
        v_and_b32 v175, s23, v175
        v_and_b32 v177, s23, v177
        v_and_b32 v179, s23, v23
        v_and_or_b32 v28, v172, s22, v173
        v_and_or_b32 v29, v174, s22, v175
        v_and_or_b32 v30, v176, s22, v177
        v_and_or_b32 v31, v178, s22, v179
        v_cvt_f16_f32 v180, v155
        v_pk_mul_f16 v28, v28, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v180 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[92:99], v[24:27], v[56:59], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[24:27], v[60:63], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[24:27], v[64:67], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[28:31], v[56:59], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[28:31], v[60:63], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[28:31], v[64:67], v[132:139]
        v_add_u32 v156, s26, v156
        v_add_u32 v157, s26, v157
        v_add_u32 v158, s26, v158
        v_add_u32 v159, s26, v159
        v_add_u32 v160, 8192, v160
        v_add_u32 v163, 8192, v163
        v_add_u32 v161, 8192, v161
        v_add_u32 v164, 8192, v164
        v_add_u32 v162, 8192, v162
        v_add_u32 v165, 8192, v165
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // a cut sum is the last piece added to every level it carries through
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lwhole
        v_lshlrev_b32 v170, 3, v4
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[32:35], v168, s[4:5]
        global_load_dwordx4 v[36:39], v168, s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[40:43], v168, s[4:5]
        global_load_dwordx4 v[44:47], v168, s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[48:51], v168, s[4:5]
        global_load_dwordx4 v[52:55], v168, s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[56:59], v168, s[4:5]
        global_load_dwordx4 v[60:63], v168, s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[64:67], v168, s[4:5]
        global_load_dwordx4 v[68:71], v168, s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[72:75], v168, s[4:5]
        global_load_dwordx4 v[76:79], v168, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v92, v32, v92
        v_add_f32 v93, v33, v93
        v_add_f32 v94, v34, v94
        v_add_f32 v95, v35, v95
        v_add_f32 v96, v36, v96
        v_add_f32 v97, v37, v97
        v_add_f32 v98, v38, v98
        v_add_f32 v99, v39, v99
        v_add_f32 v100, v40, v100
        v_add_f32 v101, v41, v101
        v_add_f32 v102, v42, v102
        v_add_f32 v103, v43, v103
        v_add_f32 v104, v44, v104
        v_add_f32 v105, v45, v105
        v_add_f32 v106, v46, v106
        v_add_f32 v107, v47, v107
        v_add_f32 v108, v48, v108
        v_add_f32 v109, v49, v109
        v_add_f32 v110, v50, v110
        v_add_f32 v111, v51, v111
        v_add_f32 v112, v52, v112
        v_add_f32 v113, v53, v113
        v_add_f32 v114, v54, v114
        v_add_f32 v115, v55, v115
        v_add_f32 v116, v56, v116
        v_add_f32 v117, v57, v117
        v_add_f32 v118, v58, v118
        v_add_f32 v119, v59, v119
        v_add_f32 v120, v60, v120
        v_add_f32 v121, v61, v121
        v_add_f32 v122, v62, v122
        v_add_f32 v123, v63, v123
        v_add_f32 v124, v64, v124
        v_add_f32 v125, v65, v125
        v_add_f32 v126, v66, v126
        v_add_f32 v127, v67, v127
        v_add_f32 v128, v68, v128
        v_add_f32 v129, v69, v129
        v_add_f32 v130, v70, v130
        v_add_f32 v131, v71, v131
        v_add_f32 v132, v72, v132
        v_add_f32 v133, v73, v133
        v_add_f32 v134, v74, v134
        v_add_f32 v135, v75, v135
        v_add_f32 v136, v76, v136
        v_add_f32 v137, v77, v137
        v_add_f32 v138, v78, v138
        v_add_f32 v139, v79, v139
        s_cmp_lt_u32 s50, 2
        s_cbranch_scc1 .Lwhole
        v_lshlrev_b32 v170, 3, v4
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[32:35], v168, s[56:57]
        global_load_dwordx4 v[36:39], v168, s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[40:43], v168, s[56:57]
        global_load_dwordx4 v[44:47], v168, s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[48:51], v168, s[56:57]
        global_load_dwordx4 v[52:55], v168, s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[56:59], v168, s[56:57]
        global_load_dwordx4 v[60:63], v168, s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[64:67], v168, s[56:57]
        global_load_dwordx4 v[68:71], v168, s[56:57] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[72:75], v168, s[56:57]
        global_load_dwordx4 v[76:79], v168, s[56:57] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v92, v32, v92
        v_add_f32 v93, v33, v93
        v_add_f32 v94, v34, v94
        v_add_f32 v95, v35, v95
        v_add_f32 v96, v36, v96
        v_add_f32 v97, v37, v97
        v_add_f32 v98, v38, v98
        v_add_f32 v99, v39, v99
        v_add_f32 v100, v40, v100
        v_add_f32 v101, v41, v101
        v_add_f32 v102, v42, v102
        v_add_f32 v103, v43, v103
        v_add_f32 v104, v44, v104
        v_add_f32 v105, v45, v105
        v_add_f32 v106, v46, v106
        v_add_f32 v107, v47, v107
        v_add_f32 v108, v48, v108
        v_add_f32 v109, v49, v109
        v_add_f32 v110, v50, v110
        v_add_f32 v111, v51, v111
        v_add_f32 v112, v52, v112
        v_add_f32 v113, v53, v113
        v_add_f32 v114, v54, v114
        v_add_f32 v115, v55, v115
        v_add_f32 v116, v56, v116
        v_add_f32 v117, v57, v117
        v_add_f32 v118, v58, v118
        v_add_f32 v119, v59, v119
        v_add_f32 v120, v60, v120
        v_add_f32 v121, v61, v121
        v_add_f32 v122, v62, v122
        v_add_f32 v123, v63, v123
        v_add_f32 v124, v64, v124
        v_add_f32 v125, v65, v125
        v_add_f32 v126, v66, v126
        v_add_f32 v127, v67, v127
        v_add_f32 v128, v68, v128
        v_add_f32 v129, v69, v129
        v_add_f32 v130, v70, v130
        v_add_f32 v131, v71, v131
        v_add_f32 v132, v72, v132
        v_add_f32 v133, v73, v133
        v_add_f32 v134, v74, v134
        v_add_f32 v135, v75, v135
        v_add_f32 v136, v76, v136
        v_add_f32 v137, v77, v137
        v_add_f32 v138, v78, v138
        v_add_f32 v139, v79, v139
        s_cmp_lt_u32 s50, 3
        s_cbranch_scc1 .Lwhole
        v_lshlrev_b32 v170, 3, v4
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[32:35], v168, s[58:59]
        global_load_dwordx4 v[36:39], v168, s[58:59] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[40:43], v168, s[58:59]
        global_load_dwordx4 v[44:47], v168, s[58:59] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[48:51], v168, s[58:59]
        global_load_dwordx4 v[52:55], v168, s[58:59] offset:16
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[56:59], v168, s[58:59]
        global_load_dwordx4 v[60:63], v168, s[58:59] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[64:67], v168, s[58:59]
        global_load_dwordx4 v[68:71], v168, s[58:59] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_load_dwordx4 v[72:75], v168, s[58:59]
        global_load_dwordx4 v[76:79], v168, s[58:59] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v92, v32, v92
        v_add_f32 v93, v33, v93
        v_add_f32 v94, v34, v94
        v_add_f32 v95, v35, v95
        v_add_f32 v96, v36, v96
        v_add_f32 v97, v37, v97
        v_add_f32 v98, v38, v98
        v_add_f32 v99, v39, v99
        v_add_f32 v100, v40, v100
        v_add_f32 v101, v41, v101
        v_add_f32 v102, v42, v102
        v_add_f32 v103, v43, v103
        v_add_f32 v104, v44, v104
        v_add_f32 v105, v45, v105
        v_add_f32 v106, v46, v106
        v_add_f32 v107, v47, v107
        v_add_f32 v108, v48, v108
        v_add_f32 v109, v49, v109
        v_add_f32 v110, v50, v110
        v_add_f32 v111, v51, v111
        v_add_f32 v112, v52, v112
        v_add_f32 v113, v53, v113
        v_add_f32 v114, v54, v114
        v_add_f32 v115, v55, v115
        v_add_f32 v116, v56, v116
        v_add_f32 v117, v57, v117
        v_add_f32 v118, v58, v118
        v_add_f32 v119, v59, v119
        v_add_f32 v120, v60, v120
        v_add_f32 v121, v61, v121
        v_add_f32 v122, v62, v122
        v_add_f32 v123, v63, v123
        v_add_f32 v124, v64, v124
        v_add_f32 v125, v65, v125
        v_add_f32 v126, v66, v126
        v_add_f32 v127, v67, v127
        v_add_f32 v128, v68, v128
        v_add_f32 v129, v69, v129
        v_add_f32 v130, v70, v130
        v_add_f32 v131, v71, v131
        v_add_f32 v132, v72, v132
        v_add_f32 v133, v73, v133
        v_add_f32 v134, v74, v134
        v_add_f32 v135, v75, v135
        v_add_f32 v136, v76, v136
        v_add_f32 v137, v77, v137
        v_add_f32 v138, v78, v138
        v_add_f32 v139, v79, v139
.Lwhole:
        // the result, token major
        v_lshlrev_b32 v170, 3, v4
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[92:95], s[4:5]
        global_store_dwordx4 v168, v[96:99], s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[100:103], s[4:5]
        global_store_dwordx4 v168, v[104:107], s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[108:111], s[4:5]
        global_store_dwordx4 v168, v[112:115], s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[116:119], s[4:5]
        global_store_dwordx4 v168, v[120:123], s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 16, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[124:127], s[4:5]
        global_store_dwordx4 v168, v[128:131], s[4:5] offset:16
        v_add_u32 v168, v167, v3
        v_add_u32 v168, 32, v168
        v_mul_lo_u32 v168, s11, v168
        v_add_u32 v169, v166, v170
        v_add_u32 v169, 16, v169
        v_add_u32 v168, v169, v168
        v_lshlrev_b32 v168, 2, v168
        global_store_dwordx4 v168, v[132:135], s[4:5]
        global_store_dwordx4 v168, v[136:139], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
