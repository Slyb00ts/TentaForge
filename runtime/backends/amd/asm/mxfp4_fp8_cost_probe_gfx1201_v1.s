// =============================================================================
// File: mxfp4_fp8_cost_probe_gfx1201_v1.s
// Description: gfx1201 MXFP4 matrix product on half-precision WMMA. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E8M0 block scale becomes 2^(e-127) by one shift, is multiplied by 2^14 and applied by one packed multiply, so a single accumulator carries the whole contraction.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mxfp4_fp8_cost_probe_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s24, s[0:1], 0x60
        s_load_dword s25, s[0:1], 0x78
        s_wait_kmcnt 0x0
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
        v_and_b32 v144, 7, v2
        v_mul_u32_u24 v142, 16, v144
        v_add_u32 v142, s17, v142
        v_lshrrev_b32 v143, 3, v2
        v_mul_u32_u24 v143, 64, v143
        v_add_u32 v143, s19, v143
        // this lane's half of every group: sixty-four bytes a half, after the scales
        v_lshlrev_b32 v145, 6, v4
        v_add_u32 v144, v142, v3
        v_lshrrev_b32 v148, s25, v144
        v_mul_lo_u32 v132, s18, v148
        v_and_b32 v148, s27, v144
        v_mul_u32_u24 v148, 136, v148
        v_add_u32 v132, v148, v132
        v_add_u32 v133, v145, v132
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v146, 4, v1
        v_lshrrev_b32 v147, 4, v143
        v_add_u32 v144, 0, v147
        v_mul_lo_u32 v134, s20, v144
        v_add_u32 v134, v146, v134
        v_add_u32 v138, 0x1000, v134
        v_add_u32 v144, 1, v147
        v_mul_lo_u32 v135, s20, v144
        v_add_u32 v135, v146, v135
        v_add_u32 v139, 0x1000, v135
        v_add_u32 v144, 2, v147
        v_mul_lo_u32 v136, s20, v144
        v_add_u32 v136, v146, v136
        v_add_u32 v140, 0x1000, v136
        v_add_u32 v144, 3, v147
        v_mul_lo_u32 v137, s20, v144
        v_add_u32 v137, v146, v137
        v_add_u32 v141, 0x1000, v137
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
        s_mov_b32 s21, 0
.Lsuperblock:
        // the eight E8M0 block scales of this lane's row, issued with the codes and the
        // first activations so that one wait covers all of them
        global_load_dwordx2 v[144:145], v132, s[6:7]
        // two half blocks of eight groups
        global_load_dwordx4 v[8:11], v133, s[6:7] offset:8
        global_load_dwordx4 v[12:15], v133, s[6:7] offset:24
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v134, s[8:9] offset:0
        global_load_dwordx4 v[24:27], v135, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v136, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v137, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v134, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v135, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v136, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v137, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v134, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v135, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v136, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v137, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v134, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v135, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v136, s[8:9] offset:1536
        global_load_dwordx4 v[80:83], v137, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // byte e of a scale is the single e << 23, then times 2^14
        v_bfe_u32 v116, v144, 0, 8
        v_lshlrev_b32 v116, 23, v116
        v_mul_f32 v116, s24, v116
        v_bfe_u32 v117, v144, 8, 8
        v_lshlrev_b32 v117, 23, v117
        v_mul_f32 v117, s24, v117
        v_bfe_u32 v118, v144, 16, 8
        v_lshlrev_b32 v118, 23, v118
        v_mul_f32 v118, s24, v118
        v_bfe_u32 v119, v144, 24, 8
        v_lshlrev_b32 v119, 23, v119
        v_mul_f32 v119, s24, v119
        v_bfe_u32 v120, v145, 0, 8
        v_lshlrev_b32 v120, 23, v120
        v_mul_f32 v120, s24, v120
        v_bfe_u32 v121, v145, 8, 8
        v_lshlrev_b32 v121, 23, v121
        v_mul_f32 v121, s24, v121
        v_bfe_u32 v122, v145, 16, 8
        v_lshlrev_b32 v122, 23, v122
        v_mul_f32 v122, s24, v122
        v_bfe_u32 v123, v145, 24, 8
        v_lshlrev_b32 v123, 23, v123
        v_mul_f32 v123, s24, v123
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v8
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v8
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v8
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v8
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[20:21], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[24:25], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[28:29], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[32:33], 0
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v9
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v9
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v9
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v9
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[36:37], v[200:207]
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[40:41], v[208:215]
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[44:45], v[216:223]
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[48:49], v[224:231]
        // the block's rows' scales, 2^(e_w), from the eight scale bytes
        v_bfe_u32 v148, v116, 0, 8
        v_lshlrev_b32 v148, 23, v148
        v_bfe_u32 v149, v117, 8, 8
        v_lshlrev_b32 v149, 23, v149
        v_bfe_u32 v150, v118, 16, 8
        v_lshlrev_b32 v150, 23, v150
        v_bfe_u32 v151, v119, 24, 8
        v_lshlrev_b32 v151, 23, v151
        v_bfe_u32 v152, v116, 0, 8
        v_lshlrev_b32 v152, 23, v152
        v_bfe_u32 v153, v117, 8, 8
        v_lshlrev_b32 v153, 23, v153
        v_bfe_u32 v154, v118, 16, 8
        v_lshlrev_b32 v154, 23, v154
        v_bfe_u32 v155, v119, 24, 8
        v_lshlrev_b32 v155, 23, v155
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v124
        v_fmac_f32 v84, v200, v156
        v_mul_f32 v156, v149, v124
        v_fmac_f32 v85, v201, v156
        v_mul_f32 v156, v150, v124
        v_fmac_f32 v86, v202, v156
        v_mul_f32 v156, v151, v124
        v_fmac_f32 v87, v203, v156
        v_mul_f32 v156, v152, v124
        v_fmac_f32 v88, v204, v156
        v_mul_f32 v156, v153, v124
        v_fmac_f32 v89, v205, v156
        v_mul_f32 v156, v154, v124
        v_fmac_f32 v90, v206, v156
        v_mul_f32 v156, v155, v124
        v_fmac_f32 v91, v207, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v125
        v_fmac_f32 v92, v208, v156
        v_mul_f32 v156, v149, v125
        v_fmac_f32 v93, v209, v156
        v_mul_f32 v156, v150, v125
        v_fmac_f32 v94, v210, v156
        v_mul_f32 v156, v151, v125
        v_fmac_f32 v95, v211, v156
        v_mul_f32 v156, v152, v125
        v_fmac_f32 v96, v212, v156
        v_mul_f32 v156, v153, v125
        v_fmac_f32 v97, v213, v156
        v_mul_f32 v156, v154, v125
        v_fmac_f32 v98, v214, v156
        v_mul_f32 v156, v155, v125
        v_fmac_f32 v99, v215, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v126
        v_fmac_f32 v100, v216, v156
        v_mul_f32 v156, v149, v126
        v_fmac_f32 v101, v217, v156
        v_mul_f32 v156, v150, v126
        v_fmac_f32 v102, v218, v156
        v_mul_f32 v156, v151, v126
        v_fmac_f32 v103, v219, v156
        v_mul_f32 v156, v152, v126
        v_fmac_f32 v104, v220, v156
        v_mul_f32 v156, v153, v126
        v_fmac_f32 v105, v221, v156
        v_mul_f32 v156, v154, v126
        v_fmac_f32 v106, v222, v156
        v_mul_f32 v156, v155, v126
        v_fmac_f32 v107, v223, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v127
        v_fmac_f32 v108, v224, v156
        v_mul_f32 v156, v149, v127
        v_fmac_f32 v109, v225, v156
        v_mul_f32 v156, v150, v127
        v_fmac_f32 v110, v226, v156
        v_mul_f32 v156, v151, v127
        v_fmac_f32 v111, v227, v156
        v_mul_f32 v156, v152, v127
        v_fmac_f32 v112, v228, v156
        v_mul_f32 v156, v153, v127
        v_fmac_f32 v113, v229, v156
        v_mul_f32 v156, v154, v127
        v_fmac_f32 v114, v230, v156
        v_mul_f32 v156, v155, v127
        v_fmac_f32 v115, v231, v156
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v10
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v10
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v10
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v10
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[52:53], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[56:57], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[60:61], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[64:65], 0
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v11
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v11
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v11
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v11
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[68:69], v[200:207]
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[72:73], v[208:215]
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[76:77], v[216:223]
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[80:81], v[224:231]
        // the block's rows' scales, 2^(e_w), from the eight scale bytes
        v_bfe_u32 v148, v116, 0, 8
        v_lshlrev_b32 v148, 23, v148
        v_bfe_u32 v149, v117, 8, 8
        v_lshlrev_b32 v149, 23, v149
        v_bfe_u32 v150, v118, 16, 8
        v_lshlrev_b32 v150, 23, v150
        v_bfe_u32 v151, v119, 24, 8
        v_lshlrev_b32 v151, 23, v151
        v_bfe_u32 v152, v116, 0, 8
        v_lshlrev_b32 v152, 23, v152
        v_bfe_u32 v153, v117, 8, 8
        v_lshlrev_b32 v153, 23, v153
        v_bfe_u32 v154, v118, 16, 8
        v_lshlrev_b32 v154, 23, v154
        v_bfe_u32 v155, v119, 24, 8
        v_lshlrev_b32 v155, 23, v155
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v124
        v_fmac_f32 v84, v200, v156
        v_mul_f32 v156, v149, v124
        v_fmac_f32 v85, v201, v156
        v_mul_f32 v156, v150, v124
        v_fmac_f32 v86, v202, v156
        v_mul_f32 v156, v151, v124
        v_fmac_f32 v87, v203, v156
        v_mul_f32 v156, v152, v124
        v_fmac_f32 v88, v204, v156
        v_mul_f32 v156, v153, v124
        v_fmac_f32 v89, v205, v156
        v_mul_f32 v156, v154, v124
        v_fmac_f32 v90, v206, v156
        v_mul_f32 v156, v155, v124
        v_fmac_f32 v91, v207, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v125
        v_fmac_f32 v92, v208, v156
        v_mul_f32 v156, v149, v125
        v_fmac_f32 v93, v209, v156
        v_mul_f32 v156, v150, v125
        v_fmac_f32 v94, v210, v156
        v_mul_f32 v156, v151, v125
        v_fmac_f32 v95, v211, v156
        v_mul_f32 v156, v152, v125
        v_fmac_f32 v96, v212, v156
        v_mul_f32 v156, v153, v125
        v_fmac_f32 v97, v213, v156
        v_mul_f32 v156, v154, v125
        v_fmac_f32 v98, v214, v156
        v_mul_f32 v156, v155, v125
        v_fmac_f32 v99, v215, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v126
        v_fmac_f32 v100, v216, v156
        v_mul_f32 v156, v149, v126
        v_fmac_f32 v101, v217, v156
        v_mul_f32 v156, v150, v126
        v_fmac_f32 v102, v218, v156
        v_mul_f32 v156, v151, v126
        v_fmac_f32 v103, v219, v156
        v_mul_f32 v156, v152, v126
        v_fmac_f32 v104, v220, v156
        v_mul_f32 v156, v153, v126
        v_fmac_f32 v105, v221, v156
        v_mul_f32 v156, v154, v126
        v_fmac_f32 v106, v222, v156
        v_mul_f32 v156, v155, v126
        v_fmac_f32 v107, v223, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v127
        v_fmac_f32 v108, v224, v156
        v_mul_f32 v156, v149, v127
        v_fmac_f32 v109, v225, v156
        v_mul_f32 v156, v150, v127
        v_fmac_f32 v110, v226, v156
        v_mul_f32 v156, v151, v127
        v_fmac_f32 v111, v227, v156
        v_mul_f32 v156, v152, v127
        v_fmac_f32 v112, v228, v156
        v_mul_f32 v156, v153, v127
        v_fmac_f32 v113, v229, v156
        v_mul_f32 v156, v154, v127
        v_fmac_f32 v114, v230, v156
        v_mul_f32 v156, v155, v127
        v_fmac_f32 v115, v231, v156
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v134, s[8:9] offset:2048
        global_load_dwordx4 v[24:27], v135, s[8:9] offset:2048
        global_load_dwordx4 v[28:31], v136, s[8:9] offset:2048
        global_load_dwordx4 v[32:35], v137, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v134, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v135, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v136, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v137, s[8:9] offset:2560
        global_load_dwordx4 v[52:55], v134, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v135, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v136, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v137, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v134, s[8:9] offset:3584
        global_load_dwordx4 v[72:75], v135, s[8:9] offset:3584
        global_load_dwordx4 v[76:79], v136, s[8:9] offset:3584
        global_load_dwordx4 v[80:83], v137, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v12
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v12
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v12
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v12
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[20:21], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[24:25], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[28:29], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[32:33], 0
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v13
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v13
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v13
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v13
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[36:37], v[200:207]
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[40:41], v[208:215]
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[44:45], v[216:223]
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[48:49], v[224:231]
        // the block's rows' scales, 2^(e_w), from the eight scale bytes
        v_bfe_u32 v148, v116, 0, 8
        v_lshlrev_b32 v148, 23, v148
        v_bfe_u32 v149, v117, 8, 8
        v_lshlrev_b32 v149, 23, v149
        v_bfe_u32 v150, v118, 16, 8
        v_lshlrev_b32 v150, 23, v150
        v_bfe_u32 v151, v119, 24, 8
        v_lshlrev_b32 v151, 23, v151
        v_bfe_u32 v152, v116, 0, 8
        v_lshlrev_b32 v152, 23, v152
        v_bfe_u32 v153, v117, 8, 8
        v_lshlrev_b32 v153, 23, v153
        v_bfe_u32 v154, v118, 16, 8
        v_lshlrev_b32 v154, 23, v154
        v_bfe_u32 v155, v119, 24, 8
        v_lshlrev_b32 v155, 23, v155
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v124
        v_fmac_f32 v84, v200, v156
        v_mul_f32 v156, v149, v124
        v_fmac_f32 v85, v201, v156
        v_mul_f32 v156, v150, v124
        v_fmac_f32 v86, v202, v156
        v_mul_f32 v156, v151, v124
        v_fmac_f32 v87, v203, v156
        v_mul_f32 v156, v152, v124
        v_fmac_f32 v88, v204, v156
        v_mul_f32 v156, v153, v124
        v_fmac_f32 v89, v205, v156
        v_mul_f32 v156, v154, v124
        v_fmac_f32 v90, v206, v156
        v_mul_f32 v156, v155, v124
        v_fmac_f32 v91, v207, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v125
        v_fmac_f32 v92, v208, v156
        v_mul_f32 v156, v149, v125
        v_fmac_f32 v93, v209, v156
        v_mul_f32 v156, v150, v125
        v_fmac_f32 v94, v210, v156
        v_mul_f32 v156, v151, v125
        v_fmac_f32 v95, v211, v156
        v_mul_f32 v156, v152, v125
        v_fmac_f32 v96, v212, v156
        v_mul_f32 v156, v153, v125
        v_fmac_f32 v97, v213, v156
        v_mul_f32 v156, v154, v125
        v_fmac_f32 v98, v214, v156
        v_mul_f32 v156, v155, v125
        v_fmac_f32 v99, v215, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v126
        v_fmac_f32 v100, v216, v156
        v_mul_f32 v156, v149, v126
        v_fmac_f32 v101, v217, v156
        v_mul_f32 v156, v150, v126
        v_fmac_f32 v102, v218, v156
        v_mul_f32 v156, v151, v126
        v_fmac_f32 v103, v219, v156
        v_mul_f32 v156, v152, v126
        v_fmac_f32 v104, v220, v156
        v_mul_f32 v156, v153, v126
        v_fmac_f32 v105, v221, v156
        v_mul_f32 v156, v154, v126
        v_fmac_f32 v106, v222, v156
        v_mul_f32 v156, v155, v126
        v_fmac_f32 v107, v223, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v127
        v_fmac_f32 v108, v224, v156
        v_mul_f32 v156, v149, v127
        v_fmac_f32 v109, v225, v156
        v_mul_f32 v156, v150, v127
        v_fmac_f32 v110, v226, v156
        v_mul_f32 v156, v151, v127
        v_fmac_f32 v111, v227, v156
        v_mul_f32 v156, v152, v127
        v_fmac_f32 v112, v228, v156
        v_mul_f32 v156, v153, v127
        v_fmac_f32 v113, v229, v156
        v_mul_f32 v156, v154, v127
        v_fmac_f32 v114, v230, v156
        v_mul_f32 v156, v155, v127
        v_fmac_f32 v115, v231, v156
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v14
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v14
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v14
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v14
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[52:53], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[56:57], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[60:61], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[64:65], 0
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v15
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v15
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v15
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v15
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[68:69], v[200:207]
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[72:73], v[208:215]
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[76:77], v[216:223]
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[80:81], v[224:231]
        // the block's rows' scales, 2^(e_w), from the eight scale bytes
        v_bfe_u32 v148, v116, 0, 8
        v_lshlrev_b32 v148, 23, v148
        v_bfe_u32 v149, v117, 8, 8
        v_lshlrev_b32 v149, 23, v149
        v_bfe_u32 v150, v118, 16, 8
        v_lshlrev_b32 v150, 23, v150
        v_bfe_u32 v151, v119, 24, 8
        v_lshlrev_b32 v151, 23, v151
        v_bfe_u32 v152, v116, 0, 8
        v_lshlrev_b32 v152, 23, v152
        v_bfe_u32 v153, v117, 8, 8
        v_lshlrev_b32 v153, 23, v153
        v_bfe_u32 v154, v118, 16, 8
        v_lshlrev_b32 v154, 23, v154
        v_bfe_u32 v155, v119, 24, 8
        v_lshlrev_b32 v155, 23, v155
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v124
        v_fmac_f32 v84, v200, v156
        v_mul_f32 v156, v149, v124
        v_fmac_f32 v85, v201, v156
        v_mul_f32 v156, v150, v124
        v_fmac_f32 v86, v202, v156
        v_mul_f32 v156, v151, v124
        v_fmac_f32 v87, v203, v156
        v_mul_f32 v156, v152, v124
        v_fmac_f32 v88, v204, v156
        v_mul_f32 v156, v153, v124
        v_fmac_f32 v89, v205, v156
        v_mul_f32 v156, v154, v124
        v_fmac_f32 v90, v206, v156
        v_mul_f32 v156, v155, v124
        v_fmac_f32 v91, v207, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v125
        v_fmac_f32 v92, v208, v156
        v_mul_f32 v156, v149, v125
        v_fmac_f32 v93, v209, v156
        v_mul_f32 v156, v150, v125
        v_fmac_f32 v94, v210, v156
        v_mul_f32 v156, v151, v125
        v_fmac_f32 v95, v211, v156
        v_mul_f32 v156, v152, v125
        v_fmac_f32 v96, v212, v156
        v_mul_f32 v156, v153, v125
        v_fmac_f32 v97, v213, v156
        v_mul_f32 v156, v154, v125
        v_fmac_f32 v98, v214, v156
        v_mul_f32 v156, v155, v125
        v_fmac_f32 v99, v215, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v126
        v_fmac_f32 v100, v216, v156
        v_mul_f32 v156, v149, v126
        v_fmac_f32 v101, v217, v156
        v_mul_f32 v156, v150, v126
        v_fmac_f32 v102, v218, v156
        v_mul_f32 v156, v151, v126
        v_fmac_f32 v103, v219, v156
        v_mul_f32 v156, v152, v126
        v_fmac_f32 v104, v220, v156
        v_mul_f32 v156, v153, v126
        v_fmac_f32 v105, v221, v156
        v_mul_f32 v156, v154, v126
        v_fmac_f32 v106, v222, v156
        v_mul_f32 v156, v155, v126
        v_fmac_f32 v107, v223, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v127
        v_fmac_f32 v108, v224, v156
        v_mul_f32 v156, v149, v127
        v_fmac_f32 v109, v225, v156
        v_mul_f32 v156, v150, v127
        v_fmac_f32 v110, v226, v156
        v_mul_f32 v156, v151, v127
        v_fmac_f32 v111, v227, v156
        v_mul_f32 v156, v152, v127
        v_fmac_f32 v112, v228, v156
        v_mul_f32 v156, v153, v127
        v_fmac_f32 v113, v229, v156
        v_mul_f32 v156, v154, v127
        v_fmac_f32 v114, v230, v156
        v_mul_f32 v156, v155, v127
        v_fmac_f32 v115, v231, v156
        global_load_dwordx4 v[8:11], v133, s[6:7] offset:40
        global_load_dwordx4 v[12:15], v133, s[6:7] offset:56
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v138, s[8:9] offset:0
        global_load_dwordx4 v[24:27], v139, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v140, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v141, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v138, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v139, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v140, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v141, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v138, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v139, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v140, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v141, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v138, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v139, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v140, s[8:9] offset:1536
        global_load_dwordx4 v[80:83], v141, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v8
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v8
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v8
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v8
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[20:21], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[24:25], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[28:29], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[32:33], 0
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v9
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v9
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v9
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v9
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[36:37], v[200:207]
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[40:41], v[208:215]
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[44:45], v[216:223]
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[48:49], v[224:231]
        // the block's rows' scales, 2^(e_w), from the eight scale bytes
        v_bfe_u32 v148, v116, 0, 8
        v_lshlrev_b32 v148, 23, v148
        v_bfe_u32 v149, v117, 8, 8
        v_lshlrev_b32 v149, 23, v149
        v_bfe_u32 v150, v118, 16, 8
        v_lshlrev_b32 v150, 23, v150
        v_bfe_u32 v151, v119, 24, 8
        v_lshlrev_b32 v151, 23, v151
        v_bfe_u32 v152, v116, 0, 8
        v_lshlrev_b32 v152, 23, v152
        v_bfe_u32 v153, v117, 8, 8
        v_lshlrev_b32 v153, 23, v153
        v_bfe_u32 v154, v118, 16, 8
        v_lshlrev_b32 v154, 23, v154
        v_bfe_u32 v155, v119, 24, 8
        v_lshlrev_b32 v155, 23, v155
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v124
        v_fmac_f32 v84, v200, v156
        v_mul_f32 v156, v149, v124
        v_fmac_f32 v85, v201, v156
        v_mul_f32 v156, v150, v124
        v_fmac_f32 v86, v202, v156
        v_mul_f32 v156, v151, v124
        v_fmac_f32 v87, v203, v156
        v_mul_f32 v156, v152, v124
        v_fmac_f32 v88, v204, v156
        v_mul_f32 v156, v153, v124
        v_fmac_f32 v89, v205, v156
        v_mul_f32 v156, v154, v124
        v_fmac_f32 v90, v206, v156
        v_mul_f32 v156, v155, v124
        v_fmac_f32 v91, v207, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v125
        v_fmac_f32 v92, v208, v156
        v_mul_f32 v156, v149, v125
        v_fmac_f32 v93, v209, v156
        v_mul_f32 v156, v150, v125
        v_fmac_f32 v94, v210, v156
        v_mul_f32 v156, v151, v125
        v_fmac_f32 v95, v211, v156
        v_mul_f32 v156, v152, v125
        v_fmac_f32 v96, v212, v156
        v_mul_f32 v156, v153, v125
        v_fmac_f32 v97, v213, v156
        v_mul_f32 v156, v154, v125
        v_fmac_f32 v98, v214, v156
        v_mul_f32 v156, v155, v125
        v_fmac_f32 v99, v215, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v126
        v_fmac_f32 v100, v216, v156
        v_mul_f32 v156, v149, v126
        v_fmac_f32 v101, v217, v156
        v_mul_f32 v156, v150, v126
        v_fmac_f32 v102, v218, v156
        v_mul_f32 v156, v151, v126
        v_fmac_f32 v103, v219, v156
        v_mul_f32 v156, v152, v126
        v_fmac_f32 v104, v220, v156
        v_mul_f32 v156, v153, v126
        v_fmac_f32 v105, v221, v156
        v_mul_f32 v156, v154, v126
        v_fmac_f32 v106, v222, v156
        v_mul_f32 v156, v155, v126
        v_fmac_f32 v107, v223, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v127
        v_fmac_f32 v108, v224, v156
        v_mul_f32 v156, v149, v127
        v_fmac_f32 v109, v225, v156
        v_mul_f32 v156, v150, v127
        v_fmac_f32 v110, v226, v156
        v_mul_f32 v156, v151, v127
        v_fmac_f32 v111, v227, v156
        v_mul_f32 v156, v152, v127
        v_fmac_f32 v112, v228, v156
        v_mul_f32 v156, v153, v127
        v_fmac_f32 v113, v229, v156
        v_mul_f32 v156, v154, v127
        v_fmac_f32 v114, v230, v156
        v_mul_f32 v156, v155, v127
        v_fmac_f32 v115, v231, v156
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v10
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v10
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v10
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v10
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[52:53], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[56:57], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[60:61], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[64:65], 0
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v11
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v11
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v11
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v11
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[68:69], v[200:207]
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[72:73], v[208:215]
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[76:77], v[216:223]
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[80:81], v[224:231]
        // the block's rows' scales, 2^(e_w), from the eight scale bytes
        v_bfe_u32 v148, v116, 0, 8
        v_lshlrev_b32 v148, 23, v148
        v_bfe_u32 v149, v117, 8, 8
        v_lshlrev_b32 v149, 23, v149
        v_bfe_u32 v150, v118, 16, 8
        v_lshlrev_b32 v150, 23, v150
        v_bfe_u32 v151, v119, 24, 8
        v_lshlrev_b32 v151, 23, v151
        v_bfe_u32 v152, v116, 0, 8
        v_lshlrev_b32 v152, 23, v152
        v_bfe_u32 v153, v117, 8, 8
        v_lshlrev_b32 v153, 23, v153
        v_bfe_u32 v154, v118, 16, 8
        v_lshlrev_b32 v154, 23, v154
        v_bfe_u32 v155, v119, 24, 8
        v_lshlrev_b32 v155, 23, v155
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v124
        v_fmac_f32 v84, v200, v156
        v_mul_f32 v156, v149, v124
        v_fmac_f32 v85, v201, v156
        v_mul_f32 v156, v150, v124
        v_fmac_f32 v86, v202, v156
        v_mul_f32 v156, v151, v124
        v_fmac_f32 v87, v203, v156
        v_mul_f32 v156, v152, v124
        v_fmac_f32 v88, v204, v156
        v_mul_f32 v156, v153, v124
        v_fmac_f32 v89, v205, v156
        v_mul_f32 v156, v154, v124
        v_fmac_f32 v90, v206, v156
        v_mul_f32 v156, v155, v124
        v_fmac_f32 v91, v207, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v125
        v_fmac_f32 v92, v208, v156
        v_mul_f32 v156, v149, v125
        v_fmac_f32 v93, v209, v156
        v_mul_f32 v156, v150, v125
        v_fmac_f32 v94, v210, v156
        v_mul_f32 v156, v151, v125
        v_fmac_f32 v95, v211, v156
        v_mul_f32 v156, v152, v125
        v_fmac_f32 v96, v212, v156
        v_mul_f32 v156, v153, v125
        v_fmac_f32 v97, v213, v156
        v_mul_f32 v156, v154, v125
        v_fmac_f32 v98, v214, v156
        v_mul_f32 v156, v155, v125
        v_fmac_f32 v99, v215, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v126
        v_fmac_f32 v100, v216, v156
        v_mul_f32 v156, v149, v126
        v_fmac_f32 v101, v217, v156
        v_mul_f32 v156, v150, v126
        v_fmac_f32 v102, v218, v156
        v_mul_f32 v156, v151, v126
        v_fmac_f32 v103, v219, v156
        v_mul_f32 v156, v152, v126
        v_fmac_f32 v104, v220, v156
        v_mul_f32 v156, v153, v126
        v_fmac_f32 v105, v221, v156
        v_mul_f32 v156, v154, v126
        v_fmac_f32 v106, v222, v156
        v_mul_f32 v156, v155, v126
        v_fmac_f32 v107, v223, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v127
        v_fmac_f32 v108, v224, v156
        v_mul_f32 v156, v149, v127
        v_fmac_f32 v109, v225, v156
        v_mul_f32 v156, v150, v127
        v_fmac_f32 v110, v226, v156
        v_mul_f32 v156, v151, v127
        v_fmac_f32 v111, v227, v156
        v_mul_f32 v156, v152, v127
        v_fmac_f32 v112, v228, v156
        v_mul_f32 v156, v153, v127
        v_fmac_f32 v113, v229, v156
        v_mul_f32 v156, v154, v127
        v_fmac_f32 v114, v230, v156
        v_mul_f32 v156, v155, v127
        v_fmac_f32 v115, v231, v156
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v138, s[8:9] offset:2048
        global_load_dwordx4 v[24:27], v139, s[8:9] offset:2048
        global_load_dwordx4 v[28:31], v140, s[8:9] offset:2048
        global_load_dwordx4 v[32:35], v141, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v138, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v139, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v140, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v141, s[8:9] offset:2560
        global_load_dwordx4 v[52:55], v138, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v139, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v140, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v141, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v138, s[8:9] offset:3584
        global_load_dwordx4 v[72:75], v139, s[8:9] offset:3584
        global_load_dwordx4 v[76:79], v140, s[8:9] offset:3584
        global_load_dwordx4 v[80:83], v141, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v12
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v12
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v12
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v12
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[20:21], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[24:25], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[28:29], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[32:33], 0
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v13
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v13
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v13
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v13
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[36:37], v[200:207]
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[40:41], v[208:215]
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[44:45], v[216:223]
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[48:49], v[224:231]
        // the block's rows' scales, 2^(e_w), from the eight scale bytes
        v_bfe_u32 v148, v116, 0, 8
        v_lshlrev_b32 v148, 23, v148
        v_bfe_u32 v149, v117, 8, 8
        v_lshlrev_b32 v149, 23, v149
        v_bfe_u32 v150, v118, 16, 8
        v_lshlrev_b32 v150, 23, v150
        v_bfe_u32 v151, v119, 24, 8
        v_lshlrev_b32 v151, 23, v151
        v_bfe_u32 v152, v116, 0, 8
        v_lshlrev_b32 v152, 23, v152
        v_bfe_u32 v153, v117, 8, 8
        v_lshlrev_b32 v153, 23, v153
        v_bfe_u32 v154, v118, 16, 8
        v_lshlrev_b32 v154, 23, v154
        v_bfe_u32 v155, v119, 24, 8
        v_lshlrev_b32 v155, 23, v155
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v124
        v_fmac_f32 v84, v200, v156
        v_mul_f32 v156, v149, v124
        v_fmac_f32 v85, v201, v156
        v_mul_f32 v156, v150, v124
        v_fmac_f32 v86, v202, v156
        v_mul_f32 v156, v151, v124
        v_fmac_f32 v87, v203, v156
        v_mul_f32 v156, v152, v124
        v_fmac_f32 v88, v204, v156
        v_mul_f32 v156, v153, v124
        v_fmac_f32 v89, v205, v156
        v_mul_f32 v156, v154, v124
        v_fmac_f32 v90, v206, v156
        v_mul_f32 v156, v155, v124
        v_fmac_f32 v91, v207, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v125
        v_fmac_f32 v92, v208, v156
        v_mul_f32 v156, v149, v125
        v_fmac_f32 v93, v209, v156
        v_mul_f32 v156, v150, v125
        v_fmac_f32 v94, v210, v156
        v_mul_f32 v156, v151, v125
        v_fmac_f32 v95, v211, v156
        v_mul_f32 v156, v152, v125
        v_fmac_f32 v96, v212, v156
        v_mul_f32 v156, v153, v125
        v_fmac_f32 v97, v213, v156
        v_mul_f32 v156, v154, v125
        v_fmac_f32 v98, v214, v156
        v_mul_f32 v156, v155, v125
        v_fmac_f32 v99, v215, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v126
        v_fmac_f32 v100, v216, v156
        v_mul_f32 v156, v149, v126
        v_fmac_f32 v101, v217, v156
        v_mul_f32 v156, v150, v126
        v_fmac_f32 v102, v218, v156
        v_mul_f32 v156, v151, v126
        v_fmac_f32 v103, v219, v156
        v_mul_f32 v156, v152, v126
        v_fmac_f32 v104, v220, v156
        v_mul_f32 v156, v153, v126
        v_fmac_f32 v105, v221, v156
        v_mul_f32 v156, v154, v126
        v_fmac_f32 v106, v222, v156
        v_mul_f32 v156, v155, v126
        v_fmac_f32 v107, v223, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v127
        v_fmac_f32 v108, v224, v156
        v_mul_f32 v156, v149, v127
        v_fmac_f32 v109, v225, v156
        v_mul_f32 v156, v150, v127
        v_fmac_f32 v110, v226, v156
        v_mul_f32 v156, v151, v127
        v_fmac_f32 v111, v227, v156
        v_mul_f32 v156, v152, v127
        v_fmac_f32 v112, v228, v156
        v_mul_f32 v156, v153, v127
        v_fmac_f32 v113, v229, v156
        v_mul_f32 v156, v154, v127
        v_fmac_f32 v114, v230, v156
        v_mul_f32 v156, v155, v127
        v_fmac_f32 v115, v231, v156
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v14
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v14
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v14
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v14
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[52:53], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[56:57], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[60:61], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[64:65], 0
        // E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in
        v_and_b32 v148, 0x07070707, v15
        v_perm_b32 v16, s23, s22, v148
        v_lshlrev_b32 v149, 4, v15
        v_and_b32 v149, 0x80808080, v149
        v_or_b32 v16, v16, v149
        v_lshrrev_b32 v148, 4, v15
        v_and_b32 v148, 0x07070707, v148
        v_perm_b32 v17, s23, s22, v148
        v_and_b32 v149, 0x80808080, v15
        v_or_b32 v17, v17, v149
        v_wmma_f32_16x16x16_fp8_fp8 v[200:207], v[16:17], v[68:69], v[200:207]
        v_wmma_f32_16x16x16_fp8_fp8 v[208:215], v[16:17], v[72:73], v[208:215]
        v_wmma_f32_16x16x16_fp8_fp8 v[216:223], v[16:17], v[76:77], v[216:223]
        v_wmma_f32_16x16x16_fp8_fp8 v[224:231], v[16:17], v[80:81], v[224:231]
        // the block's rows' scales, 2^(e_w), from the eight scale bytes
        v_bfe_u32 v148, v116, 0, 8
        v_lshlrev_b32 v148, 23, v148
        v_bfe_u32 v149, v117, 8, 8
        v_lshlrev_b32 v149, 23, v149
        v_bfe_u32 v150, v118, 16, 8
        v_lshlrev_b32 v150, 23, v150
        v_bfe_u32 v151, v119, 24, 8
        v_lshlrev_b32 v151, 23, v151
        v_bfe_u32 v152, v116, 0, 8
        v_lshlrev_b32 v152, 23, v152
        v_bfe_u32 v153, v117, 8, 8
        v_lshlrev_b32 v153, 23, v153
        v_bfe_u32 v154, v118, 16, 8
        v_lshlrev_b32 v154, 23, v154
        v_bfe_u32 v155, v119, 24, 8
        v_lshlrev_b32 v155, 23, v155
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v124
        v_fmac_f32 v84, v200, v156
        v_mul_f32 v156, v149, v124
        v_fmac_f32 v85, v201, v156
        v_mul_f32 v156, v150, v124
        v_fmac_f32 v86, v202, v156
        v_mul_f32 v156, v151, v124
        v_fmac_f32 v87, v203, v156
        v_mul_f32 v156, v152, v124
        v_fmac_f32 v88, v204, v156
        v_mul_f32 v156, v153, v124
        v_fmac_f32 v89, v205, v156
        v_mul_f32 v156, v154, v124
        v_fmac_f32 v90, v206, v156
        v_mul_f32 v156, v155, v124
        v_fmac_f32 v91, v207, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v125
        v_fmac_f32 v92, v208, v156
        v_mul_f32 v156, v149, v125
        v_fmac_f32 v93, v209, v156
        v_mul_f32 v156, v150, v125
        v_fmac_f32 v94, v210, v156
        v_mul_f32 v156, v151, v125
        v_fmac_f32 v95, v211, v156
        v_mul_f32 v156, v152, v125
        v_fmac_f32 v96, v212, v156
        v_mul_f32 v156, v153, v125
        v_fmac_f32 v97, v213, v156
        v_mul_f32 v156, v154, v125
        v_fmac_f32 v98, v214, v156
        v_mul_f32 v156, v155, v125
        v_fmac_f32 v99, v215, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v126
        v_fmac_f32 v100, v216, v156
        v_mul_f32 v156, v149, v126
        v_fmac_f32 v101, v217, v156
        v_mul_f32 v156, v150, v126
        v_fmac_f32 v102, v218, v156
        v_mul_f32 v156, v151, v126
        v_fmac_f32 v103, v219, v156
        v_mul_f32 v156, v152, v126
        v_fmac_f32 v104, v220, v156
        v_mul_f32 v156, v153, v126
        v_fmac_f32 v105, v221, v156
        v_mul_f32 v156, v154, v126
        v_fmac_f32 v106, v222, v156
        v_mul_f32 v156, v155, v126
        v_fmac_f32 v107, v223, v156
        // times the token's 2^(e_a), then into the running accumulator
        v_mul_f32 v156, v148, v127
        v_fmac_f32 v108, v224, v156
        v_mul_f32 v156, v149, v127
        v_fmac_f32 v109, v225, v156
        v_mul_f32 v156, v150, v127
        v_fmac_f32 v110, v226, v156
        v_mul_f32 v156, v151, v127
        v_fmac_f32 v111, v227, v156
        v_mul_f32 v156, v152, v127
        v_fmac_f32 v112, v228, v156
        v_mul_f32 v156, v153, v127
        v_fmac_f32 v113, v229, v156
        v_mul_f32 v156, v154, v127
        v_fmac_f32 v114, v230, v156
        v_mul_f32 v156, v155, v127
        v_fmac_f32 v115, v231, v156
        v_add_u32 v132, s26, v132
        v_add_u32 v133, s26, v133
        v_add_u32 v134, 8192, v134
        v_add_u32 v138, 8192, v138
        v_add_u32 v135, 8192, v135
        v_add_u32 v139, 8192, v139
        v_add_u32 v136, 8192, v136
        v_add_u32 v140, 8192, v140
        v_add_u32 v137, 8192, v137
        v_add_u32 v141, 8192, v141
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v146, 3, v4
        v_add_u32 v144, v143, v3
        v_mul_lo_u32 v144, s11, v144
        v_add_u32 v145, v142, v146
        v_add_u32 v144, v145, v144
        v_lshlrev_b32 v144, 2, v144
        global_store_dwordx4 v144, v[84:87], s[4:5]
        global_store_dwordx4 v144, v[88:91], s[4:5] offset:16
        v_add_u32 v144, v143, v3
        v_add_u32 v144, 16, v144
        v_mul_lo_u32 v144, s11, v144
        v_add_u32 v145, v142, v146
        v_add_u32 v144, v145, v144
        v_lshlrev_b32 v144, 2, v144
        global_store_dwordx4 v144, v[92:95], s[4:5]
        global_store_dwordx4 v144, v[96:99], s[4:5] offset:16
        v_add_u32 v144, v143, v3
        v_add_u32 v144, 32, v144
        v_mul_lo_u32 v144, s11, v144
        v_add_u32 v145, v142, v146
        v_add_u32 v144, v145, v144
        v_lshlrev_b32 v144, 2, v144
        global_store_dwordx4 v144, v[100:103], s[4:5]
        global_store_dwordx4 v144, v[104:107], s[4:5] offset:16
        v_add_u32 v144, v143, v3
        v_add_u32 v144, 48, v144
        v_mul_lo_u32 v144, s11, v144
        v_add_u32 v145, v142, v146
        v_add_u32 v144, v145, v144
        v_lshlrev_b32 v144, 2, v144
        global_store_dwordx4 v144, v[108:111], s[4:5]
        global_store_dwordx4 v144, v[112:115], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
