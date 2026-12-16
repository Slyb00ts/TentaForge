// =============================================================================
// File: f16_gemm_f16_t128_gfx1201_v1.s
// Description: gfx1201 F16 matrix product on half-precision WMMA over a row-major plane: each lane's eight values of a group are two byte permutes a dword pair into the activation tile's order.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj f16_gemm_f16_t128_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s25, s[0:1], 0x78
        // the mirror and the tokens it takes (TF-P02-095 S22; zero for none)
        s_load_dwordx2 s[34:35], s[0:1], 0x70
        s_load_dword s33, s[0:1], 0x6c
        // the narrowed copy's scale, 2^k's bits (zero for none: the file's own half values)
        s_load_dword s22, s[0:1], 0xb8
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 128
        s_lshl_b32 s19, s15, 7
        // A shift of zero is row-major and anything else is a group stride with an offset
        // inside it, exactly as for the other resident products.
        s_mul_i32 s18, s10, 512
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 512, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        v_and_b32 v192, 7, v2
        v_mul_u32_u24 v190, 16, v192
        v_add_u32 v190, s17, v190
        v_lshrrev_b32 v191, 3, v2
        v_mul_u32_u24 v191, 128, v191
        v_add_u32 v191, s19, v191
        // this lane's half of every group: sixteen bytes a half
        v_lshlrev_b32 v193, 4, v4
        v_add_u32 v192, v190, v3
        v_lshrrev_b32 v196, s25, v192
        v_mul_lo_u32 v172, s18, v196
        v_and_b32 v196, s27, v192
        v_mul_u32_u24 v196, 512, v196
        v_add_u32 v172, v196, v172
        v_add_u32 v173, v193, v172
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v194, 4, v1
        v_lshrrev_b32 v195, 4, v191
        v_add_u32 v192, 0, v195
        v_mul_lo_u32 v174, s20, v192
        v_add_u32 v174, v194, v174
        v_add_u32 v182, 0x1000, v174
        v_add_u32 v192, 1, v195
        v_mul_lo_u32 v175, s20, v192
        v_add_u32 v175, v194, v175
        v_add_u32 v183, 0x1000, v175
        v_add_u32 v192, 2, v195
        v_mul_lo_u32 v176, s20, v192
        v_add_u32 v176, v194, v176
        v_add_u32 v184, 0x1000, v176
        v_add_u32 v192, 3, v195
        v_mul_lo_u32 v177, s20, v192
        v_add_u32 v177, v194, v177
        v_add_u32 v185, 0x1000, v177
        v_add_u32 v192, 4, v195
        v_mul_lo_u32 v178, s20, v192
        v_add_u32 v178, v194, v178
        v_add_u32 v186, 0x1000, v178
        v_add_u32 v192, 5, v195
        v_mul_lo_u32 v179, s20, v192
        v_add_u32 v179, v194, v179
        v_add_u32 v187, 0x1000, v179
        v_add_u32 v192, 6, v195
        v_mul_lo_u32 v180, s20, v192
        v_add_u32 v180, v194, v180
        v_add_u32 v188, 0x1000, v180
        v_add_u32 v192, 7, v195
        v_mul_lo_u32 v181, s20, v192
        v_add_u32 v181, v194, v181
        v_add_u32 v189, 0x1000, v181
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
        s_mov_b32 s21, 0
.Lsuperblock:
        // two half blocks of eight groups
        global_load_dwordx4 v[8:11], v173, s[6:7] offset:0
        global_load_dwordx4 v[12:15], v173, s[6:7] offset:32
        global_load_dwordx4 v[16:19], v173, s[6:7] offset:64
        global_load_dwordx4 v[20:23], v173, s[6:7] offset:96
        global_load_dwordx4 v[24:27], v173, s[6:7] offset:128
        global_load_dwordx4 v[28:31], v173, s[6:7] offset:160
        global_load_dwordx4 v[32:35], v173, s[6:7] offset:192
        global_load_dwordx4 v[36:39], v173, s[6:7] offset:224
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v174, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v175, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v176, s[8:9] offset:0
        global_load_dwordx4 v[56:59], v177, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v178, s[8:9] offset:0
        global_load_dwordx4 v[64:67], v179, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v180, s[8:9] offset:0
        global_load_dwordx4 v[72:75], v181, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v174, s[8:9] offset:512
        global_load_dwordx4 v[80:83], v175, s[8:9] offset:512
        global_load_dwordx4 v[84:87], v176, s[8:9] offset:512
        global_load_dwordx4 v[88:91], v177, s[8:9] offset:512
        global_load_dwordx4 v[92:95], v178, s[8:9] offset:512
        global_load_dwordx4 v[96:99], v179, s[8:9] offset:512
        global_load_dwordx4 v[100:103], v180, s[8:9] offset:512
        global_load_dwordx4 v[104:107], v181, s[8:9] offset:512
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v9, v8, 0x05040100
        v_perm_b32 v41, v9, v8, 0x07060302
        v_perm_b32 v42, v11, v10, 0x05040100
        v_perm_b32 v43, v11, v10, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[44:47], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[48:51], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[52:55], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[56:59], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[60:63], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[64:67], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[68:71], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[72:75], v[164:171]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v13, v12, 0x05040100
        v_perm_b32 v41, v13, v12, 0x07060302
        v_perm_b32 v42, v15, v14, 0x05040100
        v_perm_b32 v43, v15, v14, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[80:83], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[84:87], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[88:91], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[92:95], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[96:99], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[100:103], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[104:107], v[164:171]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v174, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v175, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v176, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v177, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v178, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v179, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v180, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v181, s[8:9] offset:1024
        global_load_dwordx4 v[76:79], v174, s[8:9] offset:1536
        global_load_dwordx4 v[80:83], v175, s[8:9] offset:1536
        global_load_dwordx4 v[84:87], v176, s[8:9] offset:1536
        global_load_dwordx4 v[88:91], v177, s[8:9] offset:1536
        global_load_dwordx4 v[92:95], v178, s[8:9] offset:1536
        global_load_dwordx4 v[96:99], v179, s[8:9] offset:1536
        global_load_dwordx4 v[100:103], v180, s[8:9] offset:1536
        global_load_dwordx4 v[104:107], v181, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v17, v16, 0x05040100
        v_perm_b32 v41, v17, v16, 0x07060302
        v_perm_b32 v42, v19, v18, 0x05040100
        v_perm_b32 v43, v19, v18, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[44:47], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[48:51], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[52:55], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[56:59], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[60:63], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[64:67], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[68:71], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[72:75], v[164:171]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v21, v20, 0x05040100
        v_perm_b32 v41, v21, v20, 0x07060302
        v_perm_b32 v42, v23, v22, 0x05040100
        v_perm_b32 v43, v23, v22, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[80:83], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[84:87], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[88:91], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[92:95], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[96:99], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[100:103], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[104:107], v[164:171]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v174, s[8:9] offset:2048
        global_load_dwordx4 v[48:51], v175, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v176, s[8:9] offset:2048
        global_load_dwordx4 v[56:59], v177, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v178, s[8:9] offset:2048
        global_load_dwordx4 v[64:67], v179, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v180, s[8:9] offset:2048
        global_load_dwordx4 v[72:75], v181, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v174, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v175, s[8:9] offset:2560
        global_load_dwordx4 v[84:87], v176, s[8:9] offset:2560
        global_load_dwordx4 v[88:91], v177, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v178, s[8:9] offset:2560
        global_load_dwordx4 v[96:99], v179, s[8:9] offset:2560
        global_load_dwordx4 v[100:103], v180, s[8:9] offset:2560
        global_load_dwordx4 v[104:107], v181, s[8:9] offset:2560
        s_wait_loadcnt 0x0
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v25, v24, 0x05040100
        v_perm_b32 v41, v25, v24, 0x07060302
        v_perm_b32 v42, v27, v26, 0x05040100
        v_perm_b32 v43, v27, v26, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[44:47], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[48:51], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[52:55], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[56:59], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[60:63], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[64:67], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[68:71], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[72:75], v[164:171]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v29, v28, 0x05040100
        v_perm_b32 v41, v29, v28, 0x07060302
        v_perm_b32 v42, v31, v30, 0x05040100
        v_perm_b32 v43, v31, v30, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[80:83], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[84:87], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[88:91], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[92:95], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[96:99], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[100:103], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[104:107], v[164:171]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v174, s[8:9] offset:3072
        global_load_dwordx4 v[48:51], v175, s[8:9] offset:3072
        global_load_dwordx4 v[52:55], v176, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v177, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v178, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v179, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v180, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v181, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v174, s[8:9] offset:3584
        global_load_dwordx4 v[80:83], v175, s[8:9] offset:3584
        global_load_dwordx4 v[84:87], v176, s[8:9] offset:3584
        global_load_dwordx4 v[88:91], v177, s[8:9] offset:3584
        global_load_dwordx4 v[92:95], v178, s[8:9] offset:3584
        global_load_dwordx4 v[96:99], v179, s[8:9] offset:3584
        global_load_dwordx4 v[100:103], v180, s[8:9] offset:3584
        global_load_dwordx4 v[104:107], v181, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v33, v32, 0x05040100
        v_perm_b32 v41, v33, v32, 0x07060302
        v_perm_b32 v42, v35, v34, 0x05040100
        v_perm_b32 v43, v35, v34, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[44:47], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[48:51], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[52:55], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[56:59], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[60:63], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[64:67], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[68:71], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[72:75], v[164:171]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v37, v36, 0x05040100
        v_perm_b32 v41, v37, v36, 0x07060302
        v_perm_b32 v42, v39, v38, 0x05040100
        v_perm_b32 v43, v39, v38, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[80:83], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[84:87], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[88:91], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[92:95], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[96:99], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[100:103], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[104:107], v[164:171]
        global_load_dwordx4 v[8:11], v173, s[6:7] offset:256
        global_load_dwordx4 v[12:15], v173, s[6:7] offset:288
        global_load_dwordx4 v[16:19], v173, s[6:7] offset:320
        global_load_dwordx4 v[20:23], v173, s[6:7] offset:352
        global_load_dwordx4 v[24:27], v173, s[6:7] offset:384
        global_load_dwordx4 v[28:31], v173, s[6:7] offset:416
        global_load_dwordx4 v[32:35], v173, s[6:7] offset:448
        global_load_dwordx4 v[36:39], v173, s[6:7] offset:480
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v182, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v183, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v184, s[8:9] offset:0
        global_load_dwordx4 v[56:59], v185, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v186, s[8:9] offset:0
        global_load_dwordx4 v[64:67], v187, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v188, s[8:9] offset:0
        global_load_dwordx4 v[72:75], v189, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v182, s[8:9] offset:512
        global_load_dwordx4 v[80:83], v183, s[8:9] offset:512
        global_load_dwordx4 v[84:87], v184, s[8:9] offset:512
        global_load_dwordx4 v[88:91], v185, s[8:9] offset:512
        global_load_dwordx4 v[92:95], v186, s[8:9] offset:512
        global_load_dwordx4 v[96:99], v187, s[8:9] offset:512
        global_load_dwordx4 v[100:103], v188, s[8:9] offset:512
        global_load_dwordx4 v[104:107], v189, s[8:9] offset:512
        s_wait_loadcnt 0x0
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v9, v8, 0x05040100
        v_perm_b32 v41, v9, v8, 0x07060302
        v_perm_b32 v42, v11, v10, 0x05040100
        v_perm_b32 v43, v11, v10, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[44:47], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[48:51], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[52:55], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[56:59], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[60:63], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[64:67], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[68:71], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[72:75], v[164:171]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v13, v12, 0x05040100
        v_perm_b32 v41, v13, v12, 0x07060302
        v_perm_b32 v42, v15, v14, 0x05040100
        v_perm_b32 v43, v15, v14, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[80:83], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[84:87], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[88:91], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[92:95], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[96:99], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[100:103], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[104:107], v[164:171]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v182, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v183, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v184, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v185, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v186, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v187, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v188, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v189, s[8:9] offset:1024
        global_load_dwordx4 v[76:79], v182, s[8:9] offset:1536
        global_load_dwordx4 v[80:83], v183, s[8:9] offset:1536
        global_load_dwordx4 v[84:87], v184, s[8:9] offset:1536
        global_load_dwordx4 v[88:91], v185, s[8:9] offset:1536
        global_load_dwordx4 v[92:95], v186, s[8:9] offset:1536
        global_load_dwordx4 v[96:99], v187, s[8:9] offset:1536
        global_load_dwordx4 v[100:103], v188, s[8:9] offset:1536
        global_load_dwordx4 v[104:107], v189, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v17, v16, 0x05040100
        v_perm_b32 v41, v17, v16, 0x07060302
        v_perm_b32 v42, v19, v18, 0x05040100
        v_perm_b32 v43, v19, v18, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[44:47], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[48:51], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[52:55], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[56:59], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[60:63], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[64:67], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[68:71], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[72:75], v[164:171]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v21, v20, 0x05040100
        v_perm_b32 v41, v21, v20, 0x07060302
        v_perm_b32 v42, v23, v22, 0x05040100
        v_perm_b32 v43, v23, v22, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[80:83], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[84:87], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[88:91], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[92:95], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[96:99], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[100:103], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[104:107], v[164:171]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v182, s[8:9] offset:2048
        global_load_dwordx4 v[48:51], v183, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v184, s[8:9] offset:2048
        global_load_dwordx4 v[56:59], v185, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v186, s[8:9] offset:2048
        global_load_dwordx4 v[64:67], v187, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v188, s[8:9] offset:2048
        global_load_dwordx4 v[72:75], v189, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v182, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v183, s[8:9] offset:2560
        global_load_dwordx4 v[84:87], v184, s[8:9] offset:2560
        global_load_dwordx4 v[88:91], v185, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v186, s[8:9] offset:2560
        global_load_dwordx4 v[96:99], v187, s[8:9] offset:2560
        global_load_dwordx4 v[100:103], v188, s[8:9] offset:2560
        global_load_dwordx4 v[104:107], v189, s[8:9] offset:2560
        s_wait_loadcnt 0x0
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v25, v24, 0x05040100
        v_perm_b32 v41, v25, v24, 0x07060302
        v_perm_b32 v42, v27, v26, 0x05040100
        v_perm_b32 v43, v27, v26, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[44:47], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[48:51], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[52:55], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[56:59], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[60:63], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[64:67], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[68:71], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[72:75], v[164:171]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v29, v28, 0x05040100
        v_perm_b32 v41, v29, v28, 0x07060302
        v_perm_b32 v42, v31, v30, 0x05040100
        v_perm_b32 v43, v31, v30, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[80:83], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[84:87], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[88:91], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[92:95], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[96:99], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[100:103], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[104:107], v[164:171]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v182, s[8:9] offset:3072
        global_load_dwordx4 v[48:51], v183, s[8:9] offset:3072
        global_load_dwordx4 v[52:55], v184, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v185, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v186, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v187, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v188, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v189, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v182, s[8:9] offset:3584
        global_load_dwordx4 v[80:83], v183, s[8:9] offset:3584
        global_load_dwordx4 v[84:87], v184, s[8:9] offset:3584
        global_load_dwordx4 v[88:91], v185, s[8:9] offset:3584
        global_load_dwordx4 v[92:95], v186, s[8:9] offset:3584
        global_load_dwordx4 v[96:99], v187, s[8:9] offset:3584
        global_load_dwordx4 v[100:103], v188, s[8:9] offset:3584
        global_load_dwordx4 v[104:107], v189, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v33, v32, 0x05040100
        v_perm_b32 v41, v33, v32, 0x07060302
        v_perm_b32 v42, v35, v34, 0x05040100
        v_perm_b32 v43, v35, v34, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[44:47], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[48:51], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[52:55], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[56:59], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[60:63], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[64:67], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[68:71], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[72:75], v[164:171]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v37, v36, 0x05040100
        v_perm_b32 v41, v37, v36, 0x07060302
        v_perm_b32 v42, v39, v38, 0x05040100
        v_perm_b32 v43, v39, v38, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[80:83], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[84:87], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[88:91], v[132:139]
        v_wmma_f32_16x16x16_f16 v[140:147], v[40:43], v[92:95], v[140:147]
        v_wmma_f32_16x16x16_f16 v[148:155], v[40:43], v[96:99], v[148:155]
        v_wmma_f32_16x16x16_f16 v[156:163], v[40:43], v[100:103], v[156:163]
        v_wmma_f32_16x16x16_f16 v[164:171], v[40:43], v[104:107], v[164:171]
        v_add_u32 v172, s26, v172
        v_add_u32 v173, s26, v173
        v_add_u32 v174, 8192, v174
        v_add_u32 v182, 8192, v182
        v_add_u32 v175, 8192, v175
        v_add_u32 v183, 8192, v183
        v_add_u32 v176, 8192, v176
        v_add_u32 v184, 8192, v184
        v_add_u32 v177, 8192, v177
        v_add_u32 v185, 8192, v185
        v_add_u32 v178, 8192, v178
        v_add_u32 v186, 8192, v186
        v_add_u32 v179, 8192, v179
        v_add_u32 v187, 8192, v187
        v_add_u32 v180, 8192, v180
        v_add_u32 v188, 8192, v188
        v_add_u32 v181, 8192, v181
        v_add_u32 v189, 8192, v189
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // a copy narrowed from BF16 at 2^k gives its 2^-k back, exactly as the BF16 form does; zero none
        s_cmp_eq_u32 s22, 0
        s_cbranch_scc1 .Lunscaled
        s_sub_u32 s23, 0x7f000000, s22
        v_mul_f32 v108, s23, v108
        v_mul_f32 v109, s23, v109
        v_mul_f32 v110, s23, v110
        v_mul_f32 v111, s23, v111
        v_mul_f32 v112, s23, v112
        v_mul_f32 v113, s23, v113
        v_mul_f32 v114, s23, v114
        v_mul_f32 v115, s23, v115
        v_mul_f32 v116, s23, v116
        v_mul_f32 v117, s23, v117
        v_mul_f32 v118, s23, v118
        v_mul_f32 v119, s23, v119
        v_mul_f32 v120, s23, v120
        v_mul_f32 v121, s23, v121
        v_mul_f32 v122, s23, v122
        v_mul_f32 v123, s23, v123
        v_mul_f32 v124, s23, v124
        v_mul_f32 v125, s23, v125
        v_mul_f32 v126, s23, v126
        v_mul_f32 v127, s23, v127
        v_mul_f32 v128, s23, v128
        v_mul_f32 v129, s23, v129
        v_mul_f32 v130, s23, v130
        v_mul_f32 v131, s23, v131
        v_mul_f32 v132, s23, v132
        v_mul_f32 v133, s23, v133
        v_mul_f32 v134, s23, v134
        v_mul_f32 v135, s23, v135
        v_mul_f32 v136, s23, v136
        v_mul_f32 v137, s23, v137
        v_mul_f32 v138, s23, v138
        v_mul_f32 v139, s23, v139
        v_mul_f32 v140, s23, v140
        v_mul_f32 v141, s23, v141
        v_mul_f32 v142, s23, v142
        v_mul_f32 v143, s23, v143
        v_mul_f32 v144, s23, v144
        v_mul_f32 v145, s23, v145
        v_mul_f32 v146, s23, v146
        v_mul_f32 v147, s23, v147
        v_mul_f32 v148, s23, v148
        v_mul_f32 v149, s23, v149
        v_mul_f32 v150, s23, v150
        v_mul_f32 v151, s23, v151
        v_mul_f32 v152, s23, v152
        v_mul_f32 v153, s23, v153
        v_mul_f32 v154, s23, v154
        v_mul_f32 v155, s23, v155
        v_mul_f32 v156, s23, v156
        v_mul_f32 v157, s23, v157
        v_mul_f32 v158, s23, v158
        v_mul_f32 v159, s23, v159
        v_mul_f32 v160, s23, v160
        v_mul_f32 v161, s23, v161
        v_mul_f32 v162, s23, v162
        v_mul_f32 v163, s23, v163
        v_mul_f32 v164, s23, v164
        v_mul_f32 v165, s23, v165
        v_mul_f32 v166, s23, v166
        v_mul_f32 v167, s23, v167
        v_mul_f32 v168, s23, v168
        v_mul_f32 v169, s23, v169
        v_mul_f32 v170, s23, v170
        v_mul_f32 v171, s23, v171
.Lunscaled:
        // the result, token major
        v_lshlrev_b32 v194, 3, v4
        v_add_u32 v192, v191, v3
        v_mul_lo_u32 v192, s11, v192
        v_add_u32 v193, v190, v194
        v_add_u32 v192, v193, v192
        v_lshlrev_b32 v192, 2, v192
        global_store_dwordx4 v192, v[108:111], s[4:5]
        global_store_dwordx4 v192, v[112:115], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror0
        v_add_u32 v193, v191, v3
        v_cmp_gt_u32 vcc_lo, s33, v193
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v192, v[108:111], s[34:35]
        global_store_dwordx4 v192, v[112:115], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror0:
        v_add_u32 v192, v191, v3
        v_add_u32 v192, 16, v192
        v_mul_lo_u32 v192, s11, v192
        v_add_u32 v193, v190, v194
        v_add_u32 v192, v193, v192
        v_lshlrev_b32 v192, 2, v192
        global_store_dwordx4 v192, v[116:119], s[4:5]
        global_store_dwordx4 v192, v[120:123], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror1
        v_add_u32 v193, v191, v3
        v_add_u32 v193, 16, v193
        v_cmp_gt_u32 vcc_lo, s33, v193
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v192, v[116:119], s[34:35]
        global_store_dwordx4 v192, v[120:123], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror1:
        v_add_u32 v192, v191, v3
        v_add_u32 v192, 32, v192
        v_mul_lo_u32 v192, s11, v192
        v_add_u32 v193, v190, v194
        v_add_u32 v192, v193, v192
        v_lshlrev_b32 v192, 2, v192
        global_store_dwordx4 v192, v[124:127], s[4:5]
        global_store_dwordx4 v192, v[128:131], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror2
        v_add_u32 v193, v191, v3
        v_add_u32 v193, 32, v193
        v_cmp_gt_u32 vcc_lo, s33, v193
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v192, v[124:127], s[34:35]
        global_store_dwordx4 v192, v[128:131], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror2:
        v_add_u32 v192, v191, v3
        v_add_u32 v192, 48, v192
        v_mul_lo_u32 v192, s11, v192
        v_add_u32 v193, v190, v194
        v_add_u32 v192, v193, v192
        v_lshlrev_b32 v192, 2, v192
        global_store_dwordx4 v192, v[132:135], s[4:5]
        global_store_dwordx4 v192, v[136:139], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror3
        v_add_u32 v193, v191, v3
        v_add_u32 v193, 48, v193
        v_cmp_gt_u32 vcc_lo, s33, v193
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v192, v[132:135], s[34:35]
        global_store_dwordx4 v192, v[136:139], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror3:
        v_add_u32 v192, v191, v3
        v_add_u32 v192, 64, v192
        v_mul_lo_u32 v192, s11, v192
        v_add_u32 v193, v190, v194
        v_add_u32 v192, v193, v192
        v_lshlrev_b32 v192, 2, v192
        global_store_dwordx4 v192, v[140:143], s[4:5]
        global_store_dwordx4 v192, v[144:147], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror4
        v_add_u32 v193, v191, v3
        v_add_u32 v193, 64, v193
        v_cmp_gt_u32 vcc_lo, s33, v193
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v192, v[140:143], s[34:35]
        global_store_dwordx4 v192, v[144:147], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror4:
        v_add_u32 v192, v191, v3
        v_add_u32 v192, 80, v192
        v_mul_lo_u32 v192, s11, v192
        v_add_u32 v193, v190, v194
        v_add_u32 v192, v193, v192
        v_lshlrev_b32 v192, 2, v192
        global_store_dwordx4 v192, v[148:151], s[4:5]
        global_store_dwordx4 v192, v[152:155], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror5
        v_add_u32 v193, v191, v3
        v_add_u32 v193, 80, v193
        v_cmp_gt_u32 vcc_lo, s33, v193
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v192, v[148:151], s[34:35]
        global_store_dwordx4 v192, v[152:155], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror5:
        v_add_u32 v192, v191, v3
        v_add_u32 v192, 96, v192
        v_mul_lo_u32 v192, s11, v192
        v_add_u32 v193, v190, v194
        v_add_u32 v192, v193, v192
        v_lshlrev_b32 v192, 2, v192
        global_store_dwordx4 v192, v[156:159], s[4:5]
        global_store_dwordx4 v192, v[160:163], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror6
        v_add_u32 v193, v191, v3
        v_add_u32 v193, 96, v193
        v_cmp_gt_u32 vcc_lo, s33, v193
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v192, v[156:159], s[34:35]
        global_store_dwordx4 v192, v[160:163], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror6:
        v_add_u32 v192, v191, v3
        v_add_u32 v192, 112, v192
        v_mul_lo_u32 v192, s11, v192
        v_add_u32 v193, v190, v194
        v_add_u32 v192, v193, v192
        v_lshlrev_b32 v192, 2, v192
        global_store_dwordx4 v192, v[164:167], s[4:5]
        global_store_dwordx4 v192, v[168:171], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror7
        v_add_u32 v193, v191, v3
        v_add_u32 v193, 112, v193
        v_cmp_gt_u32 vcc_lo, s33, v193
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v192, v[164:167], s[34:35]
        global_store_dwordx4 v192, v[168:171], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror7:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
