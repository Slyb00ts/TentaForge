// =============================================================================
// File: f16_gemm_f16_gfx1201_v1.s
// Description: gfx1201 F16 matrix product on half-precision WMMA over a row-major plane: each lane's eight values of a group are two byte permutes a dword pair into the activation tile's order.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj f16_gemm_f16_gfx1201_v1.s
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
        s_lshl_b32 s19, s15, 6
        // A shift of zero is row-major and anything else is a group stride with an offset
        // inside it, exactly as for the other resident products.
        s_mul_i32 s18, s10, 512
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 512, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        v_and_b32 v152, 7, v2
        v_mul_u32_u24 v150, 16, v152
        v_add_u32 v150, s17, v150
        v_lshrrev_b32 v151, 3, v2
        v_mul_u32_u24 v151, 64, v151
        v_add_u32 v151, s19, v151
        // this lane's half of every group: sixteen bytes a half
        v_lshlrev_b32 v153, 4, v4
        v_add_u32 v152, v150, v3
        v_lshrrev_b32 v156, s25, v152
        v_mul_lo_u32 v140, s18, v156
        v_and_b32 v156, s27, v152
        v_mul_u32_u24 v156, 512, v156
        v_add_u32 v140, v156, v140
        v_add_u32 v141, v153, v140
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v154, 4, v1
        v_lshrrev_b32 v155, 4, v151
        v_add_u32 v152, 0, v155
        v_mul_lo_u32 v142, s20, v152
        v_add_u32 v142, v154, v142
        v_add_u32 v146, 0x1000, v142
        v_add_u32 v152, 1, v155
        v_mul_lo_u32 v143, s20, v152
        v_add_u32 v143, v154, v143
        v_add_u32 v147, 0x1000, v143
        v_add_u32 v152, 2, v155
        v_mul_lo_u32 v144, s20, v152
        v_add_u32 v144, v154, v144
        v_add_u32 v148, 0x1000, v144
        v_add_u32 v152, 3, v155
        v_mul_lo_u32 v145, s20, v152
        v_add_u32 v145, v154, v145
        v_add_u32 v149, 0x1000, v145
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
        // two half blocks of eight groups
        global_load_dwordx4 v[8:11], v141, s[6:7] offset:0
        global_load_dwordx4 v[12:15], v141, s[6:7] offset:32
        global_load_dwordx4 v[16:19], v141, s[6:7] offset:64
        global_load_dwordx4 v[20:23], v141, s[6:7] offset:96
        global_load_dwordx4 v[24:27], v141, s[6:7] offset:128
        global_load_dwordx4 v[28:31], v141, s[6:7] offset:160
        global_load_dwordx4 v[32:35], v141, s[6:7] offset:192
        global_load_dwordx4 v[36:39], v141, s[6:7] offset:224
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v142, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v143, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v144, s[8:9] offset:0
        global_load_dwordx4 v[56:59], v145, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v142, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v143, s[8:9] offset:512
        global_load_dwordx4 v[68:71], v144, s[8:9] offset:512
        global_load_dwordx4 v[72:75], v145, s[8:9] offset:512
        global_load_dwordx4 v[76:79], v142, s[8:9] offset:1024
        global_load_dwordx4 v[80:83], v143, s[8:9] offset:1024
        global_load_dwordx4 v[84:87], v144, s[8:9] offset:1024
        global_load_dwordx4 v[88:91], v145, s[8:9] offset:1024
        global_load_dwordx4 v[92:95], v142, s[8:9] offset:1536
        global_load_dwordx4 v[96:99], v143, s[8:9] offset:1536
        global_load_dwordx4 v[100:103], v144, s[8:9] offset:1536
        global_load_dwordx4 v[104:107], v145, s[8:9] offset:1536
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
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v13, v12, 0x05040100
        v_perm_b32 v41, v13, v12, 0x07060302
        v_perm_b32 v42, v15, v14, 0x05040100
        v_perm_b32 v43, v15, v14, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[60:63], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[64:67], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[68:71], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[72:75], v[132:139]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v17, v16, 0x05040100
        v_perm_b32 v41, v17, v16, 0x07060302
        v_perm_b32 v42, v19, v18, 0x05040100
        v_perm_b32 v43, v19, v18, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[80:83], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[84:87], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[88:91], v[132:139]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v21, v20, 0x05040100
        v_perm_b32 v41, v21, v20, 0x07060302
        v_perm_b32 v42, v23, v22, 0x05040100
        v_perm_b32 v43, v23, v22, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[92:95], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[96:99], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[100:103], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[104:107], v[132:139]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v142, s[8:9] offset:2048
        global_load_dwordx4 v[48:51], v143, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v144, s[8:9] offset:2048
        global_load_dwordx4 v[56:59], v145, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v142, s[8:9] offset:2560
        global_load_dwordx4 v[64:67], v143, s[8:9] offset:2560
        global_load_dwordx4 v[68:71], v144, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v145, s[8:9] offset:2560
        global_load_dwordx4 v[76:79], v142, s[8:9] offset:3072
        global_load_dwordx4 v[80:83], v143, s[8:9] offset:3072
        global_load_dwordx4 v[84:87], v144, s[8:9] offset:3072
        global_load_dwordx4 v[88:91], v145, s[8:9] offset:3072
        global_load_dwordx4 v[92:95], v142, s[8:9] offset:3584
        global_load_dwordx4 v[96:99], v143, s[8:9] offset:3584
        global_load_dwordx4 v[100:103], v144, s[8:9] offset:3584
        global_load_dwordx4 v[104:107], v145, s[8:9] offset:3584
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
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v29, v28, 0x05040100
        v_perm_b32 v41, v29, v28, 0x07060302
        v_perm_b32 v42, v31, v30, 0x05040100
        v_perm_b32 v43, v31, v30, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[60:63], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[64:67], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[68:71], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[72:75], v[132:139]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v33, v32, 0x05040100
        v_perm_b32 v41, v33, v32, 0x07060302
        v_perm_b32 v42, v35, v34, 0x05040100
        v_perm_b32 v43, v35, v34, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[80:83], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[84:87], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[88:91], v[132:139]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v37, v36, 0x05040100
        v_perm_b32 v41, v37, v36, 0x07060302
        v_perm_b32 v42, v39, v38, 0x05040100
        v_perm_b32 v43, v39, v38, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[92:95], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[96:99], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[100:103], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[104:107], v[132:139]
        global_load_dwordx4 v[8:11], v141, s[6:7] offset:256
        global_load_dwordx4 v[12:15], v141, s[6:7] offset:288
        global_load_dwordx4 v[16:19], v141, s[6:7] offset:320
        global_load_dwordx4 v[20:23], v141, s[6:7] offset:352
        global_load_dwordx4 v[24:27], v141, s[6:7] offset:384
        global_load_dwordx4 v[28:31], v141, s[6:7] offset:416
        global_load_dwordx4 v[32:35], v141, s[6:7] offset:448
        global_load_dwordx4 v[36:39], v141, s[6:7] offset:480
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v146, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v147, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v148, s[8:9] offset:0
        global_load_dwordx4 v[56:59], v149, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v146, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v147, s[8:9] offset:512
        global_load_dwordx4 v[68:71], v148, s[8:9] offset:512
        global_load_dwordx4 v[72:75], v149, s[8:9] offset:512
        global_load_dwordx4 v[76:79], v146, s[8:9] offset:1024
        global_load_dwordx4 v[80:83], v147, s[8:9] offset:1024
        global_load_dwordx4 v[84:87], v148, s[8:9] offset:1024
        global_load_dwordx4 v[88:91], v149, s[8:9] offset:1024
        global_load_dwordx4 v[92:95], v146, s[8:9] offset:1536
        global_load_dwordx4 v[96:99], v147, s[8:9] offset:1536
        global_load_dwordx4 v[100:103], v148, s[8:9] offset:1536
        global_load_dwordx4 v[104:107], v149, s[8:9] offset:1536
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
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v13, v12, 0x05040100
        v_perm_b32 v41, v13, v12, 0x07060302
        v_perm_b32 v42, v15, v14, 0x05040100
        v_perm_b32 v43, v15, v14, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[60:63], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[64:67], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[68:71], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[72:75], v[132:139]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v17, v16, 0x05040100
        v_perm_b32 v41, v17, v16, 0x07060302
        v_perm_b32 v42, v19, v18, 0x05040100
        v_perm_b32 v43, v19, v18, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[80:83], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[84:87], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[88:91], v[132:139]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v21, v20, 0x05040100
        v_perm_b32 v41, v21, v20, 0x07060302
        v_perm_b32 v42, v23, v22, 0x05040100
        v_perm_b32 v43, v23, v22, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[92:95], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[96:99], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[100:103], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[104:107], v[132:139]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v146, s[8:9] offset:2048
        global_load_dwordx4 v[48:51], v147, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v148, s[8:9] offset:2048
        global_load_dwordx4 v[56:59], v149, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v146, s[8:9] offset:2560
        global_load_dwordx4 v[64:67], v147, s[8:9] offset:2560
        global_load_dwordx4 v[68:71], v148, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v149, s[8:9] offset:2560
        global_load_dwordx4 v[76:79], v146, s[8:9] offset:3072
        global_load_dwordx4 v[80:83], v147, s[8:9] offset:3072
        global_load_dwordx4 v[84:87], v148, s[8:9] offset:3072
        global_load_dwordx4 v[88:91], v149, s[8:9] offset:3072
        global_load_dwordx4 v[92:95], v146, s[8:9] offset:3584
        global_load_dwordx4 v[96:99], v147, s[8:9] offset:3584
        global_load_dwordx4 v[100:103], v148, s[8:9] offset:3584
        global_load_dwordx4 v[104:107], v149, s[8:9] offset:3584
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
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v29, v28, 0x05040100
        v_perm_b32 v41, v29, v28, 0x07060302
        v_perm_b32 v42, v31, v30, 0x05040100
        v_perm_b32 v43, v31, v30, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[60:63], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[64:67], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[68:71], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[72:75], v[132:139]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v33, v32, 0x05040100
        v_perm_b32 v41, v33, v32, 0x07060302
        v_perm_b32 v42, v35, v34, 0x05040100
        v_perm_b32 v43, v35, v34, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[80:83], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[84:87], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[88:91], v[132:139]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v37, v36, 0x05040100
        v_perm_b32 v41, v37, v36, 0x07060302
        v_perm_b32 v42, v39, v38, 0x05040100
        v_perm_b32 v43, v39, v38, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[92:95], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[96:99], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[40:43], v[100:103], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[40:43], v[104:107], v[132:139]
        v_add_u32 v140, s26, v140
        v_add_u32 v141, s26, v141
        v_add_u32 v142, 8192, v142
        v_add_u32 v146, 8192, v146
        v_add_u32 v143, 8192, v143
        v_add_u32 v147, 8192, v147
        v_add_u32 v144, 8192, v144
        v_add_u32 v148, 8192, v148
        v_add_u32 v145, 8192, v145
        v_add_u32 v149, 8192, v149
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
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
.Lunscaled:
        // the result, token major
        v_lshlrev_b32 v154, 3, v4
        v_add_u32 v152, v151, v3
        v_mul_lo_u32 v152, s11, v152
        v_add_u32 v153, v150, v154
        v_add_u32 v152, v153, v152
        v_lshlrev_b32 v152, 2, v152
        global_store_dwordx4 v152, v[108:111], s[4:5]
        global_store_dwordx4 v152, v[112:115], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror0
        v_add_u32 v153, v151, v3
        v_cmp_gt_u32 vcc_lo, s33, v153
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v152, v[108:111], s[34:35]
        global_store_dwordx4 v152, v[112:115], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror0:
        v_add_u32 v152, v151, v3
        v_add_u32 v152, 16, v152
        v_mul_lo_u32 v152, s11, v152
        v_add_u32 v153, v150, v154
        v_add_u32 v152, v153, v152
        v_lshlrev_b32 v152, 2, v152
        global_store_dwordx4 v152, v[116:119], s[4:5]
        global_store_dwordx4 v152, v[120:123], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror1
        v_add_u32 v153, v151, v3
        v_add_u32 v153, 16, v153
        v_cmp_gt_u32 vcc_lo, s33, v153
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v152, v[116:119], s[34:35]
        global_store_dwordx4 v152, v[120:123], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror1:
        v_add_u32 v152, v151, v3
        v_add_u32 v152, 32, v152
        v_mul_lo_u32 v152, s11, v152
        v_add_u32 v153, v150, v154
        v_add_u32 v152, v153, v152
        v_lshlrev_b32 v152, 2, v152
        global_store_dwordx4 v152, v[124:127], s[4:5]
        global_store_dwordx4 v152, v[128:131], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror2
        v_add_u32 v153, v151, v3
        v_add_u32 v153, 32, v153
        v_cmp_gt_u32 vcc_lo, s33, v153
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v152, v[124:127], s[34:35]
        global_store_dwordx4 v152, v[128:131], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror2:
        v_add_u32 v152, v151, v3
        v_add_u32 v152, 48, v152
        v_mul_lo_u32 v152, s11, v152
        v_add_u32 v153, v150, v154
        v_add_u32 v152, v153, v152
        v_lshlrev_b32 v152, 2, v152
        global_store_dwordx4 v152, v[132:135], s[4:5]
        global_store_dwordx4 v152, v[136:139], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror3
        v_add_u32 v153, v151, v3
        v_add_u32 v153, 48, v153
        v_cmp_gt_u32 vcc_lo, s33, v153
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v152, v[132:135], s[34:35]
        global_store_dwordx4 v152, v[136:139], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror3:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
