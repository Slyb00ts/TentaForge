// =============================================================================
// File: f16_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 F16 matrix product on half-precision WMMA over a row-major plane: each lane's eight values of a group are two byte permutes a dword pair into the activation tile's order.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj f16_gemm_f16_t32_gfx1201_v1.s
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
        s_lshl_b32 s19, s15, 5
        // A shift of zero is row-major and anything else is a group stride with an offset
        // inside it, exactly as for the other resident products.
        s_mul_i32 s18, s10, 512
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 512, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        v_and_b32 v132, 7, v2
        v_mul_u32_u24 v130, 16, v132
        v_add_u32 v130, s17, v130
        v_lshrrev_b32 v131, 3, v2
        v_mul_u32_u24 v131, 32, v131
        v_add_u32 v131, s19, v131
        // this lane's half of every group: sixteen bytes a half
        v_lshlrev_b32 v133, 4, v4
        v_add_u32 v132, v130, v3
        v_lshrrev_b32 v136, s25, v132
        v_mul_lo_u32 v124, s18, v136
        v_and_b32 v136, s27, v132
        v_mul_u32_u24 v136, 512, v136
        v_add_u32 v124, v136, v124
        v_add_u32 v125, v133, v124
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v134, 4, v1
        v_lshrrev_b32 v135, 4, v131
        v_add_u32 v132, 0, v135
        v_mul_lo_u32 v126, s20, v132
        v_add_u32 v126, v134, v126
        v_add_u32 v128, 0x1000, v126
        v_add_u32 v132, 1, v135
        v_mul_lo_u32 v127, s20, v132
        v_add_u32 v127, v134, v127
        v_add_u32 v129, 0x1000, v127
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
        // two half blocks of eight groups
        global_load_dwordx4 v[8:11], v125, s[6:7] offset:0
        global_load_dwordx4 v[12:15], v125, s[6:7] offset:32
        global_load_dwordx4 v[16:19], v125, s[6:7] offset:64
        global_load_dwordx4 v[20:23], v125, s[6:7] offset:96
        global_load_dwordx4 v[24:27], v125, s[6:7] offset:128
        global_load_dwordx4 v[28:31], v125, s[6:7] offset:160
        global_load_dwordx4 v[32:35], v125, s[6:7] offset:192
        global_load_dwordx4 v[36:39], v125, s[6:7] offset:224
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v126, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v127, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v126, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v127, s[8:9] offset:512
        global_load_dwordx4 v[60:63], v126, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v127, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v126, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v127, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v126, s[8:9] offset:2048
        global_load_dwordx4 v[80:83], v127, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v126, s[8:9] offset:2560
        global_load_dwordx4 v[88:91], v127, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v126, s[8:9] offset:3072
        global_load_dwordx4 v[96:99], v127, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v126, s[8:9] offset:3584
        global_load_dwordx4 v[104:107], v127, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v9, v8, 0x05040100
        v_perm_b32 v41, v9, v8, 0x07060302
        v_perm_b32 v42, v11, v10, 0x05040100
        v_perm_b32 v43, v11, v10, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[44:47], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[48:51], v[116:123]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v13, v12, 0x05040100
        v_perm_b32 v41, v13, v12, 0x07060302
        v_perm_b32 v42, v15, v14, 0x05040100
        v_perm_b32 v43, v15, v14, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[52:55], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[56:59], v[116:123]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v17, v16, 0x05040100
        v_perm_b32 v41, v17, v16, 0x07060302
        v_perm_b32 v42, v19, v18, 0x05040100
        v_perm_b32 v43, v19, v18, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[60:63], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[64:67], v[116:123]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v21, v20, 0x05040100
        v_perm_b32 v41, v21, v20, 0x07060302
        v_perm_b32 v42, v23, v22, 0x05040100
        v_perm_b32 v43, v23, v22, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[68:71], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[72:75], v[116:123]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v25, v24, 0x05040100
        v_perm_b32 v41, v25, v24, 0x07060302
        v_perm_b32 v42, v27, v26, 0x05040100
        v_perm_b32 v43, v27, v26, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[80:83], v[116:123]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v29, v28, 0x05040100
        v_perm_b32 v41, v29, v28, 0x07060302
        v_perm_b32 v42, v31, v30, 0x05040100
        v_perm_b32 v43, v31, v30, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[84:87], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[88:91], v[116:123]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v33, v32, 0x05040100
        v_perm_b32 v41, v33, v32, 0x07060302
        v_perm_b32 v42, v35, v34, 0x05040100
        v_perm_b32 v43, v35, v34, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[92:95], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[96:99], v[116:123]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v37, v36, 0x05040100
        v_perm_b32 v41, v37, v36, 0x07060302
        v_perm_b32 v42, v39, v38, 0x05040100
        v_perm_b32 v43, v39, v38, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[100:103], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[104:107], v[116:123]
        global_load_dwordx4 v[8:11], v125, s[6:7] offset:256
        global_load_dwordx4 v[12:15], v125, s[6:7] offset:288
        global_load_dwordx4 v[16:19], v125, s[6:7] offset:320
        global_load_dwordx4 v[20:23], v125, s[6:7] offset:352
        global_load_dwordx4 v[24:27], v125, s[6:7] offset:384
        global_load_dwordx4 v[28:31], v125, s[6:7] offset:416
        global_load_dwordx4 v[32:35], v125, s[6:7] offset:448
        global_load_dwordx4 v[36:39], v125, s[6:7] offset:480
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[44:47], v128, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v129, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v128, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v129, s[8:9] offset:512
        global_load_dwordx4 v[60:63], v128, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v129, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v128, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v129, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v128, s[8:9] offset:2048
        global_load_dwordx4 v[80:83], v129, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v128, s[8:9] offset:2560
        global_load_dwordx4 v[88:91], v129, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v128, s[8:9] offset:3072
        global_load_dwordx4 v[96:99], v129, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v128, s[8:9] offset:3584
        global_load_dwordx4 v[104:107], v129, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v9, v8, 0x05040100
        v_perm_b32 v41, v9, v8, 0x07060302
        v_perm_b32 v42, v11, v10, 0x05040100
        v_perm_b32 v43, v11, v10, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[44:47], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[48:51], v[116:123]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v13, v12, 0x05040100
        v_perm_b32 v41, v13, v12, 0x07060302
        v_perm_b32 v42, v15, v14, 0x05040100
        v_perm_b32 v43, v15, v14, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[52:55], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[56:59], v[116:123]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v17, v16, 0x05040100
        v_perm_b32 v41, v17, v16, 0x07060302
        v_perm_b32 v42, v19, v18, 0x05040100
        v_perm_b32 v43, v19, v18, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[60:63], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[64:67], v[116:123]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v21, v20, 0x05040100
        v_perm_b32 v41, v21, v20, 0x07060302
        v_perm_b32 v42, v23, v22, 0x05040100
        v_perm_b32 v43, v23, v22, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[68:71], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[72:75], v[116:123]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v25, v24, 0x05040100
        v_perm_b32 v41, v25, v24, 0x07060302
        v_perm_b32 v42, v27, v26, 0x05040100
        v_perm_b32 v43, v27, v26, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[80:83], v[116:123]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v29, v28, 0x05040100
        v_perm_b32 v41, v29, v28, 0x07060302
        v_perm_b32 v42, v31, v30, 0x05040100
        v_perm_b32 v43, v31, v30, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[84:87], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[88:91], v[116:123]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v33, v32, 0x05040100
        v_perm_b32 v41, v33, v32, 0x07060302
        v_perm_b32 v42, v35, v34, 0x05040100
        v_perm_b32 v43, v35, v34, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[92:95], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[96:99], v[116:123]
        // the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)
        v_perm_b32 v40, v37, v36, 0x05040100
        v_perm_b32 v41, v37, v36, 0x07060302
        v_perm_b32 v42, v39, v38, 0x05040100
        v_perm_b32 v43, v39, v38, 0x07060302
        v_wmma_f32_16x16x16_f16 v[108:115], v[40:43], v[100:103], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[40:43], v[104:107], v[116:123]
        v_add_u32 v124, s26, v124
        v_add_u32 v125, s26, v125
        v_add_u32 v126, 8192, v126
        v_add_u32 v128, 8192, v128
        v_add_u32 v127, 8192, v127
        v_add_u32 v129, 8192, v129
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
.Lunscaled:
        // the result, token major
        v_lshlrev_b32 v134, 3, v4
        v_add_u32 v132, v131, v3
        v_mul_lo_u32 v132, s11, v132
        v_add_u32 v133, v130, v134
        v_add_u32 v132, v133, v132
        v_lshlrev_b32 v132, 2, v132
        global_store_dwordx4 v132, v[108:111], s[4:5]
        global_store_dwordx4 v132, v[112:115], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror0
        v_add_u32 v133, v131, v3
        v_cmp_gt_u32 vcc_lo, s33, v133
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v132, v[108:111], s[34:35]
        global_store_dwordx4 v132, v[112:115], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror0:
        v_add_u32 v132, v131, v3
        v_add_u32 v132, 16, v132
        v_mul_lo_u32 v132, s11, v132
        v_add_u32 v133, v130, v134
        v_add_u32 v132, v133, v132
        v_lshlrev_b32 v132, 2, v132
        global_store_dwordx4 v132, v[116:119], s[4:5]
        global_store_dwordx4 v132, v[120:123], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror1
        v_add_u32 v133, v131, v3
        v_add_u32 v133, 16, v133
        v_cmp_gt_u32 vcc_lo, s33, v133
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v132, v[116:119], s[34:35]
        global_store_dwordx4 v132, v[120:123], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
