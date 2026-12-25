// =============================================================================
// File: q4k_int8_d16_gfx1201_v1.s
// Description: gfx1201 Q4_K product of one-run superblocks by per-token INT8 activations on v_wmma_i32_16x16x16_iu8, a wave's sixteen rows by sixteen tokens loaded straight into the matrix fragments (Muse Glimmer 1.5's INT4w / INT8a, ADR-0050 amendment of 2026-12-19): a superblock's sixteen matrix steps one exact integer from the bits of 1.5 * 2^23, then acc = fma(wm, A_b, fma(ws, S_b, acc)) over the row's superblocks in order and the token's scale applied once at the end (tenta_quant::token_int8).
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4k_int8_d16_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_load_dword s13, s[0:1], 0x24
        s_load_dword s14, s[0:1], 0x28
        s_load_dwordx2 s[16:17], s[0:1], 0x30
        s_load_dwordx2 s[64:65], s[0:1], 0x48
        s_load_dwordx2 s[68:69], s[0:1], 0x70
        s_load_dword s70, s[0:1], 0x6c
        s_wait_kmcnt 0x0
        // v1 the lane, v3 its row in the wave's sixteen, v4 its half; s28 the wave
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        v_readfirstlane_b32 s28, v2
        // the workgroup: row group s18 and token tile s20 (first token s21); the wave's first row s19
        s_mov_b32 s15, ttmp9
        v_mov_b32 v7, s15
        v_cvt_f32_u32 v5, s12
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v7
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s12, v5
        v_sub_u32 v6, v7, v6
        v_cmp_ge_u32 vcc_lo, v6, s12
        v_mov_b32 v7, s12
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_sub_u32 v6, v6, v7
        v_mov_b32 v7, 1
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_add_u32 v5, v5, v7
        v_readfirstlane_b32 s18, v5
        v_readfirstlane_b32 s20, v6
        s_mul_i32 s19, s18, 32
        s_mul_i32 s25, s28, 16
        s_add_u32 s19, s19, s25
        s_lshl_b32 s21, s20, 4
        // the plane's strides: a group of 1 << shift rows holds its superblocks together
        s_mul_i32 s22, s10, 144
        s_lshl_b32 s22, s22, s14
        s_lshl_b32 s23, 144, s14
        s_lshl_b32 s24, 1, s14
        s_add_i32 s24, s24, -1
        // the lane's row's first superblock (w_off) and its half's codes, 16 + 8h bytes on (q_off)
        v_add_u32 v6, s19, v3
        v_lshrrev_b32 v7, s14, v6
        v_mul_lo_u32 v219, s22, v7
        v_and_b32 v7, s24, v6
        v_mul_u32_u24 v7, 144, v7
        v_add_u32 v219, v7, v219
        v_lshlrev_b32 v7, 3, v4
        v_add3_u32 v220, v219, v7, 16
        // the token group's fragments (s[40:41], superblocks * 16 tiles a group) at the lane's eight bytes
        s_lshl_b32 s25, s10, 12
        s_wait_alu 0xfffe
        s_mul_i32 s27, s20, s25
        s_add_u32 s40, s8, s27
        s_addc_u32 s41, s9, 0
        v_lshlrev_b32 v221, 3, v1
        // the sums: ((g * superblocks + b) * 16 + 8h) * 4
        s_mul_i32 s27, s20, s10
        s_lshl_b32 s27, s27, 6
        v_lshl_add_u32 v222, v4, 5, s27
        s_mov_b32 s37, 0x0f0f0f0f
        s_mov_b32 s38, 0x4b400000
        v_mov_b32 v24, s38
        v_mov_b32 v8, 0
        v_mov_b32 v25, s38
        v_mov_b32 v9, 0
        v_mov_b32 v26, s38
        v_mov_b32 v10, 0
        v_mov_b32 v27, s38
        v_mov_b32 v11, 0
        v_mov_b32 v28, s38
        v_mov_b32 v12, 0
        v_mov_b32 v29, s38
        v_mov_b32 v13, 0
        v_mov_b32 v30, s38
        v_mov_b32 v14, 0
        v_mov_b32 v31, s38
        v_mov_b32 v15, 0
        // s36 the lanes whose token is live (all where the live tokens are zero); the others' fragments stay zero
        s_cmp_eq_u32 s13, 0
        s_cselect_b32 s13, -1, s13
        v_add_u32 v6, s21, v3
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s13, v6
        s_mov_b32 s36, vcc_lo
        v_mov_b32 v51, 0
        v_mov_b32 v52, 0
        v_mov_b32 v53, 0
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        v_mov_b32 v56, 0
        v_mov_b32 v57, 0
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        v_mov_b32 v60, 0
        v_mov_b32 v61, 0
        v_mov_b32 v62, 0
        v_mov_b32 v63, 0
        v_mov_b32 v64, 0
        v_mov_b32 v65, 0
        v_mov_b32 v66, 0
        v_mov_b32 v67, 0
        v_mov_b32 v68, 0
        v_mov_b32 v69, 0
        v_mov_b32 v70, 0
        v_mov_b32 v71, 0
        v_mov_b32 v72, 0
        v_mov_b32 v73, 0
        v_mov_b32 v74, 0
        v_mov_b32 v75, 0
        v_mov_b32 v76, 0
        v_mov_b32 v77, 0
        v_mov_b32 v78, 0
        v_mov_b32 v79, 0
        v_mov_b32 v80, 0
        v_mov_b32 v81, 0
        v_mov_b32 v82, 0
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
        // s26 the superblock the next loads read, s39 the last
        s_mov_b32 s26, 0
        s_add_i32 s39, s10, -1
        // the first superblocks' loads into the sets before the last; s27 the superblocks done
        global_load_dwordx3 v[32:34], v219, s[6:7]
        global_load_dwordx2 v[35:36], v220, s[6:7] offset:0
        global_load_dwordx2 v[37:38], v220, s[6:7] offset:16
        global_load_dwordx2 v[39:40], v220, s[6:7] offset:32
        global_load_dwordx2 v[41:42], v220, s[6:7] offset:48
        global_load_dwordx2 v[43:44], v220, s[6:7] offset:64
        global_load_dwordx2 v[45:46], v220, s[6:7] offset:80
        global_load_dwordx2 v[47:48], v220, s[6:7] offset:96
        global_load_dwordx2 v[49:50], v220, s[6:7] offset:112
        s_mov_b32 s35, exec_lo
        s_mov_b32 exec_lo, s36
        global_load_dwordx2 v[51:52], v221, s[40:41] offset:0
        global_load_dwordx2 v[53:54], v221, s[40:41] offset:256
        global_load_dwordx2 v[55:56], v221, s[40:41] offset:512
        global_load_dwordx2 v[57:58], v221, s[40:41] offset:768
        global_load_dwordx2 v[59:60], v221, s[40:41] offset:1024
        global_load_dwordx2 v[61:62], v221, s[40:41] offset:1280
        global_load_dwordx2 v[63:64], v221, s[40:41] offset:1536
        global_load_dwordx2 v[65:66], v221, s[40:41] offset:1792
        global_load_dwordx2 v[67:68], v221, s[40:41] offset:2048
        global_load_dwordx2 v[69:70], v221, s[40:41] offset:2304
        global_load_dwordx2 v[71:72], v221, s[40:41] offset:2560
        global_load_dwordx2 v[73:74], v221, s[40:41] offset:2816
        global_load_dwordx2 v[75:76], v221, s[40:41] offset:3072
        global_load_dwordx2 v[77:78], v221, s[40:41] offset:3328
        global_load_dwordx2 v[79:80], v221, s[40:41] offset:3584
        global_load_dwordx2 v[81:82], v221, s[40:41] offset:3840
        s_mov_b32 exec_lo, s35
        global_load_dwordx4 v[83:86], v222, s[64:65]
        global_load_dwordx4 v[87:90], v222, s[64:65] offset:16
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s26, s39
        s_cselect_b32 s25, s23, 0
        s_cselect_b32 s32, 4096, 0
        s_cselect_b32 s33, 64, 0
        s_cselect_b32 s34, 1, 0
        s_add_u32 s26, s26, s34
        s_wait_alu 0xfffe
        v_add_u32 v219, s25, v219
        v_add_u32 v220, s25, v220
        v_add_u32 v221, s32, v221
        v_add_u32 v222, s33, v222
        global_load_dwordx3 v[91:93], v219, s[6:7]
        global_load_dwordx2 v[94:95], v220, s[6:7] offset:0
        global_load_dwordx2 v[96:97], v220, s[6:7] offset:16
        global_load_dwordx2 v[98:99], v220, s[6:7] offset:32
        global_load_dwordx2 v[100:101], v220, s[6:7] offset:48
        global_load_dwordx2 v[102:103], v220, s[6:7] offset:64
        global_load_dwordx2 v[104:105], v220, s[6:7] offset:80
        global_load_dwordx2 v[106:107], v220, s[6:7] offset:96
        global_load_dwordx2 v[108:109], v220, s[6:7] offset:112
        s_mov_b32 s35, exec_lo
        s_mov_b32 exec_lo, s36
        global_load_dwordx2 v[110:111], v221, s[40:41] offset:0
        global_load_dwordx2 v[112:113], v221, s[40:41] offset:256
        global_load_dwordx2 v[114:115], v221, s[40:41] offset:512
        global_load_dwordx2 v[116:117], v221, s[40:41] offset:768
        global_load_dwordx2 v[118:119], v221, s[40:41] offset:1024
        global_load_dwordx2 v[120:121], v221, s[40:41] offset:1280
        global_load_dwordx2 v[122:123], v221, s[40:41] offset:1536
        global_load_dwordx2 v[124:125], v221, s[40:41] offset:1792
        global_load_dwordx2 v[126:127], v221, s[40:41] offset:2048
        global_load_dwordx2 v[128:129], v221, s[40:41] offset:2304
        global_load_dwordx2 v[130:131], v221, s[40:41] offset:2560
        global_load_dwordx2 v[132:133], v221, s[40:41] offset:2816
        global_load_dwordx2 v[134:135], v221, s[40:41] offset:3072
        global_load_dwordx2 v[136:137], v221, s[40:41] offset:3328
        global_load_dwordx2 v[138:139], v221, s[40:41] offset:3584
        global_load_dwordx2 v[140:141], v221, s[40:41] offset:3840
        s_mov_b32 exec_lo, s35
        global_load_dwordx4 v[142:145], v222, s[64:65]
        global_load_dwordx4 v[146:149], v222, s[64:65] offset:16
        s_cmp_lt_u32 s26, s39
        s_cselect_b32 s25, s23, 0
        s_cselect_b32 s32, 4096, 0
        s_cselect_b32 s33, 64, 0
        s_cselect_b32 s34, 1, 0
        s_add_u32 s26, s26, s34
        s_wait_alu 0xfffe
        v_add_u32 v219, s25, v219
        v_add_u32 v220, s25, v220
        v_add_u32 v221, s32, v221
        v_add_u32 v222, s33, v222
        s_mov_b32 s27, 0
.Lsets:
        global_load_dwordx3 v[150:152], v219, s[6:7]
        global_load_dwordx2 v[153:154], v220, s[6:7] offset:0
        global_load_dwordx2 v[155:156], v220, s[6:7] offset:16
        global_load_dwordx2 v[157:158], v220, s[6:7] offset:32
        global_load_dwordx2 v[159:160], v220, s[6:7] offset:48
        global_load_dwordx2 v[161:162], v220, s[6:7] offset:64
        global_load_dwordx2 v[163:164], v220, s[6:7] offset:80
        global_load_dwordx2 v[165:166], v220, s[6:7] offset:96
        global_load_dwordx2 v[167:168], v220, s[6:7] offset:112
        s_mov_b32 s35, exec_lo
        s_mov_b32 exec_lo, s36
        global_load_dwordx2 v[169:170], v221, s[40:41] offset:0
        global_load_dwordx2 v[171:172], v221, s[40:41] offset:256
        global_load_dwordx2 v[173:174], v221, s[40:41] offset:512
        global_load_dwordx2 v[175:176], v221, s[40:41] offset:768
        global_load_dwordx2 v[177:178], v221, s[40:41] offset:1024
        global_load_dwordx2 v[179:180], v221, s[40:41] offset:1280
        global_load_dwordx2 v[181:182], v221, s[40:41] offset:1536
        global_load_dwordx2 v[183:184], v221, s[40:41] offset:1792
        global_load_dwordx2 v[185:186], v221, s[40:41] offset:2048
        global_load_dwordx2 v[187:188], v221, s[40:41] offset:2304
        global_load_dwordx2 v[189:190], v221, s[40:41] offset:2560
        global_load_dwordx2 v[191:192], v221, s[40:41] offset:2816
        global_load_dwordx2 v[193:194], v221, s[40:41] offset:3072
        global_load_dwordx2 v[195:196], v221, s[40:41] offset:3328
        global_load_dwordx2 v[197:198], v221, s[40:41] offset:3584
        global_load_dwordx2 v[199:200], v221, s[40:41] offset:3840
        s_mov_b32 exec_lo, s35
        global_load_dwordx4 v[201:204], v222, s[64:65]
        global_load_dwordx4 v[205:208], v222, s[64:65] offset:16
        s_cmp_lt_u32 s26, s39
        s_cselect_b32 s25, s23, 0
        s_cselect_b32 s32, 4096, 0
        s_cselect_b32 s33, 64, 0
        s_cselect_b32 s34, 1, 0
        s_add_u32 s26, s26, s34
        s_wait_alu 0xfffe
        v_add_u32 v219, s25, v219
        v_add_u32 v220, s25, v220
        v_add_u32 v221, s32, v221
        v_add_u32 v222, s33, v222
        s_wait_loadcnt 0x36
        // the row's ws = f32(d) * sc and wm = -(f32(dmin) * m) (sub-block 0's: the block is one run)
        v_cvt_f32_f16 v223, v32
        v_and_b32 v224, 63, v33
        v_cvt_f32_u32 v224, v224
        v_mul_f32 v217, v223, v224
        v_lshrrev_b32 v223, 16, v32
        v_cvt_f32_f16 v223, v223
        v_and_b32 v224, 63, v34
        v_cvt_f32_u32 v224, v224
        v_mul_f32 v218, -v223, v224
        v_and_b32 v209, s37, v35
        v_and_b32 v210, s37, v36
        v_wmma_i32_16x16x16_iu8 v[16:23], v[51:52], v[209:210], v[24:31] neg_lo:[1,1,0]
        v_and_b32 v211, s37, v37
        v_and_b32 v212, s37, v38
        v_wmma_i32_16x16x16_iu8 v[16:23], v[53:54], v[211:212], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v213, 4, v35
        v_lshrrev_b32 v214, 4, v36
        v_and_b32 v213, s37, v213
        v_and_b32 v214, s37, v214
        v_wmma_i32_16x16x16_iu8 v[16:23], v[55:56], v[213:214], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v215, 4, v37
        v_lshrrev_b32 v216, 4, v38
        v_and_b32 v215, s37, v215
        v_and_b32 v216, s37, v216
        v_wmma_i32_16x16x16_iu8 v[16:23], v[57:58], v[215:216], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v209, s37, v39
        v_and_b32 v210, s37, v40
        v_wmma_i32_16x16x16_iu8 v[16:23], v[59:60], v[209:210], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v211, s37, v41
        v_and_b32 v212, s37, v42
        v_wmma_i32_16x16x16_iu8 v[16:23], v[61:62], v[211:212], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v213, 4, v39
        v_lshrrev_b32 v214, 4, v40
        v_and_b32 v213, s37, v213
        v_and_b32 v214, s37, v214
        v_wmma_i32_16x16x16_iu8 v[16:23], v[63:64], v[213:214], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v215, 4, v41
        v_lshrrev_b32 v216, 4, v42
        v_and_b32 v215, s37, v215
        v_and_b32 v216, s37, v216
        v_wmma_i32_16x16x16_iu8 v[16:23], v[65:66], v[215:216], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v209, s37, v43
        v_and_b32 v210, s37, v44
        v_wmma_i32_16x16x16_iu8 v[16:23], v[67:68], v[209:210], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v211, s37, v45
        v_and_b32 v212, s37, v46
        v_wmma_i32_16x16x16_iu8 v[16:23], v[69:70], v[211:212], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v213, 4, v43
        v_lshrrev_b32 v214, 4, v44
        v_and_b32 v213, s37, v213
        v_and_b32 v214, s37, v214
        v_wmma_i32_16x16x16_iu8 v[16:23], v[71:72], v[213:214], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v215, 4, v45
        v_lshrrev_b32 v216, 4, v46
        v_and_b32 v215, s37, v215
        v_and_b32 v216, s37, v216
        v_wmma_i32_16x16x16_iu8 v[16:23], v[73:74], v[215:216], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v209, s37, v47
        v_and_b32 v210, s37, v48
        v_wmma_i32_16x16x16_iu8 v[16:23], v[75:76], v[209:210], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v211, s37, v49
        v_and_b32 v212, s37, v50
        v_wmma_i32_16x16x16_iu8 v[16:23], v[77:78], v[211:212], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v213, 4, v47
        v_lshrrev_b32 v214, 4, v48
        v_and_b32 v213, s37, v213
        v_and_b32 v214, s37, v214
        v_wmma_i32_16x16x16_iu8 v[16:23], v[79:80], v[213:214], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v215, 4, v49
        v_lshrrev_b32 v216, 4, v50
        v_and_b32 v215, s37, v215
        v_and_b32 v216, s37, v216
        v_wmma_i32_16x16x16_iu8 v[16:23], v[81:82], v[215:216], v[16:23] neg_lo:[1,1,0]
        v_dual_sub_f32 v16, v16, v24 :: v_dual_sub_f32 v17, v17, v24
        v_dual_sub_f32 v18, v18, v24 :: v_dual_sub_f32 v19, v19, v24
        v_dual_sub_f32 v20, v20, v24 :: v_dual_sub_f32 v21, v21, v24
        v_dual_sub_f32 v22, v22, v24 :: v_dual_sub_f32 v23, v23, v24
        v_dual_fmac_f32 v8, v16, v217 :: v_dual_fmac_f32 v9, v17, v217
        v_dual_fmac_f32 v10, v18, v217 :: v_dual_fmac_f32 v11, v19, v217
        v_dual_fmac_f32 v12, v20, v217 :: v_dual_fmac_f32 v13, v21, v217
        v_dual_fmac_f32 v14, v22, v217 :: v_dual_fmac_f32 v15, v23, v217
        v_dual_fmac_f32 v8, v83, v218 :: v_dual_fmac_f32 v9, v84, v218
        v_dual_fmac_f32 v10, v85, v218 :: v_dual_fmac_f32 v11, v86, v218
        v_dual_fmac_f32 v12, v87, v218 :: v_dual_fmac_f32 v13, v88, v218
        v_dual_fmac_f32 v14, v89, v218 :: v_dual_fmac_f32 v15, v90, v218
        s_add_u32 s27, s27, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s27, s10
        s_cbranch_scc1 .Lend
        global_load_dwordx3 v[32:34], v219, s[6:7]
        global_load_dwordx2 v[35:36], v220, s[6:7] offset:0
        global_load_dwordx2 v[37:38], v220, s[6:7] offset:16
        global_load_dwordx2 v[39:40], v220, s[6:7] offset:32
        global_load_dwordx2 v[41:42], v220, s[6:7] offset:48
        global_load_dwordx2 v[43:44], v220, s[6:7] offset:64
        global_load_dwordx2 v[45:46], v220, s[6:7] offset:80
        global_load_dwordx2 v[47:48], v220, s[6:7] offset:96
        global_load_dwordx2 v[49:50], v220, s[6:7] offset:112
        s_mov_b32 s35, exec_lo
        s_mov_b32 exec_lo, s36
        global_load_dwordx2 v[51:52], v221, s[40:41] offset:0
        global_load_dwordx2 v[53:54], v221, s[40:41] offset:256
        global_load_dwordx2 v[55:56], v221, s[40:41] offset:512
        global_load_dwordx2 v[57:58], v221, s[40:41] offset:768
        global_load_dwordx2 v[59:60], v221, s[40:41] offset:1024
        global_load_dwordx2 v[61:62], v221, s[40:41] offset:1280
        global_load_dwordx2 v[63:64], v221, s[40:41] offset:1536
        global_load_dwordx2 v[65:66], v221, s[40:41] offset:1792
        global_load_dwordx2 v[67:68], v221, s[40:41] offset:2048
        global_load_dwordx2 v[69:70], v221, s[40:41] offset:2304
        global_load_dwordx2 v[71:72], v221, s[40:41] offset:2560
        global_load_dwordx2 v[73:74], v221, s[40:41] offset:2816
        global_load_dwordx2 v[75:76], v221, s[40:41] offset:3072
        global_load_dwordx2 v[77:78], v221, s[40:41] offset:3328
        global_load_dwordx2 v[79:80], v221, s[40:41] offset:3584
        global_load_dwordx2 v[81:82], v221, s[40:41] offset:3840
        s_mov_b32 exec_lo, s35
        global_load_dwordx4 v[83:86], v222, s[64:65]
        global_load_dwordx4 v[87:90], v222, s[64:65] offset:16
        s_cmp_lt_u32 s26, s39
        s_cselect_b32 s25, s23, 0
        s_cselect_b32 s32, 4096, 0
        s_cselect_b32 s33, 64, 0
        s_cselect_b32 s34, 1, 0
        s_add_u32 s26, s26, s34
        s_wait_alu 0xfffe
        v_add_u32 v219, s25, v219
        v_add_u32 v220, s25, v220
        v_add_u32 v221, s32, v221
        v_add_u32 v222, s33, v222
        s_wait_loadcnt 0x36
        // the row's ws = f32(d) * sc and wm = -(f32(dmin) * m) (sub-block 0's: the block is one run)
        v_cvt_f32_f16 v223, v91
        v_and_b32 v224, 63, v92
        v_cvt_f32_u32 v224, v224
        v_mul_f32 v217, v223, v224
        v_lshrrev_b32 v223, 16, v91
        v_cvt_f32_f16 v223, v223
        v_and_b32 v224, 63, v93
        v_cvt_f32_u32 v224, v224
        v_mul_f32 v218, -v223, v224
        v_and_b32 v209, s37, v94
        v_and_b32 v210, s37, v95
        v_wmma_i32_16x16x16_iu8 v[16:23], v[110:111], v[209:210], v[24:31] neg_lo:[1,1,0]
        v_and_b32 v211, s37, v96
        v_and_b32 v212, s37, v97
        v_wmma_i32_16x16x16_iu8 v[16:23], v[112:113], v[211:212], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v213, 4, v94
        v_lshrrev_b32 v214, 4, v95
        v_and_b32 v213, s37, v213
        v_and_b32 v214, s37, v214
        v_wmma_i32_16x16x16_iu8 v[16:23], v[114:115], v[213:214], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v215, 4, v96
        v_lshrrev_b32 v216, 4, v97
        v_and_b32 v215, s37, v215
        v_and_b32 v216, s37, v216
        v_wmma_i32_16x16x16_iu8 v[16:23], v[116:117], v[215:216], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v209, s37, v98
        v_and_b32 v210, s37, v99
        v_wmma_i32_16x16x16_iu8 v[16:23], v[118:119], v[209:210], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v211, s37, v100
        v_and_b32 v212, s37, v101
        v_wmma_i32_16x16x16_iu8 v[16:23], v[120:121], v[211:212], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v213, 4, v98
        v_lshrrev_b32 v214, 4, v99
        v_and_b32 v213, s37, v213
        v_and_b32 v214, s37, v214
        v_wmma_i32_16x16x16_iu8 v[16:23], v[122:123], v[213:214], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v215, 4, v100
        v_lshrrev_b32 v216, 4, v101
        v_and_b32 v215, s37, v215
        v_and_b32 v216, s37, v216
        v_wmma_i32_16x16x16_iu8 v[16:23], v[124:125], v[215:216], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v209, s37, v102
        v_and_b32 v210, s37, v103
        v_wmma_i32_16x16x16_iu8 v[16:23], v[126:127], v[209:210], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v211, s37, v104
        v_and_b32 v212, s37, v105
        v_wmma_i32_16x16x16_iu8 v[16:23], v[128:129], v[211:212], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v213, 4, v102
        v_lshrrev_b32 v214, 4, v103
        v_and_b32 v213, s37, v213
        v_and_b32 v214, s37, v214
        v_wmma_i32_16x16x16_iu8 v[16:23], v[130:131], v[213:214], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v215, 4, v104
        v_lshrrev_b32 v216, 4, v105
        v_and_b32 v215, s37, v215
        v_and_b32 v216, s37, v216
        v_wmma_i32_16x16x16_iu8 v[16:23], v[132:133], v[215:216], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v209, s37, v106
        v_and_b32 v210, s37, v107
        v_wmma_i32_16x16x16_iu8 v[16:23], v[134:135], v[209:210], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v211, s37, v108
        v_and_b32 v212, s37, v109
        v_wmma_i32_16x16x16_iu8 v[16:23], v[136:137], v[211:212], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v213, 4, v106
        v_lshrrev_b32 v214, 4, v107
        v_and_b32 v213, s37, v213
        v_and_b32 v214, s37, v214
        v_wmma_i32_16x16x16_iu8 v[16:23], v[138:139], v[213:214], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v215, 4, v108
        v_lshrrev_b32 v216, 4, v109
        v_and_b32 v215, s37, v215
        v_and_b32 v216, s37, v216
        v_wmma_i32_16x16x16_iu8 v[16:23], v[140:141], v[215:216], v[16:23] neg_lo:[1,1,0]
        v_dual_sub_f32 v16, v16, v24 :: v_dual_sub_f32 v17, v17, v24
        v_dual_sub_f32 v18, v18, v24 :: v_dual_sub_f32 v19, v19, v24
        v_dual_sub_f32 v20, v20, v24 :: v_dual_sub_f32 v21, v21, v24
        v_dual_sub_f32 v22, v22, v24 :: v_dual_sub_f32 v23, v23, v24
        v_dual_fmac_f32 v8, v16, v217 :: v_dual_fmac_f32 v9, v17, v217
        v_dual_fmac_f32 v10, v18, v217 :: v_dual_fmac_f32 v11, v19, v217
        v_dual_fmac_f32 v12, v20, v217 :: v_dual_fmac_f32 v13, v21, v217
        v_dual_fmac_f32 v14, v22, v217 :: v_dual_fmac_f32 v15, v23, v217
        v_dual_fmac_f32 v8, v142, v218 :: v_dual_fmac_f32 v9, v143, v218
        v_dual_fmac_f32 v10, v144, v218 :: v_dual_fmac_f32 v11, v145, v218
        v_dual_fmac_f32 v12, v146, v218 :: v_dual_fmac_f32 v13, v147, v218
        v_dual_fmac_f32 v14, v148, v218 :: v_dual_fmac_f32 v15, v149, v218
        s_add_u32 s27, s27, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s27, s10
        s_cbranch_scc1 .Lend
        global_load_dwordx3 v[91:93], v219, s[6:7]
        global_load_dwordx2 v[94:95], v220, s[6:7] offset:0
        global_load_dwordx2 v[96:97], v220, s[6:7] offset:16
        global_load_dwordx2 v[98:99], v220, s[6:7] offset:32
        global_load_dwordx2 v[100:101], v220, s[6:7] offset:48
        global_load_dwordx2 v[102:103], v220, s[6:7] offset:64
        global_load_dwordx2 v[104:105], v220, s[6:7] offset:80
        global_load_dwordx2 v[106:107], v220, s[6:7] offset:96
        global_load_dwordx2 v[108:109], v220, s[6:7] offset:112
        s_mov_b32 s35, exec_lo
        s_mov_b32 exec_lo, s36
        global_load_dwordx2 v[110:111], v221, s[40:41] offset:0
        global_load_dwordx2 v[112:113], v221, s[40:41] offset:256
        global_load_dwordx2 v[114:115], v221, s[40:41] offset:512
        global_load_dwordx2 v[116:117], v221, s[40:41] offset:768
        global_load_dwordx2 v[118:119], v221, s[40:41] offset:1024
        global_load_dwordx2 v[120:121], v221, s[40:41] offset:1280
        global_load_dwordx2 v[122:123], v221, s[40:41] offset:1536
        global_load_dwordx2 v[124:125], v221, s[40:41] offset:1792
        global_load_dwordx2 v[126:127], v221, s[40:41] offset:2048
        global_load_dwordx2 v[128:129], v221, s[40:41] offset:2304
        global_load_dwordx2 v[130:131], v221, s[40:41] offset:2560
        global_load_dwordx2 v[132:133], v221, s[40:41] offset:2816
        global_load_dwordx2 v[134:135], v221, s[40:41] offset:3072
        global_load_dwordx2 v[136:137], v221, s[40:41] offset:3328
        global_load_dwordx2 v[138:139], v221, s[40:41] offset:3584
        global_load_dwordx2 v[140:141], v221, s[40:41] offset:3840
        s_mov_b32 exec_lo, s35
        global_load_dwordx4 v[142:145], v222, s[64:65]
        global_load_dwordx4 v[146:149], v222, s[64:65] offset:16
        s_cmp_lt_u32 s26, s39
        s_cselect_b32 s25, s23, 0
        s_cselect_b32 s32, 4096, 0
        s_cselect_b32 s33, 64, 0
        s_cselect_b32 s34, 1, 0
        s_add_u32 s26, s26, s34
        s_wait_alu 0xfffe
        v_add_u32 v219, s25, v219
        v_add_u32 v220, s25, v220
        v_add_u32 v221, s32, v221
        v_add_u32 v222, s33, v222
        s_wait_loadcnt 0x36
        // the row's ws = f32(d) * sc and wm = -(f32(dmin) * m) (sub-block 0's: the block is one run)
        v_cvt_f32_f16 v223, v150
        v_and_b32 v224, 63, v151
        v_cvt_f32_u32 v224, v224
        v_mul_f32 v217, v223, v224
        v_lshrrev_b32 v223, 16, v150
        v_cvt_f32_f16 v223, v223
        v_and_b32 v224, 63, v152
        v_cvt_f32_u32 v224, v224
        v_mul_f32 v218, -v223, v224
        v_and_b32 v209, s37, v153
        v_and_b32 v210, s37, v154
        v_wmma_i32_16x16x16_iu8 v[16:23], v[169:170], v[209:210], v[24:31] neg_lo:[1,1,0]
        v_and_b32 v211, s37, v155
        v_and_b32 v212, s37, v156
        v_wmma_i32_16x16x16_iu8 v[16:23], v[171:172], v[211:212], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v213, 4, v153
        v_lshrrev_b32 v214, 4, v154
        v_and_b32 v213, s37, v213
        v_and_b32 v214, s37, v214
        v_wmma_i32_16x16x16_iu8 v[16:23], v[173:174], v[213:214], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v215, 4, v155
        v_lshrrev_b32 v216, 4, v156
        v_and_b32 v215, s37, v215
        v_and_b32 v216, s37, v216
        v_wmma_i32_16x16x16_iu8 v[16:23], v[175:176], v[215:216], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v209, s37, v157
        v_and_b32 v210, s37, v158
        v_wmma_i32_16x16x16_iu8 v[16:23], v[177:178], v[209:210], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v211, s37, v159
        v_and_b32 v212, s37, v160
        v_wmma_i32_16x16x16_iu8 v[16:23], v[179:180], v[211:212], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v213, 4, v157
        v_lshrrev_b32 v214, 4, v158
        v_and_b32 v213, s37, v213
        v_and_b32 v214, s37, v214
        v_wmma_i32_16x16x16_iu8 v[16:23], v[181:182], v[213:214], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v215, 4, v159
        v_lshrrev_b32 v216, 4, v160
        v_and_b32 v215, s37, v215
        v_and_b32 v216, s37, v216
        v_wmma_i32_16x16x16_iu8 v[16:23], v[183:184], v[215:216], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v209, s37, v161
        v_and_b32 v210, s37, v162
        v_wmma_i32_16x16x16_iu8 v[16:23], v[185:186], v[209:210], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v211, s37, v163
        v_and_b32 v212, s37, v164
        v_wmma_i32_16x16x16_iu8 v[16:23], v[187:188], v[211:212], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v213, 4, v161
        v_lshrrev_b32 v214, 4, v162
        v_and_b32 v213, s37, v213
        v_and_b32 v214, s37, v214
        v_wmma_i32_16x16x16_iu8 v[16:23], v[189:190], v[213:214], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v215, 4, v163
        v_lshrrev_b32 v216, 4, v164
        v_and_b32 v215, s37, v215
        v_and_b32 v216, s37, v216
        v_wmma_i32_16x16x16_iu8 v[16:23], v[191:192], v[215:216], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v209, s37, v165
        v_and_b32 v210, s37, v166
        v_wmma_i32_16x16x16_iu8 v[16:23], v[193:194], v[209:210], v[16:23] neg_lo:[1,1,0]
        v_and_b32 v211, s37, v167
        v_and_b32 v212, s37, v168
        v_wmma_i32_16x16x16_iu8 v[16:23], v[195:196], v[211:212], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v213, 4, v165
        v_lshrrev_b32 v214, 4, v166
        v_and_b32 v213, s37, v213
        v_and_b32 v214, s37, v214
        v_wmma_i32_16x16x16_iu8 v[16:23], v[197:198], v[213:214], v[16:23] neg_lo:[1,1,0]
        v_lshrrev_b32 v215, 4, v167
        v_lshrrev_b32 v216, 4, v168
        v_and_b32 v215, s37, v215
        v_and_b32 v216, s37, v216
        v_wmma_i32_16x16x16_iu8 v[16:23], v[199:200], v[215:216], v[16:23] neg_lo:[1,1,0]
        v_dual_sub_f32 v16, v16, v24 :: v_dual_sub_f32 v17, v17, v24
        v_dual_sub_f32 v18, v18, v24 :: v_dual_sub_f32 v19, v19, v24
        v_dual_sub_f32 v20, v20, v24 :: v_dual_sub_f32 v21, v21, v24
        v_dual_sub_f32 v22, v22, v24 :: v_dual_sub_f32 v23, v23, v24
        v_dual_fmac_f32 v8, v16, v217 :: v_dual_fmac_f32 v9, v17, v217
        v_dual_fmac_f32 v10, v18, v217 :: v_dual_fmac_f32 v11, v19, v217
        v_dual_fmac_f32 v12, v20, v217 :: v_dual_fmac_f32 v13, v21, v217
        v_dual_fmac_f32 v14, v22, v217 :: v_dual_fmac_f32 v15, v23, v217
        v_dual_fmac_f32 v8, v201, v218 :: v_dual_fmac_f32 v9, v202, v218
        v_dual_fmac_f32 v10, v203, v218 :: v_dual_fmac_f32 v11, v204, v218
        v_dual_fmac_f32 v12, v205, v218 :: v_dual_fmac_f32 v13, v206, v218
        v_dual_fmac_f32 v14, v207, v218 :: v_dual_fmac_f32 v15, v208, v218
        s_add_u32 s27, s27, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s27, s10
        s_cbranch_scc1 .Lsets
.Lend:
        // each value times its token's scale: a lane's eight values are tokens s21 + 8h + e
        v_lshlrev_b32 v5, 3, v4
        v_add_u32 v5, s21, v5
        v_lshlrev_b32 v6, 2, v5
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        global_load_dwordx4 v[16:19], v6, s[16:17]
        global_load_dwordx4 v[20:23], v6, s[16:17] offset:16
        s_wait_loadcnt 0x0
        v_mul_f32 v8, v16, v8
        v_mul_f32 v9, v17, v9
        v_mul_f32 v10, v18, v10
        v_mul_f32 v11, v19, v11
        v_mul_f32 v12, v20, v12
        v_mul_f32 v13, v21, v13
        v_mul_f32 v14, v22, v14
        v_mul_f32 v15, v23, v15
        // the result, token major: the lane's row s19 + lane % 16, its live tokens only (s13)
        v_add_u32 v7, s19, v3
        s_mov_b32 s35, exec_lo
        s_mov_b32 exec_lo, s35
        v_add_u32 v224, 0, v5
        v_cmp_gt_u32 vcc_lo, s13, v224
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v8, s[4:5]
        s_mov_b32 exec_lo, s35
        v_add_u32 v224, 1, v5
        v_cmp_gt_u32 vcc_lo, s13, v224
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v9, s[4:5]
        s_mov_b32 exec_lo, s35
        v_add_u32 v224, 2, v5
        v_cmp_gt_u32 vcc_lo, s13, v224
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v10, s[4:5]
        s_mov_b32 exec_lo, s35
        v_add_u32 v224, 3, v5
        v_cmp_gt_u32 vcc_lo, s13, v224
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v11, s[4:5]
        s_mov_b32 exec_lo, s35
        v_add_u32 v224, 4, v5
        v_cmp_gt_u32 vcc_lo, s13, v224
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v12, s[4:5]
        s_mov_b32 exec_lo, s35
        v_add_u32 v224, 5, v5
        v_cmp_gt_u32 vcc_lo, s13, v224
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v13, s[4:5]
        s_mov_b32 exec_lo, s35
        v_add_u32 v224, 6, v5
        v_cmp_gt_u32 vcc_lo, s13, v224
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v14, s[4:5]
        s_mov_b32 exec_lo, s35
        v_add_u32 v224, 7, v5
        v_cmp_gt_u32 vcc_lo, s13, v224
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v15, s[4:5]
        s_mov_b32 exec_lo, s35
        s_cmp_eq_u64 s[68:69], 0
        s_cbranch_scc1 .Lnomirror
        s_mov_b32 s71, exec_lo
        s_bitcmp1_b32 s70, 31
        s_cselect_b32 s72, 1, 0
        s_bitset0_b32 s70, 31
        s_mov_b32 exec_lo, s71
        v_add_u32 v224, 0, v5
        v_cmp_gt_u32 vcc_lo, s70, v224
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_0
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v8, s[68:69] offset:0
        s_branch .Lmirrored_0_0
.Lmirror_bf16_0_0:
        v_lshlrev_b32 v223, 1, v223
        v_bfe_u32 v225, v8, 16, 1
        v_add3_u32 v225, v8, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v8, v8
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v223, v225, s[68:69] offset:0
.Lmirrored_0_0:
        s_mov_b32 exec_lo, s71
        v_add_u32 v224, 1, v5
        v_cmp_gt_u32 vcc_lo, s70, v224
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_1
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v9, s[68:69] offset:0
        s_branch .Lmirrored_0_1
.Lmirror_bf16_0_1:
        v_lshlrev_b32 v223, 1, v223
        v_bfe_u32 v225, v9, 16, 1
        v_add3_u32 v225, v9, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v9, v9
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v223, v225, s[68:69] offset:0
.Lmirrored_0_1:
        s_mov_b32 exec_lo, s71
        v_add_u32 v224, 2, v5
        v_cmp_gt_u32 vcc_lo, s70, v224
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_2
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v10, s[68:69] offset:0
        s_branch .Lmirrored_0_2
.Lmirror_bf16_0_2:
        v_lshlrev_b32 v223, 1, v223
        v_bfe_u32 v225, v10, 16, 1
        v_add3_u32 v225, v10, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v10, v10
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v223, v225, s[68:69] offset:0
.Lmirrored_0_2:
        s_mov_b32 exec_lo, s71
        v_add_u32 v224, 3, v5
        v_cmp_gt_u32 vcc_lo, s70, v224
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_3
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v11, s[68:69] offset:0
        s_branch .Lmirrored_0_3
.Lmirror_bf16_0_3:
        v_lshlrev_b32 v223, 1, v223
        v_bfe_u32 v225, v11, 16, 1
        v_add3_u32 v225, v11, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v11, v11
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v223, v225, s[68:69] offset:0
.Lmirrored_0_3:
        s_mov_b32 exec_lo, s71
        v_add_u32 v224, 4, v5
        v_cmp_gt_u32 vcc_lo, s70, v224
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_4
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v12, s[68:69] offset:0
        s_branch .Lmirrored_0_4
.Lmirror_bf16_0_4:
        v_lshlrev_b32 v223, 1, v223
        v_bfe_u32 v225, v12, 16, 1
        v_add3_u32 v225, v12, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v12, v12
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v223, v225, s[68:69] offset:0
.Lmirrored_0_4:
        s_mov_b32 exec_lo, s71
        v_add_u32 v224, 5, v5
        v_cmp_gt_u32 vcc_lo, s70, v224
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_5
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v13, s[68:69] offset:0
        s_branch .Lmirrored_0_5
.Lmirror_bf16_0_5:
        v_lshlrev_b32 v223, 1, v223
        v_bfe_u32 v225, v13, 16, 1
        v_add3_u32 v225, v13, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v13, v13
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v223, v225, s[68:69] offset:0
.Lmirrored_0_5:
        s_mov_b32 exec_lo, s71
        v_add_u32 v224, 6, v5
        v_cmp_gt_u32 vcc_lo, s70, v224
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_6
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v14, s[68:69] offset:0
        s_branch .Lmirrored_0_6
.Lmirror_bf16_0_6:
        v_lshlrev_b32 v223, 1, v223
        v_bfe_u32 v225, v14, 16, 1
        v_add3_u32 v225, v14, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v14, v14
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v223, v225, s[68:69] offset:0
.Lmirrored_0_6:
        s_mov_b32 exec_lo, s71
        v_add_u32 v224, 7, v5
        v_cmp_gt_u32 vcc_lo, s70, v224
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v223, s11, v224
        v_add_u32 v223, v7, v223
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_7
        v_lshlrev_b32 v223, 2, v223
        global_store_dword v223, v15, s[68:69] offset:0
        s_branch .Lmirrored_0_7
.Lmirror_bf16_0_7:
        v_lshlrev_b32 v223, 1, v223
        v_bfe_u32 v225, v15, 16, 1
        v_add3_u32 v225, v15, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v15, v15
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v223, v225, s[68:69] offset:0
.Lmirrored_0_7:
        s_mov_b32 exec_lo, s71
.Lnomirror:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
