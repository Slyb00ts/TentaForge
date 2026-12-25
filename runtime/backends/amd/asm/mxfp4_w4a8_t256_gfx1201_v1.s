// =============================================================================
// File: mxfp4_w4a8_t256_gfx1201_v1.s
// Description: Prototype gfx1201 MXFP4 prompt product with eight-bit float activations on v_wmma_f32_16x16x16_fp8_fp8 (TF-P02-095 S17, lossy, default off): eight waves multiply 128 rows by 256 tokens, four row tiles by four token tiles a wave; the weights are staged once a 64-value slab through the group segment in fragment order, their block scales folded into the E4M3 codes by a table lookup against the row's reference exponent, the activations read straight into the matrix operands from the fragment-tiled E4M3 tile; the row's reference and the token's scale are applied once at the end. Mode 1 writes the rows' reference exponents.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mxfp4_w4a8_t256_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dwordx2 s[30:31], s[0:1], 0x38
        s_load_dwordx2 s[36:37], s[0:1], 0x40
        s_load_dword s38, s[0:1], 0x48
        s_load_dword s32, s[0:1], 0x50
        s_load_dword s52, s[0:1], 0x58
        s_load_dword s25, s[0:1], 0x78
        s_load_dwordx4 s[48:51], s[0:1], 0x80
        s_load_dwordx2 s[54:55], s[0:1], 0x90
        s_load_dword s64, s[0:1], 0x9c
        s_load_dwordx2 s[34:35], s[0:1], 0x70
        s_load_dword s33, s[0:1], 0x6c
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        v_readfirstlane_b32 s28, v2
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 128
        s_lshl_b32 s19, s15, 8
        // A shift of zero is row-major and anything else is a group stride with an offset
        // inside it, exactly as for the other resident products.
        s_mul_i32 s18, s10, 136
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 136, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        // the staging row t / 2 and half t % 2, and the row's step-zero record
        v_lshrrev_b32 v5, 1, v0
        v_and_b32 v6, 1, v0
        // mode 2 stages 64 features of the gate (waves 0..3) and the same of the up projection
        s_mov_b64 s[56:57], s[6:7]
        s_mov_b64 s[58:59], s[36:37]
        s_cmp_eq_u32 s38, 2
        s_cbranch_scc0 .Lplainrows
        s_lshl_b32 s60, s16, 6
        s_cmp_ge_u32 s28, 4
        s_cselect_b64 s[56:57], s[48:49], s[6:7]
        s_cselect_b64 s[58:59], s[50:51], s[36:37]
        v_and_b32 v9, 63, v5
        v_add_u32 v9, s60, v9
        s_branch .Lrows
.Lplainrows:
        v_add_u32 v9, s17, v5
.Lrows:
        v_lshrrev_b32 v10, s25, v9
        v_mul_lo_u32 v7, s18, v10
        v_and_b32 v10, s27, v9
        v_mul_u32_u24 v10, 136, v10
        v_add_u32 v7, v10, v7
        s_cmp_eq_u32 s38, 1
        s_cbranch_scc1 .Lreference
        // the row's reference exponent less 25: the table's index is e - r + 25
        global_load_ubyte v10, v9, s[58:59]
        v_lshlrev_b32 v11, 6, v6
        v_add3_u32 v222, v7, v11, 8
        // step zero's scales and the codes of this thread's half for its four slabs
        global_load_dwordx2 v[200:201], v7, s[56:57]
        global_load_dwordx4 v[184:187], v222, s[56:57] offset:0
        global_load_dwordx4 v[188:191], v222, s[56:57] offset:16
        global_load_dwordx4 v[192:195], v222, s[56:57] offset:32
        global_load_dwordx4 v[196:199], v222, s[56:57] offset:48
        // **The table**: thread t < 32 writes the E4M3 codes of 0, 0.5, 1, 1.5, 2, 3, 4, 6
        // times 2^(t - 25), rounded to nearest even, at 8t of the segment's table
        v_cmp_gt_u32_e32 vcc_lo, 32, v0
        s_and_saveexec_b32 s39, vcc_lo
        v_subrev_nc_u32 v11, 25, v0
        v_ldexp_f32 v12, 0x3f000000, v11
        v_ldexp_f32 v13, 0x3f800000, v11
        v_ldexp_f32 v14, 0x3fc00000, v11
        v_ldexp_f32 v15, 0x40000000, v11
        v_ldexp_f32 v16, 0x40400000, v11
        v_ldexp_f32 v17, 0x40800000, v11
        v_ldexp_f32 v18, 0x40c00000, v11
        v_cvt_pk_fp8_f32 v19, 0, v12
        v_cvt_pk_fp8_f32 v19, v13, v14 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v20, v15, v16
        v_cvt_pk_fp8_f32 v20, v17, v18 op_sel:[0,0,1]
        v_lshlrev_b32 v11, 3, v0
        ds_store_b64 v11, v[19:20] offset:16384
        s_mov_b32 exec_lo, s39
        // wave w: s29 = w / 2 its tokens' sixty-fours, s28 = w % 2 its rows' sixty-fours
        s_lshr_b32 s29, s28, 1
        s_and_b32 s28, s28, 1
        // the activation tile's bases, one a token tile of the wave: steps * 16 tiles of 256 B
        s_lshl_b32 s20, s10, 12
        s_lshl_b32 s39, s15, 4
        s_lshl_b32 s40, s29, 2
        s_add_u32 s39, s39, s40
        s_mul_i32 s39, s39, s20
        s_add_u32 s40, s8, s39
        s_addc_u32 s41, s9, 0
        s_add_u32 s42, s40, s20
        s_addc_u32 s43, s41, 0
        s_add_u32 s44, s42, s20
        s_addc_u32 s45, s43, 0
        s_add_u32 s46, s44, s20
        s_addc_u32 s47, s45, 0
        v_lshlrev_b32 v221, 3, v1
        // the wave's row tiles: 4w..4w+3, or in mode 2 its two of the gate's and the same
        // two of the up projection's, so a lane holds the gate and up of the same features
        s_mov_b32 s61, 2048
        s_cmp_eq_u32 s38, 2
        s_wait_alu 0xfffe
        s_cselect_b32 s61, 4096, s61
        s_cselect_b32 s39, 11, 12
        s_lshl_b32 s39, s28, s39
        v_add_u32 v220, s39, v221
        s_wait_alu 0xfffe
        v_add_u32 v223, s61, v220
        // the staging store: row tile r / 16, lane (t % 2) * 16 + r % 16
        v_lshrrev_b32 v11, 4, v5
        v_lshlrev_b32 v11, 10, v11
        v_and_b32 v12, 15, v5
        v_lshl_or_b32 v12, v6, 4, v12
        v_lshl_add_u32 v219, v12, 3, v11
        s_mov_b32 s22, 0x07070707
        s_mov_b32 s23, 0x80808080
        s_add_i32 s24, s10, -1
        s_wait_loadcnt 0x5
        v_subrev_nc_u32 v218, 25, v10
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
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
        v_mov_b32 v83, 0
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
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_mov_b32 s21, 0
.Lstep:
        // slab 0: the wave's activation fragments
        global_load_dwordx2 v[136:137], v221, s[40:41] offset:0
        global_load_dwordx2 v[138:139], v221, s[40:41] offset:256
        global_load_dwordx2 v[140:141], v221, s[40:41] offset:512
        global_load_dwordx2 v[142:143], v221, s[40:41] offset:768
        global_load_dwordx2 v[144:145], v221, s[42:43] offset:0
        global_load_dwordx2 v[146:147], v221, s[42:43] offset:256
        global_load_dwordx2 v[148:149], v221, s[42:43] offset:512
        global_load_dwordx2 v[150:151], v221, s[42:43] offset:768
        global_load_dwordx2 v[152:153], v221, s[44:45] offset:0
        global_load_dwordx2 v[154:155], v221, s[44:45] offset:256
        global_load_dwordx2 v[156:157], v221, s[44:45] offset:512
        global_load_dwordx2 v[158:159], v221, s[44:45] offset:768
        global_load_dwordx2 v[160:161], v221, s[46:47] offset:0
        global_load_dwordx2 v[162:163], v221, s[46:47] offset:256
        global_load_dwordx2 v[164:165], v221, s[46:47] offset:512
        global_load_dwordx2 v[166:167], v221, s[46:47] offset:768
        v_add_u32 v221, 1024, v221
        s_wait_loadcnt 0x10
        // the two 32-blocks' tables at e - r
        v_bfe_u32 v214, v200, 0, 8
        v_sub_nc_u32 v214, v214, v218
        v_med3_i32 v214, v214, 0, 31
        v_lshlrev_b32 v214, 3, v214
        ds_load_b64 v[202:203], v214 offset:16384
        v_bfe_u32 v215, v200, 8, 8
        v_sub_nc_u32 v215, v215, v218
        v_med3_i32 v215, v215, 0, 31
        v_lshlrev_b32 v215, 3, v215
        ds_load_b64 v[204:205], v215 offset:16384
        s_wait_dscnt 0x0
        // four groups: elements 0..3 the low nibbles, 4..7 the high ones
        v_and_b32 v214, s22, v184
        v_lshrrev_b32 v215, 4, v184
        v_and_b32 v215, s22, v215
        v_perm_b32 v206, v203, v202, v214
        v_perm_b32 v207, v203, v202, v215
        v_lshlrev_b32 v216, 4, v184
        v_and_or_b32 v206, v216, s23, v206
        v_and_or_b32 v207, v184, s23, v207
        ds_store_b64 v219, v[206:207] offset:0
        v_and_b32 v214, s22, v185
        v_lshrrev_b32 v215, 4, v185
        v_and_b32 v215, s22, v215
        v_perm_b32 v208, v203, v202, v214
        v_perm_b32 v209, v203, v202, v215
        v_lshlrev_b32 v216, 4, v185
        v_and_or_b32 v208, v216, s23, v208
        v_and_or_b32 v209, v185, s23, v209
        ds_store_b64 v219, v[208:209] offset:256
        v_and_b32 v214, s22, v186
        v_lshrrev_b32 v215, 4, v186
        v_and_b32 v215, s22, v215
        v_perm_b32 v210, v205, v204, v214
        v_perm_b32 v211, v205, v204, v215
        v_lshlrev_b32 v216, 4, v186
        v_and_or_b32 v210, v216, s23, v210
        v_and_or_b32 v211, v186, s23, v211
        ds_store_b64 v219, v[210:211] offset:512
        v_and_b32 v214, s22, v187
        v_lshrrev_b32 v215, 4, v187
        v_and_b32 v215, s22, v215
        v_perm_b32 v212, v205, v204, v214
        v_perm_b32 v213, v205, v204, v215
        v_lshlrev_b32 v216, 4, v187
        v_and_or_b32 v212, v216, s23, v212
        v_and_or_b32 v213, v187, s23, v213
        ds_store_b64 v219, v[212:213] offset:768
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        ds_load_b64 v[168:169], v220 offset:0
        ds_load_b64 v[170:171], v220 offset:1024
        ds_load_b64 v[172:173], v223 offset:0
        ds_load_b64 v[174:175], v223 offset:1024
        ds_load_b64 v[176:177], v220 offset:256
        ds_load_b64 v[178:179], v220 offset:1280
        ds_load_b64 v[180:181], v223 offset:256
        ds_load_b64 v[182:183], v223 offset:1280
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[168:169], v[136:137], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[170:171], v[136:137], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[172:173], v[136:137], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[174:175], v[136:137], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[168:169], v[144:145], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[170:171], v[144:145], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[172:173], v[144:145], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[174:175], v[144:145], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[168:169], v[152:153], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[170:171], v[152:153], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[172:173], v[152:153], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[174:175], v[152:153], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[168:169], v[160:161], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[170:171], v[160:161], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[172:173], v[160:161], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[174:175], v[160:161], v[128:135]
        ds_load_b64 v[168:169], v220 offset:512
        ds_load_b64 v[170:171], v220 offset:1536
        ds_load_b64 v[172:173], v223 offset:512
        ds_load_b64 v[174:175], v223 offset:1536
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[176:177], v[138:139], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[178:179], v[138:139], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[180:181], v[138:139], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[182:183], v[138:139], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[176:177], v[146:147], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[178:179], v[146:147], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[180:181], v[146:147], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[182:183], v[146:147], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[176:177], v[154:155], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[178:179], v[154:155], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[180:181], v[154:155], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[182:183], v[154:155], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[176:177], v[162:163], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[178:179], v[162:163], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[180:181], v[162:163], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[182:183], v[162:163], v[128:135]
        ds_load_b64 v[176:177], v220 offset:768
        ds_load_b64 v[178:179], v220 offset:1792
        ds_load_b64 v[180:181], v223 offset:768
        ds_load_b64 v[182:183], v223 offset:1792
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[168:169], v[140:141], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[170:171], v[140:141], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[172:173], v[140:141], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[174:175], v[140:141], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[168:169], v[148:149], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[170:171], v[148:149], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[172:173], v[148:149], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[174:175], v[148:149], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[168:169], v[156:157], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[170:171], v[156:157], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[172:173], v[156:157], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[174:175], v[156:157], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[168:169], v[164:165], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[170:171], v[164:165], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[172:173], v[164:165], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[174:175], v[164:165], v[128:135]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[176:177], v[142:143], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[178:179], v[142:143], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[180:181], v[142:143], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[182:183], v[142:143], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[176:177], v[150:151], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[178:179], v[150:151], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[180:181], v[150:151], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[182:183], v[150:151], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[176:177], v[158:159], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[178:179], v[158:159], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[180:181], v[158:159], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[182:183], v[158:159], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[176:177], v[166:167], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[178:179], v[166:167], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[180:181], v[166:167], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[182:183], v[166:167], v[128:135]
        // slab 1: the wave's activation fragments
        global_load_dwordx2 v[136:137], v221, s[40:41] offset:0
        global_load_dwordx2 v[138:139], v221, s[40:41] offset:256
        global_load_dwordx2 v[140:141], v221, s[40:41] offset:512
        global_load_dwordx2 v[142:143], v221, s[40:41] offset:768
        global_load_dwordx2 v[144:145], v221, s[42:43] offset:0
        global_load_dwordx2 v[146:147], v221, s[42:43] offset:256
        global_load_dwordx2 v[148:149], v221, s[42:43] offset:512
        global_load_dwordx2 v[150:151], v221, s[42:43] offset:768
        global_load_dwordx2 v[152:153], v221, s[44:45] offset:0
        global_load_dwordx2 v[154:155], v221, s[44:45] offset:256
        global_load_dwordx2 v[156:157], v221, s[44:45] offset:512
        global_load_dwordx2 v[158:159], v221, s[44:45] offset:768
        global_load_dwordx2 v[160:161], v221, s[46:47] offset:0
        global_load_dwordx2 v[162:163], v221, s[46:47] offset:256
        global_load_dwordx2 v[164:165], v221, s[46:47] offset:512
        global_load_dwordx2 v[166:167], v221, s[46:47] offset:768
        v_add_u32 v221, 1024, v221
        // the two 32-blocks' tables at e - r
        v_bfe_u32 v214, v200, 16, 8
        v_sub_nc_u32 v214, v214, v218
        v_med3_i32 v214, v214, 0, 31
        v_lshlrev_b32 v214, 3, v214
        ds_load_b64 v[202:203], v214 offset:16384
        v_bfe_u32 v215, v200, 24, 8
        v_sub_nc_u32 v215, v215, v218
        v_med3_i32 v215, v215, 0, 31
        v_lshlrev_b32 v215, 3, v215
        ds_load_b64 v[204:205], v215 offset:16384
        s_wait_dscnt 0x0
        // four groups: elements 0..3 the low nibbles, 4..7 the high ones
        v_and_b32 v214, s22, v188
        v_lshrrev_b32 v215, 4, v188
        v_and_b32 v215, s22, v215
        v_perm_b32 v206, v203, v202, v214
        v_perm_b32 v207, v203, v202, v215
        v_lshlrev_b32 v216, 4, v188
        v_and_or_b32 v206, v216, s23, v206
        v_and_or_b32 v207, v188, s23, v207
        ds_store_b64 v219, v[206:207] offset:8192
        v_and_b32 v214, s22, v189
        v_lshrrev_b32 v215, 4, v189
        v_and_b32 v215, s22, v215
        v_perm_b32 v208, v203, v202, v214
        v_perm_b32 v209, v203, v202, v215
        v_lshlrev_b32 v216, 4, v189
        v_and_or_b32 v208, v216, s23, v208
        v_and_or_b32 v209, v189, s23, v209
        ds_store_b64 v219, v[208:209] offset:8448
        v_and_b32 v214, s22, v190
        v_lshrrev_b32 v215, 4, v190
        v_and_b32 v215, s22, v215
        v_perm_b32 v210, v205, v204, v214
        v_perm_b32 v211, v205, v204, v215
        v_lshlrev_b32 v216, 4, v190
        v_and_or_b32 v210, v216, s23, v210
        v_and_or_b32 v211, v190, s23, v211
        ds_store_b64 v219, v[210:211] offset:8704
        v_and_b32 v214, s22, v191
        v_lshrrev_b32 v215, 4, v191
        v_and_b32 v215, s22, v215
        v_perm_b32 v212, v205, v204, v214
        v_perm_b32 v213, v205, v204, v215
        v_lshlrev_b32 v216, 4, v191
        v_and_or_b32 v212, v216, s23, v212
        v_and_or_b32 v213, v191, s23, v213
        ds_store_b64 v219, v[212:213] offset:8960
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x0
        ds_load_b64 v[168:169], v220 offset:8192
        ds_load_b64 v[170:171], v220 offset:9216
        ds_load_b64 v[172:173], v223 offset:8192
        ds_load_b64 v[174:175], v223 offset:9216
        ds_load_b64 v[176:177], v220 offset:8448
        ds_load_b64 v[178:179], v220 offset:9472
        ds_load_b64 v[180:181], v223 offset:8448
        ds_load_b64 v[182:183], v223 offset:9472
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[168:169], v[136:137], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[170:171], v[136:137], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[172:173], v[136:137], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[174:175], v[136:137], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[168:169], v[144:145], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[170:171], v[144:145], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[172:173], v[144:145], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[174:175], v[144:145], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[168:169], v[152:153], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[170:171], v[152:153], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[172:173], v[152:153], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[174:175], v[152:153], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[168:169], v[160:161], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[170:171], v[160:161], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[172:173], v[160:161], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[174:175], v[160:161], v[128:135]
        ds_load_b64 v[168:169], v220 offset:8704
        ds_load_b64 v[170:171], v220 offset:9728
        ds_load_b64 v[172:173], v223 offset:8704
        ds_load_b64 v[174:175], v223 offset:9728
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[176:177], v[138:139], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[178:179], v[138:139], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[180:181], v[138:139], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[182:183], v[138:139], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[176:177], v[146:147], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[178:179], v[146:147], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[180:181], v[146:147], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[182:183], v[146:147], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[176:177], v[154:155], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[178:179], v[154:155], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[180:181], v[154:155], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[182:183], v[154:155], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[176:177], v[162:163], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[178:179], v[162:163], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[180:181], v[162:163], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[182:183], v[162:163], v[128:135]
        ds_load_b64 v[176:177], v220 offset:8960
        ds_load_b64 v[178:179], v220 offset:9984
        ds_load_b64 v[180:181], v223 offset:8960
        ds_load_b64 v[182:183], v223 offset:9984
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[168:169], v[140:141], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[170:171], v[140:141], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[172:173], v[140:141], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[174:175], v[140:141], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[168:169], v[148:149], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[170:171], v[148:149], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[172:173], v[148:149], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[174:175], v[148:149], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[168:169], v[156:157], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[170:171], v[156:157], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[172:173], v[156:157], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[174:175], v[156:157], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[168:169], v[164:165], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[170:171], v[164:165], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[172:173], v[164:165], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[174:175], v[164:165], v[128:135]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[176:177], v[142:143], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[178:179], v[142:143], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[180:181], v[142:143], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[182:183], v[142:143], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[176:177], v[150:151], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[178:179], v[150:151], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[180:181], v[150:151], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[182:183], v[150:151], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[176:177], v[158:159], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[178:179], v[158:159], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[180:181], v[158:159], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[182:183], v[158:159], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[176:177], v[166:167], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[178:179], v[166:167], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[180:181], v[166:167], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[182:183], v[166:167], v[128:135]
        // slab 2: the wave's activation fragments
        global_load_dwordx2 v[136:137], v221, s[40:41] offset:0
        global_load_dwordx2 v[138:139], v221, s[40:41] offset:256
        global_load_dwordx2 v[140:141], v221, s[40:41] offset:512
        global_load_dwordx2 v[142:143], v221, s[40:41] offset:768
        global_load_dwordx2 v[144:145], v221, s[42:43] offset:0
        global_load_dwordx2 v[146:147], v221, s[42:43] offset:256
        global_load_dwordx2 v[148:149], v221, s[42:43] offset:512
        global_load_dwordx2 v[150:151], v221, s[42:43] offset:768
        global_load_dwordx2 v[152:153], v221, s[44:45] offset:0
        global_load_dwordx2 v[154:155], v221, s[44:45] offset:256
        global_load_dwordx2 v[156:157], v221, s[44:45] offset:512
        global_load_dwordx2 v[158:159], v221, s[44:45] offset:768
        global_load_dwordx2 v[160:161], v221, s[46:47] offset:0
        global_load_dwordx2 v[162:163], v221, s[46:47] offset:256
        global_load_dwordx2 v[164:165], v221, s[46:47] offset:512
        global_load_dwordx2 v[166:167], v221, s[46:47] offset:768
        v_add_u32 v221, 1024, v221
        // the two 32-blocks' tables at e - r
        v_bfe_u32 v214, v201, 0, 8
        v_sub_nc_u32 v214, v214, v218
        v_med3_i32 v214, v214, 0, 31
        v_lshlrev_b32 v214, 3, v214
        ds_load_b64 v[202:203], v214 offset:16384
        v_bfe_u32 v215, v201, 8, 8
        v_sub_nc_u32 v215, v215, v218
        v_med3_i32 v215, v215, 0, 31
        v_lshlrev_b32 v215, 3, v215
        ds_load_b64 v[204:205], v215 offset:16384
        s_wait_dscnt 0x0
        // four groups: elements 0..3 the low nibbles, 4..7 the high ones
        v_and_b32 v214, s22, v192
        v_lshrrev_b32 v215, 4, v192
        v_and_b32 v215, s22, v215
        v_perm_b32 v206, v203, v202, v214
        v_perm_b32 v207, v203, v202, v215
        v_lshlrev_b32 v216, 4, v192
        v_and_or_b32 v206, v216, s23, v206
        v_and_or_b32 v207, v192, s23, v207
        ds_store_b64 v219, v[206:207] offset:0
        v_and_b32 v214, s22, v193
        v_lshrrev_b32 v215, 4, v193
        v_and_b32 v215, s22, v215
        v_perm_b32 v208, v203, v202, v214
        v_perm_b32 v209, v203, v202, v215
        v_lshlrev_b32 v216, 4, v193
        v_and_or_b32 v208, v216, s23, v208
        v_and_or_b32 v209, v193, s23, v209
        ds_store_b64 v219, v[208:209] offset:256
        v_and_b32 v214, s22, v194
        v_lshrrev_b32 v215, 4, v194
        v_and_b32 v215, s22, v215
        v_perm_b32 v210, v205, v204, v214
        v_perm_b32 v211, v205, v204, v215
        v_lshlrev_b32 v216, 4, v194
        v_and_or_b32 v210, v216, s23, v210
        v_and_or_b32 v211, v194, s23, v211
        ds_store_b64 v219, v[210:211] offset:512
        v_and_b32 v214, s22, v195
        v_lshrrev_b32 v215, 4, v195
        v_and_b32 v215, s22, v215
        v_perm_b32 v212, v205, v204, v214
        v_perm_b32 v213, v205, v204, v215
        v_lshlrev_b32 v216, 4, v195
        v_and_or_b32 v212, v216, s23, v212
        v_and_or_b32 v213, v195, s23, v213
        ds_store_b64 v219, v[212:213] offset:768
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x0
        ds_load_b64 v[168:169], v220 offset:0
        ds_load_b64 v[170:171], v220 offset:1024
        ds_load_b64 v[172:173], v223 offset:0
        ds_load_b64 v[174:175], v223 offset:1024
        ds_load_b64 v[176:177], v220 offset:256
        ds_load_b64 v[178:179], v220 offset:1280
        ds_load_b64 v[180:181], v223 offset:256
        ds_load_b64 v[182:183], v223 offset:1280
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[168:169], v[136:137], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[170:171], v[136:137], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[172:173], v[136:137], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[174:175], v[136:137], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[168:169], v[144:145], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[170:171], v[144:145], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[172:173], v[144:145], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[174:175], v[144:145], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[168:169], v[152:153], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[170:171], v[152:153], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[172:173], v[152:153], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[174:175], v[152:153], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[168:169], v[160:161], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[170:171], v[160:161], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[172:173], v[160:161], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[174:175], v[160:161], v[128:135]
        ds_load_b64 v[168:169], v220 offset:512
        ds_load_b64 v[170:171], v220 offset:1536
        ds_load_b64 v[172:173], v223 offset:512
        ds_load_b64 v[174:175], v223 offset:1536
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[176:177], v[138:139], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[178:179], v[138:139], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[180:181], v[138:139], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[182:183], v[138:139], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[176:177], v[146:147], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[178:179], v[146:147], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[180:181], v[146:147], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[182:183], v[146:147], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[176:177], v[154:155], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[178:179], v[154:155], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[180:181], v[154:155], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[182:183], v[154:155], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[176:177], v[162:163], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[178:179], v[162:163], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[180:181], v[162:163], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[182:183], v[162:163], v[128:135]
        ds_load_b64 v[176:177], v220 offset:768
        ds_load_b64 v[178:179], v220 offset:1792
        ds_load_b64 v[180:181], v223 offset:768
        ds_load_b64 v[182:183], v223 offset:1792
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[168:169], v[140:141], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[170:171], v[140:141], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[172:173], v[140:141], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[174:175], v[140:141], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[168:169], v[148:149], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[170:171], v[148:149], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[172:173], v[148:149], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[174:175], v[148:149], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[168:169], v[156:157], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[170:171], v[156:157], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[172:173], v[156:157], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[174:175], v[156:157], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[168:169], v[164:165], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[170:171], v[164:165], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[172:173], v[164:165], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[174:175], v[164:165], v[128:135]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[176:177], v[142:143], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[178:179], v[142:143], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[180:181], v[142:143], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[182:183], v[142:143], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[176:177], v[150:151], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[178:179], v[150:151], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[180:181], v[150:151], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[182:183], v[150:151], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[176:177], v[158:159], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[178:179], v[158:159], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[180:181], v[158:159], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[182:183], v[158:159], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[176:177], v[166:167], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[178:179], v[166:167], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[180:181], v[166:167], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[182:183], v[166:167], v[128:135]
        // slab 3: the wave's activation fragments
        global_load_dwordx2 v[136:137], v221, s[40:41] offset:0
        global_load_dwordx2 v[138:139], v221, s[40:41] offset:256
        global_load_dwordx2 v[140:141], v221, s[40:41] offset:512
        global_load_dwordx2 v[142:143], v221, s[40:41] offset:768
        global_load_dwordx2 v[144:145], v221, s[42:43] offset:0
        global_load_dwordx2 v[146:147], v221, s[42:43] offset:256
        global_load_dwordx2 v[148:149], v221, s[42:43] offset:512
        global_load_dwordx2 v[150:151], v221, s[42:43] offset:768
        global_load_dwordx2 v[152:153], v221, s[44:45] offset:0
        global_load_dwordx2 v[154:155], v221, s[44:45] offset:256
        global_load_dwordx2 v[156:157], v221, s[44:45] offset:512
        global_load_dwordx2 v[158:159], v221, s[44:45] offset:768
        global_load_dwordx2 v[160:161], v221, s[46:47] offset:0
        global_load_dwordx2 v[162:163], v221, s[46:47] offset:256
        global_load_dwordx2 v[164:165], v221, s[46:47] offset:512
        global_load_dwordx2 v[166:167], v221, s[46:47] offset:768
        v_add_u32 v221, 1024, v221
        // the two 32-blocks' tables at e - r
        v_bfe_u32 v214, v201, 16, 8
        v_sub_nc_u32 v214, v214, v218
        v_med3_i32 v214, v214, 0, 31
        v_lshlrev_b32 v214, 3, v214
        ds_load_b64 v[202:203], v214 offset:16384
        v_bfe_u32 v215, v201, 24, 8
        v_sub_nc_u32 v215, v215, v218
        v_med3_i32 v215, v215, 0, 31
        v_lshlrev_b32 v215, 3, v215
        ds_load_b64 v[204:205], v215 offset:16384
        s_wait_dscnt 0x0
        // four groups: elements 0..3 the low nibbles, 4..7 the high ones
        v_and_b32 v214, s22, v196
        v_lshrrev_b32 v215, 4, v196
        v_and_b32 v215, s22, v215
        v_perm_b32 v206, v203, v202, v214
        v_perm_b32 v207, v203, v202, v215
        v_lshlrev_b32 v216, 4, v196
        v_and_or_b32 v206, v216, s23, v206
        v_and_or_b32 v207, v196, s23, v207
        ds_store_b64 v219, v[206:207] offset:8192
        v_and_b32 v214, s22, v197
        v_lshrrev_b32 v215, 4, v197
        v_and_b32 v215, s22, v215
        v_perm_b32 v208, v203, v202, v214
        v_perm_b32 v209, v203, v202, v215
        v_lshlrev_b32 v216, 4, v197
        v_and_or_b32 v208, v216, s23, v208
        v_and_or_b32 v209, v197, s23, v209
        ds_store_b64 v219, v[208:209] offset:8448
        v_and_b32 v214, s22, v198
        v_lshrrev_b32 v215, 4, v198
        v_and_b32 v215, s22, v215
        v_perm_b32 v210, v205, v204, v214
        v_perm_b32 v211, v205, v204, v215
        v_lshlrev_b32 v216, 4, v198
        v_and_or_b32 v210, v216, s23, v210
        v_and_or_b32 v211, v198, s23, v211
        ds_store_b64 v219, v[210:211] offset:8704
        v_and_b32 v214, s22, v199
        v_lshrrev_b32 v215, 4, v199
        v_and_b32 v215, s22, v215
        v_perm_b32 v212, v205, v204, v214
        v_perm_b32 v213, v205, v204, v215
        v_lshlrev_b32 v216, 4, v199
        v_and_or_b32 v212, v216, s23, v212
        v_and_or_b32 v213, v199, s23, v213
        ds_store_b64 v219, v[212:213] offset:8960
        // the next step's scales and codes, the last step's again on the last
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s24
        s_cselect_b32 s39, s26, 0
        s_wait_alu 0xfffe
        v_add_u32 v7, s39, v7
        v_add_u32 v222, s39, v222
        global_load_dwordx2 v[200:201], v7, s[56:57]
        global_load_dwordx4 v[184:187], v222, s[56:57] offset:0
        global_load_dwordx4 v[188:191], v222, s[56:57] offset:16
        global_load_dwordx4 v[192:195], v222, s[56:57] offset:32
        global_load_dwordx4 v[196:199], v222, s[56:57] offset:48
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x5
        ds_load_b64 v[168:169], v220 offset:8192
        ds_load_b64 v[170:171], v220 offset:9216
        ds_load_b64 v[172:173], v223 offset:8192
        ds_load_b64 v[174:175], v223 offset:9216
        ds_load_b64 v[176:177], v220 offset:8448
        ds_load_b64 v[178:179], v220 offset:9472
        ds_load_b64 v[180:181], v223 offset:8448
        ds_load_b64 v[182:183], v223 offset:9472
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[168:169], v[136:137], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[170:171], v[136:137], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[172:173], v[136:137], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[174:175], v[136:137], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[168:169], v[144:145], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[170:171], v[144:145], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[172:173], v[144:145], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[174:175], v[144:145], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[168:169], v[152:153], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[170:171], v[152:153], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[172:173], v[152:153], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[174:175], v[152:153], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[168:169], v[160:161], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[170:171], v[160:161], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[172:173], v[160:161], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[174:175], v[160:161], v[128:135]
        ds_load_b64 v[168:169], v220 offset:8704
        ds_load_b64 v[170:171], v220 offset:9728
        ds_load_b64 v[172:173], v223 offset:8704
        ds_load_b64 v[174:175], v223 offset:9728
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[176:177], v[138:139], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[178:179], v[138:139], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[180:181], v[138:139], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[182:183], v[138:139], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[176:177], v[146:147], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[178:179], v[146:147], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[180:181], v[146:147], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[182:183], v[146:147], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[176:177], v[154:155], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[178:179], v[154:155], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[180:181], v[154:155], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[182:183], v[154:155], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[176:177], v[162:163], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[178:179], v[162:163], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[180:181], v[162:163], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[182:183], v[162:163], v[128:135]
        ds_load_b64 v[176:177], v220 offset:8960
        ds_load_b64 v[178:179], v220 offset:9984
        ds_load_b64 v[180:181], v223 offset:8960
        ds_load_b64 v[182:183], v223 offset:9984
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[168:169], v[140:141], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[170:171], v[140:141], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[172:173], v[140:141], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[174:175], v[140:141], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[168:169], v[148:149], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[170:171], v[148:149], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[172:173], v[148:149], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[174:175], v[148:149], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[168:169], v[156:157], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[170:171], v[156:157], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[172:173], v[156:157], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[174:175], v[156:157], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[168:169], v[164:165], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[170:171], v[164:165], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[172:173], v[164:165], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[174:175], v[164:165], v[128:135]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[176:177], v[142:143], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[178:179], v[142:143], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[180:181], v[142:143], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[182:183], v[142:143], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[176:177], v[150:151], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[178:179], v[150:151], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[180:181], v[150:151], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[182:183], v[150:151], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[176:177], v[158:159], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[178:179], v[158:159], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[180:181], v[158:159], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[182:183], v[158:159], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[176:177], v[166:167], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[178:179], v[166:167], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[180:181], v[166:167], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[182:183], v[166:167], v[128:135]
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lstep
        s_cmp_eq_u32 s38, 2
        s_cbranch_scc1 .Lglu
        // each value times 2^(r - 127) of its row and the scale of its token
        s_lshl_b32 s39, s29, 6
        s_wait_alu 0xfffe
        s_add_u32 s39, s39, s19
        s_wait_alu 0xfffe
        v_add_u32 v214, s39, v3
        v_lshlrev_b32 v215, 2, v214
        global_load_dword v136, v215, s[30:31] offset:0
        global_load_dword v137, v215, s[30:31] offset:64
        global_load_dword v138, v215, s[30:31] offset:128
        global_load_dword v139, v215, s[30:31] offset:192
        s_lshl_b32 s40, s28, 6
        s_add_u32 s40, s40, s17
        v_lshlrev_b32 v216, 3, v4
        v_add_u32 v216, s40, v216
        global_load_dwordx2 v[168:169], v216, s[36:37] offset:0
        global_load_dwordx2 v[170:171], v216, s[36:37] offset:16
        global_load_dwordx2 v[172:173], v216, s[36:37] offset:32
        global_load_dwordx2 v[174:175], v216, s[36:37] offset:48
        s_wait_loadcnt 0x0
        v_bfe_u32 v176, v168, 0, 8
        v_lshlrev_b32 v176, 23, v176
        v_bfe_u32 v177, v168, 8, 8
        v_lshlrev_b32 v177, 23, v177
        v_bfe_u32 v178, v168, 16, 8
        v_lshlrev_b32 v178, 23, v178
        v_bfe_u32 v179, v168, 24, 8
        v_lshlrev_b32 v179, 23, v179
        v_bfe_u32 v180, v169, 0, 8
        v_lshlrev_b32 v180, 23, v180
        v_bfe_u32 v181, v169, 8, 8
        v_lshlrev_b32 v181, 23, v181
        v_bfe_u32 v182, v169, 16, 8
        v_lshlrev_b32 v182, 23, v182
        v_bfe_u32 v183, v169, 24, 8
        v_lshlrev_b32 v183, 23, v183
        v_bfe_u32 v184, v170, 0, 8
        v_lshlrev_b32 v184, 23, v184
        v_bfe_u32 v185, v170, 8, 8
        v_lshlrev_b32 v185, 23, v185
        v_bfe_u32 v186, v170, 16, 8
        v_lshlrev_b32 v186, 23, v186
        v_bfe_u32 v187, v170, 24, 8
        v_lshlrev_b32 v187, 23, v187
        v_bfe_u32 v188, v171, 0, 8
        v_lshlrev_b32 v188, 23, v188
        v_bfe_u32 v189, v171, 8, 8
        v_lshlrev_b32 v189, 23, v189
        v_bfe_u32 v190, v171, 16, 8
        v_lshlrev_b32 v190, 23, v190
        v_bfe_u32 v191, v171, 24, 8
        v_lshlrev_b32 v191, 23, v191
        v_bfe_u32 v192, v172, 0, 8
        v_lshlrev_b32 v192, 23, v192
        v_bfe_u32 v193, v172, 8, 8
        v_lshlrev_b32 v193, 23, v193
        v_bfe_u32 v194, v172, 16, 8
        v_lshlrev_b32 v194, 23, v194
        v_bfe_u32 v195, v172, 24, 8
        v_lshlrev_b32 v195, 23, v195
        v_bfe_u32 v196, v173, 0, 8
        v_lshlrev_b32 v196, 23, v196
        v_bfe_u32 v197, v173, 8, 8
        v_lshlrev_b32 v197, 23, v197
        v_bfe_u32 v198, v173, 16, 8
        v_lshlrev_b32 v198, 23, v198
        v_bfe_u32 v199, v173, 24, 8
        v_lshlrev_b32 v199, 23, v199
        v_bfe_u32 v200, v174, 0, 8
        v_lshlrev_b32 v200, 23, v200
        v_bfe_u32 v201, v174, 8, 8
        v_lshlrev_b32 v201, 23, v201
        v_bfe_u32 v202, v174, 16, 8
        v_lshlrev_b32 v202, 23, v202
        v_bfe_u32 v203, v174, 24, 8
        v_lshlrev_b32 v203, 23, v203
        v_bfe_u32 v204, v175, 0, 8
        v_lshlrev_b32 v204, 23, v204
        v_bfe_u32 v205, v175, 8, 8
        v_lshlrev_b32 v205, 23, v205
        v_bfe_u32 v206, v175, 16, 8
        v_lshlrev_b32 v206, 23, v206
        v_bfe_u32 v207, v175, 24, 8
        v_lshlrev_b32 v207, 23, v207
        v_mul_f32 v8, v176, v8
        v_mul_f32 v8, v136, v8
        v_mul_f32 v9, v177, v9
        v_mul_f32 v9, v136, v9
        v_mul_f32 v10, v178, v10
        v_mul_f32 v10, v136, v10
        v_mul_f32 v11, v179, v11
        v_mul_f32 v11, v136, v11
        v_mul_f32 v12, v180, v12
        v_mul_f32 v12, v136, v12
        v_mul_f32 v13, v181, v13
        v_mul_f32 v13, v136, v13
        v_mul_f32 v14, v182, v14
        v_mul_f32 v14, v136, v14
        v_mul_f32 v15, v183, v15
        v_mul_f32 v15, v136, v15
        v_mul_f32 v16, v184, v16
        v_mul_f32 v16, v136, v16
        v_mul_f32 v17, v185, v17
        v_mul_f32 v17, v136, v17
        v_mul_f32 v18, v186, v18
        v_mul_f32 v18, v136, v18
        v_mul_f32 v19, v187, v19
        v_mul_f32 v19, v136, v19
        v_mul_f32 v20, v188, v20
        v_mul_f32 v20, v136, v20
        v_mul_f32 v21, v189, v21
        v_mul_f32 v21, v136, v21
        v_mul_f32 v22, v190, v22
        v_mul_f32 v22, v136, v22
        v_mul_f32 v23, v191, v23
        v_mul_f32 v23, v136, v23
        v_mul_f32 v24, v192, v24
        v_mul_f32 v24, v136, v24
        v_mul_f32 v25, v193, v25
        v_mul_f32 v25, v136, v25
        v_mul_f32 v26, v194, v26
        v_mul_f32 v26, v136, v26
        v_mul_f32 v27, v195, v27
        v_mul_f32 v27, v136, v27
        v_mul_f32 v28, v196, v28
        v_mul_f32 v28, v136, v28
        v_mul_f32 v29, v197, v29
        v_mul_f32 v29, v136, v29
        v_mul_f32 v30, v198, v30
        v_mul_f32 v30, v136, v30
        v_mul_f32 v31, v199, v31
        v_mul_f32 v31, v136, v31
        v_mul_f32 v32, v200, v32
        v_mul_f32 v32, v136, v32
        v_mul_f32 v33, v201, v33
        v_mul_f32 v33, v136, v33
        v_mul_f32 v34, v202, v34
        v_mul_f32 v34, v136, v34
        v_mul_f32 v35, v203, v35
        v_mul_f32 v35, v136, v35
        v_mul_f32 v36, v204, v36
        v_mul_f32 v36, v136, v36
        v_mul_f32 v37, v205, v37
        v_mul_f32 v37, v136, v37
        v_mul_f32 v38, v206, v38
        v_mul_f32 v38, v136, v38
        v_mul_f32 v39, v207, v39
        v_mul_f32 v39, v136, v39
        v_mul_f32 v40, v176, v40
        v_mul_f32 v40, v137, v40
        v_mul_f32 v41, v177, v41
        v_mul_f32 v41, v137, v41
        v_mul_f32 v42, v178, v42
        v_mul_f32 v42, v137, v42
        v_mul_f32 v43, v179, v43
        v_mul_f32 v43, v137, v43
        v_mul_f32 v44, v180, v44
        v_mul_f32 v44, v137, v44
        v_mul_f32 v45, v181, v45
        v_mul_f32 v45, v137, v45
        v_mul_f32 v46, v182, v46
        v_mul_f32 v46, v137, v46
        v_mul_f32 v47, v183, v47
        v_mul_f32 v47, v137, v47
        v_mul_f32 v48, v184, v48
        v_mul_f32 v48, v137, v48
        v_mul_f32 v49, v185, v49
        v_mul_f32 v49, v137, v49
        v_mul_f32 v50, v186, v50
        v_mul_f32 v50, v137, v50
        v_mul_f32 v51, v187, v51
        v_mul_f32 v51, v137, v51
        v_mul_f32 v52, v188, v52
        v_mul_f32 v52, v137, v52
        v_mul_f32 v53, v189, v53
        v_mul_f32 v53, v137, v53
        v_mul_f32 v54, v190, v54
        v_mul_f32 v54, v137, v54
        v_mul_f32 v55, v191, v55
        v_mul_f32 v55, v137, v55
        v_mul_f32 v56, v192, v56
        v_mul_f32 v56, v137, v56
        v_mul_f32 v57, v193, v57
        v_mul_f32 v57, v137, v57
        v_mul_f32 v58, v194, v58
        v_mul_f32 v58, v137, v58
        v_mul_f32 v59, v195, v59
        v_mul_f32 v59, v137, v59
        v_mul_f32 v60, v196, v60
        v_mul_f32 v60, v137, v60
        v_mul_f32 v61, v197, v61
        v_mul_f32 v61, v137, v61
        v_mul_f32 v62, v198, v62
        v_mul_f32 v62, v137, v62
        v_mul_f32 v63, v199, v63
        v_mul_f32 v63, v137, v63
        v_mul_f32 v64, v200, v64
        v_mul_f32 v64, v137, v64
        v_mul_f32 v65, v201, v65
        v_mul_f32 v65, v137, v65
        v_mul_f32 v66, v202, v66
        v_mul_f32 v66, v137, v66
        v_mul_f32 v67, v203, v67
        v_mul_f32 v67, v137, v67
        v_mul_f32 v68, v204, v68
        v_mul_f32 v68, v137, v68
        v_mul_f32 v69, v205, v69
        v_mul_f32 v69, v137, v69
        v_mul_f32 v70, v206, v70
        v_mul_f32 v70, v137, v70
        v_mul_f32 v71, v207, v71
        v_mul_f32 v71, v137, v71
        v_mul_f32 v72, v176, v72
        v_mul_f32 v72, v138, v72
        v_mul_f32 v73, v177, v73
        v_mul_f32 v73, v138, v73
        v_mul_f32 v74, v178, v74
        v_mul_f32 v74, v138, v74
        v_mul_f32 v75, v179, v75
        v_mul_f32 v75, v138, v75
        v_mul_f32 v76, v180, v76
        v_mul_f32 v76, v138, v76
        v_mul_f32 v77, v181, v77
        v_mul_f32 v77, v138, v77
        v_mul_f32 v78, v182, v78
        v_mul_f32 v78, v138, v78
        v_mul_f32 v79, v183, v79
        v_mul_f32 v79, v138, v79
        v_mul_f32 v80, v184, v80
        v_mul_f32 v80, v138, v80
        v_mul_f32 v81, v185, v81
        v_mul_f32 v81, v138, v81
        v_mul_f32 v82, v186, v82
        v_mul_f32 v82, v138, v82
        v_mul_f32 v83, v187, v83
        v_mul_f32 v83, v138, v83
        v_mul_f32 v84, v188, v84
        v_mul_f32 v84, v138, v84
        v_mul_f32 v85, v189, v85
        v_mul_f32 v85, v138, v85
        v_mul_f32 v86, v190, v86
        v_mul_f32 v86, v138, v86
        v_mul_f32 v87, v191, v87
        v_mul_f32 v87, v138, v87
        v_mul_f32 v88, v192, v88
        v_mul_f32 v88, v138, v88
        v_mul_f32 v89, v193, v89
        v_mul_f32 v89, v138, v89
        v_mul_f32 v90, v194, v90
        v_mul_f32 v90, v138, v90
        v_mul_f32 v91, v195, v91
        v_mul_f32 v91, v138, v91
        v_mul_f32 v92, v196, v92
        v_mul_f32 v92, v138, v92
        v_mul_f32 v93, v197, v93
        v_mul_f32 v93, v138, v93
        v_mul_f32 v94, v198, v94
        v_mul_f32 v94, v138, v94
        v_mul_f32 v95, v199, v95
        v_mul_f32 v95, v138, v95
        v_mul_f32 v96, v200, v96
        v_mul_f32 v96, v138, v96
        v_mul_f32 v97, v201, v97
        v_mul_f32 v97, v138, v97
        v_mul_f32 v98, v202, v98
        v_mul_f32 v98, v138, v98
        v_mul_f32 v99, v203, v99
        v_mul_f32 v99, v138, v99
        v_mul_f32 v100, v204, v100
        v_mul_f32 v100, v138, v100
        v_mul_f32 v101, v205, v101
        v_mul_f32 v101, v138, v101
        v_mul_f32 v102, v206, v102
        v_mul_f32 v102, v138, v102
        v_mul_f32 v103, v207, v103
        v_mul_f32 v103, v138, v103
        v_mul_f32 v104, v176, v104
        v_mul_f32 v104, v139, v104
        v_mul_f32 v105, v177, v105
        v_mul_f32 v105, v139, v105
        v_mul_f32 v106, v178, v106
        v_mul_f32 v106, v139, v106
        v_mul_f32 v107, v179, v107
        v_mul_f32 v107, v139, v107
        v_mul_f32 v108, v180, v108
        v_mul_f32 v108, v139, v108
        v_mul_f32 v109, v181, v109
        v_mul_f32 v109, v139, v109
        v_mul_f32 v110, v182, v110
        v_mul_f32 v110, v139, v110
        v_mul_f32 v111, v183, v111
        v_mul_f32 v111, v139, v111
        v_mul_f32 v112, v184, v112
        v_mul_f32 v112, v139, v112
        v_mul_f32 v113, v185, v113
        v_mul_f32 v113, v139, v113
        v_mul_f32 v114, v186, v114
        v_mul_f32 v114, v139, v114
        v_mul_f32 v115, v187, v115
        v_mul_f32 v115, v139, v115
        v_mul_f32 v116, v188, v116
        v_mul_f32 v116, v139, v116
        v_mul_f32 v117, v189, v117
        v_mul_f32 v117, v139, v117
        v_mul_f32 v118, v190, v118
        v_mul_f32 v118, v139, v118
        v_mul_f32 v119, v191, v119
        v_mul_f32 v119, v139, v119
        v_mul_f32 v120, v192, v120
        v_mul_f32 v120, v139, v120
        v_mul_f32 v121, v193, v121
        v_mul_f32 v121, v139, v121
        v_mul_f32 v122, v194, v122
        v_mul_f32 v122, v139, v122
        v_mul_f32 v123, v195, v123
        v_mul_f32 v123, v139, v123
        v_mul_f32 v124, v196, v124
        v_mul_f32 v124, v139, v124
        v_mul_f32 v125, v197, v125
        v_mul_f32 v125, v139, v125
        v_mul_f32 v126, v198, v126
        v_mul_f32 v126, v139, v126
        v_mul_f32 v127, v199, v127
        v_mul_f32 v127, v139, v127
        v_mul_f32 v128, v200, v128
        v_mul_f32 v128, v139, v128
        v_mul_f32 v129, v201, v129
        v_mul_f32 v129, v139, v129
        v_mul_f32 v130, v202, v130
        v_mul_f32 v130, v139, v130
        v_mul_f32 v131, v203, v131
        v_mul_f32 v131, v139, v131
        v_mul_f32 v132, v204, v132
        v_mul_f32 v132, v139, v132
        v_mul_f32 v133, v205, v133
        v_mul_f32 v133, v139, v133
        v_mul_f32 v134, v206, v134
        v_mul_f32 v134, v139, v134
        v_mul_f32 v135, v207, v135
        v_mul_f32 v135, v139, v135
        s_cmp_lg_u32 s52, 0
        s_cbranch_scc1 .Lcompressed
        // the result, token major: added to what the output holds when s32 says so
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lstore
        v_add_u32 v217, 0, v214
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_lshlrev_b32 v217, 2, v217
        global_load_dwordx4 v[140:143], v217, s[4:5] offset:0
        global_load_dwordx4 v[144:147], v217, s[4:5] offset:16
        global_load_dwordx4 v[148:151], v217, s[4:5] offset:64
        global_load_dwordx4 v[152:155], v217, s[4:5] offset:80
        global_load_dwordx4 v[156:159], v217, s[4:5] offset:128
        global_load_dwordx4 v[160:163], v217, s[4:5] offset:144
        global_load_dwordx4 v[164:167], v217, s[4:5] offset:192
        global_load_dwordx4 v[168:171], v217, s[4:5] offset:208
        s_wait_loadcnt 0x0
        v_add_f32 v8, v140, v8
        v_add_f32 v9, v141, v9
        v_add_f32 v10, v142, v10
        v_add_f32 v11, v143, v11
        v_add_f32 v12, v144, v12
        v_add_f32 v13, v145, v13
        v_add_f32 v14, v146, v14
        v_add_f32 v15, v147, v15
        v_add_f32 v16, v148, v16
        v_add_f32 v17, v149, v17
        v_add_f32 v18, v150, v18
        v_add_f32 v19, v151, v19
        v_add_f32 v20, v152, v20
        v_add_f32 v21, v153, v21
        v_add_f32 v22, v154, v22
        v_add_f32 v23, v155, v23
        v_add_f32 v24, v156, v24
        v_add_f32 v25, v157, v25
        v_add_f32 v26, v158, v26
        v_add_f32 v27, v159, v27
        v_add_f32 v28, v160, v28
        v_add_f32 v29, v161, v29
        v_add_f32 v30, v162, v30
        v_add_f32 v31, v163, v31
        v_add_f32 v32, v164, v32
        v_add_f32 v33, v165, v33
        v_add_f32 v34, v166, v34
        v_add_f32 v35, v167, v35
        v_add_f32 v36, v168, v36
        v_add_f32 v37, v169, v37
        v_add_f32 v38, v170, v38
        v_add_f32 v39, v171, v39
        global_store_dwordx4 v217, v[8:11], s[4:5] offset:0
        global_store_dwordx4 v217, v[12:15], s[4:5] offset:16
        global_store_dwordx4 v217, v[16:19], s[4:5] offset:64
        global_store_dwordx4 v217, v[20:23], s[4:5] offset:80
        global_store_dwordx4 v217, v[24:27], s[4:5] offset:128
        global_store_dwordx4 v217, v[28:31], s[4:5] offset:144
        global_store_dwordx4 v217, v[32:35], s[4:5] offset:192
        global_store_dwordx4 v217, v[36:39], s[4:5] offset:208
        v_add_u32 v217, 16, v214
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_lshlrev_b32 v217, 2, v217
        global_load_dwordx4 v[140:143], v217, s[4:5] offset:0
        global_load_dwordx4 v[144:147], v217, s[4:5] offset:16
        global_load_dwordx4 v[148:151], v217, s[4:5] offset:64
        global_load_dwordx4 v[152:155], v217, s[4:5] offset:80
        global_load_dwordx4 v[156:159], v217, s[4:5] offset:128
        global_load_dwordx4 v[160:163], v217, s[4:5] offset:144
        global_load_dwordx4 v[164:167], v217, s[4:5] offset:192
        global_load_dwordx4 v[168:171], v217, s[4:5] offset:208
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v40, v140, v40
        v_add_f32 v41, v141, v41
        v_add_f32 v42, v142, v42
        v_add_f32 v43, v143, v43
        v_add_f32 v44, v144, v44
        v_add_f32 v45, v145, v45
        v_add_f32 v46, v146, v46
        v_add_f32 v47, v147, v47
        v_add_f32 v48, v148, v48
        v_add_f32 v49, v149, v49
        v_add_f32 v50, v150, v50
        v_add_f32 v51, v151, v51
        v_add_f32 v52, v152, v52
        v_add_f32 v53, v153, v53
        v_add_f32 v54, v154, v54
        v_add_f32 v55, v155, v55
        v_add_f32 v56, v156, v56
        v_add_f32 v57, v157, v57
        v_add_f32 v58, v158, v58
        v_add_f32 v59, v159, v59
        v_add_f32 v60, v160, v60
        v_add_f32 v61, v161, v61
        v_add_f32 v62, v162, v62
        v_add_f32 v63, v163, v63
        v_add_f32 v64, v164, v64
        v_add_f32 v65, v165, v65
        v_add_f32 v66, v166, v66
        v_add_f32 v67, v167, v67
        v_add_f32 v68, v168, v68
        v_add_f32 v69, v169, v69
        v_add_f32 v70, v170, v70
        v_add_f32 v71, v171, v71
        global_store_dwordx4 v217, v[40:43], s[4:5] offset:0
        global_store_dwordx4 v217, v[44:47], s[4:5] offset:16
        global_store_dwordx4 v217, v[48:51], s[4:5] offset:64
        global_store_dwordx4 v217, v[52:55], s[4:5] offset:80
        global_store_dwordx4 v217, v[56:59], s[4:5] offset:128
        global_store_dwordx4 v217, v[60:63], s[4:5] offset:144
        global_store_dwordx4 v217, v[64:67], s[4:5] offset:192
        global_store_dwordx4 v217, v[68:71], s[4:5] offset:208
        v_add_u32 v217, 32, v214
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_lshlrev_b32 v217, 2, v217
        global_load_dwordx4 v[140:143], v217, s[4:5] offset:0
        global_load_dwordx4 v[144:147], v217, s[4:5] offset:16
        global_load_dwordx4 v[148:151], v217, s[4:5] offset:64
        global_load_dwordx4 v[152:155], v217, s[4:5] offset:80
        global_load_dwordx4 v[156:159], v217, s[4:5] offset:128
        global_load_dwordx4 v[160:163], v217, s[4:5] offset:144
        global_load_dwordx4 v[164:167], v217, s[4:5] offset:192
        global_load_dwordx4 v[168:171], v217, s[4:5] offset:208
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v72, v140, v72
        v_add_f32 v73, v141, v73
        v_add_f32 v74, v142, v74
        v_add_f32 v75, v143, v75
        v_add_f32 v76, v144, v76
        v_add_f32 v77, v145, v77
        v_add_f32 v78, v146, v78
        v_add_f32 v79, v147, v79
        v_add_f32 v80, v148, v80
        v_add_f32 v81, v149, v81
        v_add_f32 v82, v150, v82
        v_add_f32 v83, v151, v83
        v_add_f32 v84, v152, v84
        v_add_f32 v85, v153, v85
        v_add_f32 v86, v154, v86
        v_add_f32 v87, v155, v87
        v_add_f32 v88, v156, v88
        v_add_f32 v89, v157, v89
        v_add_f32 v90, v158, v90
        v_add_f32 v91, v159, v91
        v_add_f32 v92, v160, v92
        v_add_f32 v93, v161, v93
        v_add_f32 v94, v162, v94
        v_add_f32 v95, v163, v95
        v_add_f32 v96, v164, v96
        v_add_f32 v97, v165, v97
        v_add_f32 v98, v166, v98
        v_add_f32 v99, v167, v99
        v_add_f32 v100, v168, v100
        v_add_f32 v101, v169, v101
        v_add_f32 v102, v170, v102
        v_add_f32 v103, v171, v103
        global_store_dwordx4 v217, v[72:75], s[4:5] offset:0
        global_store_dwordx4 v217, v[76:79], s[4:5] offset:16
        global_store_dwordx4 v217, v[80:83], s[4:5] offset:64
        global_store_dwordx4 v217, v[84:87], s[4:5] offset:80
        global_store_dwordx4 v217, v[88:91], s[4:5] offset:128
        global_store_dwordx4 v217, v[92:95], s[4:5] offset:144
        global_store_dwordx4 v217, v[96:99], s[4:5] offset:192
        global_store_dwordx4 v217, v[100:103], s[4:5] offset:208
        v_add_u32 v217, 48, v214
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_lshlrev_b32 v217, 2, v217
        global_load_dwordx4 v[140:143], v217, s[4:5] offset:0
        global_load_dwordx4 v[144:147], v217, s[4:5] offset:16
        global_load_dwordx4 v[148:151], v217, s[4:5] offset:64
        global_load_dwordx4 v[152:155], v217, s[4:5] offset:80
        global_load_dwordx4 v[156:159], v217, s[4:5] offset:128
        global_load_dwordx4 v[160:163], v217, s[4:5] offset:144
        global_load_dwordx4 v[164:167], v217, s[4:5] offset:192
        global_load_dwordx4 v[168:171], v217, s[4:5] offset:208
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v104, v140, v104
        v_add_f32 v105, v141, v105
        v_add_f32 v106, v142, v106
        v_add_f32 v107, v143, v107
        v_add_f32 v108, v144, v108
        v_add_f32 v109, v145, v109
        v_add_f32 v110, v146, v110
        v_add_f32 v111, v147, v111
        v_add_f32 v112, v148, v112
        v_add_f32 v113, v149, v113
        v_add_f32 v114, v150, v114
        v_add_f32 v115, v151, v115
        v_add_f32 v116, v152, v116
        v_add_f32 v117, v153, v117
        v_add_f32 v118, v154, v118
        v_add_f32 v119, v155, v119
        v_add_f32 v120, v156, v120
        v_add_f32 v121, v157, v121
        v_add_f32 v122, v158, v122
        v_add_f32 v123, v159, v123
        v_add_f32 v124, v160, v124
        v_add_f32 v125, v161, v125
        v_add_f32 v126, v162, v126
        v_add_f32 v127, v163, v127
        v_add_f32 v128, v164, v128
        v_add_f32 v129, v165, v129
        v_add_f32 v130, v166, v130
        v_add_f32 v131, v167, v131
        v_add_f32 v132, v168, v132
        v_add_f32 v133, v169, v133
        v_add_f32 v134, v170, v134
        v_add_f32 v135, v171, v135
        global_store_dwordx4 v217, v[104:107], s[4:5] offset:0
        global_store_dwordx4 v217, v[108:111], s[4:5] offset:16
        global_store_dwordx4 v217, v[112:115], s[4:5] offset:64
        global_store_dwordx4 v217, v[116:119], s[4:5] offset:80
        global_store_dwordx4 v217, v[120:123], s[4:5] offset:128
        global_store_dwordx4 v217, v[124:127], s[4:5] offset:144
        global_store_dwordx4 v217, v[128:131], s[4:5] offset:192
        global_store_dwordx4 v217, v[132:135], s[4:5] offset:208
        s_branch .Lstored
.Lstore:
        v_add_u32 v217, 0, v214
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_lshlrev_b32 v217, 2, v217
        global_store_dwordx4 v217, v[8:11], s[4:5] offset:0
        global_store_dwordx4 v217, v[12:15], s[4:5] offset:16
        global_store_dwordx4 v217, v[16:19], s[4:5] offset:64
        global_store_dwordx4 v217, v[20:23], s[4:5] offset:80
        global_store_dwordx4 v217, v[24:27], s[4:5] offset:128
        global_store_dwordx4 v217, v[28:31], s[4:5] offset:144
        global_store_dwordx4 v217, v[32:35], s[4:5] offset:192
        global_store_dwordx4 v217, v[36:39], s[4:5] offset:208
        v_add_u32 v217, 16, v214
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_lshlrev_b32 v217, 2, v217
        global_store_dwordx4 v217, v[40:43], s[4:5] offset:0
        global_store_dwordx4 v217, v[44:47], s[4:5] offset:16
        global_store_dwordx4 v217, v[48:51], s[4:5] offset:64
        global_store_dwordx4 v217, v[52:55], s[4:5] offset:80
        global_store_dwordx4 v217, v[56:59], s[4:5] offset:128
        global_store_dwordx4 v217, v[60:63], s[4:5] offset:144
        global_store_dwordx4 v217, v[64:67], s[4:5] offset:192
        global_store_dwordx4 v217, v[68:71], s[4:5] offset:208
        v_add_u32 v217, 32, v214
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_lshlrev_b32 v217, 2, v217
        global_store_dwordx4 v217, v[72:75], s[4:5] offset:0
        global_store_dwordx4 v217, v[76:79], s[4:5] offset:16
        global_store_dwordx4 v217, v[80:83], s[4:5] offset:64
        global_store_dwordx4 v217, v[84:87], s[4:5] offset:80
        global_store_dwordx4 v217, v[88:91], s[4:5] offset:128
        global_store_dwordx4 v217, v[92:95], s[4:5] offset:144
        global_store_dwordx4 v217, v[96:99], s[4:5] offset:192
        global_store_dwordx4 v217, v[100:103], s[4:5] offset:208
        v_add_u32 v217, 48, v214
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_lshlrev_b32 v217, 2, v217
        global_store_dwordx4 v217, v[104:107], s[4:5] offset:0
        global_store_dwordx4 v217, v[108:111], s[4:5] offset:16
        global_store_dwordx4 v217, v[112:115], s[4:5] offset:64
        global_store_dwordx4 v217, v[116:119], s[4:5] offset:80
        global_store_dwordx4 v217, v[120:123], s[4:5] offset:128
        global_store_dwordx4 v217, v[124:127], s[4:5] offset:144
        global_store_dwordx4 v217, v[128:131], s[4:5] offset:192
        global_store_dwordx4 v217, v[132:135], s[4:5] offset:208
.Lstored:
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror
        // the mirror holds the tokens below its row count
        v_add_u32 v217, 0, v214
        v_cmp_gt_u32_e32 vcc_lo, s33, v217
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_lshlrev_b32 v217, 2, v217
        global_store_dwordx4 v217, v[8:11], s[34:35] offset:0
        global_store_dwordx4 v217, v[12:15], s[34:35] offset:16
        global_store_dwordx4 v217, v[16:19], s[34:35] offset:64
        global_store_dwordx4 v217, v[20:23], s[34:35] offset:80
        global_store_dwordx4 v217, v[24:27], s[34:35] offset:128
        global_store_dwordx4 v217, v[28:31], s[34:35] offset:144
        global_store_dwordx4 v217, v[32:35], s[34:35] offset:192
        global_store_dwordx4 v217, v[36:39], s[34:35] offset:208
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v217, 16, v214
        v_cmp_gt_u32_e32 vcc_lo, s33, v217
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_lshlrev_b32 v217, 2, v217
        global_store_dwordx4 v217, v[40:43], s[34:35] offset:0
        global_store_dwordx4 v217, v[44:47], s[34:35] offset:16
        global_store_dwordx4 v217, v[48:51], s[34:35] offset:64
        global_store_dwordx4 v217, v[52:55], s[34:35] offset:80
        global_store_dwordx4 v217, v[56:59], s[34:35] offset:128
        global_store_dwordx4 v217, v[60:63], s[34:35] offset:144
        global_store_dwordx4 v217, v[64:67], s[34:35] offset:192
        global_store_dwordx4 v217, v[68:71], s[34:35] offset:208
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v217, 32, v214
        v_cmp_gt_u32_e32 vcc_lo, s33, v217
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_lshlrev_b32 v217, 2, v217
        global_store_dwordx4 v217, v[72:75], s[34:35] offset:0
        global_store_dwordx4 v217, v[76:79], s[34:35] offset:16
        global_store_dwordx4 v217, v[80:83], s[34:35] offset:64
        global_store_dwordx4 v217, v[84:87], s[34:35] offset:80
        global_store_dwordx4 v217, v[88:91], s[34:35] offset:128
        global_store_dwordx4 v217, v[92:95], s[34:35] offset:144
        global_store_dwordx4 v217, v[96:99], s[34:35] offset:192
        global_store_dwordx4 v217, v[100:103], s[34:35] offset:208
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v217, 48, v214
        v_cmp_gt_u32_e32 vcc_lo, s33, v217
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_lshlrev_b32 v217, 2, v217
        global_store_dwordx4 v217, v[104:107], s[34:35] offset:0
        global_store_dwordx4 v217, v[108:111], s[34:35] offset:16
        global_store_dwordx4 v217, v[112:115], s[34:35] offset:64
        global_store_dwordx4 v217, v[116:119], s[34:35] offset:80
        global_store_dwordx4 v217, v[120:123], s[34:35] offset:128
        global_store_dwordx4 v217, v[124:127], s[34:35] offset:144
        global_store_dwordx4 v217, v[128:131], s[34:35] offset:192
        global_store_dwordx4 v217, v[132:135], s[34:35] offset:208
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
.Lnomirror:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
        // **The compressed exchange** (s52 nonzero): each token's values over the wave's 64
        // rows as E4M3 under max|x|/448, one byte a value at token * stride + row, and the
        // scale at s52 + (token * stride / 64 + row / 64) * 4, here and in the mirror
.Lcompressed:
        s_mov_b32 s62, 0x76543210
        s_mov_b32 s63, 0xfedcba98
        s_mov_b32 s44, 0x43e00000
        s_mov_b32 s45, 0xc3e00000
        s_lshr_b32 s53, s11, 6
        // the scale's row block: (first row of the wave) / 64
        s_lshr_b32 s46, s40, 6
        v_mov_b32 v140, 0
        v_maximum_f32 v140, |v8|, v140
        v_maximum_f32 v140, |v9|, v140
        v_maximum_f32 v140, |v10|, v140
        v_maximum_f32 v140, |v11|, v140
        v_maximum_f32 v140, |v12|, v140
        v_maximum_f32 v140, |v13|, v140
        v_maximum_f32 v140, |v14|, v140
        v_maximum_f32 v140, |v15|, v140
        v_maximum_f32 v140, |v16|, v140
        v_maximum_f32 v140, |v17|, v140
        v_maximum_f32 v140, |v18|, v140
        v_maximum_f32 v140, |v19|, v140
        v_maximum_f32 v140, |v20|, v140
        v_maximum_f32 v140, |v21|, v140
        v_maximum_f32 v140, |v22|, v140
        v_maximum_f32 v140, |v23|, v140
        v_maximum_f32 v140, |v24|, v140
        v_maximum_f32 v140, |v25|, v140
        v_maximum_f32 v140, |v26|, v140
        v_maximum_f32 v140, |v27|, v140
        v_maximum_f32 v140, |v28|, v140
        v_maximum_f32 v140, |v29|, v140
        v_maximum_f32 v140, |v30|, v140
        v_maximum_f32 v140, |v31|, v140
        v_maximum_f32 v140, |v32|, v140
        v_maximum_f32 v140, |v33|, v140
        v_maximum_f32 v140, |v34|, v140
        v_maximum_f32 v140, |v35|, v140
        v_maximum_f32 v140, |v36|, v140
        v_maximum_f32 v140, |v37|, v140
        v_maximum_f32 v140, |v38|, v140
        v_maximum_f32 v140, |v39|, v140
        v_permlanex16_b32 v141, v140, s62, s63
        v_maximum_f32 v140, v141, v140
        v_maximum_f32 v140, 0x0da24260, v140
        v_mul_f32 v144, 0x3b124925, v140
        v_rcp_f32 v148, v144
        v_mov_b32 v140, 0
        v_maximum_f32 v140, |v40|, v140
        v_maximum_f32 v140, |v41|, v140
        v_maximum_f32 v140, |v42|, v140
        v_maximum_f32 v140, |v43|, v140
        v_maximum_f32 v140, |v44|, v140
        v_maximum_f32 v140, |v45|, v140
        v_maximum_f32 v140, |v46|, v140
        v_maximum_f32 v140, |v47|, v140
        v_maximum_f32 v140, |v48|, v140
        v_maximum_f32 v140, |v49|, v140
        v_maximum_f32 v140, |v50|, v140
        v_maximum_f32 v140, |v51|, v140
        v_maximum_f32 v140, |v52|, v140
        v_maximum_f32 v140, |v53|, v140
        v_maximum_f32 v140, |v54|, v140
        v_maximum_f32 v140, |v55|, v140
        v_maximum_f32 v140, |v56|, v140
        v_maximum_f32 v140, |v57|, v140
        v_maximum_f32 v140, |v58|, v140
        v_maximum_f32 v140, |v59|, v140
        v_maximum_f32 v140, |v60|, v140
        v_maximum_f32 v140, |v61|, v140
        v_maximum_f32 v140, |v62|, v140
        v_maximum_f32 v140, |v63|, v140
        v_maximum_f32 v140, |v64|, v140
        v_maximum_f32 v140, |v65|, v140
        v_maximum_f32 v140, |v66|, v140
        v_maximum_f32 v140, |v67|, v140
        v_maximum_f32 v140, |v68|, v140
        v_maximum_f32 v140, |v69|, v140
        v_maximum_f32 v140, |v70|, v140
        v_maximum_f32 v140, |v71|, v140
        v_permlanex16_b32 v141, v140, s62, s63
        v_maximum_f32 v140, v141, v140
        v_maximum_f32 v140, 0x0da24260, v140
        v_mul_f32 v145, 0x3b124925, v140
        v_rcp_f32 v149, v145
        v_mov_b32 v140, 0
        v_maximum_f32 v140, |v72|, v140
        v_maximum_f32 v140, |v73|, v140
        v_maximum_f32 v140, |v74|, v140
        v_maximum_f32 v140, |v75|, v140
        v_maximum_f32 v140, |v76|, v140
        v_maximum_f32 v140, |v77|, v140
        v_maximum_f32 v140, |v78|, v140
        v_maximum_f32 v140, |v79|, v140
        v_maximum_f32 v140, |v80|, v140
        v_maximum_f32 v140, |v81|, v140
        v_maximum_f32 v140, |v82|, v140
        v_maximum_f32 v140, |v83|, v140
        v_maximum_f32 v140, |v84|, v140
        v_maximum_f32 v140, |v85|, v140
        v_maximum_f32 v140, |v86|, v140
        v_maximum_f32 v140, |v87|, v140
        v_maximum_f32 v140, |v88|, v140
        v_maximum_f32 v140, |v89|, v140
        v_maximum_f32 v140, |v90|, v140
        v_maximum_f32 v140, |v91|, v140
        v_maximum_f32 v140, |v92|, v140
        v_maximum_f32 v140, |v93|, v140
        v_maximum_f32 v140, |v94|, v140
        v_maximum_f32 v140, |v95|, v140
        v_maximum_f32 v140, |v96|, v140
        v_maximum_f32 v140, |v97|, v140
        v_maximum_f32 v140, |v98|, v140
        v_maximum_f32 v140, |v99|, v140
        v_maximum_f32 v140, |v100|, v140
        v_maximum_f32 v140, |v101|, v140
        v_maximum_f32 v140, |v102|, v140
        v_maximum_f32 v140, |v103|, v140
        v_permlanex16_b32 v141, v140, s62, s63
        v_maximum_f32 v140, v141, v140
        v_maximum_f32 v140, 0x0da24260, v140
        v_mul_f32 v146, 0x3b124925, v140
        v_rcp_f32 v150, v146
        v_mov_b32 v140, 0
        v_maximum_f32 v140, |v104|, v140
        v_maximum_f32 v140, |v105|, v140
        v_maximum_f32 v140, |v106|, v140
        v_maximum_f32 v140, |v107|, v140
        v_maximum_f32 v140, |v108|, v140
        v_maximum_f32 v140, |v109|, v140
        v_maximum_f32 v140, |v110|, v140
        v_maximum_f32 v140, |v111|, v140
        v_maximum_f32 v140, |v112|, v140
        v_maximum_f32 v140, |v113|, v140
        v_maximum_f32 v140, |v114|, v140
        v_maximum_f32 v140, |v115|, v140
        v_maximum_f32 v140, |v116|, v140
        v_maximum_f32 v140, |v117|, v140
        v_maximum_f32 v140, |v118|, v140
        v_maximum_f32 v140, |v119|, v140
        v_maximum_f32 v140, |v120|, v140
        v_maximum_f32 v140, |v121|, v140
        v_maximum_f32 v140, |v122|, v140
        v_maximum_f32 v140, |v123|, v140
        v_maximum_f32 v140, |v124|, v140
        v_maximum_f32 v140, |v125|, v140
        v_maximum_f32 v140, |v126|, v140
        v_maximum_f32 v140, |v127|, v140
        v_maximum_f32 v140, |v128|, v140
        v_maximum_f32 v140, |v129|, v140
        v_maximum_f32 v140, |v130|, v140
        v_maximum_f32 v140, |v131|, v140
        v_maximum_f32 v140, |v132|, v140
        v_maximum_f32 v140, |v133|, v140
        v_maximum_f32 v140, |v134|, v140
        v_maximum_f32 v140, |v135|, v140
        v_permlanex16_b32 v141, v140, s62, s63
        v_maximum_f32 v140, v141, v140
        v_maximum_f32 v140, 0x0da24260, v140
        v_mul_f32 v147, 0x3b124925, v140
        v_rcp_f32 v151, v147
        v_mul_f32 v8, v148, v8
        v_maximum_f32 v8, s45, v8
        v_minimum_f32 v8, s44, v8
        v_mul_f32 v9, v148, v9
        v_maximum_f32 v9, s45, v9
        v_minimum_f32 v9, s44, v9
        v_mul_f32 v10, v148, v10
        v_maximum_f32 v10, s45, v10
        v_minimum_f32 v10, s44, v10
        v_mul_f32 v11, v148, v11
        v_maximum_f32 v11, s45, v11
        v_minimum_f32 v11, s44, v11
        v_mul_f32 v12, v148, v12
        v_maximum_f32 v12, s45, v12
        v_minimum_f32 v12, s44, v12
        v_mul_f32 v13, v148, v13
        v_maximum_f32 v13, s45, v13
        v_minimum_f32 v13, s44, v13
        v_mul_f32 v14, v148, v14
        v_maximum_f32 v14, s45, v14
        v_minimum_f32 v14, s44, v14
        v_mul_f32 v15, v148, v15
        v_maximum_f32 v15, s45, v15
        v_minimum_f32 v15, s44, v15
        v_cvt_pk_fp8_f32 v152, v8, v9
        v_cvt_pk_fp8_f32 v152, v10, v11 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v153, v12, v13
        v_cvt_pk_fp8_f32 v153, v14, v15 op_sel:[0,0,1]
        v_mul_f32 v16, v148, v16
        v_maximum_f32 v16, s45, v16
        v_minimum_f32 v16, s44, v16
        v_mul_f32 v17, v148, v17
        v_maximum_f32 v17, s45, v17
        v_minimum_f32 v17, s44, v17
        v_mul_f32 v18, v148, v18
        v_maximum_f32 v18, s45, v18
        v_minimum_f32 v18, s44, v18
        v_mul_f32 v19, v148, v19
        v_maximum_f32 v19, s45, v19
        v_minimum_f32 v19, s44, v19
        v_mul_f32 v20, v148, v20
        v_maximum_f32 v20, s45, v20
        v_minimum_f32 v20, s44, v20
        v_mul_f32 v21, v148, v21
        v_maximum_f32 v21, s45, v21
        v_minimum_f32 v21, s44, v21
        v_mul_f32 v22, v148, v22
        v_maximum_f32 v22, s45, v22
        v_minimum_f32 v22, s44, v22
        v_mul_f32 v23, v148, v23
        v_maximum_f32 v23, s45, v23
        v_minimum_f32 v23, s44, v23
        v_cvt_pk_fp8_f32 v154, v16, v17
        v_cvt_pk_fp8_f32 v154, v18, v19 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v155, v20, v21
        v_cvt_pk_fp8_f32 v155, v22, v23 op_sel:[0,0,1]
        v_mul_f32 v24, v148, v24
        v_maximum_f32 v24, s45, v24
        v_minimum_f32 v24, s44, v24
        v_mul_f32 v25, v148, v25
        v_maximum_f32 v25, s45, v25
        v_minimum_f32 v25, s44, v25
        v_mul_f32 v26, v148, v26
        v_maximum_f32 v26, s45, v26
        v_minimum_f32 v26, s44, v26
        v_mul_f32 v27, v148, v27
        v_maximum_f32 v27, s45, v27
        v_minimum_f32 v27, s44, v27
        v_mul_f32 v28, v148, v28
        v_maximum_f32 v28, s45, v28
        v_minimum_f32 v28, s44, v28
        v_mul_f32 v29, v148, v29
        v_maximum_f32 v29, s45, v29
        v_minimum_f32 v29, s44, v29
        v_mul_f32 v30, v148, v30
        v_maximum_f32 v30, s45, v30
        v_minimum_f32 v30, s44, v30
        v_mul_f32 v31, v148, v31
        v_maximum_f32 v31, s45, v31
        v_minimum_f32 v31, s44, v31
        v_cvt_pk_fp8_f32 v156, v24, v25
        v_cvt_pk_fp8_f32 v156, v26, v27 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v157, v28, v29
        v_cvt_pk_fp8_f32 v157, v30, v31 op_sel:[0,0,1]
        v_mul_f32 v32, v148, v32
        v_maximum_f32 v32, s45, v32
        v_minimum_f32 v32, s44, v32
        v_mul_f32 v33, v148, v33
        v_maximum_f32 v33, s45, v33
        v_minimum_f32 v33, s44, v33
        v_mul_f32 v34, v148, v34
        v_maximum_f32 v34, s45, v34
        v_minimum_f32 v34, s44, v34
        v_mul_f32 v35, v148, v35
        v_maximum_f32 v35, s45, v35
        v_minimum_f32 v35, s44, v35
        v_mul_f32 v36, v148, v36
        v_maximum_f32 v36, s45, v36
        v_minimum_f32 v36, s44, v36
        v_mul_f32 v37, v148, v37
        v_maximum_f32 v37, s45, v37
        v_minimum_f32 v37, s44, v37
        v_mul_f32 v38, v148, v38
        v_maximum_f32 v38, s45, v38
        v_minimum_f32 v38, s44, v38
        v_mul_f32 v39, v148, v39
        v_maximum_f32 v39, s45, v39
        v_minimum_f32 v39, s44, v39
        v_cvt_pk_fp8_f32 v158, v32, v33
        v_cvt_pk_fp8_f32 v158, v34, v35 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v159, v36, v37
        v_cvt_pk_fp8_f32 v159, v38, v39 op_sel:[0,0,1]
        // the codes: token t_i's byte row
        v_add_u32 v217, 0, v214
        v_mul_lo_u32 v160, s53, v217
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_add_u32 v160, s46, v160
        v_lshlrev_b32 v160, 2, v160
        v_add_u32 v160, s52, v160
        global_store_dwordx2 v217, v[152:153], s[4:5] offset:0
        global_store_dwordx2 v217, v[154:155], s[4:5] offset:16
        global_store_dwordx2 v217, v[156:157], s[4:5] offset:32
        global_store_dwordx2 v217, v[158:159], s[4:5] offset:48
        // the scale, from the lanes that hold the token's first rows
        v_cmp_gt_u32_e32 vcc_lo, 16, v1
        s_and_saveexec_b32 s47, vcc_lo
        global_store_dword v160, v144, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s47
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lcompressednomirror0
        v_add_u32 v161, 0, v214
        v_cmp_gt_u32_e32 vcc_lo, s33, v161
        s_and_saveexec_b32 s39, vcc_lo
        global_store_dwordx2 v217, v[152:153], s[34:35] offset:0
        global_store_dwordx2 v217, v[154:155], s[34:35] offset:16
        global_store_dwordx2 v217, v[156:157], s[34:35] offset:32
        global_store_dwordx2 v217, v[158:159], s[34:35] offset:48
        // the scale, from the lanes that hold the token's first rows
        v_cmp_gt_u32_e32 vcc_lo, 16, v1
        s_and_saveexec_b32 s47, vcc_lo
        global_store_dword v160, v144, s[34:35]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s47
        s_mov_b32 exec_lo, s39
.Lcompressednomirror0:
        v_mul_f32 v40, v149, v40
        v_maximum_f32 v40, s45, v40
        v_minimum_f32 v40, s44, v40
        v_mul_f32 v41, v149, v41
        v_maximum_f32 v41, s45, v41
        v_minimum_f32 v41, s44, v41
        v_mul_f32 v42, v149, v42
        v_maximum_f32 v42, s45, v42
        v_minimum_f32 v42, s44, v42
        v_mul_f32 v43, v149, v43
        v_maximum_f32 v43, s45, v43
        v_minimum_f32 v43, s44, v43
        v_mul_f32 v44, v149, v44
        v_maximum_f32 v44, s45, v44
        v_minimum_f32 v44, s44, v44
        v_mul_f32 v45, v149, v45
        v_maximum_f32 v45, s45, v45
        v_minimum_f32 v45, s44, v45
        v_mul_f32 v46, v149, v46
        v_maximum_f32 v46, s45, v46
        v_minimum_f32 v46, s44, v46
        v_mul_f32 v47, v149, v47
        v_maximum_f32 v47, s45, v47
        v_minimum_f32 v47, s44, v47
        v_cvt_pk_fp8_f32 v152, v40, v41
        v_cvt_pk_fp8_f32 v152, v42, v43 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v153, v44, v45
        v_cvt_pk_fp8_f32 v153, v46, v47 op_sel:[0,0,1]
        v_mul_f32 v48, v149, v48
        v_maximum_f32 v48, s45, v48
        v_minimum_f32 v48, s44, v48
        v_mul_f32 v49, v149, v49
        v_maximum_f32 v49, s45, v49
        v_minimum_f32 v49, s44, v49
        v_mul_f32 v50, v149, v50
        v_maximum_f32 v50, s45, v50
        v_minimum_f32 v50, s44, v50
        v_mul_f32 v51, v149, v51
        v_maximum_f32 v51, s45, v51
        v_minimum_f32 v51, s44, v51
        v_mul_f32 v52, v149, v52
        v_maximum_f32 v52, s45, v52
        v_minimum_f32 v52, s44, v52
        v_mul_f32 v53, v149, v53
        v_maximum_f32 v53, s45, v53
        v_minimum_f32 v53, s44, v53
        v_mul_f32 v54, v149, v54
        v_maximum_f32 v54, s45, v54
        v_minimum_f32 v54, s44, v54
        v_mul_f32 v55, v149, v55
        v_maximum_f32 v55, s45, v55
        v_minimum_f32 v55, s44, v55
        v_cvt_pk_fp8_f32 v154, v48, v49
        v_cvt_pk_fp8_f32 v154, v50, v51 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v155, v52, v53
        v_cvt_pk_fp8_f32 v155, v54, v55 op_sel:[0,0,1]
        v_mul_f32 v56, v149, v56
        v_maximum_f32 v56, s45, v56
        v_minimum_f32 v56, s44, v56
        v_mul_f32 v57, v149, v57
        v_maximum_f32 v57, s45, v57
        v_minimum_f32 v57, s44, v57
        v_mul_f32 v58, v149, v58
        v_maximum_f32 v58, s45, v58
        v_minimum_f32 v58, s44, v58
        v_mul_f32 v59, v149, v59
        v_maximum_f32 v59, s45, v59
        v_minimum_f32 v59, s44, v59
        v_mul_f32 v60, v149, v60
        v_maximum_f32 v60, s45, v60
        v_minimum_f32 v60, s44, v60
        v_mul_f32 v61, v149, v61
        v_maximum_f32 v61, s45, v61
        v_minimum_f32 v61, s44, v61
        v_mul_f32 v62, v149, v62
        v_maximum_f32 v62, s45, v62
        v_minimum_f32 v62, s44, v62
        v_mul_f32 v63, v149, v63
        v_maximum_f32 v63, s45, v63
        v_minimum_f32 v63, s44, v63
        v_cvt_pk_fp8_f32 v156, v56, v57
        v_cvt_pk_fp8_f32 v156, v58, v59 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v157, v60, v61
        v_cvt_pk_fp8_f32 v157, v62, v63 op_sel:[0,0,1]
        v_mul_f32 v64, v149, v64
        v_maximum_f32 v64, s45, v64
        v_minimum_f32 v64, s44, v64
        v_mul_f32 v65, v149, v65
        v_maximum_f32 v65, s45, v65
        v_minimum_f32 v65, s44, v65
        v_mul_f32 v66, v149, v66
        v_maximum_f32 v66, s45, v66
        v_minimum_f32 v66, s44, v66
        v_mul_f32 v67, v149, v67
        v_maximum_f32 v67, s45, v67
        v_minimum_f32 v67, s44, v67
        v_mul_f32 v68, v149, v68
        v_maximum_f32 v68, s45, v68
        v_minimum_f32 v68, s44, v68
        v_mul_f32 v69, v149, v69
        v_maximum_f32 v69, s45, v69
        v_minimum_f32 v69, s44, v69
        v_mul_f32 v70, v149, v70
        v_maximum_f32 v70, s45, v70
        v_minimum_f32 v70, s44, v70
        v_mul_f32 v71, v149, v71
        v_maximum_f32 v71, s45, v71
        v_minimum_f32 v71, s44, v71
        v_cvt_pk_fp8_f32 v158, v64, v65
        v_cvt_pk_fp8_f32 v158, v66, v67 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v159, v68, v69
        v_cvt_pk_fp8_f32 v159, v70, v71 op_sel:[0,0,1]
        // the codes: token t_i's byte row
        v_add_u32 v217, 16, v214
        v_mul_lo_u32 v160, s53, v217
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_add_u32 v160, s46, v160
        v_lshlrev_b32 v160, 2, v160
        v_add_u32 v160, s52, v160
        global_store_dwordx2 v217, v[152:153], s[4:5] offset:0
        global_store_dwordx2 v217, v[154:155], s[4:5] offset:16
        global_store_dwordx2 v217, v[156:157], s[4:5] offset:32
        global_store_dwordx2 v217, v[158:159], s[4:5] offset:48
        // the scale, from the lanes that hold the token's first rows
        v_cmp_gt_u32_e32 vcc_lo, 16, v1
        s_and_saveexec_b32 s47, vcc_lo
        global_store_dword v160, v145, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s47
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lcompressednomirror1
        v_add_u32 v161, 16, v214
        v_cmp_gt_u32_e32 vcc_lo, s33, v161
        s_and_saveexec_b32 s39, vcc_lo
        global_store_dwordx2 v217, v[152:153], s[34:35] offset:0
        global_store_dwordx2 v217, v[154:155], s[34:35] offset:16
        global_store_dwordx2 v217, v[156:157], s[34:35] offset:32
        global_store_dwordx2 v217, v[158:159], s[34:35] offset:48
        // the scale, from the lanes that hold the token's first rows
        v_cmp_gt_u32_e32 vcc_lo, 16, v1
        s_and_saveexec_b32 s47, vcc_lo
        global_store_dword v160, v145, s[34:35]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s47
        s_mov_b32 exec_lo, s39
.Lcompressednomirror1:
        v_mul_f32 v72, v150, v72
        v_maximum_f32 v72, s45, v72
        v_minimum_f32 v72, s44, v72
        v_mul_f32 v73, v150, v73
        v_maximum_f32 v73, s45, v73
        v_minimum_f32 v73, s44, v73
        v_mul_f32 v74, v150, v74
        v_maximum_f32 v74, s45, v74
        v_minimum_f32 v74, s44, v74
        v_mul_f32 v75, v150, v75
        v_maximum_f32 v75, s45, v75
        v_minimum_f32 v75, s44, v75
        v_mul_f32 v76, v150, v76
        v_maximum_f32 v76, s45, v76
        v_minimum_f32 v76, s44, v76
        v_mul_f32 v77, v150, v77
        v_maximum_f32 v77, s45, v77
        v_minimum_f32 v77, s44, v77
        v_mul_f32 v78, v150, v78
        v_maximum_f32 v78, s45, v78
        v_minimum_f32 v78, s44, v78
        v_mul_f32 v79, v150, v79
        v_maximum_f32 v79, s45, v79
        v_minimum_f32 v79, s44, v79
        v_cvt_pk_fp8_f32 v152, v72, v73
        v_cvt_pk_fp8_f32 v152, v74, v75 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v153, v76, v77
        v_cvt_pk_fp8_f32 v153, v78, v79 op_sel:[0,0,1]
        v_mul_f32 v80, v150, v80
        v_maximum_f32 v80, s45, v80
        v_minimum_f32 v80, s44, v80
        v_mul_f32 v81, v150, v81
        v_maximum_f32 v81, s45, v81
        v_minimum_f32 v81, s44, v81
        v_mul_f32 v82, v150, v82
        v_maximum_f32 v82, s45, v82
        v_minimum_f32 v82, s44, v82
        v_mul_f32 v83, v150, v83
        v_maximum_f32 v83, s45, v83
        v_minimum_f32 v83, s44, v83
        v_mul_f32 v84, v150, v84
        v_maximum_f32 v84, s45, v84
        v_minimum_f32 v84, s44, v84
        v_mul_f32 v85, v150, v85
        v_maximum_f32 v85, s45, v85
        v_minimum_f32 v85, s44, v85
        v_mul_f32 v86, v150, v86
        v_maximum_f32 v86, s45, v86
        v_minimum_f32 v86, s44, v86
        v_mul_f32 v87, v150, v87
        v_maximum_f32 v87, s45, v87
        v_minimum_f32 v87, s44, v87
        v_cvt_pk_fp8_f32 v154, v80, v81
        v_cvt_pk_fp8_f32 v154, v82, v83 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v155, v84, v85
        v_cvt_pk_fp8_f32 v155, v86, v87 op_sel:[0,0,1]
        v_mul_f32 v88, v150, v88
        v_maximum_f32 v88, s45, v88
        v_minimum_f32 v88, s44, v88
        v_mul_f32 v89, v150, v89
        v_maximum_f32 v89, s45, v89
        v_minimum_f32 v89, s44, v89
        v_mul_f32 v90, v150, v90
        v_maximum_f32 v90, s45, v90
        v_minimum_f32 v90, s44, v90
        v_mul_f32 v91, v150, v91
        v_maximum_f32 v91, s45, v91
        v_minimum_f32 v91, s44, v91
        v_mul_f32 v92, v150, v92
        v_maximum_f32 v92, s45, v92
        v_minimum_f32 v92, s44, v92
        v_mul_f32 v93, v150, v93
        v_maximum_f32 v93, s45, v93
        v_minimum_f32 v93, s44, v93
        v_mul_f32 v94, v150, v94
        v_maximum_f32 v94, s45, v94
        v_minimum_f32 v94, s44, v94
        v_mul_f32 v95, v150, v95
        v_maximum_f32 v95, s45, v95
        v_minimum_f32 v95, s44, v95
        v_cvt_pk_fp8_f32 v156, v88, v89
        v_cvt_pk_fp8_f32 v156, v90, v91 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v157, v92, v93
        v_cvt_pk_fp8_f32 v157, v94, v95 op_sel:[0,0,1]
        v_mul_f32 v96, v150, v96
        v_maximum_f32 v96, s45, v96
        v_minimum_f32 v96, s44, v96
        v_mul_f32 v97, v150, v97
        v_maximum_f32 v97, s45, v97
        v_minimum_f32 v97, s44, v97
        v_mul_f32 v98, v150, v98
        v_maximum_f32 v98, s45, v98
        v_minimum_f32 v98, s44, v98
        v_mul_f32 v99, v150, v99
        v_maximum_f32 v99, s45, v99
        v_minimum_f32 v99, s44, v99
        v_mul_f32 v100, v150, v100
        v_maximum_f32 v100, s45, v100
        v_minimum_f32 v100, s44, v100
        v_mul_f32 v101, v150, v101
        v_maximum_f32 v101, s45, v101
        v_minimum_f32 v101, s44, v101
        v_mul_f32 v102, v150, v102
        v_maximum_f32 v102, s45, v102
        v_minimum_f32 v102, s44, v102
        v_mul_f32 v103, v150, v103
        v_maximum_f32 v103, s45, v103
        v_minimum_f32 v103, s44, v103
        v_cvt_pk_fp8_f32 v158, v96, v97
        v_cvt_pk_fp8_f32 v158, v98, v99 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v159, v100, v101
        v_cvt_pk_fp8_f32 v159, v102, v103 op_sel:[0,0,1]
        // the codes: token t_i's byte row
        v_add_u32 v217, 32, v214
        v_mul_lo_u32 v160, s53, v217
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_add_u32 v160, s46, v160
        v_lshlrev_b32 v160, 2, v160
        v_add_u32 v160, s52, v160
        global_store_dwordx2 v217, v[152:153], s[4:5] offset:0
        global_store_dwordx2 v217, v[154:155], s[4:5] offset:16
        global_store_dwordx2 v217, v[156:157], s[4:5] offset:32
        global_store_dwordx2 v217, v[158:159], s[4:5] offset:48
        // the scale, from the lanes that hold the token's first rows
        v_cmp_gt_u32_e32 vcc_lo, 16, v1
        s_and_saveexec_b32 s47, vcc_lo
        global_store_dword v160, v146, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s47
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lcompressednomirror2
        v_add_u32 v161, 32, v214
        v_cmp_gt_u32_e32 vcc_lo, s33, v161
        s_and_saveexec_b32 s39, vcc_lo
        global_store_dwordx2 v217, v[152:153], s[34:35] offset:0
        global_store_dwordx2 v217, v[154:155], s[34:35] offset:16
        global_store_dwordx2 v217, v[156:157], s[34:35] offset:32
        global_store_dwordx2 v217, v[158:159], s[34:35] offset:48
        // the scale, from the lanes that hold the token's first rows
        v_cmp_gt_u32_e32 vcc_lo, 16, v1
        s_and_saveexec_b32 s47, vcc_lo
        global_store_dword v160, v146, s[34:35]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s47
        s_mov_b32 exec_lo, s39
.Lcompressednomirror2:
        v_mul_f32 v104, v151, v104
        v_maximum_f32 v104, s45, v104
        v_minimum_f32 v104, s44, v104
        v_mul_f32 v105, v151, v105
        v_maximum_f32 v105, s45, v105
        v_minimum_f32 v105, s44, v105
        v_mul_f32 v106, v151, v106
        v_maximum_f32 v106, s45, v106
        v_minimum_f32 v106, s44, v106
        v_mul_f32 v107, v151, v107
        v_maximum_f32 v107, s45, v107
        v_minimum_f32 v107, s44, v107
        v_mul_f32 v108, v151, v108
        v_maximum_f32 v108, s45, v108
        v_minimum_f32 v108, s44, v108
        v_mul_f32 v109, v151, v109
        v_maximum_f32 v109, s45, v109
        v_minimum_f32 v109, s44, v109
        v_mul_f32 v110, v151, v110
        v_maximum_f32 v110, s45, v110
        v_minimum_f32 v110, s44, v110
        v_mul_f32 v111, v151, v111
        v_maximum_f32 v111, s45, v111
        v_minimum_f32 v111, s44, v111
        v_cvt_pk_fp8_f32 v152, v104, v105
        v_cvt_pk_fp8_f32 v152, v106, v107 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v153, v108, v109
        v_cvt_pk_fp8_f32 v153, v110, v111 op_sel:[0,0,1]
        v_mul_f32 v112, v151, v112
        v_maximum_f32 v112, s45, v112
        v_minimum_f32 v112, s44, v112
        v_mul_f32 v113, v151, v113
        v_maximum_f32 v113, s45, v113
        v_minimum_f32 v113, s44, v113
        v_mul_f32 v114, v151, v114
        v_maximum_f32 v114, s45, v114
        v_minimum_f32 v114, s44, v114
        v_mul_f32 v115, v151, v115
        v_maximum_f32 v115, s45, v115
        v_minimum_f32 v115, s44, v115
        v_mul_f32 v116, v151, v116
        v_maximum_f32 v116, s45, v116
        v_minimum_f32 v116, s44, v116
        v_mul_f32 v117, v151, v117
        v_maximum_f32 v117, s45, v117
        v_minimum_f32 v117, s44, v117
        v_mul_f32 v118, v151, v118
        v_maximum_f32 v118, s45, v118
        v_minimum_f32 v118, s44, v118
        v_mul_f32 v119, v151, v119
        v_maximum_f32 v119, s45, v119
        v_minimum_f32 v119, s44, v119
        v_cvt_pk_fp8_f32 v154, v112, v113
        v_cvt_pk_fp8_f32 v154, v114, v115 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v155, v116, v117
        v_cvt_pk_fp8_f32 v155, v118, v119 op_sel:[0,0,1]
        v_mul_f32 v120, v151, v120
        v_maximum_f32 v120, s45, v120
        v_minimum_f32 v120, s44, v120
        v_mul_f32 v121, v151, v121
        v_maximum_f32 v121, s45, v121
        v_minimum_f32 v121, s44, v121
        v_mul_f32 v122, v151, v122
        v_maximum_f32 v122, s45, v122
        v_minimum_f32 v122, s44, v122
        v_mul_f32 v123, v151, v123
        v_maximum_f32 v123, s45, v123
        v_minimum_f32 v123, s44, v123
        v_mul_f32 v124, v151, v124
        v_maximum_f32 v124, s45, v124
        v_minimum_f32 v124, s44, v124
        v_mul_f32 v125, v151, v125
        v_maximum_f32 v125, s45, v125
        v_minimum_f32 v125, s44, v125
        v_mul_f32 v126, v151, v126
        v_maximum_f32 v126, s45, v126
        v_minimum_f32 v126, s44, v126
        v_mul_f32 v127, v151, v127
        v_maximum_f32 v127, s45, v127
        v_minimum_f32 v127, s44, v127
        v_cvt_pk_fp8_f32 v156, v120, v121
        v_cvt_pk_fp8_f32 v156, v122, v123 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v157, v124, v125
        v_cvt_pk_fp8_f32 v157, v126, v127 op_sel:[0,0,1]
        v_mul_f32 v128, v151, v128
        v_maximum_f32 v128, s45, v128
        v_minimum_f32 v128, s44, v128
        v_mul_f32 v129, v151, v129
        v_maximum_f32 v129, s45, v129
        v_minimum_f32 v129, s44, v129
        v_mul_f32 v130, v151, v130
        v_maximum_f32 v130, s45, v130
        v_minimum_f32 v130, s44, v130
        v_mul_f32 v131, v151, v131
        v_maximum_f32 v131, s45, v131
        v_minimum_f32 v131, s44, v131
        v_mul_f32 v132, v151, v132
        v_maximum_f32 v132, s45, v132
        v_minimum_f32 v132, s44, v132
        v_mul_f32 v133, v151, v133
        v_maximum_f32 v133, s45, v133
        v_minimum_f32 v133, s44, v133
        v_mul_f32 v134, v151, v134
        v_maximum_f32 v134, s45, v134
        v_minimum_f32 v134, s44, v134
        v_mul_f32 v135, v151, v135
        v_maximum_f32 v135, s45, v135
        v_minimum_f32 v135, s44, v135
        v_cvt_pk_fp8_f32 v158, v128, v129
        v_cvt_pk_fp8_f32 v158, v130, v131 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v159, v132, v133
        v_cvt_pk_fp8_f32 v159, v134, v135 op_sel:[0,0,1]
        // the codes: token t_i's byte row
        v_add_u32 v217, 48, v214
        v_mul_lo_u32 v160, s53, v217
        v_mul_lo_u32 v217, s11, v217
        v_add_u32 v217, v216, v217
        v_add_u32 v160, s46, v160
        v_lshlrev_b32 v160, 2, v160
        v_add_u32 v160, s52, v160
        global_store_dwordx2 v217, v[152:153], s[4:5] offset:0
        global_store_dwordx2 v217, v[154:155], s[4:5] offset:16
        global_store_dwordx2 v217, v[156:157], s[4:5] offset:32
        global_store_dwordx2 v217, v[158:159], s[4:5] offset:48
        // the scale, from the lanes that hold the token's first rows
        v_cmp_gt_u32_e32 vcc_lo, 16, v1
        s_and_saveexec_b32 s47, vcc_lo
        global_store_dword v160, v147, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s47
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lcompressednomirror3
        v_add_u32 v161, 48, v214
        v_cmp_gt_u32_e32 vcc_lo, s33, v161
        s_and_saveexec_b32 s39, vcc_lo
        global_store_dwordx2 v217, v[152:153], s[34:35] offset:0
        global_store_dwordx2 v217, v[154:155], s[34:35] offset:16
        global_store_dwordx2 v217, v[156:157], s[34:35] offset:32
        global_store_dwordx2 v217, v[158:159], s[34:35] offset:48
        // the scale, from the lanes that hold the token's first rows
        v_cmp_gt_u32_e32 vcc_lo, 16, v1
        s_and_saveexec_b32 s47, vcc_lo
        global_store_dword v160, v147, s[34:35]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s47
        s_mov_b32 exec_lo, s39
.Lcompressednomirror3:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
        // **Mode 2: the gated activation.** g and u of the same features, each times its
        // row's 2^(r - 127) and the token's scale; p = g * u * sigma(g) as SiluHalf forms
        // it; each token's largest |p| into the maxima; p in half precision into the wide
        // tile, a lane's eight values where its E4M3 operand will be
.Lglu:
        s_lshl_b32 s39, s29, 6
        s_wait_alu 0xfffe
        s_add_u32 s39, s39, s19
        s_wait_alu 0xfffe
        v_add_u32 v214, s39, v3
        v_lshlrev_b32 v215, 2, v214
        global_load_dword v136, v215, s[30:31] offset:0
        global_load_dword v137, v215, s[30:31] offset:64
        global_load_dword v138, v215, s[30:31] offset:128
        global_load_dword v139, v215, s[30:31] offset:192
        s_lshl_b32 s40, s28, 5
        s_add_u32 s40, s40, s60
        v_lshlrev_b32 v216, 3, v4
        v_add_u32 v216, s40, v216
        global_load_dwordx2 v[168:169], v216, s[36:37] offset:0
        global_load_dwordx2 v[170:171], v216, s[36:37] offset:16
        global_load_dwordx2 v[172:173], v216, s[50:51] offset:0
        global_load_dwordx2 v[174:175], v216, s[50:51] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_bfe_u32 v176, v168, 0, 8
        v_lshlrev_b32 v176, 23, v176
        v_bfe_u32 v192, v172, 0, 8
        v_lshlrev_b32 v192, 23, v192
        v_bfe_u32 v177, v168, 8, 8
        v_lshlrev_b32 v177, 23, v177
        v_bfe_u32 v193, v172, 8, 8
        v_lshlrev_b32 v193, 23, v193
        v_bfe_u32 v178, v168, 16, 8
        v_lshlrev_b32 v178, 23, v178
        v_bfe_u32 v194, v172, 16, 8
        v_lshlrev_b32 v194, 23, v194
        v_bfe_u32 v179, v168, 24, 8
        v_lshlrev_b32 v179, 23, v179
        v_bfe_u32 v195, v172, 24, 8
        v_lshlrev_b32 v195, 23, v195
        v_bfe_u32 v180, v169, 0, 8
        v_lshlrev_b32 v180, 23, v180
        v_bfe_u32 v196, v173, 0, 8
        v_lshlrev_b32 v196, 23, v196
        v_bfe_u32 v181, v169, 8, 8
        v_lshlrev_b32 v181, 23, v181
        v_bfe_u32 v197, v173, 8, 8
        v_lshlrev_b32 v197, 23, v197
        v_bfe_u32 v182, v169, 16, 8
        v_lshlrev_b32 v182, 23, v182
        v_bfe_u32 v198, v173, 16, 8
        v_lshlrev_b32 v198, 23, v198
        v_bfe_u32 v183, v169, 24, 8
        v_lshlrev_b32 v183, 23, v183
        v_bfe_u32 v199, v173, 24, 8
        v_lshlrev_b32 v199, 23, v199
        v_bfe_u32 v184, v170, 0, 8
        v_lshlrev_b32 v184, 23, v184
        v_bfe_u32 v200, v174, 0, 8
        v_lshlrev_b32 v200, 23, v200
        v_bfe_u32 v185, v170, 8, 8
        v_lshlrev_b32 v185, 23, v185
        v_bfe_u32 v201, v174, 8, 8
        v_lshlrev_b32 v201, 23, v201
        v_bfe_u32 v186, v170, 16, 8
        v_lshlrev_b32 v186, 23, v186
        v_bfe_u32 v202, v174, 16, 8
        v_lshlrev_b32 v202, 23, v202
        v_bfe_u32 v187, v170, 24, 8
        v_lshlrev_b32 v187, 23, v187
        v_bfe_u32 v203, v174, 24, 8
        v_lshlrev_b32 v203, 23, v203
        v_bfe_u32 v188, v171, 0, 8
        v_lshlrev_b32 v188, 23, v188
        v_bfe_u32 v204, v175, 0, 8
        v_lshlrev_b32 v204, 23, v204
        v_bfe_u32 v189, v171, 8, 8
        v_lshlrev_b32 v189, 23, v189
        v_bfe_u32 v205, v175, 8, 8
        v_lshlrev_b32 v205, 23, v205
        v_bfe_u32 v190, v171, 16, 8
        v_lshlrev_b32 v190, 23, v190
        v_bfe_u32 v206, v175, 16, 8
        v_lshlrev_b32 v206, 23, v206
        v_bfe_u32 v191, v171, 24, 8
        v_lshlrev_b32 v191, 23, v191
        v_bfe_u32 v207, v175, 24, 8
        v_lshlrev_b32 v207, 23, v207
        s_cmp_lg_u32 s64, 0
        s_cbranch_scc1 .Lgelu
        v_mul_f32 v8, v176, v8
        v_mul_f32 v8, v136, v8
        v_mul_f32 v24, v192, v24
        v_mul_f32 v24, v136, v24
        v_mul_f32 v140, 0xbfb8aa3b, v8
        v_mul_f32 v9, v177, v9
        v_mul_f32 v9, v136, v9
        v_mul_f32 v25, v193, v25
        v_mul_f32 v25, v136, v25
        v_mul_f32 v141, 0xbfb8aa3b, v9
        v_mul_f32 v10, v178, v10
        v_mul_f32 v10, v136, v10
        v_mul_f32 v26, v194, v26
        v_mul_f32 v26, v136, v26
        v_mul_f32 v142, 0xbfb8aa3b, v10
        v_mul_f32 v11, v179, v11
        v_mul_f32 v11, v136, v11
        v_mul_f32 v27, v195, v27
        v_mul_f32 v27, v136, v27
        v_mul_f32 v143, 0xbfb8aa3b, v11
        v_mul_f32 v12, v180, v12
        v_mul_f32 v12, v136, v12
        v_mul_f32 v28, v196, v28
        v_mul_f32 v28, v136, v28
        v_mul_f32 v144, 0xbfb8aa3b, v12
        v_mul_f32 v13, v181, v13
        v_mul_f32 v13, v136, v13
        v_mul_f32 v29, v197, v29
        v_mul_f32 v29, v136, v29
        v_mul_f32 v145, 0xbfb8aa3b, v13
        v_mul_f32 v14, v182, v14
        v_mul_f32 v14, v136, v14
        v_mul_f32 v30, v198, v30
        v_mul_f32 v30, v136, v30
        v_mul_f32 v146, 0xbfb8aa3b, v14
        v_mul_f32 v15, v183, v15
        v_mul_f32 v15, v136, v15
        v_mul_f32 v31, v199, v31
        v_mul_f32 v31, v136, v31
        v_mul_f32 v147, 0xbfb8aa3b, v15
        v_exp_f32 v140, v140
        v_exp_f32 v141, v141
        v_exp_f32 v142, v142
        v_exp_f32 v143, v143
        v_exp_f32 v144, v144
        v_exp_f32 v145, v145
        v_exp_f32 v146, v146
        v_exp_f32 v147, v147
        v_add_f32 v140, 1.0, v140
        v_add_f32 v141, 1.0, v141
        v_add_f32 v142, 1.0, v142
        v_add_f32 v143, 1.0, v143
        v_add_f32 v144, 1.0, v144
        v_add_f32 v145, 1.0, v145
        v_add_f32 v146, 1.0, v146
        v_add_f32 v147, 1.0, v147
        v_rcp_f32 v140, v140
        v_rcp_f32 v141, v141
        v_rcp_f32 v142, v142
        v_rcp_f32 v143, v143
        v_rcp_f32 v144, v144
        v_rcp_f32 v145, v145
        v_rcp_f32 v146, v146
        v_rcp_f32 v147, v147
        v_mul_f32 v8, v8, v24
        v_mul_f32 v8, v8, v140
        v_mul_f32 v9, v9, v25
        v_mul_f32 v9, v9, v141
        v_mul_f32 v10, v10, v26
        v_mul_f32 v10, v10, v142
        v_mul_f32 v11, v11, v27
        v_mul_f32 v11, v11, v143
        v_mul_f32 v12, v12, v28
        v_mul_f32 v12, v12, v144
        v_mul_f32 v13, v13, v29
        v_mul_f32 v13, v13, v145
        v_mul_f32 v14, v14, v30
        v_mul_f32 v14, v14, v146
        v_mul_f32 v15, v15, v31
        v_mul_f32 v15, v15, v147
        v_mul_f32 v16, v184, v16
        v_mul_f32 v16, v136, v16
        v_mul_f32 v32, v200, v32
        v_mul_f32 v32, v136, v32
        v_mul_f32 v140, 0xbfb8aa3b, v16
        v_mul_f32 v17, v185, v17
        v_mul_f32 v17, v136, v17
        v_mul_f32 v33, v201, v33
        v_mul_f32 v33, v136, v33
        v_mul_f32 v141, 0xbfb8aa3b, v17
        v_mul_f32 v18, v186, v18
        v_mul_f32 v18, v136, v18
        v_mul_f32 v34, v202, v34
        v_mul_f32 v34, v136, v34
        v_mul_f32 v142, 0xbfb8aa3b, v18
        v_mul_f32 v19, v187, v19
        v_mul_f32 v19, v136, v19
        v_mul_f32 v35, v203, v35
        v_mul_f32 v35, v136, v35
        v_mul_f32 v143, 0xbfb8aa3b, v19
        v_mul_f32 v20, v188, v20
        v_mul_f32 v20, v136, v20
        v_mul_f32 v36, v204, v36
        v_mul_f32 v36, v136, v36
        v_mul_f32 v144, 0xbfb8aa3b, v20
        v_mul_f32 v21, v189, v21
        v_mul_f32 v21, v136, v21
        v_mul_f32 v37, v205, v37
        v_mul_f32 v37, v136, v37
        v_mul_f32 v145, 0xbfb8aa3b, v21
        v_mul_f32 v22, v190, v22
        v_mul_f32 v22, v136, v22
        v_mul_f32 v38, v206, v38
        v_mul_f32 v38, v136, v38
        v_mul_f32 v146, 0xbfb8aa3b, v22
        v_mul_f32 v23, v191, v23
        v_mul_f32 v23, v136, v23
        v_mul_f32 v39, v207, v39
        v_mul_f32 v39, v136, v39
        v_mul_f32 v147, 0xbfb8aa3b, v23
        v_exp_f32 v140, v140
        v_exp_f32 v141, v141
        v_exp_f32 v142, v142
        v_exp_f32 v143, v143
        v_exp_f32 v144, v144
        v_exp_f32 v145, v145
        v_exp_f32 v146, v146
        v_exp_f32 v147, v147
        v_add_f32 v140, 1.0, v140
        v_add_f32 v141, 1.0, v141
        v_add_f32 v142, 1.0, v142
        v_add_f32 v143, 1.0, v143
        v_add_f32 v144, 1.0, v144
        v_add_f32 v145, 1.0, v145
        v_add_f32 v146, 1.0, v146
        v_add_f32 v147, 1.0, v147
        v_rcp_f32 v140, v140
        v_rcp_f32 v141, v141
        v_rcp_f32 v142, v142
        v_rcp_f32 v143, v143
        v_rcp_f32 v144, v144
        v_rcp_f32 v145, v145
        v_rcp_f32 v146, v146
        v_rcp_f32 v147, v147
        v_mul_f32 v16, v16, v32
        v_mul_f32 v16, v16, v140
        v_mul_f32 v17, v17, v33
        v_mul_f32 v17, v17, v141
        v_mul_f32 v18, v18, v34
        v_mul_f32 v18, v18, v142
        v_mul_f32 v19, v19, v35
        v_mul_f32 v19, v19, v143
        v_mul_f32 v20, v20, v36
        v_mul_f32 v20, v20, v144
        v_mul_f32 v21, v21, v37
        v_mul_f32 v21, v21, v145
        v_mul_f32 v22, v22, v38
        v_mul_f32 v22, v22, v146
        v_mul_f32 v23, v23, v39
        v_mul_f32 v23, v23, v147
        v_mul_f32 v40, v176, v40
        v_mul_f32 v40, v137, v40
        v_mul_f32 v56, v192, v56
        v_mul_f32 v56, v137, v56
        v_mul_f32 v140, 0xbfb8aa3b, v40
        v_mul_f32 v41, v177, v41
        v_mul_f32 v41, v137, v41
        v_mul_f32 v57, v193, v57
        v_mul_f32 v57, v137, v57
        v_mul_f32 v141, 0xbfb8aa3b, v41
        v_mul_f32 v42, v178, v42
        v_mul_f32 v42, v137, v42
        v_mul_f32 v58, v194, v58
        v_mul_f32 v58, v137, v58
        v_mul_f32 v142, 0xbfb8aa3b, v42
        v_mul_f32 v43, v179, v43
        v_mul_f32 v43, v137, v43
        v_mul_f32 v59, v195, v59
        v_mul_f32 v59, v137, v59
        v_mul_f32 v143, 0xbfb8aa3b, v43
        v_mul_f32 v44, v180, v44
        v_mul_f32 v44, v137, v44
        v_mul_f32 v60, v196, v60
        v_mul_f32 v60, v137, v60
        v_mul_f32 v144, 0xbfb8aa3b, v44
        v_mul_f32 v45, v181, v45
        v_mul_f32 v45, v137, v45
        v_mul_f32 v61, v197, v61
        v_mul_f32 v61, v137, v61
        v_mul_f32 v145, 0xbfb8aa3b, v45
        v_mul_f32 v46, v182, v46
        v_mul_f32 v46, v137, v46
        v_mul_f32 v62, v198, v62
        v_mul_f32 v62, v137, v62
        v_mul_f32 v146, 0xbfb8aa3b, v46
        v_mul_f32 v47, v183, v47
        v_mul_f32 v47, v137, v47
        v_mul_f32 v63, v199, v63
        v_mul_f32 v63, v137, v63
        v_mul_f32 v147, 0xbfb8aa3b, v47
        v_exp_f32 v140, v140
        v_exp_f32 v141, v141
        v_exp_f32 v142, v142
        v_exp_f32 v143, v143
        v_exp_f32 v144, v144
        v_exp_f32 v145, v145
        v_exp_f32 v146, v146
        v_exp_f32 v147, v147
        v_add_f32 v140, 1.0, v140
        v_add_f32 v141, 1.0, v141
        v_add_f32 v142, 1.0, v142
        v_add_f32 v143, 1.0, v143
        v_add_f32 v144, 1.0, v144
        v_add_f32 v145, 1.0, v145
        v_add_f32 v146, 1.0, v146
        v_add_f32 v147, 1.0, v147
        v_rcp_f32 v140, v140
        v_rcp_f32 v141, v141
        v_rcp_f32 v142, v142
        v_rcp_f32 v143, v143
        v_rcp_f32 v144, v144
        v_rcp_f32 v145, v145
        v_rcp_f32 v146, v146
        v_rcp_f32 v147, v147
        v_mul_f32 v40, v40, v56
        v_mul_f32 v40, v40, v140
        v_mul_f32 v41, v41, v57
        v_mul_f32 v41, v41, v141
        v_mul_f32 v42, v42, v58
        v_mul_f32 v42, v42, v142
        v_mul_f32 v43, v43, v59
        v_mul_f32 v43, v43, v143
        v_mul_f32 v44, v44, v60
        v_mul_f32 v44, v44, v144
        v_mul_f32 v45, v45, v61
        v_mul_f32 v45, v45, v145
        v_mul_f32 v46, v46, v62
        v_mul_f32 v46, v46, v146
        v_mul_f32 v47, v47, v63
        v_mul_f32 v47, v47, v147
        v_mul_f32 v48, v184, v48
        v_mul_f32 v48, v137, v48
        v_mul_f32 v64, v200, v64
        v_mul_f32 v64, v137, v64
        v_mul_f32 v140, 0xbfb8aa3b, v48
        v_mul_f32 v49, v185, v49
        v_mul_f32 v49, v137, v49
        v_mul_f32 v65, v201, v65
        v_mul_f32 v65, v137, v65
        v_mul_f32 v141, 0xbfb8aa3b, v49
        v_mul_f32 v50, v186, v50
        v_mul_f32 v50, v137, v50
        v_mul_f32 v66, v202, v66
        v_mul_f32 v66, v137, v66
        v_mul_f32 v142, 0xbfb8aa3b, v50
        v_mul_f32 v51, v187, v51
        v_mul_f32 v51, v137, v51
        v_mul_f32 v67, v203, v67
        v_mul_f32 v67, v137, v67
        v_mul_f32 v143, 0xbfb8aa3b, v51
        v_mul_f32 v52, v188, v52
        v_mul_f32 v52, v137, v52
        v_mul_f32 v68, v204, v68
        v_mul_f32 v68, v137, v68
        v_mul_f32 v144, 0xbfb8aa3b, v52
        v_mul_f32 v53, v189, v53
        v_mul_f32 v53, v137, v53
        v_mul_f32 v69, v205, v69
        v_mul_f32 v69, v137, v69
        v_mul_f32 v145, 0xbfb8aa3b, v53
        v_mul_f32 v54, v190, v54
        v_mul_f32 v54, v137, v54
        v_mul_f32 v70, v206, v70
        v_mul_f32 v70, v137, v70
        v_mul_f32 v146, 0xbfb8aa3b, v54
        v_mul_f32 v55, v191, v55
        v_mul_f32 v55, v137, v55
        v_mul_f32 v71, v207, v71
        v_mul_f32 v71, v137, v71
        v_mul_f32 v147, 0xbfb8aa3b, v55
        v_exp_f32 v140, v140
        v_exp_f32 v141, v141
        v_exp_f32 v142, v142
        v_exp_f32 v143, v143
        v_exp_f32 v144, v144
        v_exp_f32 v145, v145
        v_exp_f32 v146, v146
        v_exp_f32 v147, v147
        v_add_f32 v140, 1.0, v140
        v_add_f32 v141, 1.0, v141
        v_add_f32 v142, 1.0, v142
        v_add_f32 v143, 1.0, v143
        v_add_f32 v144, 1.0, v144
        v_add_f32 v145, 1.0, v145
        v_add_f32 v146, 1.0, v146
        v_add_f32 v147, 1.0, v147
        v_rcp_f32 v140, v140
        v_rcp_f32 v141, v141
        v_rcp_f32 v142, v142
        v_rcp_f32 v143, v143
        v_rcp_f32 v144, v144
        v_rcp_f32 v145, v145
        v_rcp_f32 v146, v146
        v_rcp_f32 v147, v147
        v_mul_f32 v48, v48, v64
        v_mul_f32 v48, v48, v140
        v_mul_f32 v49, v49, v65
        v_mul_f32 v49, v49, v141
        v_mul_f32 v50, v50, v66
        v_mul_f32 v50, v50, v142
        v_mul_f32 v51, v51, v67
        v_mul_f32 v51, v51, v143
        v_mul_f32 v52, v52, v68
        v_mul_f32 v52, v52, v144
        v_mul_f32 v53, v53, v69
        v_mul_f32 v53, v53, v145
        v_mul_f32 v54, v54, v70
        v_mul_f32 v54, v54, v146
        v_mul_f32 v55, v55, v71
        v_mul_f32 v55, v55, v147
        v_mul_f32 v72, v176, v72
        v_mul_f32 v72, v138, v72
        v_mul_f32 v88, v192, v88
        v_mul_f32 v88, v138, v88
        v_mul_f32 v140, 0xbfb8aa3b, v72
        v_mul_f32 v73, v177, v73
        v_mul_f32 v73, v138, v73
        v_mul_f32 v89, v193, v89
        v_mul_f32 v89, v138, v89
        v_mul_f32 v141, 0xbfb8aa3b, v73
        v_mul_f32 v74, v178, v74
        v_mul_f32 v74, v138, v74
        v_mul_f32 v90, v194, v90
        v_mul_f32 v90, v138, v90
        v_mul_f32 v142, 0xbfb8aa3b, v74
        v_mul_f32 v75, v179, v75
        v_mul_f32 v75, v138, v75
        v_mul_f32 v91, v195, v91
        v_mul_f32 v91, v138, v91
        v_mul_f32 v143, 0xbfb8aa3b, v75
        v_mul_f32 v76, v180, v76
        v_mul_f32 v76, v138, v76
        v_mul_f32 v92, v196, v92
        v_mul_f32 v92, v138, v92
        v_mul_f32 v144, 0xbfb8aa3b, v76
        v_mul_f32 v77, v181, v77
        v_mul_f32 v77, v138, v77
        v_mul_f32 v93, v197, v93
        v_mul_f32 v93, v138, v93
        v_mul_f32 v145, 0xbfb8aa3b, v77
        v_mul_f32 v78, v182, v78
        v_mul_f32 v78, v138, v78
        v_mul_f32 v94, v198, v94
        v_mul_f32 v94, v138, v94
        v_mul_f32 v146, 0xbfb8aa3b, v78
        v_mul_f32 v79, v183, v79
        v_mul_f32 v79, v138, v79
        v_mul_f32 v95, v199, v95
        v_mul_f32 v95, v138, v95
        v_mul_f32 v147, 0xbfb8aa3b, v79
        v_exp_f32 v140, v140
        v_exp_f32 v141, v141
        v_exp_f32 v142, v142
        v_exp_f32 v143, v143
        v_exp_f32 v144, v144
        v_exp_f32 v145, v145
        v_exp_f32 v146, v146
        v_exp_f32 v147, v147
        v_add_f32 v140, 1.0, v140
        v_add_f32 v141, 1.0, v141
        v_add_f32 v142, 1.0, v142
        v_add_f32 v143, 1.0, v143
        v_add_f32 v144, 1.0, v144
        v_add_f32 v145, 1.0, v145
        v_add_f32 v146, 1.0, v146
        v_add_f32 v147, 1.0, v147
        v_rcp_f32 v140, v140
        v_rcp_f32 v141, v141
        v_rcp_f32 v142, v142
        v_rcp_f32 v143, v143
        v_rcp_f32 v144, v144
        v_rcp_f32 v145, v145
        v_rcp_f32 v146, v146
        v_rcp_f32 v147, v147
        v_mul_f32 v72, v72, v88
        v_mul_f32 v72, v72, v140
        v_mul_f32 v73, v73, v89
        v_mul_f32 v73, v73, v141
        v_mul_f32 v74, v74, v90
        v_mul_f32 v74, v74, v142
        v_mul_f32 v75, v75, v91
        v_mul_f32 v75, v75, v143
        v_mul_f32 v76, v76, v92
        v_mul_f32 v76, v76, v144
        v_mul_f32 v77, v77, v93
        v_mul_f32 v77, v77, v145
        v_mul_f32 v78, v78, v94
        v_mul_f32 v78, v78, v146
        v_mul_f32 v79, v79, v95
        v_mul_f32 v79, v79, v147
        v_mul_f32 v80, v184, v80
        v_mul_f32 v80, v138, v80
        v_mul_f32 v96, v200, v96
        v_mul_f32 v96, v138, v96
        v_mul_f32 v140, 0xbfb8aa3b, v80
        v_mul_f32 v81, v185, v81
        v_mul_f32 v81, v138, v81
        v_mul_f32 v97, v201, v97
        v_mul_f32 v97, v138, v97
        v_mul_f32 v141, 0xbfb8aa3b, v81
        v_mul_f32 v82, v186, v82
        v_mul_f32 v82, v138, v82
        v_mul_f32 v98, v202, v98
        v_mul_f32 v98, v138, v98
        v_mul_f32 v142, 0xbfb8aa3b, v82
        v_mul_f32 v83, v187, v83
        v_mul_f32 v83, v138, v83
        v_mul_f32 v99, v203, v99
        v_mul_f32 v99, v138, v99
        v_mul_f32 v143, 0xbfb8aa3b, v83
        v_mul_f32 v84, v188, v84
        v_mul_f32 v84, v138, v84
        v_mul_f32 v100, v204, v100
        v_mul_f32 v100, v138, v100
        v_mul_f32 v144, 0xbfb8aa3b, v84
        v_mul_f32 v85, v189, v85
        v_mul_f32 v85, v138, v85
        v_mul_f32 v101, v205, v101
        v_mul_f32 v101, v138, v101
        v_mul_f32 v145, 0xbfb8aa3b, v85
        v_mul_f32 v86, v190, v86
        v_mul_f32 v86, v138, v86
        v_mul_f32 v102, v206, v102
        v_mul_f32 v102, v138, v102
        v_mul_f32 v146, 0xbfb8aa3b, v86
        v_mul_f32 v87, v191, v87
        v_mul_f32 v87, v138, v87
        v_mul_f32 v103, v207, v103
        v_mul_f32 v103, v138, v103
        v_mul_f32 v147, 0xbfb8aa3b, v87
        v_exp_f32 v140, v140
        v_exp_f32 v141, v141
        v_exp_f32 v142, v142
        v_exp_f32 v143, v143
        v_exp_f32 v144, v144
        v_exp_f32 v145, v145
        v_exp_f32 v146, v146
        v_exp_f32 v147, v147
        v_add_f32 v140, 1.0, v140
        v_add_f32 v141, 1.0, v141
        v_add_f32 v142, 1.0, v142
        v_add_f32 v143, 1.0, v143
        v_add_f32 v144, 1.0, v144
        v_add_f32 v145, 1.0, v145
        v_add_f32 v146, 1.0, v146
        v_add_f32 v147, 1.0, v147
        v_rcp_f32 v140, v140
        v_rcp_f32 v141, v141
        v_rcp_f32 v142, v142
        v_rcp_f32 v143, v143
        v_rcp_f32 v144, v144
        v_rcp_f32 v145, v145
        v_rcp_f32 v146, v146
        v_rcp_f32 v147, v147
        v_mul_f32 v80, v80, v96
        v_mul_f32 v80, v80, v140
        v_mul_f32 v81, v81, v97
        v_mul_f32 v81, v81, v141
        v_mul_f32 v82, v82, v98
        v_mul_f32 v82, v82, v142
        v_mul_f32 v83, v83, v99
        v_mul_f32 v83, v83, v143
        v_mul_f32 v84, v84, v100
        v_mul_f32 v84, v84, v144
        v_mul_f32 v85, v85, v101
        v_mul_f32 v85, v85, v145
        v_mul_f32 v86, v86, v102
        v_mul_f32 v86, v86, v146
        v_mul_f32 v87, v87, v103
        v_mul_f32 v87, v87, v147
        v_mul_f32 v104, v176, v104
        v_mul_f32 v104, v139, v104
        v_mul_f32 v120, v192, v120
        v_mul_f32 v120, v139, v120
        v_mul_f32 v140, 0xbfb8aa3b, v104
        v_mul_f32 v105, v177, v105
        v_mul_f32 v105, v139, v105
        v_mul_f32 v121, v193, v121
        v_mul_f32 v121, v139, v121
        v_mul_f32 v141, 0xbfb8aa3b, v105
        v_mul_f32 v106, v178, v106
        v_mul_f32 v106, v139, v106
        v_mul_f32 v122, v194, v122
        v_mul_f32 v122, v139, v122
        v_mul_f32 v142, 0xbfb8aa3b, v106
        v_mul_f32 v107, v179, v107
        v_mul_f32 v107, v139, v107
        v_mul_f32 v123, v195, v123
        v_mul_f32 v123, v139, v123
        v_mul_f32 v143, 0xbfb8aa3b, v107
        v_mul_f32 v108, v180, v108
        v_mul_f32 v108, v139, v108
        v_mul_f32 v124, v196, v124
        v_mul_f32 v124, v139, v124
        v_mul_f32 v144, 0xbfb8aa3b, v108
        v_mul_f32 v109, v181, v109
        v_mul_f32 v109, v139, v109
        v_mul_f32 v125, v197, v125
        v_mul_f32 v125, v139, v125
        v_mul_f32 v145, 0xbfb8aa3b, v109
        v_mul_f32 v110, v182, v110
        v_mul_f32 v110, v139, v110
        v_mul_f32 v126, v198, v126
        v_mul_f32 v126, v139, v126
        v_mul_f32 v146, 0xbfb8aa3b, v110
        v_mul_f32 v111, v183, v111
        v_mul_f32 v111, v139, v111
        v_mul_f32 v127, v199, v127
        v_mul_f32 v127, v139, v127
        v_mul_f32 v147, 0xbfb8aa3b, v111
        v_exp_f32 v140, v140
        v_exp_f32 v141, v141
        v_exp_f32 v142, v142
        v_exp_f32 v143, v143
        v_exp_f32 v144, v144
        v_exp_f32 v145, v145
        v_exp_f32 v146, v146
        v_exp_f32 v147, v147
        v_add_f32 v140, 1.0, v140
        v_add_f32 v141, 1.0, v141
        v_add_f32 v142, 1.0, v142
        v_add_f32 v143, 1.0, v143
        v_add_f32 v144, 1.0, v144
        v_add_f32 v145, 1.0, v145
        v_add_f32 v146, 1.0, v146
        v_add_f32 v147, 1.0, v147
        v_rcp_f32 v140, v140
        v_rcp_f32 v141, v141
        v_rcp_f32 v142, v142
        v_rcp_f32 v143, v143
        v_rcp_f32 v144, v144
        v_rcp_f32 v145, v145
        v_rcp_f32 v146, v146
        v_rcp_f32 v147, v147
        v_mul_f32 v104, v104, v120
        v_mul_f32 v104, v104, v140
        v_mul_f32 v105, v105, v121
        v_mul_f32 v105, v105, v141
        v_mul_f32 v106, v106, v122
        v_mul_f32 v106, v106, v142
        v_mul_f32 v107, v107, v123
        v_mul_f32 v107, v107, v143
        v_mul_f32 v108, v108, v124
        v_mul_f32 v108, v108, v144
        v_mul_f32 v109, v109, v125
        v_mul_f32 v109, v109, v145
        v_mul_f32 v110, v110, v126
        v_mul_f32 v110, v110, v146
        v_mul_f32 v111, v111, v127
        v_mul_f32 v111, v111, v147
        v_mul_f32 v112, v184, v112
        v_mul_f32 v112, v139, v112
        v_mul_f32 v128, v200, v128
        v_mul_f32 v128, v139, v128
        v_mul_f32 v140, 0xbfb8aa3b, v112
        v_mul_f32 v113, v185, v113
        v_mul_f32 v113, v139, v113
        v_mul_f32 v129, v201, v129
        v_mul_f32 v129, v139, v129
        v_mul_f32 v141, 0xbfb8aa3b, v113
        v_mul_f32 v114, v186, v114
        v_mul_f32 v114, v139, v114
        v_mul_f32 v130, v202, v130
        v_mul_f32 v130, v139, v130
        v_mul_f32 v142, 0xbfb8aa3b, v114
        v_mul_f32 v115, v187, v115
        v_mul_f32 v115, v139, v115
        v_mul_f32 v131, v203, v131
        v_mul_f32 v131, v139, v131
        v_mul_f32 v143, 0xbfb8aa3b, v115
        v_mul_f32 v116, v188, v116
        v_mul_f32 v116, v139, v116
        v_mul_f32 v132, v204, v132
        v_mul_f32 v132, v139, v132
        v_mul_f32 v144, 0xbfb8aa3b, v116
        v_mul_f32 v117, v189, v117
        v_mul_f32 v117, v139, v117
        v_mul_f32 v133, v205, v133
        v_mul_f32 v133, v139, v133
        v_mul_f32 v145, 0xbfb8aa3b, v117
        v_mul_f32 v118, v190, v118
        v_mul_f32 v118, v139, v118
        v_mul_f32 v134, v206, v134
        v_mul_f32 v134, v139, v134
        v_mul_f32 v146, 0xbfb8aa3b, v118
        v_mul_f32 v119, v191, v119
        v_mul_f32 v119, v139, v119
        v_mul_f32 v135, v207, v135
        v_mul_f32 v135, v139, v135
        v_mul_f32 v147, 0xbfb8aa3b, v119
        v_exp_f32 v140, v140
        v_exp_f32 v141, v141
        v_exp_f32 v142, v142
        v_exp_f32 v143, v143
        v_exp_f32 v144, v144
        v_exp_f32 v145, v145
        v_exp_f32 v146, v146
        v_exp_f32 v147, v147
        v_add_f32 v140, 1.0, v140
        v_add_f32 v141, 1.0, v141
        v_add_f32 v142, 1.0, v142
        v_add_f32 v143, 1.0, v143
        v_add_f32 v144, 1.0, v144
        v_add_f32 v145, 1.0, v145
        v_add_f32 v146, 1.0, v146
        v_add_f32 v147, 1.0, v147
        v_rcp_f32 v140, v140
        v_rcp_f32 v141, v141
        v_rcp_f32 v142, v142
        v_rcp_f32 v143, v143
        v_rcp_f32 v144, v144
        v_rcp_f32 v145, v145
        v_rcp_f32 v146, v146
        v_rcp_f32 v147, v147
        v_mul_f32 v112, v112, v128
        v_mul_f32 v112, v112, v140
        v_mul_f32 v113, v113, v129
        v_mul_f32 v113, v113, v141
        v_mul_f32 v114, v114, v130
        v_mul_f32 v114, v114, v142
        v_mul_f32 v115, v115, v131
        v_mul_f32 v115, v115, v143
        v_mul_f32 v116, v116, v132
        v_mul_f32 v116, v116, v144
        v_mul_f32 v117, v117, v133
        v_mul_f32 v117, v117, v145
        v_mul_f32 v118, v118, v134
        v_mul_f32 v118, v118, v146
        v_mul_f32 v119, v119, v135
        v_mul_f32 v119, v119, v147
        s_branch .Lgated
        // the GELU-tanh form: gelu(g) = g / (1 + 2^(-2 log2(e) y)), y = sqrt(2/pi) (g + 0.044715 g^3), times u,
        // each instruction Gemma's GeluGate's; the value rounded to half precision and widened back
.Lgelu:
        v_mul_f32 v8, v176, v8
        v_mul_f32 v8, v136, v8
        v_mul_f32 v24, v192, v24
        v_mul_f32 v24, v136, v24
        v_mul_f32 v140, v8, v8
        v_mul_f32 v140, v140, v8
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v8, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v8
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v8, v142, v8
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v8
        v_mul_f32 v8, v141, v24
        v_cvt_f16_f32 v140, v8
        v_cvt_f32_f16 v8, v140
        v_mul_f32 v9, v177, v9
        v_mul_f32 v9, v136, v9
        v_mul_f32 v25, v193, v25
        v_mul_f32 v25, v136, v25
        v_mul_f32 v140, v9, v9
        v_mul_f32 v140, v140, v9
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v9, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v9
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v9, v142, v9
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v9
        v_mul_f32 v9, v141, v25
        v_cvt_f16_f32 v140, v9
        v_cvt_f32_f16 v9, v140
        v_mul_f32 v10, v178, v10
        v_mul_f32 v10, v136, v10
        v_mul_f32 v26, v194, v26
        v_mul_f32 v26, v136, v26
        v_mul_f32 v140, v10, v10
        v_mul_f32 v140, v140, v10
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v10, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v10
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v10, v142, v10
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v10
        v_mul_f32 v10, v141, v26
        v_cvt_f16_f32 v140, v10
        v_cvt_f32_f16 v10, v140
        v_mul_f32 v11, v179, v11
        v_mul_f32 v11, v136, v11
        v_mul_f32 v27, v195, v27
        v_mul_f32 v27, v136, v27
        v_mul_f32 v140, v11, v11
        v_mul_f32 v140, v140, v11
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v11, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v11
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v11, v142, v11
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v11
        v_mul_f32 v11, v141, v27
        v_cvt_f16_f32 v140, v11
        v_cvt_f32_f16 v11, v140
        v_mul_f32 v12, v180, v12
        v_mul_f32 v12, v136, v12
        v_mul_f32 v28, v196, v28
        v_mul_f32 v28, v136, v28
        v_mul_f32 v140, v12, v12
        v_mul_f32 v140, v140, v12
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v12, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v12
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v12, v142, v12
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v12
        v_mul_f32 v12, v141, v28
        v_cvt_f16_f32 v140, v12
        v_cvt_f32_f16 v12, v140
        v_mul_f32 v13, v181, v13
        v_mul_f32 v13, v136, v13
        v_mul_f32 v29, v197, v29
        v_mul_f32 v29, v136, v29
        v_mul_f32 v140, v13, v13
        v_mul_f32 v140, v140, v13
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v13, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v13
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v13, v142, v13
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v13
        v_mul_f32 v13, v141, v29
        v_cvt_f16_f32 v140, v13
        v_cvt_f32_f16 v13, v140
        v_mul_f32 v14, v182, v14
        v_mul_f32 v14, v136, v14
        v_mul_f32 v30, v198, v30
        v_mul_f32 v30, v136, v30
        v_mul_f32 v140, v14, v14
        v_mul_f32 v140, v140, v14
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v14, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v14
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v14, v142, v14
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v14
        v_mul_f32 v14, v141, v30
        v_cvt_f16_f32 v140, v14
        v_cvt_f32_f16 v14, v140
        v_mul_f32 v15, v183, v15
        v_mul_f32 v15, v136, v15
        v_mul_f32 v31, v199, v31
        v_mul_f32 v31, v136, v31
        v_mul_f32 v140, v15, v15
        v_mul_f32 v140, v140, v15
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v15, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v15
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v15, v142, v15
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v15
        v_mul_f32 v15, v141, v31
        v_cvt_f16_f32 v140, v15
        v_cvt_f32_f16 v15, v140
        v_mul_f32 v16, v184, v16
        v_mul_f32 v16, v136, v16
        v_mul_f32 v32, v200, v32
        v_mul_f32 v32, v136, v32
        v_mul_f32 v140, v16, v16
        v_mul_f32 v140, v140, v16
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v16, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v16
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v16, v142, v16
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v16
        v_mul_f32 v16, v141, v32
        v_cvt_f16_f32 v140, v16
        v_cvt_f32_f16 v16, v140
        v_mul_f32 v17, v185, v17
        v_mul_f32 v17, v136, v17
        v_mul_f32 v33, v201, v33
        v_mul_f32 v33, v136, v33
        v_mul_f32 v140, v17, v17
        v_mul_f32 v140, v140, v17
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v17, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v17
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v17, v142, v17
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v17
        v_mul_f32 v17, v141, v33
        v_cvt_f16_f32 v140, v17
        v_cvt_f32_f16 v17, v140
        v_mul_f32 v18, v186, v18
        v_mul_f32 v18, v136, v18
        v_mul_f32 v34, v202, v34
        v_mul_f32 v34, v136, v34
        v_mul_f32 v140, v18, v18
        v_mul_f32 v140, v140, v18
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v18, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v18
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v18, v142, v18
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v18
        v_mul_f32 v18, v141, v34
        v_cvt_f16_f32 v140, v18
        v_cvt_f32_f16 v18, v140
        v_mul_f32 v19, v187, v19
        v_mul_f32 v19, v136, v19
        v_mul_f32 v35, v203, v35
        v_mul_f32 v35, v136, v35
        v_mul_f32 v140, v19, v19
        v_mul_f32 v140, v140, v19
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v19, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v19
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v19, v142, v19
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v19
        v_mul_f32 v19, v141, v35
        v_cvt_f16_f32 v140, v19
        v_cvt_f32_f16 v19, v140
        v_mul_f32 v20, v188, v20
        v_mul_f32 v20, v136, v20
        v_mul_f32 v36, v204, v36
        v_mul_f32 v36, v136, v36
        v_mul_f32 v140, v20, v20
        v_mul_f32 v140, v140, v20
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v20, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v20
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v20, v142, v20
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v20
        v_mul_f32 v20, v141, v36
        v_cvt_f16_f32 v140, v20
        v_cvt_f32_f16 v20, v140
        v_mul_f32 v21, v189, v21
        v_mul_f32 v21, v136, v21
        v_mul_f32 v37, v205, v37
        v_mul_f32 v37, v136, v37
        v_mul_f32 v140, v21, v21
        v_mul_f32 v140, v140, v21
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v21, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v21
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v21, v142, v21
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v21
        v_mul_f32 v21, v141, v37
        v_cvt_f16_f32 v140, v21
        v_cvt_f32_f16 v21, v140
        v_mul_f32 v22, v190, v22
        v_mul_f32 v22, v136, v22
        v_mul_f32 v38, v206, v38
        v_mul_f32 v38, v136, v38
        v_mul_f32 v140, v22, v22
        v_mul_f32 v140, v140, v22
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v22, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v22
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v22, v142, v22
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v22
        v_mul_f32 v22, v141, v38
        v_cvt_f16_f32 v140, v22
        v_cvt_f32_f16 v22, v140
        v_mul_f32 v23, v191, v23
        v_mul_f32 v23, v136, v23
        v_mul_f32 v39, v207, v39
        v_mul_f32 v39, v136, v39
        v_mul_f32 v140, v23, v23
        v_mul_f32 v140, v140, v23
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v23, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v23
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v23, v142, v23
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v23
        v_mul_f32 v23, v141, v39
        v_cvt_f16_f32 v140, v23
        v_cvt_f32_f16 v23, v140
        v_mul_f32 v40, v176, v40
        v_mul_f32 v40, v137, v40
        v_mul_f32 v56, v192, v56
        v_mul_f32 v56, v137, v56
        v_mul_f32 v140, v40, v40
        v_mul_f32 v140, v140, v40
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v40, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v40
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v40, v142, v40
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v40
        v_mul_f32 v40, v141, v56
        v_cvt_f16_f32 v140, v40
        v_cvt_f32_f16 v40, v140
        v_mul_f32 v41, v177, v41
        v_mul_f32 v41, v137, v41
        v_mul_f32 v57, v193, v57
        v_mul_f32 v57, v137, v57
        v_mul_f32 v140, v41, v41
        v_mul_f32 v140, v140, v41
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v41, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v41
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v41, v142, v41
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v41
        v_mul_f32 v41, v141, v57
        v_cvt_f16_f32 v140, v41
        v_cvt_f32_f16 v41, v140
        v_mul_f32 v42, v178, v42
        v_mul_f32 v42, v137, v42
        v_mul_f32 v58, v194, v58
        v_mul_f32 v58, v137, v58
        v_mul_f32 v140, v42, v42
        v_mul_f32 v140, v140, v42
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v42, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v42
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v42, v142, v42
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v42
        v_mul_f32 v42, v141, v58
        v_cvt_f16_f32 v140, v42
        v_cvt_f32_f16 v42, v140
        v_mul_f32 v43, v179, v43
        v_mul_f32 v43, v137, v43
        v_mul_f32 v59, v195, v59
        v_mul_f32 v59, v137, v59
        v_mul_f32 v140, v43, v43
        v_mul_f32 v140, v140, v43
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v43, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v43
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v43, v142, v43
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v43
        v_mul_f32 v43, v141, v59
        v_cvt_f16_f32 v140, v43
        v_cvt_f32_f16 v43, v140
        v_mul_f32 v44, v180, v44
        v_mul_f32 v44, v137, v44
        v_mul_f32 v60, v196, v60
        v_mul_f32 v60, v137, v60
        v_mul_f32 v140, v44, v44
        v_mul_f32 v140, v140, v44
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v44, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v44
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v44, v142, v44
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v44
        v_mul_f32 v44, v141, v60
        v_cvt_f16_f32 v140, v44
        v_cvt_f32_f16 v44, v140
        v_mul_f32 v45, v181, v45
        v_mul_f32 v45, v137, v45
        v_mul_f32 v61, v197, v61
        v_mul_f32 v61, v137, v61
        v_mul_f32 v140, v45, v45
        v_mul_f32 v140, v140, v45
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v45, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v45
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v45, v142, v45
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v45
        v_mul_f32 v45, v141, v61
        v_cvt_f16_f32 v140, v45
        v_cvt_f32_f16 v45, v140
        v_mul_f32 v46, v182, v46
        v_mul_f32 v46, v137, v46
        v_mul_f32 v62, v198, v62
        v_mul_f32 v62, v137, v62
        v_mul_f32 v140, v46, v46
        v_mul_f32 v140, v140, v46
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v46, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v46
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v46, v142, v46
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v46
        v_mul_f32 v46, v141, v62
        v_cvt_f16_f32 v140, v46
        v_cvt_f32_f16 v46, v140
        v_mul_f32 v47, v183, v47
        v_mul_f32 v47, v137, v47
        v_mul_f32 v63, v199, v63
        v_mul_f32 v63, v137, v63
        v_mul_f32 v140, v47, v47
        v_mul_f32 v140, v140, v47
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v47, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v47
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v47, v142, v47
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v47
        v_mul_f32 v47, v141, v63
        v_cvt_f16_f32 v140, v47
        v_cvt_f32_f16 v47, v140
        v_mul_f32 v48, v184, v48
        v_mul_f32 v48, v137, v48
        v_mul_f32 v64, v200, v64
        v_mul_f32 v64, v137, v64
        v_mul_f32 v140, v48, v48
        v_mul_f32 v140, v140, v48
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v48, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v48
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v48, v142, v48
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v48
        v_mul_f32 v48, v141, v64
        v_cvt_f16_f32 v140, v48
        v_cvt_f32_f16 v48, v140
        v_mul_f32 v49, v185, v49
        v_mul_f32 v49, v137, v49
        v_mul_f32 v65, v201, v65
        v_mul_f32 v65, v137, v65
        v_mul_f32 v140, v49, v49
        v_mul_f32 v140, v140, v49
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v49, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v49
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v49, v142, v49
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v49
        v_mul_f32 v49, v141, v65
        v_cvt_f16_f32 v140, v49
        v_cvt_f32_f16 v49, v140
        v_mul_f32 v50, v186, v50
        v_mul_f32 v50, v137, v50
        v_mul_f32 v66, v202, v66
        v_mul_f32 v66, v137, v66
        v_mul_f32 v140, v50, v50
        v_mul_f32 v140, v140, v50
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v50, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v50
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v50, v142, v50
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v50
        v_mul_f32 v50, v141, v66
        v_cvt_f16_f32 v140, v50
        v_cvt_f32_f16 v50, v140
        v_mul_f32 v51, v187, v51
        v_mul_f32 v51, v137, v51
        v_mul_f32 v67, v203, v67
        v_mul_f32 v67, v137, v67
        v_mul_f32 v140, v51, v51
        v_mul_f32 v140, v140, v51
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v51, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v51
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v51, v142, v51
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v51
        v_mul_f32 v51, v141, v67
        v_cvt_f16_f32 v140, v51
        v_cvt_f32_f16 v51, v140
        v_mul_f32 v52, v188, v52
        v_mul_f32 v52, v137, v52
        v_mul_f32 v68, v204, v68
        v_mul_f32 v68, v137, v68
        v_mul_f32 v140, v52, v52
        v_mul_f32 v140, v140, v52
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v52, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v52
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v52, v142, v52
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v52
        v_mul_f32 v52, v141, v68
        v_cvt_f16_f32 v140, v52
        v_cvt_f32_f16 v52, v140
        v_mul_f32 v53, v189, v53
        v_mul_f32 v53, v137, v53
        v_mul_f32 v69, v205, v69
        v_mul_f32 v69, v137, v69
        v_mul_f32 v140, v53, v53
        v_mul_f32 v140, v140, v53
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v53, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v53
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v53, v142, v53
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v53
        v_mul_f32 v53, v141, v69
        v_cvt_f16_f32 v140, v53
        v_cvt_f32_f16 v53, v140
        v_mul_f32 v54, v190, v54
        v_mul_f32 v54, v137, v54
        v_mul_f32 v70, v206, v70
        v_mul_f32 v70, v137, v70
        v_mul_f32 v140, v54, v54
        v_mul_f32 v140, v140, v54
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v54, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v54
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v54, v142, v54
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v54
        v_mul_f32 v54, v141, v70
        v_cvt_f16_f32 v140, v54
        v_cvt_f32_f16 v54, v140
        v_mul_f32 v55, v191, v55
        v_mul_f32 v55, v137, v55
        v_mul_f32 v71, v207, v71
        v_mul_f32 v71, v137, v71
        v_mul_f32 v140, v55, v55
        v_mul_f32 v140, v140, v55
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v55, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v55
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v55, v142, v55
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v55
        v_mul_f32 v55, v141, v71
        v_cvt_f16_f32 v140, v55
        v_cvt_f32_f16 v55, v140
        v_mul_f32 v72, v176, v72
        v_mul_f32 v72, v138, v72
        v_mul_f32 v88, v192, v88
        v_mul_f32 v88, v138, v88
        v_mul_f32 v140, v72, v72
        v_mul_f32 v140, v140, v72
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v72, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v72
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v72, v142, v72
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v72
        v_mul_f32 v72, v141, v88
        v_cvt_f16_f32 v140, v72
        v_cvt_f32_f16 v72, v140
        v_mul_f32 v73, v177, v73
        v_mul_f32 v73, v138, v73
        v_mul_f32 v89, v193, v89
        v_mul_f32 v89, v138, v89
        v_mul_f32 v140, v73, v73
        v_mul_f32 v140, v140, v73
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v73, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v73
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v73, v142, v73
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v73
        v_mul_f32 v73, v141, v89
        v_cvt_f16_f32 v140, v73
        v_cvt_f32_f16 v73, v140
        v_mul_f32 v74, v178, v74
        v_mul_f32 v74, v138, v74
        v_mul_f32 v90, v194, v90
        v_mul_f32 v90, v138, v90
        v_mul_f32 v140, v74, v74
        v_mul_f32 v140, v140, v74
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v74, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v74
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v74, v142, v74
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v74
        v_mul_f32 v74, v141, v90
        v_cvt_f16_f32 v140, v74
        v_cvt_f32_f16 v74, v140
        v_mul_f32 v75, v179, v75
        v_mul_f32 v75, v138, v75
        v_mul_f32 v91, v195, v91
        v_mul_f32 v91, v138, v91
        v_mul_f32 v140, v75, v75
        v_mul_f32 v140, v140, v75
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v75, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v75
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v75, v142, v75
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v75
        v_mul_f32 v75, v141, v91
        v_cvt_f16_f32 v140, v75
        v_cvt_f32_f16 v75, v140
        v_mul_f32 v76, v180, v76
        v_mul_f32 v76, v138, v76
        v_mul_f32 v92, v196, v92
        v_mul_f32 v92, v138, v92
        v_mul_f32 v140, v76, v76
        v_mul_f32 v140, v140, v76
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v76, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v76
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v76, v142, v76
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v76
        v_mul_f32 v76, v141, v92
        v_cvt_f16_f32 v140, v76
        v_cvt_f32_f16 v76, v140
        v_mul_f32 v77, v181, v77
        v_mul_f32 v77, v138, v77
        v_mul_f32 v93, v197, v93
        v_mul_f32 v93, v138, v93
        v_mul_f32 v140, v77, v77
        v_mul_f32 v140, v140, v77
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v77, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v77
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v77, v142, v77
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v77
        v_mul_f32 v77, v141, v93
        v_cvt_f16_f32 v140, v77
        v_cvt_f32_f16 v77, v140
        v_mul_f32 v78, v182, v78
        v_mul_f32 v78, v138, v78
        v_mul_f32 v94, v198, v94
        v_mul_f32 v94, v138, v94
        v_mul_f32 v140, v78, v78
        v_mul_f32 v140, v140, v78
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v78, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v78
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v78, v142, v78
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v78
        v_mul_f32 v78, v141, v94
        v_cvt_f16_f32 v140, v78
        v_cvt_f32_f16 v78, v140
        v_mul_f32 v79, v183, v79
        v_mul_f32 v79, v138, v79
        v_mul_f32 v95, v199, v95
        v_mul_f32 v95, v138, v95
        v_mul_f32 v140, v79, v79
        v_mul_f32 v140, v140, v79
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v79, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v79
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v79, v142, v79
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v79
        v_mul_f32 v79, v141, v95
        v_cvt_f16_f32 v140, v79
        v_cvt_f32_f16 v79, v140
        v_mul_f32 v80, v184, v80
        v_mul_f32 v80, v138, v80
        v_mul_f32 v96, v200, v96
        v_mul_f32 v96, v138, v96
        v_mul_f32 v140, v80, v80
        v_mul_f32 v140, v140, v80
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v80, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v80
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v80, v142, v80
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v80
        v_mul_f32 v80, v141, v96
        v_cvt_f16_f32 v140, v80
        v_cvt_f32_f16 v80, v140
        v_mul_f32 v81, v185, v81
        v_mul_f32 v81, v138, v81
        v_mul_f32 v97, v201, v97
        v_mul_f32 v97, v138, v97
        v_mul_f32 v140, v81, v81
        v_mul_f32 v140, v140, v81
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v81, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v81
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v81, v142, v81
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v81
        v_mul_f32 v81, v141, v97
        v_cvt_f16_f32 v140, v81
        v_cvt_f32_f16 v81, v140
        v_mul_f32 v82, v186, v82
        v_mul_f32 v82, v138, v82
        v_mul_f32 v98, v202, v98
        v_mul_f32 v98, v138, v98
        v_mul_f32 v140, v82, v82
        v_mul_f32 v140, v140, v82
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v82, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v82
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v82, v142, v82
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v82
        v_mul_f32 v82, v141, v98
        v_cvt_f16_f32 v140, v82
        v_cvt_f32_f16 v82, v140
        v_mul_f32 v83, v187, v83
        v_mul_f32 v83, v138, v83
        v_mul_f32 v99, v203, v99
        v_mul_f32 v99, v138, v99
        v_mul_f32 v140, v83, v83
        v_mul_f32 v140, v140, v83
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v83, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v83
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v83, v142, v83
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v83
        v_mul_f32 v83, v141, v99
        v_cvt_f16_f32 v140, v83
        v_cvt_f32_f16 v83, v140
        v_mul_f32 v84, v188, v84
        v_mul_f32 v84, v138, v84
        v_mul_f32 v100, v204, v100
        v_mul_f32 v100, v138, v100
        v_mul_f32 v140, v84, v84
        v_mul_f32 v140, v140, v84
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v84, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v84
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v84, v142, v84
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v84
        v_mul_f32 v84, v141, v100
        v_cvt_f16_f32 v140, v84
        v_cvt_f32_f16 v84, v140
        v_mul_f32 v85, v189, v85
        v_mul_f32 v85, v138, v85
        v_mul_f32 v101, v205, v101
        v_mul_f32 v101, v138, v101
        v_mul_f32 v140, v85, v85
        v_mul_f32 v140, v140, v85
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v85, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v85
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v85, v142, v85
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v85
        v_mul_f32 v85, v141, v101
        v_cvt_f16_f32 v140, v85
        v_cvt_f32_f16 v85, v140
        v_mul_f32 v86, v190, v86
        v_mul_f32 v86, v138, v86
        v_mul_f32 v102, v206, v102
        v_mul_f32 v102, v138, v102
        v_mul_f32 v140, v86, v86
        v_mul_f32 v140, v140, v86
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v86, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v86
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v86, v142, v86
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v86
        v_mul_f32 v86, v141, v102
        v_cvt_f16_f32 v140, v86
        v_cvt_f32_f16 v86, v140
        v_mul_f32 v87, v191, v87
        v_mul_f32 v87, v138, v87
        v_mul_f32 v103, v207, v103
        v_mul_f32 v103, v138, v103
        v_mul_f32 v140, v87, v87
        v_mul_f32 v140, v140, v87
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v87, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v87
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v87, v142, v87
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v87
        v_mul_f32 v87, v141, v103
        v_cvt_f16_f32 v140, v87
        v_cvt_f32_f16 v87, v140
        v_mul_f32 v104, v176, v104
        v_mul_f32 v104, v139, v104
        v_mul_f32 v120, v192, v120
        v_mul_f32 v120, v139, v120
        v_mul_f32 v140, v104, v104
        v_mul_f32 v140, v140, v104
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v104, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v104
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v104, v142, v104
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v104
        v_mul_f32 v104, v141, v120
        v_cvt_f16_f32 v140, v104
        v_cvt_f32_f16 v104, v140
        v_mul_f32 v105, v177, v105
        v_mul_f32 v105, v139, v105
        v_mul_f32 v121, v193, v121
        v_mul_f32 v121, v139, v121
        v_mul_f32 v140, v105, v105
        v_mul_f32 v140, v140, v105
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v105, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v105
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v105, v142, v105
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v105
        v_mul_f32 v105, v141, v121
        v_cvt_f16_f32 v140, v105
        v_cvt_f32_f16 v105, v140
        v_mul_f32 v106, v178, v106
        v_mul_f32 v106, v139, v106
        v_mul_f32 v122, v194, v122
        v_mul_f32 v122, v139, v122
        v_mul_f32 v140, v106, v106
        v_mul_f32 v140, v140, v106
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v106, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v106
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v106, v142, v106
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v106
        v_mul_f32 v106, v141, v122
        v_cvt_f16_f32 v140, v106
        v_cvt_f32_f16 v106, v140
        v_mul_f32 v107, v179, v107
        v_mul_f32 v107, v139, v107
        v_mul_f32 v123, v195, v123
        v_mul_f32 v123, v139, v123
        v_mul_f32 v140, v107, v107
        v_mul_f32 v140, v140, v107
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v107, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v107
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v107, v142, v107
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v107
        v_mul_f32 v107, v141, v123
        v_cvt_f16_f32 v140, v107
        v_cvt_f32_f16 v107, v140
        v_mul_f32 v108, v180, v108
        v_mul_f32 v108, v139, v108
        v_mul_f32 v124, v196, v124
        v_mul_f32 v124, v139, v124
        v_mul_f32 v140, v108, v108
        v_mul_f32 v140, v140, v108
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v108, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v108
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v108, v142, v108
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v108
        v_mul_f32 v108, v141, v124
        v_cvt_f16_f32 v140, v108
        v_cvt_f32_f16 v108, v140
        v_mul_f32 v109, v181, v109
        v_mul_f32 v109, v139, v109
        v_mul_f32 v125, v197, v125
        v_mul_f32 v125, v139, v125
        v_mul_f32 v140, v109, v109
        v_mul_f32 v140, v140, v109
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v109, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v109
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v109, v142, v109
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v109
        v_mul_f32 v109, v141, v125
        v_cvt_f16_f32 v140, v109
        v_cvt_f32_f16 v109, v140
        v_mul_f32 v110, v182, v110
        v_mul_f32 v110, v139, v110
        v_mul_f32 v126, v198, v126
        v_mul_f32 v126, v139, v126
        v_mul_f32 v140, v110, v110
        v_mul_f32 v140, v140, v110
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v110, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v110
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v110, v142, v110
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v110
        v_mul_f32 v110, v141, v126
        v_cvt_f16_f32 v140, v110
        v_cvt_f32_f16 v110, v140
        v_mul_f32 v111, v183, v111
        v_mul_f32 v111, v139, v111
        v_mul_f32 v127, v199, v127
        v_mul_f32 v127, v139, v127
        v_mul_f32 v140, v111, v111
        v_mul_f32 v140, v140, v111
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v111, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v111
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v111, v142, v111
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v111
        v_mul_f32 v111, v141, v127
        v_cvt_f16_f32 v140, v111
        v_cvt_f32_f16 v111, v140
        v_mul_f32 v112, v184, v112
        v_mul_f32 v112, v139, v112
        v_mul_f32 v128, v200, v128
        v_mul_f32 v128, v139, v128
        v_mul_f32 v140, v112, v112
        v_mul_f32 v140, v140, v112
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v112, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v112
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v112, v142, v112
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v112
        v_mul_f32 v112, v141, v128
        v_cvt_f16_f32 v140, v112
        v_cvt_f32_f16 v112, v140
        v_mul_f32 v113, v185, v113
        v_mul_f32 v113, v139, v113
        v_mul_f32 v129, v201, v129
        v_mul_f32 v129, v139, v129
        v_mul_f32 v140, v113, v113
        v_mul_f32 v140, v140, v113
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v113, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v113
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v113, v142, v113
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v113
        v_mul_f32 v113, v141, v129
        v_cvt_f16_f32 v140, v113
        v_cvt_f32_f16 v113, v140
        v_mul_f32 v114, v186, v114
        v_mul_f32 v114, v139, v114
        v_mul_f32 v130, v202, v130
        v_mul_f32 v130, v139, v130
        v_mul_f32 v140, v114, v114
        v_mul_f32 v140, v140, v114
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v114, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v114
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v114, v142, v114
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v114
        v_mul_f32 v114, v141, v130
        v_cvt_f16_f32 v140, v114
        v_cvt_f32_f16 v114, v140
        v_mul_f32 v115, v187, v115
        v_mul_f32 v115, v139, v115
        v_mul_f32 v131, v203, v131
        v_mul_f32 v131, v139, v131
        v_mul_f32 v140, v115, v115
        v_mul_f32 v140, v140, v115
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v115, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v115
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v115, v142, v115
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v115
        v_mul_f32 v115, v141, v131
        v_cvt_f16_f32 v140, v115
        v_cvt_f32_f16 v115, v140
        v_mul_f32 v116, v188, v116
        v_mul_f32 v116, v139, v116
        v_mul_f32 v132, v204, v132
        v_mul_f32 v132, v139, v132
        v_mul_f32 v140, v116, v116
        v_mul_f32 v140, v140, v116
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v116, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v116
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v116, v142, v116
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v116
        v_mul_f32 v116, v141, v132
        v_cvt_f16_f32 v140, v116
        v_cvt_f32_f16 v116, v140
        v_mul_f32 v117, v189, v117
        v_mul_f32 v117, v139, v117
        v_mul_f32 v133, v205, v133
        v_mul_f32 v133, v139, v133
        v_mul_f32 v140, v117, v117
        v_mul_f32 v140, v140, v117
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v117, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v117
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v117, v142, v117
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v117
        v_mul_f32 v117, v141, v133
        v_cvt_f16_f32 v140, v117
        v_cvt_f32_f16 v117, v140
        v_mul_f32 v118, v190, v118
        v_mul_f32 v118, v139, v118
        v_mul_f32 v134, v206, v134
        v_mul_f32 v134, v139, v134
        v_mul_f32 v140, v118, v118
        v_mul_f32 v140, v140, v118
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v118, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v118
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v118, v142, v118
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v118
        v_mul_f32 v118, v141, v134
        v_cvt_f16_f32 v140, v118
        v_cvt_f32_f16 v118, v140
        v_mul_f32 v119, v191, v119
        v_mul_f32 v119, v139, v119
        v_mul_f32 v135, v207, v135
        v_mul_f32 v135, v139, v135
        v_mul_f32 v140, v119, v119
        v_mul_f32 v140, v140, v119
        v_mul_f32 v140, 0x3d372713, v140
        v_add_f32 v140, v119, v140
        v_mul_f32 v140, 0x3f4c422a, v140
        v_mul_f32 v141, 0xc038aa3b, v140
        v_exp_f32 v141, v141
        v_add_f32 v142, 1.0, v141
        v_div_scale_f32 v143, null, v142, v142, v119
        v_rcp_f32 v144, v143
        v_xor_b32 v143, 0x80000000, v143
        v_fma_f32 v145, v143, v144, 1.0
        v_fmac_f32 v144, v145, v144
        v_div_scale_f32 v145, vcc_lo, v119, v142, v119
        v_mul_f32 v146, v145, v144
        v_fma_f32 v147, v143, v146, v145
        v_fmac_f32 v146, v147, v144
        v_fmac_f32 v145, v143, v146
        s_wait_alu 0xfffd
        v_div_fmas_f32 v143, v145, v144, v146
        v_div_fixup_f32 v141, v143, v142, v119
        v_mul_f32 v119, v141, v135
        v_cvt_f16_f32 v140, v119
        v_cvt_f32_f16 v119, v140
.Lgated:
        // each token's largest magnitude over the wave's 32 features, then the maxima
        s_mov_b32 s62, 0x76543210
        s_mov_b32 s63, 0xfedcba98
        v_mov_b32 v216, 0
        v_maximum_f32 v216, |v8|, v216
        v_maximum_f32 v216, |v9|, v216
        v_maximum_f32 v216, |v10|, v216
        v_maximum_f32 v216, |v11|, v216
        v_maximum_f32 v216, |v12|, v216
        v_maximum_f32 v216, |v13|, v216
        v_maximum_f32 v216, |v14|, v216
        v_maximum_f32 v216, |v15|, v216
        v_maximum_f32 v216, |v16|, v216
        v_maximum_f32 v216, |v17|, v216
        v_maximum_f32 v216, |v18|, v216
        v_maximum_f32 v216, |v19|, v216
        v_maximum_f32 v216, |v20|, v216
        v_maximum_f32 v216, |v21|, v216
        v_maximum_f32 v216, |v22|, v216
        v_maximum_f32 v216, |v23|, v216
        v_permlanex16_b32 v136, v216, s62, s63
        v_maximum_f32 v136, v136, v216
        v_mov_b32 v216, 0
        v_maximum_f32 v216, |v40|, v216
        v_maximum_f32 v216, |v41|, v216
        v_maximum_f32 v216, |v42|, v216
        v_maximum_f32 v216, |v43|, v216
        v_maximum_f32 v216, |v44|, v216
        v_maximum_f32 v216, |v45|, v216
        v_maximum_f32 v216, |v46|, v216
        v_maximum_f32 v216, |v47|, v216
        v_maximum_f32 v216, |v48|, v216
        v_maximum_f32 v216, |v49|, v216
        v_maximum_f32 v216, |v50|, v216
        v_maximum_f32 v216, |v51|, v216
        v_maximum_f32 v216, |v52|, v216
        v_maximum_f32 v216, |v53|, v216
        v_maximum_f32 v216, |v54|, v216
        v_maximum_f32 v216, |v55|, v216
        v_permlanex16_b32 v137, v216, s62, s63
        v_maximum_f32 v137, v137, v216
        v_mov_b32 v216, 0
        v_maximum_f32 v216, |v72|, v216
        v_maximum_f32 v216, |v73|, v216
        v_maximum_f32 v216, |v74|, v216
        v_maximum_f32 v216, |v75|, v216
        v_maximum_f32 v216, |v76|, v216
        v_maximum_f32 v216, |v77|, v216
        v_maximum_f32 v216, |v78|, v216
        v_maximum_f32 v216, |v79|, v216
        v_maximum_f32 v216, |v80|, v216
        v_maximum_f32 v216, |v81|, v216
        v_maximum_f32 v216, |v82|, v216
        v_maximum_f32 v216, |v83|, v216
        v_maximum_f32 v216, |v84|, v216
        v_maximum_f32 v216, |v85|, v216
        v_maximum_f32 v216, |v86|, v216
        v_maximum_f32 v216, |v87|, v216
        v_permlanex16_b32 v138, v216, s62, s63
        v_maximum_f32 v138, v138, v216
        v_mov_b32 v216, 0
        v_maximum_f32 v216, |v104|, v216
        v_maximum_f32 v216, |v105|, v216
        v_maximum_f32 v216, |v106|, v216
        v_maximum_f32 v216, |v107|, v216
        v_maximum_f32 v216, |v108|, v216
        v_maximum_f32 v216, |v109|, v216
        v_maximum_f32 v216, |v110|, v216
        v_maximum_f32 v216, |v111|, v216
        v_maximum_f32 v216, |v112|, v216
        v_maximum_f32 v216, |v113|, v216
        v_maximum_f32 v216, |v114|, v216
        v_maximum_f32 v216, |v115|, v216
        v_maximum_f32 v216, |v116|, v216
        v_maximum_f32 v216, |v117|, v216
        v_maximum_f32 v216, |v118|, v216
        v_maximum_f32 v216, |v119|, v216
        v_permlanex16_b32 v139, v216, s62, s63
        v_maximum_f32 v139, v139, v216
        v_cmp_gt_u32_e32 vcc_lo, 16, v1
        s_and_saveexec_b32 s39, vcc_lo
        global_atomic_max_u32 v215, v136, s[54:55] offset:0
        global_atomic_max_u32 v215, v137, s[54:55] offset:64
        global_atomic_max_u32 v215, v138, s[54:55] offset:128
        global_atomic_max_u32 v215, v139, s[54:55] offset:192
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        // the wide tile: token tile T, feature tile f at (T * features / 16 + f) * 512
        s_lshl_b32 s41, s15, 4
        s_lshl_b32 s42, s29, 2
        s_wait_alu 0xfffe
        s_add_u32 s41, s41, s42
        s_wait_alu 0xfffe
        s_mul_i32 s41, s41, s11
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 5
        s_lshl_b32 s42, s60, 5
        s_wait_alu 0xfffe
        s_add_u32 s41, s41, s42
        s_lshl_b32 s42, s28, 10
        s_wait_alu 0xfffe
        s_add_u32 s41, s41, s42
        s_lshl_b32 s44, s11, 5
        v_lshlrev_b32 v217, 4, v1
        s_wait_alu 0xfffe
        v_add_u32 v217, s41, v217
        v_cvt_f16_f32 v148, v8
        v_cvt_f16_f32 v149, v9
        v_pack_b32_f16 v150, v148, v149
        v_cvt_f16_f32 v148, v10
        v_cvt_f16_f32 v149, v11
        v_pack_b32_f16 v151, v148, v149
        v_cvt_f16_f32 v148, v12
        v_cvt_f16_f32 v149, v13
        v_pack_b32_f16 v152, v148, v149
        v_cvt_f16_f32 v148, v14
        v_cvt_f16_f32 v149, v15
        v_pack_b32_f16 v153, v148, v149
        global_store_dwordx4 v217, v[150:153], s[4:5] offset:0
        v_cvt_f16_f32 v148, v16
        v_cvt_f16_f32 v149, v17
        v_pack_b32_f16 v150, v148, v149
        v_cvt_f16_f32 v148, v18
        v_cvt_f16_f32 v149, v19
        v_pack_b32_f16 v151, v148, v149
        v_cvt_f16_f32 v148, v20
        v_cvt_f16_f32 v149, v21
        v_pack_b32_f16 v152, v148, v149
        v_cvt_f16_f32 v148, v22
        v_cvt_f16_f32 v149, v23
        v_pack_b32_f16 v153, v148, v149
        global_store_dwordx4 v217, v[150:153], s[4:5] offset:512
        v_add_u32 v217, s44, v217
        v_cvt_f16_f32 v148, v40
        v_cvt_f16_f32 v149, v41
        v_pack_b32_f16 v150, v148, v149
        v_cvt_f16_f32 v148, v42
        v_cvt_f16_f32 v149, v43
        v_pack_b32_f16 v151, v148, v149
        v_cvt_f16_f32 v148, v44
        v_cvt_f16_f32 v149, v45
        v_pack_b32_f16 v152, v148, v149
        v_cvt_f16_f32 v148, v46
        v_cvt_f16_f32 v149, v47
        v_pack_b32_f16 v153, v148, v149
        global_store_dwordx4 v217, v[150:153], s[4:5] offset:0
        v_cvt_f16_f32 v148, v48
        v_cvt_f16_f32 v149, v49
        v_pack_b32_f16 v150, v148, v149
        v_cvt_f16_f32 v148, v50
        v_cvt_f16_f32 v149, v51
        v_pack_b32_f16 v151, v148, v149
        v_cvt_f16_f32 v148, v52
        v_cvt_f16_f32 v149, v53
        v_pack_b32_f16 v152, v148, v149
        v_cvt_f16_f32 v148, v54
        v_cvt_f16_f32 v149, v55
        v_pack_b32_f16 v153, v148, v149
        global_store_dwordx4 v217, v[150:153], s[4:5] offset:512
        v_add_u32 v217, s44, v217
        v_cvt_f16_f32 v148, v72
        v_cvt_f16_f32 v149, v73
        v_pack_b32_f16 v150, v148, v149
        v_cvt_f16_f32 v148, v74
        v_cvt_f16_f32 v149, v75
        v_pack_b32_f16 v151, v148, v149
        v_cvt_f16_f32 v148, v76
        v_cvt_f16_f32 v149, v77
        v_pack_b32_f16 v152, v148, v149
        v_cvt_f16_f32 v148, v78
        v_cvt_f16_f32 v149, v79
        v_pack_b32_f16 v153, v148, v149
        global_store_dwordx4 v217, v[150:153], s[4:5] offset:0
        v_cvt_f16_f32 v148, v80
        v_cvt_f16_f32 v149, v81
        v_pack_b32_f16 v150, v148, v149
        v_cvt_f16_f32 v148, v82
        v_cvt_f16_f32 v149, v83
        v_pack_b32_f16 v151, v148, v149
        v_cvt_f16_f32 v148, v84
        v_cvt_f16_f32 v149, v85
        v_pack_b32_f16 v152, v148, v149
        v_cvt_f16_f32 v148, v86
        v_cvt_f16_f32 v149, v87
        v_pack_b32_f16 v153, v148, v149
        global_store_dwordx4 v217, v[150:153], s[4:5] offset:512
        v_add_u32 v217, s44, v217
        v_cvt_f16_f32 v148, v104
        v_cvt_f16_f32 v149, v105
        v_pack_b32_f16 v150, v148, v149
        v_cvt_f16_f32 v148, v106
        v_cvt_f16_f32 v149, v107
        v_pack_b32_f16 v151, v148, v149
        v_cvt_f16_f32 v148, v108
        v_cvt_f16_f32 v149, v109
        v_pack_b32_f16 v152, v148, v149
        v_cvt_f16_f32 v148, v110
        v_cvt_f16_f32 v149, v111
        v_pack_b32_f16 v153, v148, v149
        global_store_dwordx4 v217, v[150:153], s[4:5] offset:0
        v_cvt_f16_f32 v148, v112
        v_cvt_f16_f32 v149, v113
        v_pack_b32_f16 v150, v148, v149
        v_cvt_f16_f32 v148, v114
        v_cvt_f16_f32 v149, v115
        v_pack_b32_f16 v151, v148, v149
        v_cvt_f16_f32 v148, v116
        v_cvt_f16_f32 v149, v117
        v_pack_b32_f16 v152, v148, v149
        v_cvt_f16_f32 v148, v118
        v_cvt_f16_f32 v149, v119
        v_pack_b32_f16 v153, v148, v149
        global_store_dwordx4 v217, v[150:153], s[4:5] offset:512
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
        // **Mode 1: the rows' reference exponents.** Thread t scans the steps t % 2, t % 2 + 2,
        // ... of row t / 2 (the last step again for an odd count), the pair meets through the
        // segment, and the even thread writes max(e_max - 6, 1).
.Lreference:
        v_mov_b32 v11, 0
        v_mov_b32 v12, v6
        s_add_u32 s39, s10, 1
        s_lshr_b32 s39, s39, 1
        s_add_i32 s24, s10, -1
        s_mov_b32 s21, 0
.Lscan:
        s_wait_alu 0xfffe
        v_min_u32 v13, s24, v12
        v_mad_u32_u24 v13, v13, s26, v7
        global_load_dwordx2 v[14:15], v13, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_bfe_u32 v16, v14, 0, 8
        v_bfe_u32 v17, v14, 8, 8
        v_bfe_u32 v18, v14, 16, 8
        v_lshrrev_b32 v19, 24, v14
        v_max3_u32 v11, v16, v17, v11
        v_max3_u32 v11, v18, v19, v11
        v_bfe_u32 v16, v15, 0, 8
        v_bfe_u32 v17, v15, 8, 8
        v_bfe_u32 v18, v15, 16, 8
        v_lshrrev_b32 v19, 24, v15
        v_max3_u32 v11, v16, v17, v11
        v_max3_u32 v11, v18, v19, v11
        v_add_u32 v12, 2, v12
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s39
        s_cbranch_scc1 .Lscan
        v_lshlrev_b32 v13, 2, v0
        ds_store_b32 v13, v11
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_lshlrev_b32 v13, 3, v5
        ds_load_b64 v[14:15], v13
        s_wait_dscnt 0x0
        v_max_u32 v14, v15, v14
        v_subrev_nc_u32 v14, 6, v14
        v_max_i32 v14, 1, v14
        v_cmp_eq_u32_e32 vcc_lo, 0, v6
        s_and_saveexec_b32 s39, vcc_lo
        global_store_byte v9, v14, s[36:37]
        s_mov_b32 exec_lo, s39
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
