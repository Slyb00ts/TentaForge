// =============================================================================
// File: mxfp4_w4a8_r112_t256_gfx1201_v1.s
// Description: gfx1201 MXFP4 prompt product with eight-bit float activations on v_wmma_f32_16x16x16_fp8_fp8 over a plane too narrow to fill the card with 128-row workgroups (Gemma 4 31B's 5,376-row planes): eight waves multiply 112 rows by 256 tokens, each wave 32 tokens by the seven row tiles; the 128-row product's staging, fold table, fragments and contraction order, so a row answers its bits.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mxfp4_w4a8_r112_t256_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dwordx2 s[30:31], s[0:1], 0x38
        s_load_dwordx2 s[36:37], s[0:1], 0x40
        s_load_dword s25, s[0:1], 0x78
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        v_readfirstlane_b32 s28, v2
        // the workgroup: its row group s16 (first row s17) and its token tile s15 (first token s19)
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 112
        s_lshl_b32 s19, s15, 8
        // A shift of zero is row-major and anything else is a group stride with an offset
        // inside it, exactly as for the other resident products.
        s_mul_i32 s18, s10, 136
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 136, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        // the staging row t / 2 (past the workgroup's rows, the row sixteen before it) and half t % 2
        v_lshrrev_b32 v5, 1, v0
        v_subrev_nc_u32 v11, 16, v5
        v_cmp_gt_u32_e32 vcc_lo, 112, v5
        v_cndmask_b32_e32 v5, v11, v5, vcc_lo
        v_and_b32 v6, 1, v0
        v_add_u32 v9, s17, v5
        v_lshrrev_b32 v10, s25, v9
        v_mul_lo_u32 v7, s18, v10
        v_and_b32 v10, s27, v9
        v_mul_u32_u24 v10, 136, v10
        v_add_u32 v7, v10, v7
        // the row's reference exponent less 25: the table's index is e - r + 25
        global_load_ubyte v10, v9, s[36:37]
        v_lshlrev_b32 v11, 6, v6
        v_add3_u32 v202, v7, v11, 8
        // step zero's scales and the codes of this thread's half for its four slabs
        global_load_dwordx2 v[180:181], v7, s[6:7]
        global_load_dwordx4 v[164:167], v202, s[6:7] offset:0
        global_load_dwordx4 v[168:171], v202, s[6:7] offset:16
        global_load_dwordx4 v[172:175], v202, s[6:7] offset:32
        global_load_dwordx4 v[176:179], v202, s[6:7] offset:48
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
        ds_store_b64 v11, v[19:20] offset:14336
        s_mov_b32 exec_lo, s39
        // the wave's activation tiles: sixteen-token tiles 16 * s15 + 2 w and the next, steps * 16 tiles of 256 B
        s_lshl_b32 s20, s10, 12
        s_lshl_b32 s39, s15, 4
        s_lshl_b32 s40, s28, 1
        s_add_u32 s39, s39, s40
        s_mul_i32 s39, s39, s20
        s_add_u32 s40, s8, s39
        s_addc_u32 s41, s9, 0
        s_add_u32 s42, s40, s20
        s_addc_u32 s43, s41, 0
        v_lshlrev_b32 v201, 3, v1
        v_mov_b32 v200, v201
        // the staging store: row tile r / 16, lane (t % 2) * 16 + r % 16
        v_lshrrev_b32 v11, 4, v5
        v_lshlrev_b32 v11, 10, v11
        v_and_b32 v12, 15, v5
        v_lshl_or_b32 v12, v6, 4, v12
        v_lshl_add_u32 v199, v12, 3, v11
        s_mov_b32 s22, 0x07070707
        s_mov_b32 s23, 0x80808080
        s_add_i32 s24, s10, -1
        s_wait_loadcnt 0x5
        v_subrev_nc_u32 v198, 25, v10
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
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_mov_b32 s21, 0
.Lstep:
        // slab 0: the wave's activation fragments
        global_load_dwordx2 v[120:121], v201, s[40:41] offset:0
        global_load_dwordx2 v[122:123], v201, s[40:41] offset:256
        global_load_dwordx2 v[124:125], v201, s[40:41] offset:512
        global_load_dwordx2 v[126:127], v201, s[40:41] offset:768
        global_load_dwordx2 v[128:129], v201, s[42:43] offset:0
        global_load_dwordx2 v[130:131], v201, s[42:43] offset:256
        global_load_dwordx2 v[132:133], v201, s[42:43] offset:512
        global_load_dwordx2 v[134:135], v201, s[42:43] offset:768
        v_add_u32 v201, 1024, v201
        s_wait_loadcnt 0x8
        // the two 32-blocks' tables at e - r
        v_bfe_u32 v194, v180, 0, 8
        v_sub_nc_u32 v194, v194, v198
        v_med3_i32 v194, v194, 0, 31
        v_lshlrev_b32 v194, 3, v194
        ds_load_b64 v[182:183], v194 offset:14336
        v_bfe_u32 v195, v180, 8, 8
        v_sub_nc_u32 v195, v195, v198
        v_med3_i32 v195, v195, 0, 31
        v_lshlrev_b32 v195, 3, v195
        ds_load_b64 v[184:185], v195 offset:14336
        s_wait_dscnt 0x0
        // four groups: elements 0..3 the low nibbles, 4..7 the high ones
        v_and_b32 v194, s22, v164
        v_lshrrev_b32 v195, 4, v164
        v_and_b32 v195, s22, v195
        v_perm_b32 v186, v183, v182, v194
        v_perm_b32 v187, v183, v182, v195
        v_lshlrev_b32 v196, 4, v164
        v_and_or_b32 v186, v196, s23, v186
        v_and_or_b32 v187, v164, s23, v187
        ds_store_b64 v199, v[186:187] offset:0
        v_and_b32 v194, s22, v165
        v_lshrrev_b32 v195, 4, v165
        v_and_b32 v195, s22, v195
        v_perm_b32 v188, v183, v182, v194
        v_perm_b32 v189, v183, v182, v195
        v_lshlrev_b32 v196, 4, v165
        v_and_or_b32 v188, v196, s23, v188
        v_and_or_b32 v189, v165, s23, v189
        ds_store_b64 v199, v[188:189] offset:256
        v_and_b32 v194, s22, v166
        v_lshrrev_b32 v195, 4, v166
        v_and_b32 v195, s22, v195
        v_perm_b32 v190, v185, v184, v194
        v_perm_b32 v191, v185, v184, v195
        v_lshlrev_b32 v196, 4, v166
        v_and_or_b32 v190, v196, s23, v190
        v_and_or_b32 v191, v166, s23, v191
        ds_store_b64 v199, v[190:191] offset:512
        v_and_b32 v194, s22, v167
        v_lshrrev_b32 v195, 4, v167
        v_and_b32 v195, s22, v195
        v_perm_b32 v192, v185, v184, v194
        v_perm_b32 v193, v185, v184, v195
        v_lshlrev_b32 v196, 4, v167
        v_and_or_b32 v192, v196, s23, v192
        v_and_or_b32 v193, v167, s23, v193
        ds_store_b64 v199, v[192:193] offset:768
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        ds_load_b64 v[136:137], v200 offset:0
        ds_load_b64 v[138:139], v200 offset:1024
        ds_load_b64 v[140:141], v200 offset:2048
        ds_load_b64 v[142:143], v200 offset:3072
        ds_load_b64 v[144:145], v200 offset:4096
        ds_load_b64 v[146:147], v200 offset:5120
        ds_load_b64 v[148:149], v200 offset:6144
        ds_load_b64 v[150:151], v200 offset:256
        ds_load_b64 v[152:153], v200 offset:1280
        ds_load_b64 v[154:155], v200 offset:2304
        ds_load_b64 v[156:157], v200 offset:3328
        ds_load_b64 v[158:159], v200 offset:4352
        ds_load_b64 v[160:161], v200 offset:5376
        ds_load_b64 v[162:163], v200 offset:6400
        s_wait_dscnt 0x7
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[136:137], v[120:121], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[138:139], v[120:121], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[140:141], v[120:121], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[142:143], v[120:121], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[144:145], v[120:121], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[146:147], v[120:121], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[148:149], v[120:121], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[136:137], v[128:129], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[138:139], v[128:129], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[140:141], v[128:129], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[142:143], v[128:129], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[144:145], v[128:129], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[146:147], v[128:129], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[148:149], v[128:129], v[112:119]
        ds_load_b64 v[136:137], v200 offset:512
        ds_load_b64 v[138:139], v200 offset:1536
        ds_load_b64 v[140:141], v200 offset:2560
        ds_load_b64 v[142:143], v200 offset:3584
        ds_load_b64 v[144:145], v200 offset:4608
        ds_load_b64 v[146:147], v200 offset:5632
        ds_load_b64 v[148:149], v200 offset:6656
        s_wait_dscnt 0x7
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[150:151], v[122:123], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[152:153], v[122:123], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[154:155], v[122:123], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[156:157], v[122:123], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[158:159], v[122:123], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[160:161], v[122:123], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[162:163], v[122:123], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[150:151], v[130:131], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[152:153], v[130:131], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[154:155], v[130:131], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[156:157], v[130:131], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[158:159], v[130:131], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[160:161], v[130:131], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[162:163], v[130:131], v[112:119]
        ds_load_b64 v[150:151], v200 offset:768
        ds_load_b64 v[152:153], v200 offset:1792
        ds_load_b64 v[154:155], v200 offset:2816
        ds_load_b64 v[156:157], v200 offset:3840
        ds_load_b64 v[158:159], v200 offset:4864
        ds_load_b64 v[160:161], v200 offset:5888
        ds_load_b64 v[162:163], v200 offset:6912
        s_wait_dscnt 0x7
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[136:137], v[124:125], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[138:139], v[124:125], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[140:141], v[124:125], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[142:143], v[124:125], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[144:145], v[124:125], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[146:147], v[124:125], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[148:149], v[124:125], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[136:137], v[132:133], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[138:139], v[132:133], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[140:141], v[132:133], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[142:143], v[132:133], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[144:145], v[132:133], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[146:147], v[132:133], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[148:149], v[132:133], v[112:119]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[150:151], v[126:127], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[152:153], v[126:127], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[154:155], v[126:127], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[156:157], v[126:127], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[158:159], v[126:127], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[160:161], v[126:127], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[162:163], v[126:127], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[150:151], v[134:135], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[152:153], v[134:135], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[154:155], v[134:135], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[156:157], v[134:135], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[158:159], v[134:135], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[160:161], v[134:135], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[162:163], v[134:135], v[112:119]
        // slab 1: the wave's activation fragments
        global_load_dwordx2 v[120:121], v201, s[40:41] offset:0
        global_load_dwordx2 v[122:123], v201, s[40:41] offset:256
        global_load_dwordx2 v[124:125], v201, s[40:41] offset:512
        global_load_dwordx2 v[126:127], v201, s[40:41] offset:768
        global_load_dwordx2 v[128:129], v201, s[42:43] offset:0
        global_load_dwordx2 v[130:131], v201, s[42:43] offset:256
        global_load_dwordx2 v[132:133], v201, s[42:43] offset:512
        global_load_dwordx2 v[134:135], v201, s[42:43] offset:768
        v_add_u32 v201, 1024, v201
        // the two 32-blocks' tables at e - r
        v_bfe_u32 v194, v180, 16, 8
        v_sub_nc_u32 v194, v194, v198
        v_med3_i32 v194, v194, 0, 31
        v_lshlrev_b32 v194, 3, v194
        ds_load_b64 v[182:183], v194 offset:14336
        v_bfe_u32 v195, v180, 24, 8
        v_sub_nc_u32 v195, v195, v198
        v_med3_i32 v195, v195, 0, 31
        v_lshlrev_b32 v195, 3, v195
        ds_load_b64 v[184:185], v195 offset:14336
        s_wait_dscnt 0x0
        // four groups: elements 0..3 the low nibbles, 4..7 the high ones
        v_and_b32 v194, s22, v168
        v_lshrrev_b32 v195, 4, v168
        v_and_b32 v195, s22, v195
        v_perm_b32 v186, v183, v182, v194
        v_perm_b32 v187, v183, v182, v195
        v_lshlrev_b32 v196, 4, v168
        v_and_or_b32 v186, v196, s23, v186
        v_and_or_b32 v187, v168, s23, v187
        ds_store_b64 v199, v[186:187] offset:7168
        v_and_b32 v194, s22, v169
        v_lshrrev_b32 v195, 4, v169
        v_and_b32 v195, s22, v195
        v_perm_b32 v188, v183, v182, v194
        v_perm_b32 v189, v183, v182, v195
        v_lshlrev_b32 v196, 4, v169
        v_and_or_b32 v188, v196, s23, v188
        v_and_or_b32 v189, v169, s23, v189
        ds_store_b64 v199, v[188:189] offset:7424
        v_and_b32 v194, s22, v170
        v_lshrrev_b32 v195, 4, v170
        v_and_b32 v195, s22, v195
        v_perm_b32 v190, v185, v184, v194
        v_perm_b32 v191, v185, v184, v195
        v_lshlrev_b32 v196, 4, v170
        v_and_or_b32 v190, v196, s23, v190
        v_and_or_b32 v191, v170, s23, v191
        ds_store_b64 v199, v[190:191] offset:7680
        v_and_b32 v194, s22, v171
        v_lshrrev_b32 v195, 4, v171
        v_and_b32 v195, s22, v195
        v_perm_b32 v192, v185, v184, v194
        v_perm_b32 v193, v185, v184, v195
        v_lshlrev_b32 v196, 4, v171
        v_and_or_b32 v192, v196, s23, v192
        v_and_or_b32 v193, v171, s23, v193
        ds_store_b64 v199, v[192:193] offset:7936
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x0
        ds_load_b64 v[136:137], v200 offset:7168
        ds_load_b64 v[138:139], v200 offset:8192
        ds_load_b64 v[140:141], v200 offset:9216
        ds_load_b64 v[142:143], v200 offset:10240
        ds_load_b64 v[144:145], v200 offset:11264
        ds_load_b64 v[146:147], v200 offset:12288
        ds_load_b64 v[148:149], v200 offset:13312
        ds_load_b64 v[150:151], v200 offset:7424
        ds_load_b64 v[152:153], v200 offset:8448
        ds_load_b64 v[154:155], v200 offset:9472
        ds_load_b64 v[156:157], v200 offset:10496
        ds_load_b64 v[158:159], v200 offset:11520
        ds_load_b64 v[160:161], v200 offset:12544
        ds_load_b64 v[162:163], v200 offset:13568
        s_wait_dscnt 0x7
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[136:137], v[120:121], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[138:139], v[120:121], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[140:141], v[120:121], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[142:143], v[120:121], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[144:145], v[120:121], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[146:147], v[120:121], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[148:149], v[120:121], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[136:137], v[128:129], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[138:139], v[128:129], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[140:141], v[128:129], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[142:143], v[128:129], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[144:145], v[128:129], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[146:147], v[128:129], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[148:149], v[128:129], v[112:119]
        ds_load_b64 v[136:137], v200 offset:7680
        ds_load_b64 v[138:139], v200 offset:8704
        ds_load_b64 v[140:141], v200 offset:9728
        ds_load_b64 v[142:143], v200 offset:10752
        ds_load_b64 v[144:145], v200 offset:11776
        ds_load_b64 v[146:147], v200 offset:12800
        ds_load_b64 v[148:149], v200 offset:13824
        s_wait_dscnt 0x7
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[150:151], v[122:123], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[152:153], v[122:123], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[154:155], v[122:123], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[156:157], v[122:123], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[158:159], v[122:123], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[160:161], v[122:123], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[162:163], v[122:123], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[150:151], v[130:131], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[152:153], v[130:131], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[154:155], v[130:131], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[156:157], v[130:131], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[158:159], v[130:131], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[160:161], v[130:131], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[162:163], v[130:131], v[112:119]
        ds_load_b64 v[150:151], v200 offset:7936
        ds_load_b64 v[152:153], v200 offset:8960
        ds_load_b64 v[154:155], v200 offset:9984
        ds_load_b64 v[156:157], v200 offset:11008
        ds_load_b64 v[158:159], v200 offset:12032
        ds_load_b64 v[160:161], v200 offset:13056
        ds_load_b64 v[162:163], v200 offset:14080
        s_wait_dscnt 0x7
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[136:137], v[124:125], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[138:139], v[124:125], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[140:141], v[124:125], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[142:143], v[124:125], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[144:145], v[124:125], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[146:147], v[124:125], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[148:149], v[124:125], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[136:137], v[132:133], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[138:139], v[132:133], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[140:141], v[132:133], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[142:143], v[132:133], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[144:145], v[132:133], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[146:147], v[132:133], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[148:149], v[132:133], v[112:119]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[150:151], v[126:127], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[152:153], v[126:127], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[154:155], v[126:127], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[156:157], v[126:127], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[158:159], v[126:127], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[160:161], v[126:127], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[162:163], v[126:127], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[150:151], v[134:135], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[152:153], v[134:135], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[154:155], v[134:135], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[156:157], v[134:135], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[158:159], v[134:135], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[160:161], v[134:135], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[162:163], v[134:135], v[112:119]
        // slab 2: the wave's activation fragments
        global_load_dwordx2 v[120:121], v201, s[40:41] offset:0
        global_load_dwordx2 v[122:123], v201, s[40:41] offset:256
        global_load_dwordx2 v[124:125], v201, s[40:41] offset:512
        global_load_dwordx2 v[126:127], v201, s[40:41] offset:768
        global_load_dwordx2 v[128:129], v201, s[42:43] offset:0
        global_load_dwordx2 v[130:131], v201, s[42:43] offset:256
        global_load_dwordx2 v[132:133], v201, s[42:43] offset:512
        global_load_dwordx2 v[134:135], v201, s[42:43] offset:768
        v_add_u32 v201, 1024, v201
        // the two 32-blocks' tables at e - r
        v_bfe_u32 v194, v181, 0, 8
        v_sub_nc_u32 v194, v194, v198
        v_med3_i32 v194, v194, 0, 31
        v_lshlrev_b32 v194, 3, v194
        ds_load_b64 v[182:183], v194 offset:14336
        v_bfe_u32 v195, v181, 8, 8
        v_sub_nc_u32 v195, v195, v198
        v_med3_i32 v195, v195, 0, 31
        v_lshlrev_b32 v195, 3, v195
        ds_load_b64 v[184:185], v195 offset:14336
        s_wait_dscnt 0x0
        // four groups: elements 0..3 the low nibbles, 4..7 the high ones
        v_and_b32 v194, s22, v172
        v_lshrrev_b32 v195, 4, v172
        v_and_b32 v195, s22, v195
        v_perm_b32 v186, v183, v182, v194
        v_perm_b32 v187, v183, v182, v195
        v_lshlrev_b32 v196, 4, v172
        v_and_or_b32 v186, v196, s23, v186
        v_and_or_b32 v187, v172, s23, v187
        ds_store_b64 v199, v[186:187] offset:0
        v_and_b32 v194, s22, v173
        v_lshrrev_b32 v195, 4, v173
        v_and_b32 v195, s22, v195
        v_perm_b32 v188, v183, v182, v194
        v_perm_b32 v189, v183, v182, v195
        v_lshlrev_b32 v196, 4, v173
        v_and_or_b32 v188, v196, s23, v188
        v_and_or_b32 v189, v173, s23, v189
        ds_store_b64 v199, v[188:189] offset:256
        v_and_b32 v194, s22, v174
        v_lshrrev_b32 v195, 4, v174
        v_and_b32 v195, s22, v195
        v_perm_b32 v190, v185, v184, v194
        v_perm_b32 v191, v185, v184, v195
        v_lshlrev_b32 v196, 4, v174
        v_and_or_b32 v190, v196, s23, v190
        v_and_or_b32 v191, v174, s23, v191
        ds_store_b64 v199, v[190:191] offset:512
        v_and_b32 v194, s22, v175
        v_lshrrev_b32 v195, 4, v175
        v_and_b32 v195, s22, v195
        v_perm_b32 v192, v185, v184, v194
        v_perm_b32 v193, v185, v184, v195
        v_lshlrev_b32 v196, 4, v175
        v_and_or_b32 v192, v196, s23, v192
        v_and_or_b32 v193, v175, s23, v193
        ds_store_b64 v199, v[192:193] offset:768
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x0
        ds_load_b64 v[136:137], v200 offset:0
        ds_load_b64 v[138:139], v200 offset:1024
        ds_load_b64 v[140:141], v200 offset:2048
        ds_load_b64 v[142:143], v200 offset:3072
        ds_load_b64 v[144:145], v200 offset:4096
        ds_load_b64 v[146:147], v200 offset:5120
        ds_load_b64 v[148:149], v200 offset:6144
        ds_load_b64 v[150:151], v200 offset:256
        ds_load_b64 v[152:153], v200 offset:1280
        ds_load_b64 v[154:155], v200 offset:2304
        ds_load_b64 v[156:157], v200 offset:3328
        ds_load_b64 v[158:159], v200 offset:4352
        ds_load_b64 v[160:161], v200 offset:5376
        ds_load_b64 v[162:163], v200 offset:6400
        s_wait_dscnt 0x7
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[136:137], v[120:121], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[138:139], v[120:121], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[140:141], v[120:121], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[142:143], v[120:121], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[144:145], v[120:121], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[146:147], v[120:121], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[148:149], v[120:121], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[136:137], v[128:129], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[138:139], v[128:129], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[140:141], v[128:129], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[142:143], v[128:129], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[144:145], v[128:129], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[146:147], v[128:129], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[148:149], v[128:129], v[112:119]
        ds_load_b64 v[136:137], v200 offset:512
        ds_load_b64 v[138:139], v200 offset:1536
        ds_load_b64 v[140:141], v200 offset:2560
        ds_load_b64 v[142:143], v200 offset:3584
        ds_load_b64 v[144:145], v200 offset:4608
        ds_load_b64 v[146:147], v200 offset:5632
        ds_load_b64 v[148:149], v200 offset:6656
        s_wait_dscnt 0x7
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[150:151], v[122:123], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[152:153], v[122:123], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[154:155], v[122:123], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[156:157], v[122:123], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[158:159], v[122:123], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[160:161], v[122:123], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[162:163], v[122:123], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[150:151], v[130:131], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[152:153], v[130:131], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[154:155], v[130:131], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[156:157], v[130:131], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[158:159], v[130:131], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[160:161], v[130:131], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[162:163], v[130:131], v[112:119]
        ds_load_b64 v[150:151], v200 offset:768
        ds_load_b64 v[152:153], v200 offset:1792
        ds_load_b64 v[154:155], v200 offset:2816
        ds_load_b64 v[156:157], v200 offset:3840
        ds_load_b64 v[158:159], v200 offset:4864
        ds_load_b64 v[160:161], v200 offset:5888
        ds_load_b64 v[162:163], v200 offset:6912
        s_wait_dscnt 0x7
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[136:137], v[124:125], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[138:139], v[124:125], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[140:141], v[124:125], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[142:143], v[124:125], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[144:145], v[124:125], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[146:147], v[124:125], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[148:149], v[124:125], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[136:137], v[132:133], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[138:139], v[132:133], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[140:141], v[132:133], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[142:143], v[132:133], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[144:145], v[132:133], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[146:147], v[132:133], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[148:149], v[132:133], v[112:119]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[150:151], v[126:127], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[152:153], v[126:127], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[154:155], v[126:127], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[156:157], v[126:127], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[158:159], v[126:127], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[160:161], v[126:127], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[162:163], v[126:127], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[150:151], v[134:135], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[152:153], v[134:135], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[154:155], v[134:135], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[156:157], v[134:135], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[158:159], v[134:135], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[160:161], v[134:135], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[162:163], v[134:135], v[112:119]
        // slab 3: the wave's activation fragments
        global_load_dwordx2 v[120:121], v201, s[40:41] offset:0
        global_load_dwordx2 v[122:123], v201, s[40:41] offset:256
        global_load_dwordx2 v[124:125], v201, s[40:41] offset:512
        global_load_dwordx2 v[126:127], v201, s[40:41] offset:768
        global_load_dwordx2 v[128:129], v201, s[42:43] offset:0
        global_load_dwordx2 v[130:131], v201, s[42:43] offset:256
        global_load_dwordx2 v[132:133], v201, s[42:43] offset:512
        global_load_dwordx2 v[134:135], v201, s[42:43] offset:768
        v_add_u32 v201, 1024, v201
        // the two 32-blocks' tables at e - r
        v_bfe_u32 v194, v181, 16, 8
        v_sub_nc_u32 v194, v194, v198
        v_med3_i32 v194, v194, 0, 31
        v_lshlrev_b32 v194, 3, v194
        ds_load_b64 v[182:183], v194 offset:14336
        v_bfe_u32 v195, v181, 24, 8
        v_sub_nc_u32 v195, v195, v198
        v_med3_i32 v195, v195, 0, 31
        v_lshlrev_b32 v195, 3, v195
        ds_load_b64 v[184:185], v195 offset:14336
        s_wait_dscnt 0x0
        // four groups: elements 0..3 the low nibbles, 4..7 the high ones
        v_and_b32 v194, s22, v176
        v_lshrrev_b32 v195, 4, v176
        v_and_b32 v195, s22, v195
        v_perm_b32 v186, v183, v182, v194
        v_perm_b32 v187, v183, v182, v195
        v_lshlrev_b32 v196, 4, v176
        v_and_or_b32 v186, v196, s23, v186
        v_and_or_b32 v187, v176, s23, v187
        ds_store_b64 v199, v[186:187] offset:7168
        v_and_b32 v194, s22, v177
        v_lshrrev_b32 v195, 4, v177
        v_and_b32 v195, s22, v195
        v_perm_b32 v188, v183, v182, v194
        v_perm_b32 v189, v183, v182, v195
        v_lshlrev_b32 v196, 4, v177
        v_and_or_b32 v188, v196, s23, v188
        v_and_or_b32 v189, v177, s23, v189
        ds_store_b64 v199, v[188:189] offset:7424
        v_and_b32 v194, s22, v178
        v_lshrrev_b32 v195, 4, v178
        v_and_b32 v195, s22, v195
        v_perm_b32 v190, v185, v184, v194
        v_perm_b32 v191, v185, v184, v195
        v_lshlrev_b32 v196, 4, v178
        v_and_or_b32 v190, v196, s23, v190
        v_and_or_b32 v191, v178, s23, v191
        ds_store_b64 v199, v[190:191] offset:7680
        v_and_b32 v194, s22, v179
        v_lshrrev_b32 v195, 4, v179
        v_and_b32 v195, s22, v195
        v_perm_b32 v192, v185, v184, v194
        v_perm_b32 v193, v185, v184, v195
        v_lshlrev_b32 v196, 4, v179
        v_and_or_b32 v192, v196, s23, v192
        v_and_or_b32 v193, v179, s23, v193
        ds_store_b64 v199, v[192:193] offset:7936
        // the next step's scales and codes, the last step's again on the last
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s24
        s_cselect_b32 s39, s26, 0
        s_wait_alu 0xfffe
        v_add_u32 v7, s39, v7
        v_add_u32 v202, s39, v202
        global_load_dwordx2 v[180:181], v7, s[6:7]
        global_load_dwordx4 v[164:167], v202, s[6:7] offset:0
        global_load_dwordx4 v[168:171], v202, s[6:7] offset:16
        global_load_dwordx4 v[172:175], v202, s[6:7] offset:32
        global_load_dwordx4 v[176:179], v202, s[6:7] offset:48
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x5
        ds_load_b64 v[136:137], v200 offset:7168
        ds_load_b64 v[138:139], v200 offset:8192
        ds_load_b64 v[140:141], v200 offset:9216
        ds_load_b64 v[142:143], v200 offset:10240
        ds_load_b64 v[144:145], v200 offset:11264
        ds_load_b64 v[146:147], v200 offset:12288
        ds_load_b64 v[148:149], v200 offset:13312
        ds_load_b64 v[150:151], v200 offset:7424
        ds_load_b64 v[152:153], v200 offset:8448
        ds_load_b64 v[154:155], v200 offset:9472
        ds_load_b64 v[156:157], v200 offset:10496
        ds_load_b64 v[158:159], v200 offset:11520
        ds_load_b64 v[160:161], v200 offset:12544
        ds_load_b64 v[162:163], v200 offset:13568
        s_wait_dscnt 0x7
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[136:137], v[120:121], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[138:139], v[120:121], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[140:141], v[120:121], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[142:143], v[120:121], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[144:145], v[120:121], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[146:147], v[120:121], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[148:149], v[120:121], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[136:137], v[128:129], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[138:139], v[128:129], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[140:141], v[128:129], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[142:143], v[128:129], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[144:145], v[128:129], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[146:147], v[128:129], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[148:149], v[128:129], v[112:119]
        ds_load_b64 v[136:137], v200 offset:7680
        ds_load_b64 v[138:139], v200 offset:8704
        ds_load_b64 v[140:141], v200 offset:9728
        ds_load_b64 v[142:143], v200 offset:10752
        ds_load_b64 v[144:145], v200 offset:11776
        ds_load_b64 v[146:147], v200 offset:12800
        ds_load_b64 v[148:149], v200 offset:13824
        s_wait_dscnt 0x7
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[150:151], v[122:123], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[152:153], v[122:123], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[154:155], v[122:123], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[156:157], v[122:123], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[158:159], v[122:123], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[160:161], v[122:123], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[162:163], v[122:123], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[150:151], v[130:131], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[152:153], v[130:131], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[154:155], v[130:131], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[156:157], v[130:131], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[158:159], v[130:131], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[160:161], v[130:131], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[162:163], v[130:131], v[112:119]
        ds_load_b64 v[150:151], v200 offset:7936
        ds_load_b64 v[152:153], v200 offset:8960
        ds_load_b64 v[154:155], v200 offset:9984
        ds_load_b64 v[156:157], v200 offset:11008
        ds_load_b64 v[158:159], v200 offset:12032
        ds_load_b64 v[160:161], v200 offset:13056
        ds_load_b64 v[162:163], v200 offset:14080
        s_wait_dscnt 0x7
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[136:137], v[124:125], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[138:139], v[124:125], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[140:141], v[124:125], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[142:143], v[124:125], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[144:145], v[124:125], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[146:147], v[124:125], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[148:149], v[124:125], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[136:137], v[132:133], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[138:139], v[132:133], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[140:141], v[132:133], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[142:143], v[132:133], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[144:145], v[132:133], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[146:147], v[132:133], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[148:149], v[132:133], v[112:119]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[8:15], v[150:151], v[126:127], v[8:15]
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[152:153], v[126:127], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[154:155], v[126:127], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[156:157], v[126:127], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[158:159], v[126:127], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[160:161], v[126:127], v[48:55]
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[162:163], v[126:127], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[150:151], v[134:135], v[64:71]
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[152:153], v[134:135], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[154:155], v[134:135], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[156:157], v[134:135], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[158:159], v[134:135], v[96:103]
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[160:161], v[134:135], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[162:163], v[134:135], v[112:119]
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lstep
        // each value times 2^(r - 127) of its row and the scale of its token
        s_lshl_b32 s39, s28, 5
        s_wait_alu 0xfffe
        s_add_u32 s39, s39, s19
        s_wait_alu 0xfffe
        v_add_u32 v194, s39, v3
        v_lshlrev_b32 v195, 2, v194
        global_load_dword v120, v195, s[30:31] offset:0
        global_load_dword v121, v195, s[30:31] offset:64
        v_lshlrev_b32 v196, 3, v4
        v_add_u32 v196, s17, v196
        global_load_dwordx2 v[122:123], v196, s[36:37] offset:0
        global_load_dwordx2 v[124:125], v196, s[36:37] offset:16
        global_load_dwordx2 v[126:127], v196, s[36:37] offset:32
        global_load_dwordx2 v[128:129], v196, s[36:37] offset:48
        global_load_dwordx2 v[130:131], v196, s[36:37] offset:64
        global_load_dwordx2 v[132:133], v196, s[36:37] offset:80
        global_load_dwordx2 v[134:135], v196, s[36:37] offset:96
        s_wait_loadcnt 0x0
        v_bfe_u32 v136, v122, 0, 8
        v_lshlrev_b32 v136, 23, v136
        v_bfe_u32 v137, v122, 8, 8
        v_lshlrev_b32 v137, 23, v137
        v_bfe_u32 v138, v122, 16, 8
        v_lshlrev_b32 v138, 23, v138
        v_bfe_u32 v139, v122, 24, 8
        v_lshlrev_b32 v139, 23, v139
        v_bfe_u32 v140, v123, 0, 8
        v_lshlrev_b32 v140, 23, v140
        v_bfe_u32 v141, v123, 8, 8
        v_lshlrev_b32 v141, 23, v141
        v_bfe_u32 v142, v123, 16, 8
        v_lshlrev_b32 v142, 23, v142
        v_bfe_u32 v143, v123, 24, 8
        v_lshlrev_b32 v143, 23, v143
        v_bfe_u32 v144, v124, 0, 8
        v_lshlrev_b32 v144, 23, v144
        v_bfe_u32 v145, v124, 8, 8
        v_lshlrev_b32 v145, 23, v145
        v_bfe_u32 v146, v124, 16, 8
        v_lshlrev_b32 v146, 23, v146
        v_bfe_u32 v147, v124, 24, 8
        v_lshlrev_b32 v147, 23, v147
        v_bfe_u32 v148, v125, 0, 8
        v_lshlrev_b32 v148, 23, v148
        v_bfe_u32 v149, v125, 8, 8
        v_lshlrev_b32 v149, 23, v149
        v_bfe_u32 v150, v125, 16, 8
        v_lshlrev_b32 v150, 23, v150
        v_bfe_u32 v151, v125, 24, 8
        v_lshlrev_b32 v151, 23, v151
        v_bfe_u32 v152, v126, 0, 8
        v_lshlrev_b32 v152, 23, v152
        v_bfe_u32 v153, v126, 8, 8
        v_lshlrev_b32 v153, 23, v153
        v_bfe_u32 v154, v126, 16, 8
        v_lshlrev_b32 v154, 23, v154
        v_bfe_u32 v155, v126, 24, 8
        v_lshlrev_b32 v155, 23, v155
        v_bfe_u32 v156, v127, 0, 8
        v_lshlrev_b32 v156, 23, v156
        v_bfe_u32 v157, v127, 8, 8
        v_lshlrev_b32 v157, 23, v157
        v_bfe_u32 v158, v127, 16, 8
        v_lshlrev_b32 v158, 23, v158
        v_bfe_u32 v159, v127, 24, 8
        v_lshlrev_b32 v159, 23, v159
        v_bfe_u32 v160, v128, 0, 8
        v_lshlrev_b32 v160, 23, v160
        v_bfe_u32 v161, v128, 8, 8
        v_lshlrev_b32 v161, 23, v161
        v_bfe_u32 v162, v128, 16, 8
        v_lshlrev_b32 v162, 23, v162
        v_bfe_u32 v163, v128, 24, 8
        v_lshlrev_b32 v163, 23, v163
        v_bfe_u32 v164, v129, 0, 8
        v_lshlrev_b32 v164, 23, v164
        v_bfe_u32 v165, v129, 8, 8
        v_lshlrev_b32 v165, 23, v165
        v_bfe_u32 v166, v129, 16, 8
        v_lshlrev_b32 v166, 23, v166
        v_bfe_u32 v167, v129, 24, 8
        v_lshlrev_b32 v167, 23, v167
        v_bfe_u32 v168, v130, 0, 8
        v_lshlrev_b32 v168, 23, v168
        v_bfe_u32 v169, v130, 8, 8
        v_lshlrev_b32 v169, 23, v169
        v_bfe_u32 v170, v130, 16, 8
        v_lshlrev_b32 v170, 23, v170
        v_bfe_u32 v171, v130, 24, 8
        v_lshlrev_b32 v171, 23, v171
        v_bfe_u32 v172, v131, 0, 8
        v_lshlrev_b32 v172, 23, v172
        v_bfe_u32 v173, v131, 8, 8
        v_lshlrev_b32 v173, 23, v173
        v_bfe_u32 v174, v131, 16, 8
        v_lshlrev_b32 v174, 23, v174
        v_bfe_u32 v175, v131, 24, 8
        v_lshlrev_b32 v175, 23, v175
        v_bfe_u32 v176, v132, 0, 8
        v_lshlrev_b32 v176, 23, v176
        v_bfe_u32 v177, v132, 8, 8
        v_lshlrev_b32 v177, 23, v177
        v_bfe_u32 v178, v132, 16, 8
        v_lshlrev_b32 v178, 23, v178
        v_bfe_u32 v179, v132, 24, 8
        v_lshlrev_b32 v179, 23, v179
        v_bfe_u32 v180, v133, 0, 8
        v_lshlrev_b32 v180, 23, v180
        v_bfe_u32 v181, v133, 8, 8
        v_lshlrev_b32 v181, 23, v181
        v_bfe_u32 v182, v133, 16, 8
        v_lshlrev_b32 v182, 23, v182
        v_bfe_u32 v183, v133, 24, 8
        v_lshlrev_b32 v183, 23, v183
        v_bfe_u32 v184, v134, 0, 8
        v_lshlrev_b32 v184, 23, v184
        v_bfe_u32 v185, v134, 8, 8
        v_lshlrev_b32 v185, 23, v185
        v_bfe_u32 v186, v134, 16, 8
        v_lshlrev_b32 v186, 23, v186
        v_bfe_u32 v187, v134, 24, 8
        v_lshlrev_b32 v187, 23, v187
        v_bfe_u32 v188, v135, 0, 8
        v_lshlrev_b32 v188, 23, v188
        v_bfe_u32 v189, v135, 8, 8
        v_lshlrev_b32 v189, 23, v189
        v_bfe_u32 v190, v135, 16, 8
        v_lshlrev_b32 v190, 23, v190
        v_bfe_u32 v191, v135, 24, 8
        v_lshlrev_b32 v191, 23, v191
        v_mul_f32 v8, v136, v8
        v_mul_f32 v8, v120, v8
        v_mul_f32 v9, v137, v9
        v_mul_f32 v9, v120, v9
        v_mul_f32 v10, v138, v10
        v_mul_f32 v10, v120, v10
        v_mul_f32 v11, v139, v11
        v_mul_f32 v11, v120, v11
        v_mul_f32 v12, v140, v12
        v_mul_f32 v12, v120, v12
        v_mul_f32 v13, v141, v13
        v_mul_f32 v13, v120, v13
        v_mul_f32 v14, v142, v14
        v_mul_f32 v14, v120, v14
        v_mul_f32 v15, v143, v15
        v_mul_f32 v15, v120, v15
        v_mul_f32 v16, v144, v16
        v_mul_f32 v16, v120, v16
        v_mul_f32 v17, v145, v17
        v_mul_f32 v17, v120, v17
        v_mul_f32 v18, v146, v18
        v_mul_f32 v18, v120, v18
        v_mul_f32 v19, v147, v19
        v_mul_f32 v19, v120, v19
        v_mul_f32 v20, v148, v20
        v_mul_f32 v20, v120, v20
        v_mul_f32 v21, v149, v21
        v_mul_f32 v21, v120, v21
        v_mul_f32 v22, v150, v22
        v_mul_f32 v22, v120, v22
        v_mul_f32 v23, v151, v23
        v_mul_f32 v23, v120, v23
        v_mul_f32 v24, v152, v24
        v_mul_f32 v24, v120, v24
        v_mul_f32 v25, v153, v25
        v_mul_f32 v25, v120, v25
        v_mul_f32 v26, v154, v26
        v_mul_f32 v26, v120, v26
        v_mul_f32 v27, v155, v27
        v_mul_f32 v27, v120, v27
        v_mul_f32 v28, v156, v28
        v_mul_f32 v28, v120, v28
        v_mul_f32 v29, v157, v29
        v_mul_f32 v29, v120, v29
        v_mul_f32 v30, v158, v30
        v_mul_f32 v30, v120, v30
        v_mul_f32 v31, v159, v31
        v_mul_f32 v31, v120, v31
        v_mul_f32 v32, v160, v32
        v_mul_f32 v32, v120, v32
        v_mul_f32 v33, v161, v33
        v_mul_f32 v33, v120, v33
        v_mul_f32 v34, v162, v34
        v_mul_f32 v34, v120, v34
        v_mul_f32 v35, v163, v35
        v_mul_f32 v35, v120, v35
        v_mul_f32 v36, v164, v36
        v_mul_f32 v36, v120, v36
        v_mul_f32 v37, v165, v37
        v_mul_f32 v37, v120, v37
        v_mul_f32 v38, v166, v38
        v_mul_f32 v38, v120, v38
        v_mul_f32 v39, v167, v39
        v_mul_f32 v39, v120, v39
        v_mul_f32 v40, v168, v40
        v_mul_f32 v40, v120, v40
        v_mul_f32 v41, v169, v41
        v_mul_f32 v41, v120, v41
        v_mul_f32 v42, v170, v42
        v_mul_f32 v42, v120, v42
        v_mul_f32 v43, v171, v43
        v_mul_f32 v43, v120, v43
        v_mul_f32 v44, v172, v44
        v_mul_f32 v44, v120, v44
        v_mul_f32 v45, v173, v45
        v_mul_f32 v45, v120, v45
        v_mul_f32 v46, v174, v46
        v_mul_f32 v46, v120, v46
        v_mul_f32 v47, v175, v47
        v_mul_f32 v47, v120, v47
        v_mul_f32 v48, v176, v48
        v_mul_f32 v48, v120, v48
        v_mul_f32 v49, v177, v49
        v_mul_f32 v49, v120, v49
        v_mul_f32 v50, v178, v50
        v_mul_f32 v50, v120, v50
        v_mul_f32 v51, v179, v51
        v_mul_f32 v51, v120, v51
        v_mul_f32 v52, v180, v52
        v_mul_f32 v52, v120, v52
        v_mul_f32 v53, v181, v53
        v_mul_f32 v53, v120, v53
        v_mul_f32 v54, v182, v54
        v_mul_f32 v54, v120, v54
        v_mul_f32 v55, v183, v55
        v_mul_f32 v55, v120, v55
        v_mul_f32 v56, v184, v56
        v_mul_f32 v56, v120, v56
        v_mul_f32 v57, v185, v57
        v_mul_f32 v57, v120, v57
        v_mul_f32 v58, v186, v58
        v_mul_f32 v58, v120, v58
        v_mul_f32 v59, v187, v59
        v_mul_f32 v59, v120, v59
        v_mul_f32 v60, v188, v60
        v_mul_f32 v60, v120, v60
        v_mul_f32 v61, v189, v61
        v_mul_f32 v61, v120, v61
        v_mul_f32 v62, v190, v62
        v_mul_f32 v62, v120, v62
        v_mul_f32 v63, v191, v63
        v_mul_f32 v63, v120, v63
        v_mul_f32 v64, v136, v64
        v_mul_f32 v64, v121, v64
        v_mul_f32 v65, v137, v65
        v_mul_f32 v65, v121, v65
        v_mul_f32 v66, v138, v66
        v_mul_f32 v66, v121, v66
        v_mul_f32 v67, v139, v67
        v_mul_f32 v67, v121, v67
        v_mul_f32 v68, v140, v68
        v_mul_f32 v68, v121, v68
        v_mul_f32 v69, v141, v69
        v_mul_f32 v69, v121, v69
        v_mul_f32 v70, v142, v70
        v_mul_f32 v70, v121, v70
        v_mul_f32 v71, v143, v71
        v_mul_f32 v71, v121, v71
        v_mul_f32 v72, v144, v72
        v_mul_f32 v72, v121, v72
        v_mul_f32 v73, v145, v73
        v_mul_f32 v73, v121, v73
        v_mul_f32 v74, v146, v74
        v_mul_f32 v74, v121, v74
        v_mul_f32 v75, v147, v75
        v_mul_f32 v75, v121, v75
        v_mul_f32 v76, v148, v76
        v_mul_f32 v76, v121, v76
        v_mul_f32 v77, v149, v77
        v_mul_f32 v77, v121, v77
        v_mul_f32 v78, v150, v78
        v_mul_f32 v78, v121, v78
        v_mul_f32 v79, v151, v79
        v_mul_f32 v79, v121, v79
        v_mul_f32 v80, v152, v80
        v_mul_f32 v80, v121, v80
        v_mul_f32 v81, v153, v81
        v_mul_f32 v81, v121, v81
        v_mul_f32 v82, v154, v82
        v_mul_f32 v82, v121, v82
        v_mul_f32 v83, v155, v83
        v_mul_f32 v83, v121, v83
        v_mul_f32 v84, v156, v84
        v_mul_f32 v84, v121, v84
        v_mul_f32 v85, v157, v85
        v_mul_f32 v85, v121, v85
        v_mul_f32 v86, v158, v86
        v_mul_f32 v86, v121, v86
        v_mul_f32 v87, v159, v87
        v_mul_f32 v87, v121, v87
        v_mul_f32 v88, v160, v88
        v_mul_f32 v88, v121, v88
        v_mul_f32 v89, v161, v89
        v_mul_f32 v89, v121, v89
        v_mul_f32 v90, v162, v90
        v_mul_f32 v90, v121, v90
        v_mul_f32 v91, v163, v91
        v_mul_f32 v91, v121, v91
        v_mul_f32 v92, v164, v92
        v_mul_f32 v92, v121, v92
        v_mul_f32 v93, v165, v93
        v_mul_f32 v93, v121, v93
        v_mul_f32 v94, v166, v94
        v_mul_f32 v94, v121, v94
        v_mul_f32 v95, v167, v95
        v_mul_f32 v95, v121, v95
        v_mul_f32 v96, v168, v96
        v_mul_f32 v96, v121, v96
        v_mul_f32 v97, v169, v97
        v_mul_f32 v97, v121, v97
        v_mul_f32 v98, v170, v98
        v_mul_f32 v98, v121, v98
        v_mul_f32 v99, v171, v99
        v_mul_f32 v99, v121, v99
        v_mul_f32 v100, v172, v100
        v_mul_f32 v100, v121, v100
        v_mul_f32 v101, v173, v101
        v_mul_f32 v101, v121, v101
        v_mul_f32 v102, v174, v102
        v_mul_f32 v102, v121, v102
        v_mul_f32 v103, v175, v103
        v_mul_f32 v103, v121, v103
        v_mul_f32 v104, v176, v104
        v_mul_f32 v104, v121, v104
        v_mul_f32 v105, v177, v105
        v_mul_f32 v105, v121, v105
        v_mul_f32 v106, v178, v106
        v_mul_f32 v106, v121, v106
        v_mul_f32 v107, v179, v107
        v_mul_f32 v107, v121, v107
        v_mul_f32 v108, v180, v108
        v_mul_f32 v108, v121, v108
        v_mul_f32 v109, v181, v109
        v_mul_f32 v109, v121, v109
        v_mul_f32 v110, v182, v110
        v_mul_f32 v110, v121, v110
        v_mul_f32 v111, v183, v111
        v_mul_f32 v111, v121, v111
        v_mul_f32 v112, v184, v112
        v_mul_f32 v112, v121, v112
        v_mul_f32 v113, v185, v113
        v_mul_f32 v113, v121, v113
        v_mul_f32 v114, v186, v114
        v_mul_f32 v114, v121, v114
        v_mul_f32 v115, v187, v115
        v_mul_f32 v115, v121, v115
        v_mul_f32 v116, v188, v116
        v_mul_f32 v116, v121, v116
        v_mul_f32 v117, v189, v117
        v_mul_f32 v117, v121, v117
        v_mul_f32 v118, v190, v118
        v_mul_f32 v118, v121, v118
        v_mul_f32 v119, v191, v119
        v_mul_f32 v119, v121, v119
        // the result, token major: a lane's rows 8 * (lane / 16) + 16 jj, its token 16 i + lane % 16
        v_add_u32 v197, 0, v194
        v_mul_lo_u32 v197, s11, v197
        v_add_u32 v197, v196, v197
        v_lshlrev_b32 v197, 2, v197
        global_store_dwordx4 v197, v[8:11], s[4:5] offset:0
        global_store_dwordx4 v197, v[12:15], s[4:5] offset:16
        global_store_dwordx4 v197, v[16:19], s[4:5] offset:64
        global_store_dwordx4 v197, v[20:23], s[4:5] offset:80
        global_store_dwordx4 v197, v[24:27], s[4:5] offset:128
        global_store_dwordx4 v197, v[28:31], s[4:5] offset:144
        global_store_dwordx4 v197, v[32:35], s[4:5] offset:192
        global_store_dwordx4 v197, v[36:39], s[4:5] offset:208
        global_store_dwordx4 v197, v[40:43], s[4:5] offset:256
        global_store_dwordx4 v197, v[44:47], s[4:5] offset:272
        global_store_dwordx4 v197, v[48:51], s[4:5] offset:320
        global_store_dwordx4 v197, v[52:55], s[4:5] offset:336
        global_store_dwordx4 v197, v[56:59], s[4:5] offset:384
        global_store_dwordx4 v197, v[60:63], s[4:5] offset:400
        v_add_u32 v197, 16, v194
        v_mul_lo_u32 v197, s11, v197
        v_add_u32 v197, v196, v197
        v_lshlrev_b32 v197, 2, v197
        global_store_dwordx4 v197, v[64:67], s[4:5] offset:0
        global_store_dwordx4 v197, v[68:71], s[4:5] offset:16
        global_store_dwordx4 v197, v[72:75], s[4:5] offset:64
        global_store_dwordx4 v197, v[76:79], s[4:5] offset:80
        global_store_dwordx4 v197, v[80:83], s[4:5] offset:128
        global_store_dwordx4 v197, v[84:87], s[4:5] offset:144
        global_store_dwordx4 v197, v[88:91], s[4:5] offset:192
        global_store_dwordx4 v197, v[92:95], s[4:5] offset:208
        global_store_dwordx4 v197, v[96:99], s[4:5] offset:256
        global_store_dwordx4 v197, v[100:103], s[4:5] offset:272
        global_store_dwordx4 v197, v[104:107], s[4:5] offset:320
        global_store_dwordx4 v197, v[108:111], s[4:5] offset:336
        global_store_dwordx4 v197, v[112:115], s[4:5] offset:384
        global_store_dwordx4 v197, v[116:119], s[4:5] offset:400
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
