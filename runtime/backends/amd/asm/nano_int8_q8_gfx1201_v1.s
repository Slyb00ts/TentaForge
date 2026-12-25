// =============================================================================
// File: nano_int8_q8_gfx1201_v1.s
// Description: Q8_0 rows by token tiles of eight-bit codes on the integer matrix unit, 128 rows a workgroup, stored as FP32 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_int8_q8_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        v_and_b32 v0, 0x3ff, v0
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s46, v1
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s24, ttmp9, s13
        s_cmp_eq_u32 s12, 1
        s_cselect_b32 s24, ttmp9, s24
        s_mul_i32 s25, s24, s12
        s_sub_u32 s25, ttmp9, s25
        // s26 the record, s27 the wave's 32 rows, s50 its number in the group
        s_mov_b32 s60, 0x4b400000
        s_cmp_eq_u32 s14, 0
        s_cselect_b32 s26, s24, s25
        s_cselect_b32 s27, s25, s24
        s_mov_b32 s43, s46
        s_lshl_b32 s27, s27, 2
        s_add_u32 s27, s27, s43
        s_lshl_b32 s28, s26, 5
        s_add_u32 s10, s10, s28
        s_addc_u32 s11, s11, 0
        s_load_dwordx8 s[44:51], s[10:11], 0x0
        s_mul_i32 s28, s27, s16
        s_lshl_b32 s28, s28, 5
        s_wait_kmcnt 0x0
        s_mov_b32 s50, s43
        s_cmp_eq_u32 s49, 0
        s_cbranch_scc1 .Ldone
        s_add_u32 s4, s4, s44
        s_addc_u32 s5, s5, s45
        s_add_u32 s4, s4, s28
        s_addc_u32 s5, s5, 0
        s_lshl_b32 s29, s16, 4
        s_add_u32 s28, s4, s29
        s_addc_u32 s29, s5, 0
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, s47
        // s[32:33] the wave's token tile, the last one where the record has fewer
        s_add_u32 s30, s49, 15
        s_lshr_b32 s30, s30, 4
        s_sub_u32 s30, s30, 1
        s_min_u32 s30, s30, s50
        s_add_u32 s30, s30, s48
        s_mul_i32 s31, s15, 576
        s_mul_hi_u32 s33, s30, s31
        s_mul_i32 s32, s30, s31
        s_add_u32 s32, s32, s6
        s_addc_u32 s33, s33, s7
        // a lane is one of sixteen rows, or tokens, and one half of a block's columns
        v_and_b32 v5, 15, v0
        v_lshrrev_b32 v6, 4, v0
        v_mul_u32_u24 v2, s16, v5
        v_lshl_add_u32 v1, v6, 4, v2
        v_lshlrev_b32 v3, 4, v0
        v_lshlrev_b32 v4, 2, v5
        s_mul_i32 s30, s50, 2112
        v_add_nc_u32 v7, s30, v4
        v_lshlrev_b32 v5, 4, v5
        v_lshl_add_u32 v5, v6, 3, v5
        v_add_nc_u32 v5, s30, v5
        v_lshlrev_b32 v249, 5, v6
        v_lshlrev_b32 v6, 4, v0
        v_mov_b32 v8, s60
        v_mov_b32 v9, s60
        v_mov_b32 v10, s60
        v_mov_b32 v11, s60
        v_mov_b32 v12, s60
        v_mov_b32 v13, s60
        v_mov_b32 v14, s60
        v_mov_b32 v15, s60
        v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0
        v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v19, 0
        v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v21, 0
        v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v23, 0
        v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
        v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v51, 0
        v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v53, 0
        v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v55, 0
        v_dual_mov_b32 v24, 0 :: v_dual_mov_b32 v25, 0
        v_dual_mov_b32 v26, 0 :: v_dual_mov_b32 v27, 0
        v_dual_mov_b32 v28, 0 :: v_dual_mov_b32 v29, 0
        v_dual_mov_b32 v30, 0 :: v_dual_mov_b32 v31, 0
        v_dual_mov_b32 v56, 0 :: v_dual_mov_b32 v57, 0
        v_dual_mov_b32 v58, 0 :: v_dual_mov_b32 v59, 0
        v_dual_mov_b32 v60, 0 :: v_dual_mov_b32 v61, 0
        v_dual_mov_b32 v62, 0 :: v_dual_mov_b32 v63, 0
        v_dual_mov_b32 v32, 0 :: v_dual_mov_b32 v33, 0
        v_dual_mov_b32 v34, 0 :: v_dual_mov_b32 v35, 0
        v_dual_mov_b32 v36, 0 :: v_dual_mov_b32 v37, 0
        v_dual_mov_b32 v38, 0 :: v_dual_mov_b32 v39, 0
        v_dual_mov_b32 v64, 0 :: v_dual_mov_b32 v65, 0
        v_dual_mov_b32 v66, 0 :: v_dual_mov_b32 v67, 0
        v_dual_mov_b32 v68, 0 :: v_dual_mov_b32 v69, 0
        v_dual_mov_b32 v70, 0 :: v_dual_mov_b32 v71, 0
        v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
        v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
        v_dual_mov_b32 v44, 0 :: v_dual_mov_b32 v45, 0
        v_dual_mov_b32 v46, 0 :: v_dual_mov_b32 v47, 0
        v_dual_mov_b32 v72, 0 :: v_dual_mov_b32 v73, 0
        v_dual_mov_b32 v74, 0 :: v_dual_mov_b32 v75, 0
        v_dual_mov_b32 v76, 0 :: v_dual_mov_b32 v77, 0
        v_dual_mov_b32 v78, 0 :: v_dual_mov_b32 v79, 0
        global_load_dwordx4 v[232:235], v3, s[32:33] offset:64
        global_load_dwordx4 v[236:239], v3, s[32:33] offset:640
        global_load_dwordx4 v[240:243], v3, s[32:33] offset:1216
        global_load_dwordx4 v[244:247], v3, s[32:33] offset:1792
        global_load_dword v248, v4, s[32:33] offset:0
        global_load_dwordx4 v[152:155], v1, s[4:5] offset:2
        global_load_d16_b16 v216, v2, s[4:5] offset:0
        global_load_dwordx4 v[156:159], v1, s[4:5] offset:36
        global_load_d16_hi_b16 v216, v2, s[4:5] offset:34
        global_load_dwordx4 v[160:163], v1, s[4:5] offset:70
        global_load_d16_b16 v217, v2, s[4:5] offset:68
        global_load_dwordx4 v[164:167], v1, s[4:5] offset:104
        global_load_d16_hi_b16 v217, v2, s[4:5] offset:102
        global_load_dwordx4 v[168:171], v1, s[28:29] offset:2
        global_load_d16_b16 v218, v2, s[28:29] offset:0
        global_load_dwordx4 v[172:175], v1, s[28:29] offset:36
        global_load_d16_hi_b16 v218, v2, s[28:29] offset:34
        global_load_dwordx4 v[176:179], v1, s[28:29] offset:70
        global_load_d16_b16 v219, v2, s[28:29] offset:68
        global_load_dwordx4 v[180:183], v1, s[28:29] offset:104
        global_load_d16_hi_b16 v219, v2, s[28:29] offset:102
        s_wait_loadcnt 16
        ds_store_b64 v5, v[232:233] offset:0
        ds_store_b64 v5, v[234:235] offset:256
        ds_store_b64 v5, v[236:237] offset:512
        ds_store_b64 v5, v[238:239] offset:768
        ds_store_b64 v5, v[240:241] offset:1024
        ds_store_b64 v5, v[242:243] offset:1280
        ds_store_b64 v5, v[244:245] offset:1536
        ds_store_b64 v5, v[246:247] offset:1792
        ds_store_b32 v7, v248 offset:2048
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
        // s40 the turns of two spans, s44 the bytes of the columns walked, s43 those of a token tile
        s_lshr_b32 s40, s15, 3
        s_mul_i32 s44, s15, 34
        s_mov_b32 s43, s31
.Lturn:
        s_wait_loadcnt 0
        v_cvt_f32_f16 v220, v216.l
        v_cvt_f32_f16 v221, v216.h
        v_cvt_f32_f16 v222, v217.l
        v_cvt_f32_f16 v223, v217.h
        v_add_f32 v228, v220, v221
        v_add_f32 v228, v228, v222
        v_add_f32 v228, v228, v223
        v_mov_b32 v229, v228
        v_cvt_f32_f16 v224, v218.l
        v_cvt_f32_f16 v225, v218.h
        v_cvt_f32_f16 v226, v219.l
        v_cvt_f32_f16 v227, v219.h
        v_add_f32 v230, v224, v225
        v_add_f32 v230, v230, v226
        v_add_f32 v230, v230, v227
        v_mov_b32 v231, v230
        global_load_dwordx4 v[232:235], v3, s[32:33] offset:2368
        global_load_dwordx4 v[236:239], v3, s[32:33] offset:2944
        global_load_dwordx4 v[240:243], v3, s[32:33] offset:3520
        global_load_dwordx4 v[244:247], v3, s[32:33] offset:4096
        global_load_dword v248, v4, s[32:33] offset:2304
        global_load_dwordx4 v[184:187], v1, s[4:5] offset:138
        global_load_d16_b16 v216, v2, s[4:5] offset:136
        global_load_dwordx4 v[188:191], v1, s[4:5] offset:172
        global_load_d16_hi_b16 v216, v2, s[4:5] offset:170
        global_load_dwordx4 v[192:195], v1, s[4:5] offset:206
        global_load_d16_b16 v217, v2, s[4:5] offset:204
        global_load_dwordx4 v[196:199], v1, s[4:5] offset:240
        global_load_d16_hi_b16 v217, v2, s[4:5] offset:238
        global_load_dwordx4 v[200:203], v1, s[28:29] offset:138
        global_load_d16_b16 v218, v2, s[28:29] offset:136
        global_load_dwordx4 v[204:207], v1, s[28:29] offset:172
        global_load_d16_hi_b16 v218, v2, s[28:29] offset:170
        global_load_dwordx4 v[208:211], v1, s[28:29] offset:206
        global_load_d16_b16 v219, v2, s[28:29] offset:204
        global_load_dwordx4 v[212:215], v1, s[28:29] offset:240
        global_load_d16_hi_b16 v219, v2, s[28:29] offset:238
        ds_load_b128 v[112:115], v6 offset:0
        ds_load_b128 v[116:119], v6 offset:512
        ds_load_b128 v[120:123], v6 offset:1024
        ds_load_b128 v[124:127], v6 offset:1536
        ds_load_b128 v[144:147], v249 offset:2048
        ds_load_b128 v[148:151], v249 offset:2064
        ds_load_b128 v[128:131], v6 offset:2112
        ds_load_b128 v[132:135], v6 offset:2624
        ds_load_b128 v[136:139], v6 offset:3136
        ds_load_b128 v[140:143], v6 offset:3648
        s_wait_dscnt 6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[112:113], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[112:113], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[114:115], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[114:115], v[170:171], v[88:95] neg_lo:[1,1,0]
        v_dual_mul_f32 v96, v80, v220 :: v_dual_mul_f32 v97, v81, v220
        v_dual_mul_f32 v98, v82, v220 :: v_dual_mul_f32 v99, v83, v220
        v_dual_mul_f32 v100, v84, v220 :: v_dual_mul_f32 v101, v85, v220
        v_dual_mul_f32 v102, v86, v220 :: v_dual_mul_f32 v103, v87, v220
        v_dual_mul_f32 v104, v88, v224 :: v_dual_mul_f32 v105, v89, v224
        v_dual_mul_f32 v106, v90, v224 :: v_dual_mul_f32 v107, v91, v224
        v_dual_mul_f32 v108, v92, v224 :: v_dual_mul_f32 v109, v93, v224
        v_dual_mul_f32 v110, v94, v224 :: v_dual_mul_f32 v111, v95, v224
        v_wmma_i32_16x16x16_iu8 v[80:87], v[116:117], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[116:117], v[172:173], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[118:119], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[118:119], v[174:175], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v221 :: v_dual_fmac_f32 v97, v81, v221
        v_dual_fmac_f32 v98, v82, v221 :: v_dual_fmac_f32 v99, v83, v221
        v_dual_fmac_f32 v100, v84, v221 :: v_dual_fmac_f32 v101, v85, v221
        v_dual_fmac_f32 v102, v86, v221 :: v_dual_fmac_f32 v103, v87, v221
        v_dual_fmac_f32 v104, v88, v225 :: v_dual_fmac_f32 v105, v89, v225
        v_dual_fmac_f32 v106, v90, v225 :: v_dual_fmac_f32 v107, v91, v225
        v_dual_fmac_f32 v108, v92, v225 :: v_dual_fmac_f32 v109, v93, v225
        v_dual_fmac_f32 v110, v94, v225 :: v_dual_fmac_f32 v111, v95, v225
        v_wmma_i32_16x16x16_iu8 v[80:87], v[120:121], v[160:161], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[120:121], v[176:177], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[122:123], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[122:123], v[178:179], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v222 :: v_dual_fmac_f32 v97, v81, v222
        v_dual_fmac_f32 v98, v82, v222 :: v_dual_fmac_f32 v99, v83, v222
        v_dual_fmac_f32 v100, v84, v222 :: v_dual_fmac_f32 v101, v85, v222
        v_dual_fmac_f32 v102, v86, v222 :: v_dual_fmac_f32 v103, v87, v222
        v_dual_fmac_f32 v104, v88, v226 :: v_dual_fmac_f32 v105, v89, v226
        v_dual_fmac_f32 v106, v90, v226 :: v_dual_fmac_f32 v107, v91, v226
        v_dual_fmac_f32 v108, v92, v226 :: v_dual_fmac_f32 v109, v93, v226
        v_dual_fmac_f32 v110, v94, v226 :: v_dual_fmac_f32 v111, v95, v226
        v_wmma_i32_16x16x16_iu8 v[80:87], v[124:125], v[164:165], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[124:125], v[180:181], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[126:127], v[166:167], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[126:127], v[182:183], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v223 :: v_dual_fmac_f32 v97, v81, v223
        v_dual_fmac_f32 v98, v82, v223 :: v_dual_fmac_f32 v99, v83, v223
        v_dual_fmac_f32 v100, v84, v223 :: v_dual_fmac_f32 v101, v85, v223
        v_dual_fmac_f32 v102, v86, v223 :: v_dual_fmac_f32 v103, v87, v223
        v_dual_fmac_f32 v104, v88, v227 :: v_dual_fmac_f32 v105, v89, v227
        v_dual_fmac_f32 v106, v90, v227 :: v_dual_fmac_f32 v107, v91, v227
        v_dual_fmac_f32 v108, v92, v227 :: v_dual_fmac_f32 v109, v93, v227
        v_dual_fmac_f32 v110, v94, v227 :: v_dual_fmac_f32 v111, v95, v227
        v_dual_fmamk_f32 v96, v228, 0xcb400000, v96 :: v_dual_fmamk_f32 v97, v229, 0xcb400000, v97
        v_dual_fmamk_f32 v98, v228, 0xcb400000, v98 :: v_dual_fmamk_f32 v99, v229, 0xcb400000, v99
        v_dual_fmamk_f32 v100, v228, 0xcb400000, v100 :: v_dual_fmamk_f32 v101, v229, 0xcb400000, v101
        v_dual_fmamk_f32 v102, v228, 0xcb400000, v102 :: v_dual_fmamk_f32 v103, v229, 0xcb400000, v103
        v_dual_fmamk_f32 v104, v230, 0xcb400000, v104 :: v_dual_fmamk_f32 v105, v231, 0xcb400000, v105
        v_dual_fmamk_f32 v106, v230, 0xcb400000, v106 :: v_dual_fmamk_f32 v107, v231, 0xcb400000, v107
        v_dual_fmamk_f32 v108, v230, 0xcb400000, v108 :: v_dual_fmamk_f32 v109, v231, 0xcb400000, v109
        v_dual_fmamk_f32 v110, v230, 0xcb400000, v110 :: v_dual_fmamk_f32 v111, v231, 0xcb400000, v111
        s_wait_dscnt 4
        v_dual_fmac_f32 v16, v96, v144 :: v_dual_fmac_f32 v17, v97, v145
        v_dual_fmac_f32 v18, v98, v146 :: v_dual_fmac_f32 v19, v99, v147
        v_dual_fmac_f32 v20, v100, v148 :: v_dual_fmac_f32 v21, v101, v149
        v_dual_fmac_f32 v22, v102, v150 :: v_dual_fmac_f32 v23, v103, v151
        v_dual_fmac_f32 v48, v104, v144 :: v_dual_fmac_f32 v49, v105, v145
        v_dual_fmac_f32 v50, v106, v146 :: v_dual_fmac_f32 v51, v107, v147
        v_dual_fmac_f32 v52, v108, v148 :: v_dual_fmac_f32 v53, v109, v149
        v_dual_fmac_f32 v54, v110, v150 :: v_dual_fmac_f32 v55, v111, v151
        ds_load_b128 v[144:147], v249 offset:4160
        ds_load_b128 v[148:151], v249 offset:4176
        s_cmp_le_u32 s49, 16
        s_cbranch_scc1 .Lspan0
        ds_load_b128 v[112:115], v6 offset:4224
        ds_load_b128 v[116:119], v6 offset:4736
        ds_load_b128 v[120:123], v6 offset:5248
        ds_load_b128 v[124:127], v6 offset:5760
        s_wait_dscnt 6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[128:129], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[128:129], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[130:131], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[130:131], v[170:171], v[88:95] neg_lo:[1,1,0]
        v_dual_mul_f32 v96, v80, v220 :: v_dual_mul_f32 v97, v81, v220
        v_dual_mul_f32 v98, v82, v220 :: v_dual_mul_f32 v99, v83, v220
        v_dual_mul_f32 v100, v84, v220 :: v_dual_mul_f32 v101, v85, v220
        v_dual_mul_f32 v102, v86, v220 :: v_dual_mul_f32 v103, v87, v220
        v_dual_mul_f32 v104, v88, v224 :: v_dual_mul_f32 v105, v89, v224
        v_dual_mul_f32 v106, v90, v224 :: v_dual_mul_f32 v107, v91, v224
        v_dual_mul_f32 v108, v92, v224 :: v_dual_mul_f32 v109, v93, v224
        v_dual_mul_f32 v110, v94, v224 :: v_dual_mul_f32 v111, v95, v224
        v_wmma_i32_16x16x16_iu8 v[80:87], v[132:133], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[132:133], v[172:173], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[134:135], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[134:135], v[174:175], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v221 :: v_dual_fmac_f32 v97, v81, v221
        v_dual_fmac_f32 v98, v82, v221 :: v_dual_fmac_f32 v99, v83, v221
        v_dual_fmac_f32 v100, v84, v221 :: v_dual_fmac_f32 v101, v85, v221
        v_dual_fmac_f32 v102, v86, v221 :: v_dual_fmac_f32 v103, v87, v221
        v_dual_fmac_f32 v104, v88, v225 :: v_dual_fmac_f32 v105, v89, v225
        v_dual_fmac_f32 v106, v90, v225 :: v_dual_fmac_f32 v107, v91, v225
        v_dual_fmac_f32 v108, v92, v225 :: v_dual_fmac_f32 v109, v93, v225
        v_dual_fmac_f32 v110, v94, v225 :: v_dual_fmac_f32 v111, v95, v225
        v_wmma_i32_16x16x16_iu8 v[80:87], v[136:137], v[160:161], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[136:137], v[176:177], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[138:139], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[138:139], v[178:179], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v222 :: v_dual_fmac_f32 v97, v81, v222
        v_dual_fmac_f32 v98, v82, v222 :: v_dual_fmac_f32 v99, v83, v222
        v_dual_fmac_f32 v100, v84, v222 :: v_dual_fmac_f32 v101, v85, v222
        v_dual_fmac_f32 v102, v86, v222 :: v_dual_fmac_f32 v103, v87, v222
        v_dual_fmac_f32 v104, v88, v226 :: v_dual_fmac_f32 v105, v89, v226
        v_dual_fmac_f32 v106, v90, v226 :: v_dual_fmac_f32 v107, v91, v226
        v_dual_fmac_f32 v108, v92, v226 :: v_dual_fmac_f32 v109, v93, v226
        v_dual_fmac_f32 v110, v94, v226 :: v_dual_fmac_f32 v111, v95, v226
        v_wmma_i32_16x16x16_iu8 v[80:87], v[140:141], v[164:165], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[140:141], v[180:181], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[142:143], v[166:167], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[142:143], v[182:183], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v223 :: v_dual_fmac_f32 v97, v81, v223
        v_dual_fmac_f32 v98, v82, v223 :: v_dual_fmac_f32 v99, v83, v223
        v_dual_fmac_f32 v100, v84, v223 :: v_dual_fmac_f32 v101, v85, v223
        v_dual_fmac_f32 v102, v86, v223 :: v_dual_fmac_f32 v103, v87, v223
        v_dual_fmac_f32 v104, v88, v227 :: v_dual_fmac_f32 v105, v89, v227
        v_dual_fmac_f32 v106, v90, v227 :: v_dual_fmac_f32 v107, v91, v227
        v_dual_fmac_f32 v108, v92, v227 :: v_dual_fmac_f32 v109, v93, v227
        v_dual_fmac_f32 v110, v94, v227 :: v_dual_fmac_f32 v111, v95, v227
        v_dual_fmamk_f32 v96, v228, 0xcb400000, v96 :: v_dual_fmamk_f32 v97, v229, 0xcb400000, v97
        v_dual_fmamk_f32 v98, v228, 0xcb400000, v98 :: v_dual_fmamk_f32 v99, v229, 0xcb400000, v99
        v_dual_fmamk_f32 v100, v228, 0xcb400000, v100 :: v_dual_fmamk_f32 v101, v229, 0xcb400000, v101
        v_dual_fmamk_f32 v102, v228, 0xcb400000, v102 :: v_dual_fmamk_f32 v103, v229, 0xcb400000, v103
        v_dual_fmamk_f32 v104, v230, 0xcb400000, v104 :: v_dual_fmamk_f32 v105, v231, 0xcb400000, v105
        v_dual_fmamk_f32 v106, v230, 0xcb400000, v106 :: v_dual_fmamk_f32 v107, v231, 0xcb400000, v107
        v_dual_fmamk_f32 v108, v230, 0xcb400000, v108 :: v_dual_fmamk_f32 v109, v231, 0xcb400000, v109
        v_dual_fmamk_f32 v110, v230, 0xcb400000, v110 :: v_dual_fmamk_f32 v111, v231, 0xcb400000, v111
        s_wait_dscnt 4
        v_dual_fmac_f32 v24, v96, v144 :: v_dual_fmac_f32 v25, v97, v145
        v_dual_fmac_f32 v26, v98, v146 :: v_dual_fmac_f32 v27, v99, v147
        v_dual_fmac_f32 v28, v100, v148 :: v_dual_fmac_f32 v29, v101, v149
        v_dual_fmac_f32 v30, v102, v150 :: v_dual_fmac_f32 v31, v103, v151
        v_dual_fmac_f32 v56, v104, v144 :: v_dual_fmac_f32 v57, v105, v145
        v_dual_fmac_f32 v58, v106, v146 :: v_dual_fmac_f32 v59, v107, v147
        v_dual_fmac_f32 v60, v108, v148 :: v_dual_fmac_f32 v61, v109, v149
        v_dual_fmac_f32 v62, v110, v150 :: v_dual_fmac_f32 v63, v111, v151
        ds_load_b128 v[144:147], v249 offset:6272
        ds_load_b128 v[148:151], v249 offset:6288
        s_cmp_le_u32 s49, 32
        s_cbranch_scc1 .Lspan0
        ds_load_b128 v[128:131], v6 offset:6336
        ds_load_b128 v[132:135], v6 offset:6848
        ds_load_b128 v[136:139], v6 offset:7360
        ds_load_b128 v[140:143], v6 offset:7872
        s_wait_dscnt 6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[112:113], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[112:113], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[114:115], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[114:115], v[170:171], v[88:95] neg_lo:[1,1,0]
        v_dual_mul_f32 v96, v80, v220 :: v_dual_mul_f32 v97, v81, v220
        v_dual_mul_f32 v98, v82, v220 :: v_dual_mul_f32 v99, v83, v220
        v_dual_mul_f32 v100, v84, v220 :: v_dual_mul_f32 v101, v85, v220
        v_dual_mul_f32 v102, v86, v220 :: v_dual_mul_f32 v103, v87, v220
        v_dual_mul_f32 v104, v88, v224 :: v_dual_mul_f32 v105, v89, v224
        v_dual_mul_f32 v106, v90, v224 :: v_dual_mul_f32 v107, v91, v224
        v_dual_mul_f32 v108, v92, v224 :: v_dual_mul_f32 v109, v93, v224
        v_dual_mul_f32 v110, v94, v224 :: v_dual_mul_f32 v111, v95, v224
        v_wmma_i32_16x16x16_iu8 v[80:87], v[116:117], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[116:117], v[172:173], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[118:119], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[118:119], v[174:175], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v221 :: v_dual_fmac_f32 v97, v81, v221
        v_dual_fmac_f32 v98, v82, v221 :: v_dual_fmac_f32 v99, v83, v221
        v_dual_fmac_f32 v100, v84, v221 :: v_dual_fmac_f32 v101, v85, v221
        v_dual_fmac_f32 v102, v86, v221 :: v_dual_fmac_f32 v103, v87, v221
        v_dual_fmac_f32 v104, v88, v225 :: v_dual_fmac_f32 v105, v89, v225
        v_dual_fmac_f32 v106, v90, v225 :: v_dual_fmac_f32 v107, v91, v225
        v_dual_fmac_f32 v108, v92, v225 :: v_dual_fmac_f32 v109, v93, v225
        v_dual_fmac_f32 v110, v94, v225 :: v_dual_fmac_f32 v111, v95, v225
        v_wmma_i32_16x16x16_iu8 v[80:87], v[120:121], v[160:161], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[120:121], v[176:177], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[122:123], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[122:123], v[178:179], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v222 :: v_dual_fmac_f32 v97, v81, v222
        v_dual_fmac_f32 v98, v82, v222 :: v_dual_fmac_f32 v99, v83, v222
        v_dual_fmac_f32 v100, v84, v222 :: v_dual_fmac_f32 v101, v85, v222
        v_dual_fmac_f32 v102, v86, v222 :: v_dual_fmac_f32 v103, v87, v222
        v_dual_fmac_f32 v104, v88, v226 :: v_dual_fmac_f32 v105, v89, v226
        v_dual_fmac_f32 v106, v90, v226 :: v_dual_fmac_f32 v107, v91, v226
        v_dual_fmac_f32 v108, v92, v226 :: v_dual_fmac_f32 v109, v93, v226
        v_dual_fmac_f32 v110, v94, v226 :: v_dual_fmac_f32 v111, v95, v226
        v_wmma_i32_16x16x16_iu8 v[80:87], v[124:125], v[164:165], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[124:125], v[180:181], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[126:127], v[166:167], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[126:127], v[182:183], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v223 :: v_dual_fmac_f32 v97, v81, v223
        v_dual_fmac_f32 v98, v82, v223 :: v_dual_fmac_f32 v99, v83, v223
        v_dual_fmac_f32 v100, v84, v223 :: v_dual_fmac_f32 v101, v85, v223
        v_dual_fmac_f32 v102, v86, v223 :: v_dual_fmac_f32 v103, v87, v223
        v_dual_fmac_f32 v104, v88, v227 :: v_dual_fmac_f32 v105, v89, v227
        v_dual_fmac_f32 v106, v90, v227 :: v_dual_fmac_f32 v107, v91, v227
        v_dual_fmac_f32 v108, v92, v227 :: v_dual_fmac_f32 v109, v93, v227
        v_dual_fmac_f32 v110, v94, v227 :: v_dual_fmac_f32 v111, v95, v227
        v_dual_fmamk_f32 v96, v228, 0xcb400000, v96 :: v_dual_fmamk_f32 v97, v229, 0xcb400000, v97
        v_dual_fmamk_f32 v98, v228, 0xcb400000, v98 :: v_dual_fmamk_f32 v99, v229, 0xcb400000, v99
        v_dual_fmamk_f32 v100, v228, 0xcb400000, v100 :: v_dual_fmamk_f32 v101, v229, 0xcb400000, v101
        v_dual_fmamk_f32 v102, v228, 0xcb400000, v102 :: v_dual_fmamk_f32 v103, v229, 0xcb400000, v103
        v_dual_fmamk_f32 v104, v230, 0xcb400000, v104 :: v_dual_fmamk_f32 v105, v231, 0xcb400000, v105
        v_dual_fmamk_f32 v106, v230, 0xcb400000, v106 :: v_dual_fmamk_f32 v107, v231, 0xcb400000, v107
        v_dual_fmamk_f32 v108, v230, 0xcb400000, v108 :: v_dual_fmamk_f32 v109, v231, 0xcb400000, v109
        v_dual_fmamk_f32 v110, v230, 0xcb400000, v110 :: v_dual_fmamk_f32 v111, v231, 0xcb400000, v111
        s_wait_dscnt 4
        v_dual_fmac_f32 v32, v96, v144 :: v_dual_fmac_f32 v33, v97, v145
        v_dual_fmac_f32 v34, v98, v146 :: v_dual_fmac_f32 v35, v99, v147
        v_dual_fmac_f32 v36, v100, v148 :: v_dual_fmac_f32 v37, v101, v149
        v_dual_fmac_f32 v38, v102, v150 :: v_dual_fmac_f32 v39, v103, v151
        v_dual_fmac_f32 v64, v104, v144 :: v_dual_fmac_f32 v65, v105, v145
        v_dual_fmac_f32 v66, v106, v146 :: v_dual_fmac_f32 v67, v107, v147
        v_dual_fmac_f32 v68, v108, v148 :: v_dual_fmac_f32 v69, v109, v149
        v_dual_fmac_f32 v70, v110, v150 :: v_dual_fmac_f32 v71, v111, v151
        ds_load_b128 v[144:147], v249 offset:8384
        ds_load_b128 v[148:151], v249 offset:8400
        s_cmp_le_u32 s49, 48
        s_cbranch_scc1 .Lspan0
        s_wait_dscnt 2
        v_wmma_i32_16x16x16_iu8 v[80:87], v[128:129], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[128:129], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[130:131], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[130:131], v[170:171], v[88:95] neg_lo:[1,1,0]
        v_dual_mul_f32 v96, v80, v220 :: v_dual_mul_f32 v97, v81, v220
        v_dual_mul_f32 v98, v82, v220 :: v_dual_mul_f32 v99, v83, v220
        v_dual_mul_f32 v100, v84, v220 :: v_dual_mul_f32 v101, v85, v220
        v_dual_mul_f32 v102, v86, v220 :: v_dual_mul_f32 v103, v87, v220
        v_dual_mul_f32 v104, v88, v224 :: v_dual_mul_f32 v105, v89, v224
        v_dual_mul_f32 v106, v90, v224 :: v_dual_mul_f32 v107, v91, v224
        v_dual_mul_f32 v108, v92, v224 :: v_dual_mul_f32 v109, v93, v224
        v_dual_mul_f32 v110, v94, v224 :: v_dual_mul_f32 v111, v95, v224
        v_wmma_i32_16x16x16_iu8 v[80:87], v[132:133], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[132:133], v[172:173], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[134:135], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[134:135], v[174:175], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v221 :: v_dual_fmac_f32 v97, v81, v221
        v_dual_fmac_f32 v98, v82, v221 :: v_dual_fmac_f32 v99, v83, v221
        v_dual_fmac_f32 v100, v84, v221 :: v_dual_fmac_f32 v101, v85, v221
        v_dual_fmac_f32 v102, v86, v221 :: v_dual_fmac_f32 v103, v87, v221
        v_dual_fmac_f32 v104, v88, v225 :: v_dual_fmac_f32 v105, v89, v225
        v_dual_fmac_f32 v106, v90, v225 :: v_dual_fmac_f32 v107, v91, v225
        v_dual_fmac_f32 v108, v92, v225 :: v_dual_fmac_f32 v109, v93, v225
        v_dual_fmac_f32 v110, v94, v225 :: v_dual_fmac_f32 v111, v95, v225
        v_wmma_i32_16x16x16_iu8 v[80:87], v[136:137], v[160:161], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[136:137], v[176:177], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[138:139], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[138:139], v[178:179], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v222 :: v_dual_fmac_f32 v97, v81, v222
        v_dual_fmac_f32 v98, v82, v222 :: v_dual_fmac_f32 v99, v83, v222
        v_dual_fmac_f32 v100, v84, v222 :: v_dual_fmac_f32 v101, v85, v222
        v_dual_fmac_f32 v102, v86, v222 :: v_dual_fmac_f32 v103, v87, v222
        v_dual_fmac_f32 v104, v88, v226 :: v_dual_fmac_f32 v105, v89, v226
        v_dual_fmac_f32 v106, v90, v226 :: v_dual_fmac_f32 v107, v91, v226
        v_dual_fmac_f32 v108, v92, v226 :: v_dual_fmac_f32 v109, v93, v226
        v_dual_fmac_f32 v110, v94, v226 :: v_dual_fmac_f32 v111, v95, v226
        v_wmma_i32_16x16x16_iu8 v[80:87], v[140:141], v[164:165], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[140:141], v[180:181], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[142:143], v[166:167], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[142:143], v[182:183], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v223 :: v_dual_fmac_f32 v97, v81, v223
        v_dual_fmac_f32 v98, v82, v223 :: v_dual_fmac_f32 v99, v83, v223
        v_dual_fmac_f32 v100, v84, v223 :: v_dual_fmac_f32 v101, v85, v223
        v_dual_fmac_f32 v102, v86, v223 :: v_dual_fmac_f32 v103, v87, v223
        v_dual_fmac_f32 v104, v88, v227 :: v_dual_fmac_f32 v105, v89, v227
        v_dual_fmac_f32 v106, v90, v227 :: v_dual_fmac_f32 v107, v91, v227
        v_dual_fmac_f32 v108, v92, v227 :: v_dual_fmac_f32 v109, v93, v227
        v_dual_fmac_f32 v110, v94, v227 :: v_dual_fmac_f32 v111, v95, v227
        v_dual_fmamk_f32 v96, v228, 0xcb400000, v96 :: v_dual_fmamk_f32 v97, v229, 0xcb400000, v97
        v_dual_fmamk_f32 v98, v228, 0xcb400000, v98 :: v_dual_fmamk_f32 v99, v229, 0xcb400000, v99
        v_dual_fmamk_f32 v100, v228, 0xcb400000, v100 :: v_dual_fmamk_f32 v101, v229, 0xcb400000, v101
        v_dual_fmamk_f32 v102, v228, 0xcb400000, v102 :: v_dual_fmamk_f32 v103, v229, 0xcb400000, v103
        v_dual_fmamk_f32 v104, v230, 0xcb400000, v104 :: v_dual_fmamk_f32 v105, v231, 0xcb400000, v105
        v_dual_fmamk_f32 v106, v230, 0xcb400000, v106 :: v_dual_fmamk_f32 v107, v231, 0xcb400000, v107
        v_dual_fmamk_f32 v108, v230, 0xcb400000, v108 :: v_dual_fmamk_f32 v109, v231, 0xcb400000, v109
        v_dual_fmamk_f32 v110, v230, 0xcb400000, v110 :: v_dual_fmamk_f32 v111, v231, 0xcb400000, v111
        s_wait_dscnt 0
        v_dual_fmac_f32 v40, v96, v144 :: v_dual_fmac_f32 v41, v97, v145
        v_dual_fmac_f32 v42, v98, v146 :: v_dual_fmac_f32 v43, v99, v147
        v_dual_fmac_f32 v44, v100, v148 :: v_dual_fmac_f32 v45, v101, v149
        v_dual_fmac_f32 v46, v102, v150 :: v_dual_fmac_f32 v47, v103, v151
        v_dual_fmac_f32 v72, v104, v144 :: v_dual_fmac_f32 v73, v105, v145
        v_dual_fmac_f32 v74, v106, v146 :: v_dual_fmac_f32 v75, v107, v147
        v_dual_fmac_f32 v76, v108, v148 :: v_dual_fmac_f32 v77, v109, v149
        v_dual_fmac_f32 v78, v110, v150 :: v_dual_fmac_f32 v79, v111, v151
.Lspan0:
        s_wait_dscnt 0
        s_wait_loadcnt 16
        ds_store_b64 v5, v[232:233] offset:8448
        ds_store_b64 v5, v[234:235] offset:8704
        ds_store_b64 v5, v[236:237] offset:8960
        ds_store_b64 v5, v[238:239] offset:9216
        ds_store_b64 v5, v[240:241] offset:9472
        ds_store_b64 v5, v[242:243] offset:9728
        ds_store_b64 v5, v[244:245] offset:9984
        ds_store_b64 v5, v[246:247] offset:10240
        ds_store_b32 v7, v248 offset:10496
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0
        v_cvt_f32_f16 v220, v216.l
        v_cvt_f32_f16 v221, v216.h
        v_cvt_f32_f16 v222, v217.l
        v_cvt_f32_f16 v223, v217.h
        v_add_f32 v228, v220, v221
        v_add_f32 v228, v228, v222
        v_add_f32 v228, v228, v223
        v_mov_b32 v229, v228
        v_cvt_f32_f16 v224, v218.l
        v_cvt_f32_f16 v225, v218.h
        v_cvt_f32_f16 v226, v219.l
        v_cvt_f32_f16 v227, v219.h
        v_add_f32 v230, v224, v225
        v_add_f32 v230, v230, v226
        v_add_f32 v230, v230, v227
        v_mov_b32 v231, v230
        // what is ahead of the last turn is the row's start again, read and not used
        s_sub_u32 s42, 272, s44
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 272
        s_wait_alu 0xfffe
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
        s_sub_u32 s42, 4608, s43
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 4608
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s42, v3
        v_add_nc_u32 v4, s42, v4
        global_load_dwordx4 v[232:235], v3, s[32:33] offset:64
        global_load_dwordx4 v[236:239], v3, s[32:33] offset:640
        global_load_dwordx4 v[240:243], v3, s[32:33] offset:1216
        global_load_dwordx4 v[244:247], v3, s[32:33] offset:1792
        global_load_dword v248, v4, s[32:33] offset:0
        global_load_dwordx4 v[152:155], v1, s[4:5] offset:2
        global_load_d16_b16 v216, v2, s[4:5] offset:0
        global_load_dwordx4 v[156:159], v1, s[4:5] offset:36
        global_load_d16_hi_b16 v216, v2, s[4:5] offset:34
        global_load_dwordx4 v[160:163], v1, s[4:5] offset:70
        global_load_d16_b16 v217, v2, s[4:5] offset:68
        global_load_dwordx4 v[164:167], v1, s[4:5] offset:104
        global_load_d16_hi_b16 v217, v2, s[4:5] offset:102
        global_load_dwordx4 v[168:171], v1, s[28:29] offset:2
        global_load_d16_b16 v218, v2, s[28:29] offset:0
        global_load_dwordx4 v[172:175], v1, s[28:29] offset:36
        global_load_d16_hi_b16 v218, v2, s[28:29] offset:34
        global_load_dwordx4 v[176:179], v1, s[28:29] offset:70
        global_load_d16_b16 v219, v2, s[28:29] offset:68
        global_load_dwordx4 v[180:183], v1, s[28:29] offset:104
        global_load_d16_hi_b16 v219, v2, s[28:29] offset:102
        ds_load_b128 v[112:115], v6 offset:8448
        ds_load_b128 v[116:119], v6 offset:8960
        ds_load_b128 v[120:123], v6 offset:9472
        ds_load_b128 v[124:127], v6 offset:9984
        ds_load_b128 v[144:147], v249 offset:10496
        ds_load_b128 v[148:151], v249 offset:10512
        ds_load_b128 v[128:131], v6 offset:10560
        ds_load_b128 v[132:135], v6 offset:11072
        ds_load_b128 v[136:139], v6 offset:11584
        ds_load_b128 v[140:143], v6 offset:12096
        s_wait_dscnt 6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[112:113], v[184:185], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[112:113], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[114:115], v[186:187], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[114:115], v[202:203], v[88:95] neg_lo:[1,1,0]
        v_dual_mul_f32 v96, v80, v220 :: v_dual_mul_f32 v97, v81, v220
        v_dual_mul_f32 v98, v82, v220 :: v_dual_mul_f32 v99, v83, v220
        v_dual_mul_f32 v100, v84, v220 :: v_dual_mul_f32 v101, v85, v220
        v_dual_mul_f32 v102, v86, v220 :: v_dual_mul_f32 v103, v87, v220
        v_dual_mul_f32 v104, v88, v224 :: v_dual_mul_f32 v105, v89, v224
        v_dual_mul_f32 v106, v90, v224 :: v_dual_mul_f32 v107, v91, v224
        v_dual_mul_f32 v108, v92, v224 :: v_dual_mul_f32 v109, v93, v224
        v_dual_mul_f32 v110, v94, v224 :: v_dual_mul_f32 v111, v95, v224
        v_wmma_i32_16x16x16_iu8 v[80:87], v[116:117], v[188:189], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[116:117], v[204:205], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[118:119], v[190:191], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[118:119], v[206:207], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v221 :: v_dual_fmac_f32 v97, v81, v221
        v_dual_fmac_f32 v98, v82, v221 :: v_dual_fmac_f32 v99, v83, v221
        v_dual_fmac_f32 v100, v84, v221 :: v_dual_fmac_f32 v101, v85, v221
        v_dual_fmac_f32 v102, v86, v221 :: v_dual_fmac_f32 v103, v87, v221
        v_dual_fmac_f32 v104, v88, v225 :: v_dual_fmac_f32 v105, v89, v225
        v_dual_fmac_f32 v106, v90, v225 :: v_dual_fmac_f32 v107, v91, v225
        v_dual_fmac_f32 v108, v92, v225 :: v_dual_fmac_f32 v109, v93, v225
        v_dual_fmac_f32 v110, v94, v225 :: v_dual_fmac_f32 v111, v95, v225
        v_wmma_i32_16x16x16_iu8 v[80:87], v[120:121], v[192:193], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[120:121], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[122:123], v[194:195], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[122:123], v[210:211], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v222 :: v_dual_fmac_f32 v97, v81, v222
        v_dual_fmac_f32 v98, v82, v222 :: v_dual_fmac_f32 v99, v83, v222
        v_dual_fmac_f32 v100, v84, v222 :: v_dual_fmac_f32 v101, v85, v222
        v_dual_fmac_f32 v102, v86, v222 :: v_dual_fmac_f32 v103, v87, v222
        v_dual_fmac_f32 v104, v88, v226 :: v_dual_fmac_f32 v105, v89, v226
        v_dual_fmac_f32 v106, v90, v226 :: v_dual_fmac_f32 v107, v91, v226
        v_dual_fmac_f32 v108, v92, v226 :: v_dual_fmac_f32 v109, v93, v226
        v_dual_fmac_f32 v110, v94, v226 :: v_dual_fmac_f32 v111, v95, v226
        v_wmma_i32_16x16x16_iu8 v[80:87], v[124:125], v[196:197], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[124:125], v[212:213], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[126:127], v[198:199], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[126:127], v[214:215], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v223 :: v_dual_fmac_f32 v97, v81, v223
        v_dual_fmac_f32 v98, v82, v223 :: v_dual_fmac_f32 v99, v83, v223
        v_dual_fmac_f32 v100, v84, v223 :: v_dual_fmac_f32 v101, v85, v223
        v_dual_fmac_f32 v102, v86, v223 :: v_dual_fmac_f32 v103, v87, v223
        v_dual_fmac_f32 v104, v88, v227 :: v_dual_fmac_f32 v105, v89, v227
        v_dual_fmac_f32 v106, v90, v227 :: v_dual_fmac_f32 v107, v91, v227
        v_dual_fmac_f32 v108, v92, v227 :: v_dual_fmac_f32 v109, v93, v227
        v_dual_fmac_f32 v110, v94, v227 :: v_dual_fmac_f32 v111, v95, v227
        v_dual_fmamk_f32 v96, v228, 0xcb400000, v96 :: v_dual_fmamk_f32 v97, v229, 0xcb400000, v97
        v_dual_fmamk_f32 v98, v228, 0xcb400000, v98 :: v_dual_fmamk_f32 v99, v229, 0xcb400000, v99
        v_dual_fmamk_f32 v100, v228, 0xcb400000, v100 :: v_dual_fmamk_f32 v101, v229, 0xcb400000, v101
        v_dual_fmamk_f32 v102, v228, 0xcb400000, v102 :: v_dual_fmamk_f32 v103, v229, 0xcb400000, v103
        v_dual_fmamk_f32 v104, v230, 0xcb400000, v104 :: v_dual_fmamk_f32 v105, v231, 0xcb400000, v105
        v_dual_fmamk_f32 v106, v230, 0xcb400000, v106 :: v_dual_fmamk_f32 v107, v231, 0xcb400000, v107
        v_dual_fmamk_f32 v108, v230, 0xcb400000, v108 :: v_dual_fmamk_f32 v109, v231, 0xcb400000, v109
        v_dual_fmamk_f32 v110, v230, 0xcb400000, v110 :: v_dual_fmamk_f32 v111, v231, 0xcb400000, v111
        s_wait_dscnt 4
        v_dual_fmac_f32 v16, v96, v144 :: v_dual_fmac_f32 v17, v97, v145
        v_dual_fmac_f32 v18, v98, v146 :: v_dual_fmac_f32 v19, v99, v147
        v_dual_fmac_f32 v20, v100, v148 :: v_dual_fmac_f32 v21, v101, v149
        v_dual_fmac_f32 v22, v102, v150 :: v_dual_fmac_f32 v23, v103, v151
        v_dual_fmac_f32 v48, v104, v144 :: v_dual_fmac_f32 v49, v105, v145
        v_dual_fmac_f32 v50, v106, v146 :: v_dual_fmac_f32 v51, v107, v147
        v_dual_fmac_f32 v52, v108, v148 :: v_dual_fmac_f32 v53, v109, v149
        v_dual_fmac_f32 v54, v110, v150 :: v_dual_fmac_f32 v55, v111, v151
        ds_load_b128 v[144:147], v249 offset:12608
        ds_load_b128 v[148:151], v249 offset:12624
        s_cmp_le_u32 s49, 16
        s_cbranch_scc1 .Lspan1
        ds_load_b128 v[112:115], v6 offset:12672
        ds_load_b128 v[116:119], v6 offset:13184
        ds_load_b128 v[120:123], v6 offset:13696
        ds_load_b128 v[124:127], v6 offset:14208
        s_wait_dscnt 6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[128:129], v[184:185], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[128:129], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[130:131], v[186:187], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[130:131], v[202:203], v[88:95] neg_lo:[1,1,0]
        v_dual_mul_f32 v96, v80, v220 :: v_dual_mul_f32 v97, v81, v220
        v_dual_mul_f32 v98, v82, v220 :: v_dual_mul_f32 v99, v83, v220
        v_dual_mul_f32 v100, v84, v220 :: v_dual_mul_f32 v101, v85, v220
        v_dual_mul_f32 v102, v86, v220 :: v_dual_mul_f32 v103, v87, v220
        v_dual_mul_f32 v104, v88, v224 :: v_dual_mul_f32 v105, v89, v224
        v_dual_mul_f32 v106, v90, v224 :: v_dual_mul_f32 v107, v91, v224
        v_dual_mul_f32 v108, v92, v224 :: v_dual_mul_f32 v109, v93, v224
        v_dual_mul_f32 v110, v94, v224 :: v_dual_mul_f32 v111, v95, v224
        v_wmma_i32_16x16x16_iu8 v[80:87], v[132:133], v[188:189], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[132:133], v[204:205], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[134:135], v[190:191], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[134:135], v[206:207], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v221 :: v_dual_fmac_f32 v97, v81, v221
        v_dual_fmac_f32 v98, v82, v221 :: v_dual_fmac_f32 v99, v83, v221
        v_dual_fmac_f32 v100, v84, v221 :: v_dual_fmac_f32 v101, v85, v221
        v_dual_fmac_f32 v102, v86, v221 :: v_dual_fmac_f32 v103, v87, v221
        v_dual_fmac_f32 v104, v88, v225 :: v_dual_fmac_f32 v105, v89, v225
        v_dual_fmac_f32 v106, v90, v225 :: v_dual_fmac_f32 v107, v91, v225
        v_dual_fmac_f32 v108, v92, v225 :: v_dual_fmac_f32 v109, v93, v225
        v_dual_fmac_f32 v110, v94, v225 :: v_dual_fmac_f32 v111, v95, v225
        v_wmma_i32_16x16x16_iu8 v[80:87], v[136:137], v[192:193], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[136:137], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[138:139], v[194:195], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[138:139], v[210:211], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v222 :: v_dual_fmac_f32 v97, v81, v222
        v_dual_fmac_f32 v98, v82, v222 :: v_dual_fmac_f32 v99, v83, v222
        v_dual_fmac_f32 v100, v84, v222 :: v_dual_fmac_f32 v101, v85, v222
        v_dual_fmac_f32 v102, v86, v222 :: v_dual_fmac_f32 v103, v87, v222
        v_dual_fmac_f32 v104, v88, v226 :: v_dual_fmac_f32 v105, v89, v226
        v_dual_fmac_f32 v106, v90, v226 :: v_dual_fmac_f32 v107, v91, v226
        v_dual_fmac_f32 v108, v92, v226 :: v_dual_fmac_f32 v109, v93, v226
        v_dual_fmac_f32 v110, v94, v226 :: v_dual_fmac_f32 v111, v95, v226
        v_wmma_i32_16x16x16_iu8 v[80:87], v[140:141], v[196:197], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[140:141], v[212:213], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[142:143], v[198:199], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[142:143], v[214:215], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v223 :: v_dual_fmac_f32 v97, v81, v223
        v_dual_fmac_f32 v98, v82, v223 :: v_dual_fmac_f32 v99, v83, v223
        v_dual_fmac_f32 v100, v84, v223 :: v_dual_fmac_f32 v101, v85, v223
        v_dual_fmac_f32 v102, v86, v223 :: v_dual_fmac_f32 v103, v87, v223
        v_dual_fmac_f32 v104, v88, v227 :: v_dual_fmac_f32 v105, v89, v227
        v_dual_fmac_f32 v106, v90, v227 :: v_dual_fmac_f32 v107, v91, v227
        v_dual_fmac_f32 v108, v92, v227 :: v_dual_fmac_f32 v109, v93, v227
        v_dual_fmac_f32 v110, v94, v227 :: v_dual_fmac_f32 v111, v95, v227
        v_dual_fmamk_f32 v96, v228, 0xcb400000, v96 :: v_dual_fmamk_f32 v97, v229, 0xcb400000, v97
        v_dual_fmamk_f32 v98, v228, 0xcb400000, v98 :: v_dual_fmamk_f32 v99, v229, 0xcb400000, v99
        v_dual_fmamk_f32 v100, v228, 0xcb400000, v100 :: v_dual_fmamk_f32 v101, v229, 0xcb400000, v101
        v_dual_fmamk_f32 v102, v228, 0xcb400000, v102 :: v_dual_fmamk_f32 v103, v229, 0xcb400000, v103
        v_dual_fmamk_f32 v104, v230, 0xcb400000, v104 :: v_dual_fmamk_f32 v105, v231, 0xcb400000, v105
        v_dual_fmamk_f32 v106, v230, 0xcb400000, v106 :: v_dual_fmamk_f32 v107, v231, 0xcb400000, v107
        v_dual_fmamk_f32 v108, v230, 0xcb400000, v108 :: v_dual_fmamk_f32 v109, v231, 0xcb400000, v109
        v_dual_fmamk_f32 v110, v230, 0xcb400000, v110 :: v_dual_fmamk_f32 v111, v231, 0xcb400000, v111
        s_wait_dscnt 4
        v_dual_fmac_f32 v24, v96, v144 :: v_dual_fmac_f32 v25, v97, v145
        v_dual_fmac_f32 v26, v98, v146 :: v_dual_fmac_f32 v27, v99, v147
        v_dual_fmac_f32 v28, v100, v148 :: v_dual_fmac_f32 v29, v101, v149
        v_dual_fmac_f32 v30, v102, v150 :: v_dual_fmac_f32 v31, v103, v151
        v_dual_fmac_f32 v56, v104, v144 :: v_dual_fmac_f32 v57, v105, v145
        v_dual_fmac_f32 v58, v106, v146 :: v_dual_fmac_f32 v59, v107, v147
        v_dual_fmac_f32 v60, v108, v148 :: v_dual_fmac_f32 v61, v109, v149
        v_dual_fmac_f32 v62, v110, v150 :: v_dual_fmac_f32 v63, v111, v151
        ds_load_b128 v[144:147], v249 offset:14720
        ds_load_b128 v[148:151], v249 offset:14736
        s_cmp_le_u32 s49, 32
        s_cbranch_scc1 .Lspan1
        ds_load_b128 v[128:131], v6 offset:14784
        ds_load_b128 v[132:135], v6 offset:15296
        ds_load_b128 v[136:139], v6 offset:15808
        ds_load_b128 v[140:143], v6 offset:16320
        s_wait_dscnt 6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[112:113], v[184:185], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[112:113], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[114:115], v[186:187], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[114:115], v[202:203], v[88:95] neg_lo:[1,1,0]
        v_dual_mul_f32 v96, v80, v220 :: v_dual_mul_f32 v97, v81, v220
        v_dual_mul_f32 v98, v82, v220 :: v_dual_mul_f32 v99, v83, v220
        v_dual_mul_f32 v100, v84, v220 :: v_dual_mul_f32 v101, v85, v220
        v_dual_mul_f32 v102, v86, v220 :: v_dual_mul_f32 v103, v87, v220
        v_dual_mul_f32 v104, v88, v224 :: v_dual_mul_f32 v105, v89, v224
        v_dual_mul_f32 v106, v90, v224 :: v_dual_mul_f32 v107, v91, v224
        v_dual_mul_f32 v108, v92, v224 :: v_dual_mul_f32 v109, v93, v224
        v_dual_mul_f32 v110, v94, v224 :: v_dual_mul_f32 v111, v95, v224
        v_wmma_i32_16x16x16_iu8 v[80:87], v[116:117], v[188:189], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[116:117], v[204:205], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[118:119], v[190:191], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[118:119], v[206:207], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v221 :: v_dual_fmac_f32 v97, v81, v221
        v_dual_fmac_f32 v98, v82, v221 :: v_dual_fmac_f32 v99, v83, v221
        v_dual_fmac_f32 v100, v84, v221 :: v_dual_fmac_f32 v101, v85, v221
        v_dual_fmac_f32 v102, v86, v221 :: v_dual_fmac_f32 v103, v87, v221
        v_dual_fmac_f32 v104, v88, v225 :: v_dual_fmac_f32 v105, v89, v225
        v_dual_fmac_f32 v106, v90, v225 :: v_dual_fmac_f32 v107, v91, v225
        v_dual_fmac_f32 v108, v92, v225 :: v_dual_fmac_f32 v109, v93, v225
        v_dual_fmac_f32 v110, v94, v225 :: v_dual_fmac_f32 v111, v95, v225
        v_wmma_i32_16x16x16_iu8 v[80:87], v[120:121], v[192:193], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[120:121], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[122:123], v[194:195], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[122:123], v[210:211], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v222 :: v_dual_fmac_f32 v97, v81, v222
        v_dual_fmac_f32 v98, v82, v222 :: v_dual_fmac_f32 v99, v83, v222
        v_dual_fmac_f32 v100, v84, v222 :: v_dual_fmac_f32 v101, v85, v222
        v_dual_fmac_f32 v102, v86, v222 :: v_dual_fmac_f32 v103, v87, v222
        v_dual_fmac_f32 v104, v88, v226 :: v_dual_fmac_f32 v105, v89, v226
        v_dual_fmac_f32 v106, v90, v226 :: v_dual_fmac_f32 v107, v91, v226
        v_dual_fmac_f32 v108, v92, v226 :: v_dual_fmac_f32 v109, v93, v226
        v_dual_fmac_f32 v110, v94, v226 :: v_dual_fmac_f32 v111, v95, v226
        v_wmma_i32_16x16x16_iu8 v[80:87], v[124:125], v[196:197], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[124:125], v[212:213], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[126:127], v[198:199], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[126:127], v[214:215], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v223 :: v_dual_fmac_f32 v97, v81, v223
        v_dual_fmac_f32 v98, v82, v223 :: v_dual_fmac_f32 v99, v83, v223
        v_dual_fmac_f32 v100, v84, v223 :: v_dual_fmac_f32 v101, v85, v223
        v_dual_fmac_f32 v102, v86, v223 :: v_dual_fmac_f32 v103, v87, v223
        v_dual_fmac_f32 v104, v88, v227 :: v_dual_fmac_f32 v105, v89, v227
        v_dual_fmac_f32 v106, v90, v227 :: v_dual_fmac_f32 v107, v91, v227
        v_dual_fmac_f32 v108, v92, v227 :: v_dual_fmac_f32 v109, v93, v227
        v_dual_fmac_f32 v110, v94, v227 :: v_dual_fmac_f32 v111, v95, v227
        v_dual_fmamk_f32 v96, v228, 0xcb400000, v96 :: v_dual_fmamk_f32 v97, v229, 0xcb400000, v97
        v_dual_fmamk_f32 v98, v228, 0xcb400000, v98 :: v_dual_fmamk_f32 v99, v229, 0xcb400000, v99
        v_dual_fmamk_f32 v100, v228, 0xcb400000, v100 :: v_dual_fmamk_f32 v101, v229, 0xcb400000, v101
        v_dual_fmamk_f32 v102, v228, 0xcb400000, v102 :: v_dual_fmamk_f32 v103, v229, 0xcb400000, v103
        v_dual_fmamk_f32 v104, v230, 0xcb400000, v104 :: v_dual_fmamk_f32 v105, v231, 0xcb400000, v105
        v_dual_fmamk_f32 v106, v230, 0xcb400000, v106 :: v_dual_fmamk_f32 v107, v231, 0xcb400000, v107
        v_dual_fmamk_f32 v108, v230, 0xcb400000, v108 :: v_dual_fmamk_f32 v109, v231, 0xcb400000, v109
        v_dual_fmamk_f32 v110, v230, 0xcb400000, v110 :: v_dual_fmamk_f32 v111, v231, 0xcb400000, v111
        s_wait_dscnt 4
        v_dual_fmac_f32 v32, v96, v144 :: v_dual_fmac_f32 v33, v97, v145
        v_dual_fmac_f32 v34, v98, v146 :: v_dual_fmac_f32 v35, v99, v147
        v_dual_fmac_f32 v36, v100, v148 :: v_dual_fmac_f32 v37, v101, v149
        v_dual_fmac_f32 v38, v102, v150 :: v_dual_fmac_f32 v39, v103, v151
        v_dual_fmac_f32 v64, v104, v144 :: v_dual_fmac_f32 v65, v105, v145
        v_dual_fmac_f32 v66, v106, v146 :: v_dual_fmac_f32 v67, v107, v147
        v_dual_fmac_f32 v68, v108, v148 :: v_dual_fmac_f32 v69, v109, v149
        v_dual_fmac_f32 v70, v110, v150 :: v_dual_fmac_f32 v71, v111, v151
        ds_load_b128 v[144:147], v249 offset:16832
        ds_load_b128 v[148:151], v249 offset:16848
        s_cmp_le_u32 s49, 48
        s_cbranch_scc1 .Lspan1
        s_wait_dscnt 2
        v_wmma_i32_16x16x16_iu8 v[80:87], v[128:129], v[184:185], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[128:129], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[130:131], v[186:187], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[130:131], v[202:203], v[88:95] neg_lo:[1,1,0]
        v_dual_mul_f32 v96, v80, v220 :: v_dual_mul_f32 v97, v81, v220
        v_dual_mul_f32 v98, v82, v220 :: v_dual_mul_f32 v99, v83, v220
        v_dual_mul_f32 v100, v84, v220 :: v_dual_mul_f32 v101, v85, v220
        v_dual_mul_f32 v102, v86, v220 :: v_dual_mul_f32 v103, v87, v220
        v_dual_mul_f32 v104, v88, v224 :: v_dual_mul_f32 v105, v89, v224
        v_dual_mul_f32 v106, v90, v224 :: v_dual_mul_f32 v107, v91, v224
        v_dual_mul_f32 v108, v92, v224 :: v_dual_mul_f32 v109, v93, v224
        v_dual_mul_f32 v110, v94, v224 :: v_dual_mul_f32 v111, v95, v224
        v_wmma_i32_16x16x16_iu8 v[80:87], v[132:133], v[188:189], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[132:133], v[204:205], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[134:135], v[190:191], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[134:135], v[206:207], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v221 :: v_dual_fmac_f32 v97, v81, v221
        v_dual_fmac_f32 v98, v82, v221 :: v_dual_fmac_f32 v99, v83, v221
        v_dual_fmac_f32 v100, v84, v221 :: v_dual_fmac_f32 v101, v85, v221
        v_dual_fmac_f32 v102, v86, v221 :: v_dual_fmac_f32 v103, v87, v221
        v_dual_fmac_f32 v104, v88, v225 :: v_dual_fmac_f32 v105, v89, v225
        v_dual_fmac_f32 v106, v90, v225 :: v_dual_fmac_f32 v107, v91, v225
        v_dual_fmac_f32 v108, v92, v225 :: v_dual_fmac_f32 v109, v93, v225
        v_dual_fmac_f32 v110, v94, v225 :: v_dual_fmac_f32 v111, v95, v225
        v_wmma_i32_16x16x16_iu8 v[80:87], v[136:137], v[192:193], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[136:137], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[138:139], v[194:195], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[138:139], v[210:211], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v222 :: v_dual_fmac_f32 v97, v81, v222
        v_dual_fmac_f32 v98, v82, v222 :: v_dual_fmac_f32 v99, v83, v222
        v_dual_fmac_f32 v100, v84, v222 :: v_dual_fmac_f32 v101, v85, v222
        v_dual_fmac_f32 v102, v86, v222 :: v_dual_fmac_f32 v103, v87, v222
        v_dual_fmac_f32 v104, v88, v226 :: v_dual_fmac_f32 v105, v89, v226
        v_dual_fmac_f32 v106, v90, v226 :: v_dual_fmac_f32 v107, v91, v226
        v_dual_fmac_f32 v108, v92, v226 :: v_dual_fmac_f32 v109, v93, v226
        v_dual_fmac_f32 v110, v94, v226 :: v_dual_fmac_f32 v111, v95, v226
        v_wmma_i32_16x16x16_iu8 v[80:87], v[140:141], v[196:197], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[140:141], v[212:213], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[142:143], v[198:199], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[142:143], v[214:215], v[88:95] neg_lo:[1,1,0]
        v_dual_fmac_f32 v96, v80, v223 :: v_dual_fmac_f32 v97, v81, v223
        v_dual_fmac_f32 v98, v82, v223 :: v_dual_fmac_f32 v99, v83, v223
        v_dual_fmac_f32 v100, v84, v223 :: v_dual_fmac_f32 v101, v85, v223
        v_dual_fmac_f32 v102, v86, v223 :: v_dual_fmac_f32 v103, v87, v223
        v_dual_fmac_f32 v104, v88, v227 :: v_dual_fmac_f32 v105, v89, v227
        v_dual_fmac_f32 v106, v90, v227 :: v_dual_fmac_f32 v107, v91, v227
        v_dual_fmac_f32 v108, v92, v227 :: v_dual_fmac_f32 v109, v93, v227
        v_dual_fmac_f32 v110, v94, v227 :: v_dual_fmac_f32 v111, v95, v227
        v_dual_fmamk_f32 v96, v228, 0xcb400000, v96 :: v_dual_fmamk_f32 v97, v229, 0xcb400000, v97
        v_dual_fmamk_f32 v98, v228, 0xcb400000, v98 :: v_dual_fmamk_f32 v99, v229, 0xcb400000, v99
        v_dual_fmamk_f32 v100, v228, 0xcb400000, v100 :: v_dual_fmamk_f32 v101, v229, 0xcb400000, v101
        v_dual_fmamk_f32 v102, v228, 0xcb400000, v102 :: v_dual_fmamk_f32 v103, v229, 0xcb400000, v103
        v_dual_fmamk_f32 v104, v230, 0xcb400000, v104 :: v_dual_fmamk_f32 v105, v231, 0xcb400000, v105
        v_dual_fmamk_f32 v106, v230, 0xcb400000, v106 :: v_dual_fmamk_f32 v107, v231, 0xcb400000, v107
        v_dual_fmamk_f32 v108, v230, 0xcb400000, v108 :: v_dual_fmamk_f32 v109, v231, 0xcb400000, v109
        v_dual_fmamk_f32 v110, v230, 0xcb400000, v110 :: v_dual_fmamk_f32 v111, v231, 0xcb400000, v111
        s_wait_dscnt 0
        v_dual_fmac_f32 v40, v96, v144 :: v_dual_fmac_f32 v41, v97, v145
        v_dual_fmac_f32 v42, v98, v146 :: v_dual_fmac_f32 v43, v99, v147
        v_dual_fmac_f32 v44, v100, v148 :: v_dual_fmac_f32 v45, v101, v149
        v_dual_fmac_f32 v46, v102, v150 :: v_dual_fmac_f32 v47, v103, v151
        v_dual_fmac_f32 v72, v104, v144 :: v_dual_fmac_f32 v73, v105, v145
        v_dual_fmac_f32 v74, v106, v146 :: v_dual_fmac_f32 v75, v107, v147
        v_dual_fmac_f32 v76, v108, v148 :: v_dual_fmac_f32 v77, v109, v149
        v_dual_fmac_f32 v78, v110, v150 :: v_dual_fmac_f32 v79, v111, v151
.Lspan1:
        s_wait_dscnt 0
        s_wait_loadcnt 16
        ds_store_b64 v5, v[232:233] offset:0
        ds_store_b64 v5, v[234:235] offset:256
        ds_store_b64 v5, v[236:237] offset:512
        ds_store_b64 v5, v[238:239] offset:768
        ds_store_b64 v5, v[240:241] offset:1024
        ds_store_b64 v5, v[242:243] offset:1280
        ds_store_b64 v5, v[244:245] offset:1536
        ds_store_b64 v5, v[246:247] offset:1792
        ds_store_b32 v7, v248 offset:2048
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
        s_sub_u32 s40, s40, 1
        s_cmp_eq_u32 s40, 0
        s_cbranch_scc0 .Lturn
        // the last turn's loads land in registers the stores use
        s_wait_loadcnt 0
        s_lshl_b32 s28, s27, 7
        s_add_u32 s8, s8, s28
        s_addc_u32 s9, s9, 0
        v_and_b32 v5, 15, v0
        v_lshlrev_b32 v5, 2, v5
        v_lshrrev_b32 v6, 4, v0
        v_lshlrev_b32 v6, 3, v6
        v_mul_u32_u24 v7, s17, v6
        v_add_nc_u32 v5, v5, v7
        // v5 the lane's place in its token's row, v6 the token
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v16, s[8:9] offset:0
        global_store_dword v5, v48, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v17, s[8:9] offset:0
        global_store_dword v5, v49, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v18, s[8:9] offset:0
        global_store_dword v5, v50, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v19, s[8:9] offset:0
        global_store_dword v5, v51, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v20, s[8:9] offset:0
        global_store_dword v5, v52, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v21, s[8:9] offset:0
        global_store_dword v5, v53, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v22, s[8:9] offset:0
        global_store_dword v5, v54, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v23, s[8:9] offset:0
        global_store_dword v5, v55, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s49, 16
        s_cbranch_scc1 .Ldone
        v_add_nc_u32 v6, 9, v6
        s_mul_i32 s28, s17, 9
        v_add_nc_u32 v5, s28, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v24, s[8:9] offset:0
        global_store_dword v5, v56, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v25, s[8:9] offset:0
        global_store_dword v5, v57, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v26, s[8:9] offset:0
        global_store_dword v5, v58, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v27, s[8:9] offset:0
        global_store_dword v5, v59, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v28, s[8:9] offset:0
        global_store_dword v5, v60, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v29, s[8:9] offset:0
        global_store_dword v5, v61, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v30, s[8:9] offset:0
        global_store_dword v5, v62, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v31, s[8:9] offset:0
        global_store_dword v5, v63, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s49, 32
        s_cbranch_scc1 .Ldone
        v_add_nc_u32 v6, 9, v6
        s_mul_i32 s28, s17, 9
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s28, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v32, s[8:9] offset:0
        global_store_dword v5, v64, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v33, s[8:9] offset:0
        global_store_dword v5, v65, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v34, s[8:9] offset:0
        global_store_dword v5, v66, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v35, s[8:9] offset:0
        global_store_dword v5, v67, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v36, s[8:9] offset:0
        global_store_dword v5, v68, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v37, s[8:9] offset:0
        global_store_dword v5, v69, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v38, s[8:9] offset:0
        global_store_dword v5, v70, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v39, s[8:9] offset:0
        global_store_dword v5, v71, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s49, 48
        s_cbranch_scc1 .Ldone
        v_add_nc_u32 v6, 9, v6
        s_mul_i32 s28, s17, 9
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s28, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v40, s[8:9] offset:0
        global_store_dword v5, v72, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v41, s[8:9] offset:0
        global_store_dword v5, v73, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v42, s[8:9] offset:0
        global_store_dword v5, v74, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v43, s[8:9] offset:0
        global_store_dword v5, v75, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v44, s[8:9] offset:0
        global_store_dword v5, v76, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v45, s[8:9] offset:0
        global_store_dword v5, v77, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v46, s[8:9] offset:0
        global_store_dword v5, v78, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v47, s[8:9] offset:0
        global_store_dword v5, v79, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
.Ldone:
        s_endpgm
