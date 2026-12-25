// =============================================================================
// File: fp8_channel_t256_gfx1201_v1.s
// Description: Project-owned gfx1201 FP8 W8A8 prompt product of a release's FP8 matrices as released (resident code 199, fp8-e4m3-channel, TF-P02-139) on v_wmma_f32_16x16x16_fp8_fp8: eight waves multiply 128 rows by 256 tokens, four row tiles by four token tiles a wave; the codes are staged once a 64-value slab through the group segment in fragment order, the E4M3 activations read straight into the matrix operands; each value is one accumulator over the contraction in ascending sixteen-value groups, times its row's scale and then its token's.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj fp8_channel_t256_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dwordx2 s[30:31], s[0:1], 0x38
        s_load_dwordx2 s[36:37], s[0:1], 0x40
        s_load_dword s32, s[0:1], 0x50
        s_load_dword s25, s[0:1], 0x78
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
        s_mul_i32 s18, s10, 256
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 256, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        // the staging row t / 2 and half t % 2, and the row's step-zero codes of its half
        v_lshrrev_b32 v5, 1, v0
        v_and_b32 v6, 1, v0
        v_add_u32 v9, s17, v5
        v_lshrrev_b32 v10, s25, v9
        v_mul_lo_u32 v223, s18, v10
        v_and_b32 v10, s27, v9
        v_mul_u32_u24 v10, 256, v10
        v_add_u32 v223, v10, v223
        v_lshlrev_b32 v11, 5, v6
        v_add_u32 v223, v11, v223
        // step zero's codes of this thread's half of its four slabs
        global_load_dwordx4 v[184:187], v223, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v223, s[6:7] offset:16
        global_load_dwordx4 v[192:195], v223, s[6:7] offset:64
        global_load_dwordx4 v[196:199], v223, s[6:7] offset:80
        global_load_dwordx4 v[200:203], v223, s[6:7] offset:128
        global_load_dwordx4 v[204:207], v223, s[6:7] offset:144
        global_load_dwordx4 v[208:211], v223, s[6:7] offset:192
        global_load_dwordx4 v[212:215], v223, s[6:7] offset:208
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
        v_lshlrev_b32 v222, 3, v1
        // the wave's row tiles 4w..4w+3: two kilobytes on for the third and fourth
        s_lshl_b32 s39, s28, 12
        v_add_u32 v221, s39, v222
        v_add_u32 v224, 2048, v221
        // the staging store: row tile r / 16, lane r % 16, the half's two groups at 512 h
        v_lshrrev_b32 v11, 4, v5
        v_lshlrev_b32 v11, 10, v11
        v_and_b32 v12, 15, v5
        v_lshl_add_u32 v11, v12, 3, v11
        v_lshlrev_b32 v12, 9, v6
        v_add_u32 v220, v12, v11
        s_add_i32 s24, s10, -1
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
        s_mov_b32 s21, 0
.Lstep:
        // slab 0: the wave's activation fragments
        global_load_dwordx2 v[136:137], v222, s[40:41] offset:0
        global_load_dwordx2 v[138:139], v222, s[40:41] offset:256
        global_load_dwordx2 v[140:141], v222, s[40:41] offset:512
        global_load_dwordx2 v[142:143], v222, s[40:41] offset:768
        global_load_dwordx2 v[144:145], v222, s[42:43] offset:0
        global_load_dwordx2 v[146:147], v222, s[42:43] offset:256
        global_load_dwordx2 v[148:149], v222, s[42:43] offset:512
        global_load_dwordx2 v[150:151], v222, s[42:43] offset:768
        global_load_dwordx2 v[152:153], v222, s[44:45] offset:0
        global_load_dwordx2 v[154:155], v222, s[44:45] offset:256
        global_load_dwordx2 v[156:157], v222, s[44:45] offset:512
        global_load_dwordx2 v[158:159], v222, s[44:45] offset:768
        global_load_dwordx2 v[160:161], v222, s[46:47] offset:0
        global_load_dwordx2 v[162:163], v222, s[46:47] offset:256
        global_load_dwordx2 v[164:165], v222, s[46:47] offset:512
        global_load_dwordx2 v[166:167], v222, s[46:47] offset:768
        v_add_u32 v222, 1024, v222
        s_wait_loadcnt 0x10
        // the slab's two groups of this row: eight codes a lane, two lanes a group
        ds_store_b64 v220, v[184:185] offset:0
        ds_store_b64 v220, v[186:187] offset:128
        ds_store_b64 v220, v[188:189] offset:256
        ds_store_b64 v220, v[190:191] offset:384
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        ds_load_b64 v[168:169], v221 offset:0
        ds_load_b64 v[170:171], v221 offset:1024
        ds_load_b64 v[172:173], v224 offset:0
        ds_load_b64 v[174:175], v224 offset:1024
        ds_load_b64 v[176:177], v221 offset:256
        ds_load_b64 v[178:179], v221 offset:1280
        ds_load_b64 v[180:181], v224 offset:256
        ds_load_b64 v[182:183], v224 offset:1280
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
        ds_load_b64 v[168:169], v221 offset:512
        ds_load_b64 v[170:171], v221 offset:1536
        ds_load_b64 v[172:173], v224 offset:512
        ds_load_b64 v[174:175], v224 offset:1536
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
        ds_load_b64 v[176:177], v221 offset:768
        ds_load_b64 v[178:179], v221 offset:1792
        ds_load_b64 v[180:181], v224 offset:768
        ds_load_b64 v[182:183], v224 offset:1792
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
        global_load_dwordx2 v[136:137], v222, s[40:41] offset:0
        global_load_dwordx2 v[138:139], v222, s[40:41] offset:256
        global_load_dwordx2 v[140:141], v222, s[40:41] offset:512
        global_load_dwordx2 v[142:143], v222, s[40:41] offset:768
        global_load_dwordx2 v[144:145], v222, s[42:43] offset:0
        global_load_dwordx2 v[146:147], v222, s[42:43] offset:256
        global_load_dwordx2 v[148:149], v222, s[42:43] offset:512
        global_load_dwordx2 v[150:151], v222, s[42:43] offset:768
        global_load_dwordx2 v[152:153], v222, s[44:45] offset:0
        global_load_dwordx2 v[154:155], v222, s[44:45] offset:256
        global_load_dwordx2 v[156:157], v222, s[44:45] offset:512
        global_load_dwordx2 v[158:159], v222, s[44:45] offset:768
        global_load_dwordx2 v[160:161], v222, s[46:47] offset:0
        global_load_dwordx2 v[162:163], v222, s[46:47] offset:256
        global_load_dwordx2 v[164:165], v222, s[46:47] offset:512
        global_load_dwordx2 v[166:167], v222, s[46:47] offset:768
        v_add_u32 v222, 1024, v222
        // the slab's two groups of this row: eight codes a lane, two lanes a group
        ds_store_b64 v220, v[192:193] offset:8192
        ds_store_b64 v220, v[194:195] offset:8320
        ds_store_b64 v220, v[196:197] offset:8448
        ds_store_b64 v220, v[198:199] offset:8576
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x0
        ds_load_b64 v[168:169], v221 offset:8192
        ds_load_b64 v[170:171], v221 offset:9216
        ds_load_b64 v[172:173], v224 offset:8192
        ds_load_b64 v[174:175], v224 offset:9216
        ds_load_b64 v[176:177], v221 offset:8448
        ds_load_b64 v[178:179], v221 offset:9472
        ds_load_b64 v[180:181], v224 offset:8448
        ds_load_b64 v[182:183], v224 offset:9472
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
        ds_load_b64 v[168:169], v221 offset:8704
        ds_load_b64 v[170:171], v221 offset:9728
        ds_load_b64 v[172:173], v224 offset:8704
        ds_load_b64 v[174:175], v224 offset:9728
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
        ds_load_b64 v[176:177], v221 offset:8960
        ds_load_b64 v[178:179], v221 offset:9984
        ds_load_b64 v[180:181], v224 offset:8960
        ds_load_b64 v[182:183], v224 offset:9984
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
        global_load_dwordx2 v[136:137], v222, s[40:41] offset:0
        global_load_dwordx2 v[138:139], v222, s[40:41] offset:256
        global_load_dwordx2 v[140:141], v222, s[40:41] offset:512
        global_load_dwordx2 v[142:143], v222, s[40:41] offset:768
        global_load_dwordx2 v[144:145], v222, s[42:43] offset:0
        global_load_dwordx2 v[146:147], v222, s[42:43] offset:256
        global_load_dwordx2 v[148:149], v222, s[42:43] offset:512
        global_load_dwordx2 v[150:151], v222, s[42:43] offset:768
        global_load_dwordx2 v[152:153], v222, s[44:45] offset:0
        global_load_dwordx2 v[154:155], v222, s[44:45] offset:256
        global_load_dwordx2 v[156:157], v222, s[44:45] offset:512
        global_load_dwordx2 v[158:159], v222, s[44:45] offset:768
        global_load_dwordx2 v[160:161], v222, s[46:47] offset:0
        global_load_dwordx2 v[162:163], v222, s[46:47] offset:256
        global_load_dwordx2 v[164:165], v222, s[46:47] offset:512
        global_load_dwordx2 v[166:167], v222, s[46:47] offset:768
        v_add_u32 v222, 1024, v222
        // the slab's two groups of this row: eight codes a lane, two lanes a group
        ds_store_b64 v220, v[200:201] offset:0
        ds_store_b64 v220, v[202:203] offset:128
        ds_store_b64 v220, v[204:205] offset:256
        ds_store_b64 v220, v[206:207] offset:384
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x0
        ds_load_b64 v[168:169], v221 offset:0
        ds_load_b64 v[170:171], v221 offset:1024
        ds_load_b64 v[172:173], v224 offset:0
        ds_load_b64 v[174:175], v224 offset:1024
        ds_load_b64 v[176:177], v221 offset:256
        ds_load_b64 v[178:179], v221 offset:1280
        ds_load_b64 v[180:181], v224 offset:256
        ds_load_b64 v[182:183], v224 offset:1280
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
        ds_load_b64 v[168:169], v221 offset:512
        ds_load_b64 v[170:171], v221 offset:1536
        ds_load_b64 v[172:173], v224 offset:512
        ds_load_b64 v[174:175], v224 offset:1536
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
        ds_load_b64 v[176:177], v221 offset:768
        ds_load_b64 v[178:179], v221 offset:1792
        ds_load_b64 v[180:181], v224 offset:768
        ds_load_b64 v[182:183], v224 offset:1792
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
        global_load_dwordx2 v[136:137], v222, s[40:41] offset:0
        global_load_dwordx2 v[138:139], v222, s[40:41] offset:256
        global_load_dwordx2 v[140:141], v222, s[40:41] offset:512
        global_load_dwordx2 v[142:143], v222, s[40:41] offset:768
        global_load_dwordx2 v[144:145], v222, s[42:43] offset:0
        global_load_dwordx2 v[146:147], v222, s[42:43] offset:256
        global_load_dwordx2 v[148:149], v222, s[42:43] offset:512
        global_load_dwordx2 v[150:151], v222, s[42:43] offset:768
        global_load_dwordx2 v[152:153], v222, s[44:45] offset:0
        global_load_dwordx2 v[154:155], v222, s[44:45] offset:256
        global_load_dwordx2 v[156:157], v222, s[44:45] offset:512
        global_load_dwordx2 v[158:159], v222, s[44:45] offset:768
        global_load_dwordx2 v[160:161], v222, s[46:47] offset:0
        global_load_dwordx2 v[162:163], v222, s[46:47] offset:256
        global_load_dwordx2 v[164:165], v222, s[46:47] offset:512
        global_load_dwordx2 v[166:167], v222, s[46:47] offset:768
        v_add_u32 v222, 1024, v222
        // the slab's two groups of this row: eight codes a lane, two lanes a group
        ds_store_b64 v220, v[208:209] offset:8192
        ds_store_b64 v220, v[210:211] offset:8320
        ds_store_b64 v220, v[212:213] offset:8448
        ds_store_b64 v220, v[214:215] offset:8576
        // the next step's codes, the last step's again on the last
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s24
        s_cselect_b32 s39, s26, 0
        s_wait_alu 0xfffe
        v_add_u32 v223, s39, v223
        global_load_dwordx4 v[184:187], v223, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v223, s[6:7] offset:16
        global_load_dwordx4 v[192:195], v223, s[6:7] offset:64
        global_load_dwordx4 v[196:199], v223, s[6:7] offset:80
        global_load_dwordx4 v[200:203], v223, s[6:7] offset:128
        global_load_dwordx4 v[204:207], v223, s[6:7] offset:144
        global_load_dwordx4 v[208:211], v223, s[6:7] offset:192
        global_load_dwordx4 v[212:215], v223, s[6:7] offset:208
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x8
        ds_load_b64 v[168:169], v221 offset:8192
        ds_load_b64 v[170:171], v221 offset:9216
        ds_load_b64 v[172:173], v224 offset:8192
        ds_load_b64 v[174:175], v224 offset:9216
        ds_load_b64 v[176:177], v221 offset:8448
        ds_load_b64 v[178:179], v221 offset:9472
        ds_load_b64 v[180:181], v224 offset:8448
        ds_load_b64 v[182:183], v224 offset:9472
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
        ds_load_b64 v[168:169], v221 offset:8704
        ds_load_b64 v[170:171], v221 offset:9728
        ds_load_b64 v[172:173], v224 offset:8704
        ds_load_b64 v[174:175], v224 offset:9728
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
        ds_load_b64 v[176:177], v221 offset:8960
        ds_load_b64 v[178:179], v221 offset:9984
        ds_load_b64 v[180:181], v224 offset:8960
        ds_load_b64 v[182:183], v224 offset:9984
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
        // each value times its row's scale and then its token's (the last step's codes
        // loaded again are in flight into the registers the row scales take)
        s_wait_loadcnt 0x0
        s_lshl_b32 s39, s29, 6
        s_wait_alu 0xfffe
        s_add_u32 s39, s39, s19
        s_wait_alu 0xfffe
        v_add_u32 v216, s39, v3
        v_lshlrev_b32 v217, 2, v216
        global_load_dword v136, v217, s[30:31] offset:0
        global_load_dword v137, v217, s[30:31] offset:64
        global_load_dword v138, v217, s[30:31] offset:128
        global_load_dword v139, v217, s[30:31] offset:192
        s_lshl_b32 s40, s28, 6
        s_add_u32 s40, s40, s17
        v_lshlrev_b32 v218, 3, v4
        v_add_u32 v218, s40, v218
        v_lshlrev_b32 v219, 2, v218
        global_load_dwordx4 v[184:187], v219, s[36:37] offset:0
        global_load_dwordx4 v[188:191], v219, s[36:37] offset:16
        global_load_dwordx4 v[192:195], v219, s[36:37] offset:64
        global_load_dwordx4 v[196:199], v219, s[36:37] offset:80
        global_load_dwordx4 v[200:203], v219, s[36:37] offset:128
        global_load_dwordx4 v[204:207], v219, s[36:37] offset:144
        global_load_dwordx4 v[208:211], v219, s[36:37] offset:192
        global_load_dwordx4 v[212:215], v219, s[36:37] offset:208
        s_wait_loadcnt 0x0
        v_mul_f32 v8, v8, v184
        v_mul_f32 v8, v8, v136
        v_mul_f32 v9, v9, v185
        v_mul_f32 v9, v9, v136
        v_mul_f32 v10, v10, v186
        v_mul_f32 v10, v10, v136
        v_mul_f32 v11, v11, v187
        v_mul_f32 v11, v11, v136
        v_mul_f32 v12, v12, v188
        v_mul_f32 v12, v12, v136
        v_mul_f32 v13, v13, v189
        v_mul_f32 v13, v13, v136
        v_mul_f32 v14, v14, v190
        v_mul_f32 v14, v14, v136
        v_mul_f32 v15, v15, v191
        v_mul_f32 v15, v15, v136
        v_mul_f32 v16, v16, v192
        v_mul_f32 v16, v16, v136
        v_mul_f32 v17, v17, v193
        v_mul_f32 v17, v17, v136
        v_mul_f32 v18, v18, v194
        v_mul_f32 v18, v18, v136
        v_mul_f32 v19, v19, v195
        v_mul_f32 v19, v19, v136
        v_mul_f32 v20, v20, v196
        v_mul_f32 v20, v20, v136
        v_mul_f32 v21, v21, v197
        v_mul_f32 v21, v21, v136
        v_mul_f32 v22, v22, v198
        v_mul_f32 v22, v22, v136
        v_mul_f32 v23, v23, v199
        v_mul_f32 v23, v23, v136
        v_mul_f32 v24, v24, v200
        v_mul_f32 v24, v24, v136
        v_mul_f32 v25, v25, v201
        v_mul_f32 v25, v25, v136
        v_mul_f32 v26, v26, v202
        v_mul_f32 v26, v26, v136
        v_mul_f32 v27, v27, v203
        v_mul_f32 v27, v27, v136
        v_mul_f32 v28, v28, v204
        v_mul_f32 v28, v28, v136
        v_mul_f32 v29, v29, v205
        v_mul_f32 v29, v29, v136
        v_mul_f32 v30, v30, v206
        v_mul_f32 v30, v30, v136
        v_mul_f32 v31, v31, v207
        v_mul_f32 v31, v31, v136
        v_mul_f32 v32, v32, v208
        v_mul_f32 v32, v32, v136
        v_mul_f32 v33, v33, v209
        v_mul_f32 v33, v33, v136
        v_mul_f32 v34, v34, v210
        v_mul_f32 v34, v34, v136
        v_mul_f32 v35, v35, v211
        v_mul_f32 v35, v35, v136
        v_mul_f32 v36, v36, v212
        v_mul_f32 v36, v36, v136
        v_mul_f32 v37, v37, v213
        v_mul_f32 v37, v37, v136
        v_mul_f32 v38, v38, v214
        v_mul_f32 v38, v38, v136
        v_mul_f32 v39, v39, v215
        v_mul_f32 v39, v39, v136
        v_mul_f32 v40, v40, v184
        v_mul_f32 v40, v40, v137
        v_mul_f32 v41, v41, v185
        v_mul_f32 v41, v41, v137
        v_mul_f32 v42, v42, v186
        v_mul_f32 v42, v42, v137
        v_mul_f32 v43, v43, v187
        v_mul_f32 v43, v43, v137
        v_mul_f32 v44, v44, v188
        v_mul_f32 v44, v44, v137
        v_mul_f32 v45, v45, v189
        v_mul_f32 v45, v45, v137
        v_mul_f32 v46, v46, v190
        v_mul_f32 v46, v46, v137
        v_mul_f32 v47, v47, v191
        v_mul_f32 v47, v47, v137
        v_mul_f32 v48, v48, v192
        v_mul_f32 v48, v48, v137
        v_mul_f32 v49, v49, v193
        v_mul_f32 v49, v49, v137
        v_mul_f32 v50, v50, v194
        v_mul_f32 v50, v50, v137
        v_mul_f32 v51, v51, v195
        v_mul_f32 v51, v51, v137
        v_mul_f32 v52, v52, v196
        v_mul_f32 v52, v52, v137
        v_mul_f32 v53, v53, v197
        v_mul_f32 v53, v53, v137
        v_mul_f32 v54, v54, v198
        v_mul_f32 v54, v54, v137
        v_mul_f32 v55, v55, v199
        v_mul_f32 v55, v55, v137
        v_mul_f32 v56, v56, v200
        v_mul_f32 v56, v56, v137
        v_mul_f32 v57, v57, v201
        v_mul_f32 v57, v57, v137
        v_mul_f32 v58, v58, v202
        v_mul_f32 v58, v58, v137
        v_mul_f32 v59, v59, v203
        v_mul_f32 v59, v59, v137
        v_mul_f32 v60, v60, v204
        v_mul_f32 v60, v60, v137
        v_mul_f32 v61, v61, v205
        v_mul_f32 v61, v61, v137
        v_mul_f32 v62, v62, v206
        v_mul_f32 v62, v62, v137
        v_mul_f32 v63, v63, v207
        v_mul_f32 v63, v63, v137
        v_mul_f32 v64, v64, v208
        v_mul_f32 v64, v64, v137
        v_mul_f32 v65, v65, v209
        v_mul_f32 v65, v65, v137
        v_mul_f32 v66, v66, v210
        v_mul_f32 v66, v66, v137
        v_mul_f32 v67, v67, v211
        v_mul_f32 v67, v67, v137
        v_mul_f32 v68, v68, v212
        v_mul_f32 v68, v68, v137
        v_mul_f32 v69, v69, v213
        v_mul_f32 v69, v69, v137
        v_mul_f32 v70, v70, v214
        v_mul_f32 v70, v70, v137
        v_mul_f32 v71, v71, v215
        v_mul_f32 v71, v71, v137
        v_mul_f32 v72, v72, v184
        v_mul_f32 v72, v72, v138
        v_mul_f32 v73, v73, v185
        v_mul_f32 v73, v73, v138
        v_mul_f32 v74, v74, v186
        v_mul_f32 v74, v74, v138
        v_mul_f32 v75, v75, v187
        v_mul_f32 v75, v75, v138
        v_mul_f32 v76, v76, v188
        v_mul_f32 v76, v76, v138
        v_mul_f32 v77, v77, v189
        v_mul_f32 v77, v77, v138
        v_mul_f32 v78, v78, v190
        v_mul_f32 v78, v78, v138
        v_mul_f32 v79, v79, v191
        v_mul_f32 v79, v79, v138
        v_mul_f32 v80, v80, v192
        v_mul_f32 v80, v80, v138
        v_mul_f32 v81, v81, v193
        v_mul_f32 v81, v81, v138
        v_mul_f32 v82, v82, v194
        v_mul_f32 v82, v82, v138
        v_mul_f32 v83, v83, v195
        v_mul_f32 v83, v83, v138
        v_mul_f32 v84, v84, v196
        v_mul_f32 v84, v84, v138
        v_mul_f32 v85, v85, v197
        v_mul_f32 v85, v85, v138
        v_mul_f32 v86, v86, v198
        v_mul_f32 v86, v86, v138
        v_mul_f32 v87, v87, v199
        v_mul_f32 v87, v87, v138
        v_mul_f32 v88, v88, v200
        v_mul_f32 v88, v88, v138
        v_mul_f32 v89, v89, v201
        v_mul_f32 v89, v89, v138
        v_mul_f32 v90, v90, v202
        v_mul_f32 v90, v90, v138
        v_mul_f32 v91, v91, v203
        v_mul_f32 v91, v91, v138
        v_mul_f32 v92, v92, v204
        v_mul_f32 v92, v92, v138
        v_mul_f32 v93, v93, v205
        v_mul_f32 v93, v93, v138
        v_mul_f32 v94, v94, v206
        v_mul_f32 v94, v94, v138
        v_mul_f32 v95, v95, v207
        v_mul_f32 v95, v95, v138
        v_mul_f32 v96, v96, v208
        v_mul_f32 v96, v96, v138
        v_mul_f32 v97, v97, v209
        v_mul_f32 v97, v97, v138
        v_mul_f32 v98, v98, v210
        v_mul_f32 v98, v98, v138
        v_mul_f32 v99, v99, v211
        v_mul_f32 v99, v99, v138
        v_mul_f32 v100, v100, v212
        v_mul_f32 v100, v100, v138
        v_mul_f32 v101, v101, v213
        v_mul_f32 v101, v101, v138
        v_mul_f32 v102, v102, v214
        v_mul_f32 v102, v102, v138
        v_mul_f32 v103, v103, v215
        v_mul_f32 v103, v103, v138
        v_mul_f32 v104, v104, v184
        v_mul_f32 v104, v104, v139
        v_mul_f32 v105, v105, v185
        v_mul_f32 v105, v105, v139
        v_mul_f32 v106, v106, v186
        v_mul_f32 v106, v106, v139
        v_mul_f32 v107, v107, v187
        v_mul_f32 v107, v107, v139
        v_mul_f32 v108, v108, v188
        v_mul_f32 v108, v108, v139
        v_mul_f32 v109, v109, v189
        v_mul_f32 v109, v109, v139
        v_mul_f32 v110, v110, v190
        v_mul_f32 v110, v110, v139
        v_mul_f32 v111, v111, v191
        v_mul_f32 v111, v111, v139
        v_mul_f32 v112, v112, v192
        v_mul_f32 v112, v112, v139
        v_mul_f32 v113, v113, v193
        v_mul_f32 v113, v113, v139
        v_mul_f32 v114, v114, v194
        v_mul_f32 v114, v114, v139
        v_mul_f32 v115, v115, v195
        v_mul_f32 v115, v115, v139
        v_mul_f32 v116, v116, v196
        v_mul_f32 v116, v116, v139
        v_mul_f32 v117, v117, v197
        v_mul_f32 v117, v117, v139
        v_mul_f32 v118, v118, v198
        v_mul_f32 v118, v118, v139
        v_mul_f32 v119, v119, v199
        v_mul_f32 v119, v119, v139
        v_mul_f32 v120, v120, v200
        v_mul_f32 v120, v120, v139
        v_mul_f32 v121, v121, v201
        v_mul_f32 v121, v121, v139
        v_mul_f32 v122, v122, v202
        v_mul_f32 v122, v122, v139
        v_mul_f32 v123, v123, v203
        v_mul_f32 v123, v123, v139
        v_mul_f32 v124, v124, v204
        v_mul_f32 v124, v124, v139
        v_mul_f32 v125, v125, v205
        v_mul_f32 v125, v125, v139
        v_mul_f32 v126, v126, v206
        v_mul_f32 v126, v126, v139
        v_mul_f32 v127, v127, v207
        v_mul_f32 v127, v127, v139
        v_mul_f32 v128, v128, v208
        v_mul_f32 v128, v128, v139
        v_mul_f32 v129, v129, v209
        v_mul_f32 v129, v129, v139
        v_mul_f32 v130, v130, v210
        v_mul_f32 v130, v130, v139
        v_mul_f32 v131, v131, v211
        v_mul_f32 v131, v131, v139
        v_mul_f32 v132, v132, v212
        v_mul_f32 v132, v132, v139
        v_mul_f32 v133, v133, v213
        v_mul_f32 v133, v133, v139
        v_mul_f32 v134, v134, v214
        v_mul_f32 v134, v134, v139
        v_mul_f32 v135, v135, v215
        v_mul_f32 v135, v135, v139
        // the result, token major: added to what the output holds when s32 says so
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lstore
        v_add_u32 v219, 0, v216
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        global_load_dwordx4 v[140:143], v219, s[4:5] offset:0
        global_load_dwordx4 v[144:147], v219, s[4:5] offset:16
        global_load_dwordx4 v[148:151], v219, s[4:5] offset:64
        global_load_dwordx4 v[152:155], v219, s[4:5] offset:80
        global_load_dwordx4 v[156:159], v219, s[4:5] offset:128
        global_load_dwordx4 v[160:163], v219, s[4:5] offset:144
        global_load_dwordx4 v[164:167], v219, s[4:5] offset:192
        global_load_dwordx4 v[168:171], v219, s[4:5] offset:208
        s_wait_loadcnt 0x0
        v_add_f32 v8, v8, v140
        v_add_f32 v9, v9, v141
        v_add_f32 v10, v10, v142
        v_add_f32 v11, v11, v143
        v_add_f32 v12, v12, v144
        v_add_f32 v13, v13, v145
        v_add_f32 v14, v14, v146
        v_add_f32 v15, v15, v147
        v_add_f32 v16, v16, v148
        v_add_f32 v17, v17, v149
        v_add_f32 v18, v18, v150
        v_add_f32 v19, v19, v151
        v_add_f32 v20, v20, v152
        v_add_f32 v21, v21, v153
        v_add_f32 v22, v22, v154
        v_add_f32 v23, v23, v155
        v_add_f32 v24, v24, v156
        v_add_f32 v25, v25, v157
        v_add_f32 v26, v26, v158
        v_add_f32 v27, v27, v159
        v_add_f32 v28, v28, v160
        v_add_f32 v29, v29, v161
        v_add_f32 v30, v30, v162
        v_add_f32 v31, v31, v163
        v_add_f32 v32, v32, v164
        v_add_f32 v33, v33, v165
        v_add_f32 v34, v34, v166
        v_add_f32 v35, v35, v167
        v_add_f32 v36, v36, v168
        v_add_f32 v37, v37, v169
        v_add_f32 v38, v38, v170
        v_add_f32 v39, v39, v171
        global_store_dwordx4 v219, v[8:11], s[4:5] offset:0
        global_store_dwordx4 v219, v[12:15], s[4:5] offset:16
        global_store_dwordx4 v219, v[16:19], s[4:5] offset:64
        global_store_dwordx4 v219, v[20:23], s[4:5] offset:80
        global_store_dwordx4 v219, v[24:27], s[4:5] offset:128
        global_store_dwordx4 v219, v[28:31], s[4:5] offset:144
        global_store_dwordx4 v219, v[32:35], s[4:5] offset:192
        global_store_dwordx4 v219, v[36:39], s[4:5] offset:208
        v_add_u32 v219, 16, v216
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        global_load_dwordx4 v[140:143], v219, s[4:5] offset:0
        global_load_dwordx4 v[144:147], v219, s[4:5] offset:16
        global_load_dwordx4 v[148:151], v219, s[4:5] offset:64
        global_load_dwordx4 v[152:155], v219, s[4:5] offset:80
        global_load_dwordx4 v[156:159], v219, s[4:5] offset:128
        global_load_dwordx4 v[160:163], v219, s[4:5] offset:144
        global_load_dwordx4 v[164:167], v219, s[4:5] offset:192
        global_load_dwordx4 v[168:171], v219, s[4:5] offset:208
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v40, v40, v140
        v_add_f32 v41, v41, v141
        v_add_f32 v42, v42, v142
        v_add_f32 v43, v43, v143
        v_add_f32 v44, v44, v144
        v_add_f32 v45, v45, v145
        v_add_f32 v46, v46, v146
        v_add_f32 v47, v47, v147
        v_add_f32 v48, v48, v148
        v_add_f32 v49, v49, v149
        v_add_f32 v50, v50, v150
        v_add_f32 v51, v51, v151
        v_add_f32 v52, v52, v152
        v_add_f32 v53, v53, v153
        v_add_f32 v54, v54, v154
        v_add_f32 v55, v55, v155
        v_add_f32 v56, v56, v156
        v_add_f32 v57, v57, v157
        v_add_f32 v58, v58, v158
        v_add_f32 v59, v59, v159
        v_add_f32 v60, v60, v160
        v_add_f32 v61, v61, v161
        v_add_f32 v62, v62, v162
        v_add_f32 v63, v63, v163
        v_add_f32 v64, v64, v164
        v_add_f32 v65, v65, v165
        v_add_f32 v66, v66, v166
        v_add_f32 v67, v67, v167
        v_add_f32 v68, v68, v168
        v_add_f32 v69, v69, v169
        v_add_f32 v70, v70, v170
        v_add_f32 v71, v71, v171
        global_store_dwordx4 v219, v[40:43], s[4:5] offset:0
        global_store_dwordx4 v219, v[44:47], s[4:5] offset:16
        global_store_dwordx4 v219, v[48:51], s[4:5] offset:64
        global_store_dwordx4 v219, v[52:55], s[4:5] offset:80
        global_store_dwordx4 v219, v[56:59], s[4:5] offset:128
        global_store_dwordx4 v219, v[60:63], s[4:5] offset:144
        global_store_dwordx4 v219, v[64:67], s[4:5] offset:192
        global_store_dwordx4 v219, v[68:71], s[4:5] offset:208
        v_add_u32 v219, 32, v216
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        global_load_dwordx4 v[140:143], v219, s[4:5] offset:0
        global_load_dwordx4 v[144:147], v219, s[4:5] offset:16
        global_load_dwordx4 v[148:151], v219, s[4:5] offset:64
        global_load_dwordx4 v[152:155], v219, s[4:5] offset:80
        global_load_dwordx4 v[156:159], v219, s[4:5] offset:128
        global_load_dwordx4 v[160:163], v219, s[4:5] offset:144
        global_load_dwordx4 v[164:167], v219, s[4:5] offset:192
        global_load_dwordx4 v[168:171], v219, s[4:5] offset:208
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v72, v72, v140
        v_add_f32 v73, v73, v141
        v_add_f32 v74, v74, v142
        v_add_f32 v75, v75, v143
        v_add_f32 v76, v76, v144
        v_add_f32 v77, v77, v145
        v_add_f32 v78, v78, v146
        v_add_f32 v79, v79, v147
        v_add_f32 v80, v80, v148
        v_add_f32 v81, v81, v149
        v_add_f32 v82, v82, v150
        v_add_f32 v83, v83, v151
        v_add_f32 v84, v84, v152
        v_add_f32 v85, v85, v153
        v_add_f32 v86, v86, v154
        v_add_f32 v87, v87, v155
        v_add_f32 v88, v88, v156
        v_add_f32 v89, v89, v157
        v_add_f32 v90, v90, v158
        v_add_f32 v91, v91, v159
        v_add_f32 v92, v92, v160
        v_add_f32 v93, v93, v161
        v_add_f32 v94, v94, v162
        v_add_f32 v95, v95, v163
        v_add_f32 v96, v96, v164
        v_add_f32 v97, v97, v165
        v_add_f32 v98, v98, v166
        v_add_f32 v99, v99, v167
        v_add_f32 v100, v100, v168
        v_add_f32 v101, v101, v169
        v_add_f32 v102, v102, v170
        v_add_f32 v103, v103, v171
        global_store_dwordx4 v219, v[72:75], s[4:5] offset:0
        global_store_dwordx4 v219, v[76:79], s[4:5] offset:16
        global_store_dwordx4 v219, v[80:83], s[4:5] offset:64
        global_store_dwordx4 v219, v[84:87], s[4:5] offset:80
        global_store_dwordx4 v219, v[88:91], s[4:5] offset:128
        global_store_dwordx4 v219, v[92:95], s[4:5] offset:144
        global_store_dwordx4 v219, v[96:99], s[4:5] offset:192
        global_store_dwordx4 v219, v[100:103], s[4:5] offset:208
        v_add_u32 v219, 48, v216
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        global_load_dwordx4 v[140:143], v219, s[4:5] offset:0
        global_load_dwordx4 v[144:147], v219, s[4:5] offset:16
        global_load_dwordx4 v[148:151], v219, s[4:5] offset:64
        global_load_dwordx4 v[152:155], v219, s[4:5] offset:80
        global_load_dwordx4 v[156:159], v219, s[4:5] offset:128
        global_load_dwordx4 v[160:163], v219, s[4:5] offset:144
        global_load_dwordx4 v[164:167], v219, s[4:5] offset:192
        global_load_dwordx4 v[168:171], v219, s[4:5] offset:208
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v104, v104, v140
        v_add_f32 v105, v105, v141
        v_add_f32 v106, v106, v142
        v_add_f32 v107, v107, v143
        v_add_f32 v108, v108, v144
        v_add_f32 v109, v109, v145
        v_add_f32 v110, v110, v146
        v_add_f32 v111, v111, v147
        v_add_f32 v112, v112, v148
        v_add_f32 v113, v113, v149
        v_add_f32 v114, v114, v150
        v_add_f32 v115, v115, v151
        v_add_f32 v116, v116, v152
        v_add_f32 v117, v117, v153
        v_add_f32 v118, v118, v154
        v_add_f32 v119, v119, v155
        v_add_f32 v120, v120, v156
        v_add_f32 v121, v121, v157
        v_add_f32 v122, v122, v158
        v_add_f32 v123, v123, v159
        v_add_f32 v124, v124, v160
        v_add_f32 v125, v125, v161
        v_add_f32 v126, v126, v162
        v_add_f32 v127, v127, v163
        v_add_f32 v128, v128, v164
        v_add_f32 v129, v129, v165
        v_add_f32 v130, v130, v166
        v_add_f32 v131, v131, v167
        v_add_f32 v132, v132, v168
        v_add_f32 v133, v133, v169
        v_add_f32 v134, v134, v170
        v_add_f32 v135, v135, v171
        global_store_dwordx4 v219, v[104:107], s[4:5] offset:0
        global_store_dwordx4 v219, v[108:111], s[4:5] offset:16
        global_store_dwordx4 v219, v[112:115], s[4:5] offset:64
        global_store_dwordx4 v219, v[116:119], s[4:5] offset:80
        global_store_dwordx4 v219, v[120:123], s[4:5] offset:128
        global_store_dwordx4 v219, v[124:127], s[4:5] offset:144
        global_store_dwordx4 v219, v[128:131], s[4:5] offset:192
        global_store_dwordx4 v219, v[132:135], s[4:5] offset:208
        s_branch .Lstored
.Lstore:
        v_add_u32 v219, 0, v216
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        global_store_dwordx4 v219, v[8:11], s[4:5] offset:0
        global_store_dwordx4 v219, v[12:15], s[4:5] offset:16
        global_store_dwordx4 v219, v[16:19], s[4:5] offset:64
        global_store_dwordx4 v219, v[20:23], s[4:5] offset:80
        global_store_dwordx4 v219, v[24:27], s[4:5] offset:128
        global_store_dwordx4 v219, v[28:31], s[4:5] offset:144
        global_store_dwordx4 v219, v[32:35], s[4:5] offset:192
        global_store_dwordx4 v219, v[36:39], s[4:5] offset:208
        v_add_u32 v219, 16, v216
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        global_store_dwordx4 v219, v[40:43], s[4:5] offset:0
        global_store_dwordx4 v219, v[44:47], s[4:5] offset:16
        global_store_dwordx4 v219, v[48:51], s[4:5] offset:64
        global_store_dwordx4 v219, v[52:55], s[4:5] offset:80
        global_store_dwordx4 v219, v[56:59], s[4:5] offset:128
        global_store_dwordx4 v219, v[60:63], s[4:5] offset:144
        global_store_dwordx4 v219, v[64:67], s[4:5] offset:192
        global_store_dwordx4 v219, v[68:71], s[4:5] offset:208
        v_add_u32 v219, 32, v216
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        global_store_dwordx4 v219, v[72:75], s[4:5] offset:0
        global_store_dwordx4 v219, v[76:79], s[4:5] offset:16
        global_store_dwordx4 v219, v[80:83], s[4:5] offset:64
        global_store_dwordx4 v219, v[84:87], s[4:5] offset:80
        global_store_dwordx4 v219, v[88:91], s[4:5] offset:128
        global_store_dwordx4 v219, v[92:95], s[4:5] offset:144
        global_store_dwordx4 v219, v[96:99], s[4:5] offset:192
        global_store_dwordx4 v219, v[100:103], s[4:5] offset:208
        v_add_u32 v219, 48, v216
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        global_store_dwordx4 v219, v[104:107], s[4:5] offset:0
        global_store_dwordx4 v219, v[108:111], s[4:5] offset:16
        global_store_dwordx4 v219, v[112:115], s[4:5] offset:64
        global_store_dwordx4 v219, v[116:119], s[4:5] offset:80
        global_store_dwordx4 v219, v[120:123], s[4:5] offset:128
        global_store_dwordx4 v219, v[124:127], s[4:5] offset:144
        global_store_dwordx4 v219, v[128:131], s[4:5] offset:192
        global_store_dwordx4 v219, v[132:135], s[4:5] offset:208
.Lstored:
        // the mirror holds the tokens below its row count: f32 rows, or BF16 values
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror
        s_bitcmp1_b32 s33, 31
        s_cbranch_scc1 .Lmirrorbf16
        v_add_u32 v219, 0, v216
        v_cmp_gt_u32_e32 vcc_lo, s33, v219
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        v_add_u32 v226, 0, v219
        global_store_dwordx4 v226, v[8:11], s[34:35]
        global_store_dwordx4 v226, v[12:15], s[34:35] offset:16
        v_add_u32 v226, 64, v219
        global_store_dwordx4 v226, v[16:19], s[34:35]
        global_store_dwordx4 v226, v[20:23], s[34:35] offset:16
        v_add_u32 v226, 128, v219
        global_store_dwordx4 v226, v[24:27], s[34:35]
        global_store_dwordx4 v226, v[28:31], s[34:35] offset:16
        v_add_u32 v226, 192, v219
        global_store_dwordx4 v226, v[32:35], s[34:35]
        global_store_dwordx4 v226, v[36:39], s[34:35] offset:16
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v219, 16, v216
        v_cmp_gt_u32_e32 vcc_lo, s33, v219
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        v_add_u32 v226, 0, v219
        global_store_dwordx4 v226, v[40:43], s[34:35]
        global_store_dwordx4 v226, v[44:47], s[34:35] offset:16
        v_add_u32 v226, 64, v219
        global_store_dwordx4 v226, v[48:51], s[34:35]
        global_store_dwordx4 v226, v[52:55], s[34:35] offset:16
        v_add_u32 v226, 128, v219
        global_store_dwordx4 v226, v[56:59], s[34:35]
        global_store_dwordx4 v226, v[60:63], s[34:35] offset:16
        v_add_u32 v226, 192, v219
        global_store_dwordx4 v226, v[64:67], s[34:35]
        global_store_dwordx4 v226, v[68:71], s[34:35] offset:16
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v219, 32, v216
        v_cmp_gt_u32_e32 vcc_lo, s33, v219
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        v_add_u32 v226, 0, v219
        global_store_dwordx4 v226, v[72:75], s[34:35]
        global_store_dwordx4 v226, v[76:79], s[34:35] offset:16
        v_add_u32 v226, 64, v219
        global_store_dwordx4 v226, v[80:83], s[34:35]
        global_store_dwordx4 v226, v[84:87], s[34:35] offset:16
        v_add_u32 v226, 128, v219
        global_store_dwordx4 v226, v[88:91], s[34:35]
        global_store_dwordx4 v226, v[92:95], s[34:35] offset:16
        v_add_u32 v226, 192, v219
        global_store_dwordx4 v226, v[96:99], s[34:35]
        global_store_dwordx4 v226, v[100:103], s[34:35] offset:16
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v219, 48, v216
        v_cmp_gt_u32_e32 vcc_lo, s33, v219
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        v_add_u32 v226, 0, v219
        global_store_dwordx4 v226, v[104:107], s[34:35]
        global_store_dwordx4 v226, v[108:111], s[34:35] offset:16
        v_add_u32 v226, 64, v219
        global_store_dwordx4 v226, v[112:115], s[34:35]
        global_store_dwordx4 v226, v[116:119], s[34:35] offset:16
        v_add_u32 v226, 128, v219
        global_store_dwordx4 v226, v[120:123], s[34:35]
        global_store_dwordx4 v226, v[124:127], s[34:35] offset:16
        v_add_u32 v226, 192, v219
        global_store_dwordx4 v226, v[128:131], s[34:35]
        global_store_dwordx4 v226, v[132:135], s[34:35] offset:16
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        s_branch .Lnomirror
        // the BF16 exchange: each value rounded to BF16, two bytes a value (MIRROR_BF16)
.Lmirrorbf16:
        s_bitset0_b32 s33, 31
        v_add_u32 v219, 0, v216
        v_cmp_gt_u32_e32 vcc_lo, s33, v219
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        v_add_u32 v226, 0, v219
        v_bfe_u32 v217, v8, 16, 1
        v_add3_u32 v217, v8, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v8, v8
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v9, 16, 1
        v_add3_u32 v225, v9, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v9, v9
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v8, v225, v217, 0x7060302
        v_bfe_u32 v217, v10, 16, 1
        v_add3_u32 v217, v10, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v10, v10
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v11, 16, 1
        v_add3_u32 v225, v11, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v11, v11
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v9, v225, v217, 0x7060302
        v_bfe_u32 v217, v12, 16, 1
        v_add3_u32 v217, v12, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v12, v12
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v13, 16, 1
        v_add3_u32 v225, v13, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v13, v13
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v10, v225, v217, 0x7060302
        v_bfe_u32 v217, v14, 16, 1
        v_add3_u32 v217, v14, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v14, v14
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v15, 16, 1
        v_add3_u32 v225, v15, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v15, v15
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v11, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[8:11], s[34:35]
        v_add_u32 v226, 64, v219
        v_bfe_u32 v217, v16, 16, 1
        v_add3_u32 v217, v16, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v16, v16
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v17, 16, 1
        v_add3_u32 v225, v17, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v17, v17
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v16, v225, v217, 0x7060302
        v_bfe_u32 v217, v18, 16, 1
        v_add3_u32 v217, v18, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v18, v18
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v19, 16, 1
        v_add3_u32 v225, v19, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v19, v19
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v17, v225, v217, 0x7060302
        v_bfe_u32 v217, v20, 16, 1
        v_add3_u32 v217, v20, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v20, v20
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v21, 16, 1
        v_add3_u32 v225, v21, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v21, v21
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v18, v225, v217, 0x7060302
        v_bfe_u32 v217, v22, 16, 1
        v_add3_u32 v217, v22, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v22, v22
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v23, 16, 1
        v_add3_u32 v225, v23, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v23, v23
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v19, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[16:19], s[34:35]
        v_add_u32 v226, 128, v219
        v_bfe_u32 v217, v24, 16, 1
        v_add3_u32 v217, v24, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v24, v24
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v25, 16, 1
        v_add3_u32 v225, v25, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v25, v25
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v24, v225, v217, 0x7060302
        v_bfe_u32 v217, v26, 16, 1
        v_add3_u32 v217, v26, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v26, v26
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v27, 16, 1
        v_add3_u32 v225, v27, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v27, v27
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v25, v225, v217, 0x7060302
        v_bfe_u32 v217, v28, 16, 1
        v_add3_u32 v217, v28, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v28, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v29, 16, 1
        v_add3_u32 v225, v29, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v29, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v26, v225, v217, 0x7060302
        v_bfe_u32 v217, v30, 16, 1
        v_add3_u32 v217, v30, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v30, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v31, 16, 1
        v_add3_u32 v225, v31, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v31, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v27, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[24:27], s[34:35]
        v_add_u32 v226, 192, v219
        v_bfe_u32 v217, v32, 16, 1
        v_add3_u32 v217, v32, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v32, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v33, 16, 1
        v_add3_u32 v225, v33, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v33, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v32, v225, v217, 0x7060302
        v_bfe_u32 v217, v34, 16, 1
        v_add3_u32 v217, v34, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v34, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v35, 16, 1
        v_add3_u32 v225, v35, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v35, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v33, v225, v217, 0x7060302
        v_bfe_u32 v217, v36, 16, 1
        v_add3_u32 v217, v36, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v36, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v37, 16, 1
        v_add3_u32 v225, v37, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v37, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v34, v225, v217, 0x7060302
        v_bfe_u32 v217, v38, 16, 1
        v_add3_u32 v217, v38, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v38, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v39, 16, 1
        v_add3_u32 v225, v39, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v39, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v35, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[32:35], s[34:35]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v219, 16, v216
        v_cmp_gt_u32_e32 vcc_lo, s33, v219
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        v_add_u32 v226, 0, v219
        v_bfe_u32 v217, v40, 16, 1
        v_add3_u32 v217, v40, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v40, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v41, 16, 1
        v_add3_u32 v225, v41, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v41, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v40, v225, v217, 0x7060302
        v_bfe_u32 v217, v42, 16, 1
        v_add3_u32 v217, v42, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v42, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v43, 16, 1
        v_add3_u32 v225, v43, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v43, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v41, v225, v217, 0x7060302
        v_bfe_u32 v217, v44, 16, 1
        v_add3_u32 v217, v44, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v44, v44
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v45, 16, 1
        v_add3_u32 v225, v45, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v45, v45
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v42, v225, v217, 0x7060302
        v_bfe_u32 v217, v46, 16, 1
        v_add3_u32 v217, v46, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v46, v46
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v47, 16, 1
        v_add3_u32 v225, v47, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v47, v47
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v43, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[40:43], s[34:35]
        v_add_u32 v226, 64, v219
        v_bfe_u32 v217, v48, 16, 1
        v_add3_u32 v217, v48, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v48, v48
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v49, 16, 1
        v_add3_u32 v225, v49, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v49, v49
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v48, v225, v217, 0x7060302
        v_bfe_u32 v217, v50, 16, 1
        v_add3_u32 v217, v50, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v50, v50
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v51, 16, 1
        v_add3_u32 v225, v51, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v51, v51
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v49, v225, v217, 0x7060302
        v_bfe_u32 v217, v52, 16, 1
        v_add3_u32 v217, v52, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v52, v52
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v53, 16, 1
        v_add3_u32 v225, v53, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v53, v53
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v50, v225, v217, 0x7060302
        v_bfe_u32 v217, v54, 16, 1
        v_add3_u32 v217, v54, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v54, v54
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v55, 16, 1
        v_add3_u32 v225, v55, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v55, v55
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v51, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[48:51], s[34:35]
        v_add_u32 v226, 128, v219
        v_bfe_u32 v217, v56, 16, 1
        v_add3_u32 v217, v56, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v56, v56
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v57, 16, 1
        v_add3_u32 v225, v57, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v57, v57
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v56, v225, v217, 0x7060302
        v_bfe_u32 v217, v58, 16, 1
        v_add3_u32 v217, v58, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v58, v58
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v59, 16, 1
        v_add3_u32 v225, v59, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v59, v59
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v57, v225, v217, 0x7060302
        v_bfe_u32 v217, v60, 16, 1
        v_add3_u32 v217, v60, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v60, v60
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v61, 16, 1
        v_add3_u32 v225, v61, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v61, v61
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v58, v225, v217, 0x7060302
        v_bfe_u32 v217, v62, 16, 1
        v_add3_u32 v217, v62, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v62, v62
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v63, 16, 1
        v_add3_u32 v225, v63, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v63, v63
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v59, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[56:59], s[34:35]
        v_add_u32 v226, 192, v219
        v_bfe_u32 v217, v64, 16, 1
        v_add3_u32 v217, v64, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v64, v64
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v65, 16, 1
        v_add3_u32 v225, v65, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v65, v65
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v64, v225, v217, 0x7060302
        v_bfe_u32 v217, v66, 16, 1
        v_add3_u32 v217, v66, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v66, v66
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v67, 16, 1
        v_add3_u32 v225, v67, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v67, v67
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v65, v225, v217, 0x7060302
        v_bfe_u32 v217, v68, 16, 1
        v_add3_u32 v217, v68, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v68, v68
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v69, 16, 1
        v_add3_u32 v225, v69, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v69, v69
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v66, v225, v217, 0x7060302
        v_bfe_u32 v217, v70, 16, 1
        v_add3_u32 v217, v70, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v70, v70
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v71, 16, 1
        v_add3_u32 v225, v71, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v71, v71
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v67, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[64:67], s[34:35]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v219, 32, v216
        v_cmp_gt_u32_e32 vcc_lo, s33, v219
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        v_add_u32 v226, 0, v219
        v_bfe_u32 v217, v72, 16, 1
        v_add3_u32 v217, v72, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v72, v72
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v73, 16, 1
        v_add3_u32 v225, v73, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v73, v73
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v72, v225, v217, 0x7060302
        v_bfe_u32 v217, v74, 16, 1
        v_add3_u32 v217, v74, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v74, v74
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v75, 16, 1
        v_add3_u32 v225, v75, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v75, v75
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v73, v225, v217, 0x7060302
        v_bfe_u32 v217, v76, 16, 1
        v_add3_u32 v217, v76, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v76, v76
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v77, 16, 1
        v_add3_u32 v225, v77, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v77, v77
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v74, v225, v217, 0x7060302
        v_bfe_u32 v217, v78, 16, 1
        v_add3_u32 v217, v78, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v78, v78
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v79, 16, 1
        v_add3_u32 v225, v79, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v79, v79
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v75, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[72:75], s[34:35]
        v_add_u32 v226, 64, v219
        v_bfe_u32 v217, v80, 16, 1
        v_add3_u32 v217, v80, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v80, v80
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v81, 16, 1
        v_add3_u32 v225, v81, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v81, v81
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v80, v225, v217, 0x7060302
        v_bfe_u32 v217, v82, 16, 1
        v_add3_u32 v217, v82, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v82, v82
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v83, 16, 1
        v_add3_u32 v225, v83, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v83, v83
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v81, v225, v217, 0x7060302
        v_bfe_u32 v217, v84, 16, 1
        v_add3_u32 v217, v84, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v84, v84
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v85, 16, 1
        v_add3_u32 v225, v85, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v85, v85
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v82, v225, v217, 0x7060302
        v_bfe_u32 v217, v86, 16, 1
        v_add3_u32 v217, v86, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v86, v86
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v87, 16, 1
        v_add3_u32 v225, v87, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v87, v87
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v83, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[80:83], s[34:35]
        v_add_u32 v226, 128, v219
        v_bfe_u32 v217, v88, 16, 1
        v_add3_u32 v217, v88, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v88, v88
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v89, 16, 1
        v_add3_u32 v225, v89, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v89, v89
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v88, v225, v217, 0x7060302
        v_bfe_u32 v217, v90, 16, 1
        v_add3_u32 v217, v90, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v90, v90
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v91, 16, 1
        v_add3_u32 v225, v91, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v91, v91
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v89, v225, v217, 0x7060302
        v_bfe_u32 v217, v92, 16, 1
        v_add3_u32 v217, v92, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v92, v92
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v93, 16, 1
        v_add3_u32 v225, v93, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v93, v93
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v90, v225, v217, 0x7060302
        v_bfe_u32 v217, v94, 16, 1
        v_add3_u32 v217, v94, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v94, v94
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v95, 16, 1
        v_add3_u32 v225, v95, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v95, v95
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v91, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[88:91], s[34:35]
        v_add_u32 v226, 192, v219
        v_bfe_u32 v217, v96, 16, 1
        v_add3_u32 v217, v96, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v96, v96
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v97, 16, 1
        v_add3_u32 v225, v97, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v97, v97
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v96, v225, v217, 0x7060302
        v_bfe_u32 v217, v98, 16, 1
        v_add3_u32 v217, v98, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v98, v98
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v99, 16, 1
        v_add3_u32 v225, v99, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v99, v99
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v97, v225, v217, 0x7060302
        v_bfe_u32 v217, v100, 16, 1
        v_add3_u32 v217, v100, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v100, v100
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v101, 16, 1
        v_add3_u32 v225, v101, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v101, v101
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v98, v225, v217, 0x7060302
        v_bfe_u32 v217, v102, 16, 1
        v_add3_u32 v217, v102, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v102, v102
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v103, 16, 1
        v_add3_u32 v225, v103, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v103, v103
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v99, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[96:99], s[34:35]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v219, 48, v216
        v_cmp_gt_u32_e32 vcc_lo, s33, v219
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v219, s11, v219
        v_add_u32 v219, v218, v219
        v_lshlrev_b32 v219, 2, v219
        v_add_u32 v226, 0, v219
        v_bfe_u32 v217, v104, 16, 1
        v_add3_u32 v217, v104, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v104, v104
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v105, 16, 1
        v_add3_u32 v225, v105, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v105, v105
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v104, v225, v217, 0x7060302
        v_bfe_u32 v217, v106, 16, 1
        v_add3_u32 v217, v106, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v106, v106
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v107, 16, 1
        v_add3_u32 v225, v107, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v107, v107
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v105, v225, v217, 0x7060302
        v_bfe_u32 v217, v108, 16, 1
        v_add3_u32 v217, v108, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v108, v108
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v109, 16, 1
        v_add3_u32 v225, v109, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v109, v109
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v106, v225, v217, 0x7060302
        v_bfe_u32 v217, v110, 16, 1
        v_add3_u32 v217, v110, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v110, v110
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v111, 16, 1
        v_add3_u32 v225, v111, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v111, v111
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v107, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[104:107], s[34:35]
        v_add_u32 v226, 64, v219
        v_bfe_u32 v217, v112, 16, 1
        v_add3_u32 v217, v112, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v112, v112
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v113, 16, 1
        v_add3_u32 v225, v113, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v113, v113
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v112, v225, v217, 0x7060302
        v_bfe_u32 v217, v114, 16, 1
        v_add3_u32 v217, v114, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v114, v114
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v115, 16, 1
        v_add3_u32 v225, v115, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v115, v115
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v113, v225, v217, 0x7060302
        v_bfe_u32 v217, v116, 16, 1
        v_add3_u32 v217, v116, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v116, v116
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v117, 16, 1
        v_add3_u32 v225, v117, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v117, v117
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v114, v225, v217, 0x7060302
        v_bfe_u32 v217, v118, 16, 1
        v_add3_u32 v217, v118, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v118, v118
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v119, 16, 1
        v_add3_u32 v225, v119, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v119, v119
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v115, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[112:115], s[34:35]
        v_add_u32 v226, 128, v219
        v_bfe_u32 v217, v120, 16, 1
        v_add3_u32 v217, v120, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v120, v120
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v121, 16, 1
        v_add3_u32 v225, v121, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v121, v121
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v120, v225, v217, 0x7060302
        v_bfe_u32 v217, v122, 16, 1
        v_add3_u32 v217, v122, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v122, v122
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v123, 16, 1
        v_add3_u32 v225, v123, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v123, v123
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v121, v225, v217, 0x7060302
        v_bfe_u32 v217, v124, 16, 1
        v_add3_u32 v217, v124, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v124, v124
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v125, 16, 1
        v_add3_u32 v225, v125, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v125, v125
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v122, v225, v217, 0x7060302
        v_bfe_u32 v217, v126, 16, 1
        v_add3_u32 v217, v126, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v126, v126
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v127, 16, 1
        v_add3_u32 v225, v127, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v127, v127
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v123, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[120:123], s[34:35]
        v_add_u32 v226, 192, v219
        v_bfe_u32 v217, v128, 16, 1
        v_add3_u32 v217, v128, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v128, v128
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v129, 16, 1
        v_add3_u32 v225, v129, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v129, v129
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v128, v225, v217, 0x7060302
        v_bfe_u32 v217, v130, 16, 1
        v_add3_u32 v217, v130, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v130, v130
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v131, 16, 1
        v_add3_u32 v225, v131, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v131, v131
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v129, v225, v217, 0x7060302
        v_bfe_u32 v217, v132, 16, 1
        v_add3_u32 v217, v132, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v132, v132
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v133, 16, 1
        v_add3_u32 v225, v133, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v133, v133
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v130, v225, v217, 0x7060302
        v_bfe_u32 v217, v134, 16, 1
        v_add3_u32 v217, v134, v217, 0x7fff
        v_cmp_u_f32 vcc_lo, v134, v134
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v217, v217, 0x7fc00000, vcc_lo
        v_bfe_u32 v225, v135, 16, 1
        v_add3_u32 v225, v135, v225, 0x7fff
        v_cmp_u_f32 vcc_lo, v135, v135
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v225, v225, 0x7fc00000, vcc_lo
        v_perm_b32 v131, v225, v217, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[128:131], s[34:35]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
.Lnomirror:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
