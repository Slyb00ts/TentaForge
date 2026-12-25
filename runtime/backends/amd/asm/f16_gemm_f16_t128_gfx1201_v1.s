// =============================================================================
// File: f16_gemm_f16_t128_gfx1201_v1.s
// Description: gfx1201 F16 matrix product at a 128-token tile, its operands staged through local memory: 128 rows by 128 tokens a workgroup, each wave 32 rows by 64 tokens, every column's WMMA chain the unblocked form's.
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
        // s15 the token block, s16 the row block, s17 its first row
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 128
        // a row's place: a shift of zero is row-major, anything else a group stride with an offset inside it
        s_mul_i32 s18, s10, 512
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 512, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        // s20 a 16-token tile's activation bytes; s28 the slices of 64 values
        s_mul_i32 s20, s10, 8192
        s_lshl_b32 s28, s10, 2
        // the four weight chunks this thread stages: row t/8 + 32i, sixteen bytes (t%8) of the slice
        v_lshrrev_b32 v226, 3, v0
        v_and_b32 v227, 7, v0
        v_lshlrev_b32 v227, 4, v227
        v_add_u32 v228, 0, v226
        v_mul_u32_u24 v216, 144, v228
        v_add_u32 v216, v227, v216
        v_add_u32 v228, s17, v228
        v_lshrrev_b32 v229, s25, v228
        v_mul_lo_u32 v208, s18, v229
        v_and_b32 v228, s27, v228
        v_mul_u32_u24 v228, 512, v228
        v_add_u32 v208, v228, v208
        v_add_u32 v208, v227, v208
        v_add_u32 v228, 32, v226
        v_mul_u32_u24 v217, 144, v228
        v_add_u32 v217, v227, v217
        v_add_u32 v228, s17, v228
        v_lshrrev_b32 v229, s25, v228
        v_mul_lo_u32 v209, s18, v229
        v_and_b32 v228, s27, v228
        v_mul_u32_u24 v228, 512, v228
        v_add_u32 v209, v228, v209
        v_add_u32 v209, v227, v209
        v_add_u32 v228, 64, v226
        v_mul_u32_u24 v218, 144, v228
        v_add_u32 v218, v227, v218
        v_add_u32 v228, s17, v228
        v_lshrrev_b32 v229, s25, v228
        v_mul_lo_u32 v210, s18, v229
        v_and_b32 v228, s27, v228
        v_mul_u32_u24 v228, 512, v228
        v_add_u32 v210, v228, v210
        v_add_u32 v210, v227, v210
        v_add_u32 v228, 96, v226
        v_mul_u32_u24 v219, 144, v228
        v_add_u32 v219, v227, v219
        v_add_u32 v228, s17, v228
        v_lshrrev_b32 v229, s25, v228
        v_mul_lo_u32 v211, s18, v229
        v_and_b32 v228, s27, v228
        v_mul_u32_u24 v228, 512, v228
        v_add_u32 v211, v228, v211
        v_add_u32 v211, v227, v211
        // the four activation chunks: token tile t/128 + 2i of the block, sixteen bytes (t%128) of its run
        v_and_b32 v226, 127, v0
        v_lshlrev_b32 v226, 4, v226
        v_lshrrev_b32 v227, 7, v0
        s_lshl_b32 s29, s15, 3
        v_add_u32 v228, 0, v227
        v_lshlrev_b32 v220, 11, v228
        v_add_u32 v220, v226, v220
        v_add_u32 v220, 18432, v220
        v_add_u32 v228, s29, v228
        v_mul_lo_u32 v212, s20, v228
        v_add_u32 v212, v226, v212
        v_add_u32 v228, 2, v227
        v_lshlrev_b32 v221, 11, v228
        v_add_u32 v221, v226, v221
        v_add_u32 v221, 18432, v221
        v_add_u32 v228, s29, v228
        v_mul_lo_u32 v213, s20, v228
        v_add_u32 v213, v226, v213
        v_add_u32 v228, 4, v227
        v_lshlrev_b32 v222, 11, v228
        v_add_u32 v222, v226, v222
        v_add_u32 v222, 18432, v222
        v_add_u32 v228, s29, v228
        v_mul_lo_u32 v214, s20, v228
        v_add_u32 v214, v226, v214
        v_add_u32 v228, 6, v227
        v_lshlrev_b32 v223, 11, v228
        v_add_u32 v223, v226, v223
        v_add_u32 v223, 18432, v223
        v_add_u32 v228, s29, v228
        v_mul_lo_u32 v215, s20, v228
        v_add_u32 v215, v226, v215
        // a wave's fragments: rows 32 (w % 4) + lane % 16 at its half's sixteen bytes; tokens 64 (w / 4)
        v_and_b32 v226, 3, v2
        v_lshlrev_b32 v226, 5, v226
        v_add_u32 v226, v3, v226
        v_mul_u32_u24 v224, 144, v226
        v_lshlrev_b32 v227, 4, v4
        v_add_u32 v224, v227, v224
        v_lshrrev_b32 v226, 2, v2
        v_lshlrev_b32 v225, 13, v226
        v_lshlrev_b32 v227, 4, v1
        v_add_u32 v225, v227, v225
        v_add_u32 v225, 18432, v225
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
        // the first slice's chunks into registers
        s_mov_b32 s21, 0
        s_wait_alu 0xfffe
        s_lshr_b32 s24, s21, 2
        s_wait_alu 0xfffe
        s_mul_i32 s24, s24, s26
        s_and_b32 s29, s21, 3
        s_wait_alu 0xfffe
        s_lshl_b32 s29, s29, 7
        s_wait_alu 0xfffe
        s_add_u32 s24, s24, s29
        s_wait_alu 0xfffe
        s_add_u32 s40, s6, s24
        s_addc_u32 s41, s7, 0
        s_lshl_b32 s24, s21, 11
        s_wait_alu 0xfffe
        s_add_u32 s42, s8, s24
        s_addc_u32 s43, s9, 0
        global_load_dwordx4 v[176:179], v208, s[40:41]
        global_load_dwordx4 v[180:183], v209, s[40:41]
        global_load_dwordx4 v[184:187], v210, s[40:41]
        global_load_dwordx4 v[188:191], v211, s[40:41]
        global_load_dwordx4 v[192:195], v212, s[42:43]
        global_load_dwordx4 v[196:199], v213, s[42:43]
        global_load_dwordx4 v[200:203], v214, s[42:43]
        global_load_dwordx4 v[204:207], v215, s[42:43]
.Lslice:
        // every wave has read the slice before: its chunks go into local memory
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_store_b128 v216, v[176:179]
        ds_store_b128 v217, v[180:183]
        ds_store_b128 v218, v[184:187]
        ds_store_b128 v219, v[188:191]
        ds_store_b128 v220, v[192:195]
        ds_store_b128 v221, v[196:199]
        ds_store_b128 v222, v[200:203]
        ds_store_b128 v223, v[204:207]
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the next slice's chunks load while this one computes
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s28
        s_cbranch_scc0 .Lstaged
        s_lshr_b32 s24, s21, 2
        s_wait_alu 0xfffe
        s_mul_i32 s24, s24, s26
        s_and_b32 s29, s21, 3
        s_wait_alu 0xfffe
        s_lshl_b32 s29, s29, 7
        s_wait_alu 0xfffe
        s_add_u32 s24, s24, s29
        s_wait_alu 0xfffe
        s_add_u32 s40, s6, s24
        s_addc_u32 s41, s7, 0
        s_lshl_b32 s24, s21, 11
        s_wait_alu 0xfffe
        s_add_u32 s42, s8, s24
        s_addc_u32 s43, s9, 0
        global_load_dwordx4 v[176:179], v208, s[40:41]
        global_load_dwordx4 v[180:183], v209, s[40:41]
        global_load_dwordx4 v[184:187], v210, s[40:41]
        global_load_dwordx4 v[188:191], v211, s[40:41]
        global_load_dwordx4 v[192:195], v212, s[42:43]
        global_load_dwordx4 v[196:199], v213, s[42:43]
        global_load_dwordx4 v[200:203], v214, s[42:43]
        global_load_dwordx4 v[204:207], v215, s[42:43]
.Lstaged:
        ds_load_b128 v[72:75], v224 offset:0
        ds_load_b128 v[76:79], v224 offset:32
        ds_load_b128 v[80:83], v224 offset:64
        ds_load_b128 v[84:87], v224 offset:96
        ds_load_b128 v[88:91], v224 offset:2304
        ds_load_b128 v[92:95], v224 offset:2336
        ds_load_b128 v[96:99], v224 offset:2368
        ds_load_b128 v[100:103], v224 offset:2400
        ds_load_b128 v[104:107], v225 offset:0
        ds_load_b128 v[108:111], v225 offset:512
        ds_load_b128 v[112:115], v225 offset:1024
        ds_load_b128 v[116:119], v225 offset:1536
        ds_load_b128 v[120:123], v225 offset:2048
        ds_load_b128 v[124:127], v225 offset:2560
        ds_load_b128 v[128:131], v225 offset:3072
        ds_load_b128 v[132:135], v225 offset:3584
        ds_load_b128 v[136:139], v225 offset:4096
        ds_load_b128 v[140:143], v225 offset:4608
        ds_load_b128 v[144:147], v225 offset:5120
        ds_load_b128 v[148:151], v225 offset:5632
        ds_load_b128 v[152:155], v225 offset:6144
        ds_load_b128 v[156:159], v225 offset:6656
        ds_load_b128 v[160:163], v225 offset:7168
        ds_load_b128 v[164:167], v225 offset:7680
        s_wait_dscnt 0x0
        // a 16-value step: each row fragment in the tile's order (0, 2), (1, 3), (4, 6), (5, 7), then eight WMMAs
        v_perm_b32 v168, v73, v72, 0x05040100
        v_perm_b32 v169, v73, v72, 0x07060302
        v_perm_b32 v170, v75, v74, 0x05040100
        v_perm_b32 v171, v75, v74, 0x07060302
        v_perm_b32 v172, v89, v88, 0x05040100
        v_perm_b32 v173, v89, v88, 0x07060302
        v_perm_b32 v174, v91, v90, 0x05040100
        v_perm_b32 v175, v91, v90, 0x07060302
        v_wmma_f32_16x16x16_f16 v[8:15], v[168:171], v[104:107], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[168:171], v[120:123], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[168:171], v[136:139], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[168:171], v[152:155], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[172:175], v[104:107], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[172:175], v[120:123], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[172:175], v[136:139], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[172:175], v[152:155], v[64:71]
        // a 16-value step: each row fragment in the tile's order (0, 2), (1, 3), (4, 6), (5, 7), then eight WMMAs
        v_perm_b32 v168, v77, v76, 0x05040100
        v_perm_b32 v169, v77, v76, 0x07060302
        v_perm_b32 v170, v79, v78, 0x05040100
        v_perm_b32 v171, v79, v78, 0x07060302
        v_perm_b32 v172, v93, v92, 0x05040100
        v_perm_b32 v173, v93, v92, 0x07060302
        v_perm_b32 v174, v95, v94, 0x05040100
        v_perm_b32 v175, v95, v94, 0x07060302
        v_wmma_f32_16x16x16_f16 v[8:15], v[168:171], v[108:111], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[168:171], v[124:127], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[168:171], v[140:143], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[168:171], v[156:159], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[172:175], v[108:111], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[172:175], v[124:127], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[172:175], v[140:143], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[172:175], v[156:159], v[64:71]
        // a 16-value step: each row fragment in the tile's order (0, 2), (1, 3), (4, 6), (5, 7), then eight WMMAs
        v_perm_b32 v168, v81, v80, 0x05040100
        v_perm_b32 v169, v81, v80, 0x07060302
        v_perm_b32 v170, v83, v82, 0x05040100
        v_perm_b32 v171, v83, v82, 0x07060302
        v_perm_b32 v172, v97, v96, 0x05040100
        v_perm_b32 v173, v97, v96, 0x07060302
        v_perm_b32 v174, v99, v98, 0x05040100
        v_perm_b32 v175, v99, v98, 0x07060302
        v_wmma_f32_16x16x16_f16 v[8:15], v[168:171], v[112:115], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[168:171], v[128:131], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[168:171], v[144:147], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[168:171], v[160:163], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[172:175], v[112:115], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[172:175], v[128:131], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[172:175], v[144:147], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[172:175], v[160:163], v[64:71]
        // a 16-value step: each row fragment in the tile's order (0, 2), (1, 3), (4, 6), (5, 7), then eight WMMAs
        v_perm_b32 v168, v85, v84, 0x05040100
        v_perm_b32 v169, v85, v84, 0x07060302
        v_perm_b32 v170, v87, v86, 0x05040100
        v_perm_b32 v171, v87, v86, 0x07060302
        v_perm_b32 v172, v101, v100, 0x05040100
        v_perm_b32 v173, v101, v100, 0x07060302
        v_perm_b32 v174, v103, v102, 0x05040100
        v_perm_b32 v175, v103, v102, 0x07060302
        v_wmma_f32_16x16x16_f16 v[8:15], v[168:171], v[116:119], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[168:171], v[132:135], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[168:171], v[148:151], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[168:171], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[172:175], v[116:119], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[172:175], v[132:135], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[172:175], v[148:151], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[172:175], v[164:167], v[64:71]
        s_cmp_lt_u32 s21, s28
        s_cbranch_scc1 .Lslice
        // a copy narrowed from BF16 at 2^k gives its 2^-k back; zero none
        s_cmp_eq_u32 s22, 0
        s_cbranch_scc1 .Lunscaled
        s_sub_u32 s23, 0x7f000000, s22
        v_mul_f32 v8, s23, v8
        v_mul_f32 v9, s23, v9
        v_mul_f32 v10, s23, v10
        v_mul_f32 v11, s23, v11
        v_mul_f32 v12, s23, v12
        v_mul_f32 v13, s23, v13
        v_mul_f32 v14, s23, v14
        v_mul_f32 v15, s23, v15
        v_mul_f32 v16, s23, v16
        v_mul_f32 v17, s23, v17
        v_mul_f32 v18, s23, v18
        v_mul_f32 v19, s23, v19
        v_mul_f32 v20, s23, v20
        v_mul_f32 v21, s23, v21
        v_mul_f32 v22, s23, v22
        v_mul_f32 v23, s23, v23
        v_mul_f32 v24, s23, v24
        v_mul_f32 v25, s23, v25
        v_mul_f32 v26, s23, v26
        v_mul_f32 v27, s23, v27
        v_mul_f32 v28, s23, v28
        v_mul_f32 v29, s23, v29
        v_mul_f32 v30, s23, v30
        v_mul_f32 v31, s23, v31
        v_mul_f32 v32, s23, v32
        v_mul_f32 v33, s23, v33
        v_mul_f32 v34, s23, v34
        v_mul_f32 v35, s23, v35
        v_mul_f32 v36, s23, v36
        v_mul_f32 v37, s23, v37
        v_mul_f32 v38, s23, v38
        v_mul_f32 v39, s23, v39
        v_mul_f32 v40, s23, v40
        v_mul_f32 v41, s23, v41
        v_mul_f32 v42, s23, v42
        v_mul_f32 v43, s23, v43
        v_mul_f32 v44, s23, v44
        v_mul_f32 v45, s23, v45
        v_mul_f32 v46, s23, v46
        v_mul_f32 v47, s23, v47
        v_mul_f32 v48, s23, v48
        v_mul_f32 v49, s23, v49
        v_mul_f32 v50, s23, v50
        v_mul_f32 v51, s23, v51
        v_mul_f32 v52, s23, v52
        v_mul_f32 v53, s23, v53
        v_mul_f32 v54, s23, v54
        v_mul_f32 v55, s23, v55
        v_mul_f32 v56, s23, v56
        v_mul_f32 v57, s23, v57
        v_mul_f32 v58, s23, v58
        v_mul_f32 v59, s23, v59
        v_mul_f32 v60, s23, v60
        v_mul_f32 v61, s23, v61
        v_mul_f32 v62, s23, v62
        v_mul_f32 v63, s23, v63
        v_mul_f32 v64, s23, v64
        v_mul_f32 v65, s23, v65
        v_mul_f32 v66, s23, v66
        v_mul_f32 v67, s23, v67
        v_mul_f32 v68, s23, v68
        v_mul_f32 v69, s23, v69
        v_mul_f32 v70, s23, v70
        v_mul_f32 v71, s23, v71
.Lunscaled:
        // the result, token major: tile (i, j)'s rows 32 (w % 4) + 16 i + 8 (lane / 16), token 64 (w / 4) + 16 j + lane % 16
        v_and_b32 v226, 3, v2
        v_lshlrev_b32 v226, 5, v226
        v_add_u32 v226, s17, v226
        v_lshlrev_b32 v227, 3, v4
        v_add_u32 v226, v227, v226
        s_lshl_b32 s19, s15, 7
        v_lshrrev_b32 v227, 2, v2
        v_lshlrev_b32 v227, 6, v227
        s_wait_alu 0xfffe
        v_add_u32 v227, s19, v227
        v_add_u32 v227, v3, v227
        v_add_u32 v228, 0, v227
        v_mul_lo_u32 v229, s11, v228
        v_add_u32 v229, v226, v229
        v_lshlrev_b32 v229, 2, v229
        global_store_dwordx4 v229, v[8:11], s[4:5]
        global_store_dwordx4 v229, v[12:15], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror00
        v_cmp_gt_u32 vcc_lo, s33, v228
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v229, v[8:11], s[34:35]
        global_store_dwordx4 v229, v[12:15], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror00:
        v_add_u32 v228, 16, v227
        v_mul_lo_u32 v229, s11, v228
        v_add_u32 v229, v226, v229
        v_lshlrev_b32 v229, 2, v229
        global_store_dwordx4 v229, v[16:19], s[4:5]
        global_store_dwordx4 v229, v[20:23], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror01
        v_cmp_gt_u32 vcc_lo, s33, v228
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v229, v[16:19], s[34:35]
        global_store_dwordx4 v229, v[20:23], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror01:
        v_add_u32 v228, 32, v227
        v_mul_lo_u32 v229, s11, v228
        v_add_u32 v229, v226, v229
        v_lshlrev_b32 v229, 2, v229
        global_store_dwordx4 v229, v[24:27], s[4:5]
        global_store_dwordx4 v229, v[28:31], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror02
        v_cmp_gt_u32 vcc_lo, s33, v228
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v229, v[24:27], s[34:35]
        global_store_dwordx4 v229, v[28:31], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror02:
        v_add_u32 v228, 48, v227
        v_mul_lo_u32 v229, s11, v228
        v_add_u32 v229, v226, v229
        v_lshlrev_b32 v229, 2, v229
        global_store_dwordx4 v229, v[32:35], s[4:5]
        global_store_dwordx4 v229, v[36:39], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror03
        v_cmp_gt_u32 vcc_lo, s33, v228
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v229, v[32:35], s[34:35]
        global_store_dwordx4 v229, v[36:39], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror03:
        v_add_u32 v228, 0, v227
        v_mul_lo_u32 v229, s11, v228
        v_add_u32 v229, v226, v229
        v_add_u32 v229, 16, v229
        v_lshlrev_b32 v229, 2, v229
        global_store_dwordx4 v229, v[40:43], s[4:5]
        global_store_dwordx4 v229, v[44:47], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror10
        v_cmp_gt_u32 vcc_lo, s33, v228
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v229, v[40:43], s[34:35]
        global_store_dwordx4 v229, v[44:47], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror10:
        v_add_u32 v228, 16, v227
        v_mul_lo_u32 v229, s11, v228
        v_add_u32 v229, v226, v229
        v_add_u32 v229, 16, v229
        v_lshlrev_b32 v229, 2, v229
        global_store_dwordx4 v229, v[48:51], s[4:5]
        global_store_dwordx4 v229, v[52:55], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror11
        v_cmp_gt_u32 vcc_lo, s33, v228
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v229, v[48:51], s[34:35]
        global_store_dwordx4 v229, v[52:55], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror11:
        v_add_u32 v228, 32, v227
        v_mul_lo_u32 v229, s11, v228
        v_add_u32 v229, v226, v229
        v_add_u32 v229, 16, v229
        v_lshlrev_b32 v229, 2, v229
        global_store_dwordx4 v229, v[56:59], s[4:5]
        global_store_dwordx4 v229, v[60:63], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror12
        v_cmp_gt_u32 vcc_lo, s33, v228
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v229, v[56:59], s[34:35]
        global_store_dwordx4 v229, v[60:63], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror12:
        v_add_u32 v228, 48, v227
        v_mul_lo_u32 v229, s11, v228
        v_add_u32 v229, v226, v229
        v_add_u32 v229, 16, v229
        v_lshlrev_b32 v229, 2, v229
        global_store_dwordx4 v229, v[64:67], s[4:5]
        global_store_dwordx4 v229, v[68:71], s[4:5] offset:16
        // the same rows into the mirror, when there is one, its tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror13
        v_cmp_gt_u32 vcc_lo, s33, v228
        s_and_saveexec_b32 s36, vcc_lo
        global_store_dwordx4 v229, v[64:67], s[34:35]
        global_store_dwordx4 v229, v[68:71], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
.Lnomirror13:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
