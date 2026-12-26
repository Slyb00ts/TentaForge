// =============================================================================
// File: nano_sparse_weigh_gfx1201_v1.s
// Description: The weights of 128 listed positions a wave for sixteen Nano heads, on the BF16 matrix unit.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sparse_weigh_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dword s16, s[0:1], 0x30
        v_and_b32 v0, 0x3ff, v0
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s29, v1
        v_and_b32 v1, 15, v0
        v_bfe_u32 v2, v0, 4, 1
        s_mov_b32 s60, 0x07060302
        s_mov_b32 s61, 0x8000
        s_mov_b32 s27, 0xff800000
        s_lshl_b32 s30, ttmp9, 2
        s_wait_kmcnt 0x0
        s_load_dword s18, s[10:11], s30
        s_mul_i32 s30, ttmp9, s16
        s_add_u32 s8, s8, s30
        s_addc_u32 s9, s9, 0
        s_lshl_b32 s30, ttmp9, 14
        s_add_u32 s4, s4, s30
        s_addc_u32 s5, s5, 0
        s_lshl_b32 s30, ttmp9, 16
        s_add_u32 s12, s12, s30
        s_addc_u32 s13, s13, 0
        s_lshl_b32 s30, ttmp9, 7
        s_add_u32 s14, s14, s30
        s_addc_u32 s15, s15, 0
        s_lshl_b32 s20, s29, 7
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
        // s18 the row's positions, s20 the wave's first one, s21 how many it has, s22 the waves that have some
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s18, 0
        s_cbranch_scc1 .Lnone
        s_add_u32 s22, s18, 127
        s_lshr_b32 s22, s22, 7
        s_mov_b32 s21, 0
        s_cmp_le_u32 s18, s20
        s_cbranch_scc1 .Lempty
        s_sub_u32 s21, s18, s20
        s_min_u32 s21, s21, 128
        // the lane's half of the key of its position in every tile
        v_add_nc_u32 v3, 0, v1
        v_cmp_gt_u32 vcc_lo, s21, v3
        v_add_nc_u32 v3, s20, v3
        v_cndmask_b32 v3, 0, v3, vcc_lo
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v32, v3, s[8:9]
        v_add_nc_u32 v3, 16, v1
        v_cmp_gt_u32 vcc_lo, s21, v3
        v_add_nc_u32 v3, s20, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 0, v3, vcc_lo
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v40, v3, s[8:9]
        v_add_nc_u32 v3, 32, v1
        v_cmp_gt_u32 vcc_lo, s21, v3
        v_add_nc_u32 v3, s20, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 0, v3, vcc_lo
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v48, v3, s[8:9]
        v_add_nc_u32 v3, 48, v1
        v_cmp_gt_u32 vcc_lo, s21, v3
        v_add_nc_u32 v3, s20, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 0, v3, vcc_lo
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v56, v3, s[8:9]
        v_add_nc_u32 v3, 64, v1
        v_cmp_gt_u32 vcc_lo, s21, v3
        v_add_nc_u32 v3, s20, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 0, v3, vcc_lo
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v64, v3, s[8:9]
        v_add_nc_u32 v3, 80, v1
        v_cmp_gt_u32 vcc_lo, s21, v3
        v_add_nc_u32 v3, s20, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 0, v3, vcc_lo
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v72, v3, s[8:9]
        v_add_nc_u32 v3, 96, v1
        v_cmp_gt_u32 vcc_lo, s21, v3
        v_add_nc_u32 v3, s20, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 0, v3, vcc_lo
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v80, v3, s[8:9]
        v_add_nc_u32 v3, 112, v1
        v_cmp_gt_u32 vcc_lo, s21, v3
        v_add_nc_u32 v3, s20, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 0, v3, vcc_lo
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v88, v3, s[8:9]
        v_lshlrev_b32 v3, 7, v2
        v_add_co_u32 v4, vcc_lo, s6, v3
        s_wait_alu 0xfffd
        v_add_co_ci_u32_e64 v5, vcc_lo, s7, 0, vcc_lo
        v_lshlrev_b32 v3, 10, v1
        v_lshl_add_u32 v3, v2, 9, v3
        s_wait_loadcnt 0x0
        v_mov_b32 v6, v32
        v_mad_co_u64_u32 v[32:33], null, v6, 0x100, v[4:5]
        v_mov_b32 v6, v40
        v_mad_co_u64_u32 v[40:41], null, v6, 0x100, v[4:5]
        v_mov_b32 v6, v48
        v_mad_co_u64_u32 v[48:49], null, v6, 0x100, v[4:5]
        v_mov_b32 v6, v56
        v_mad_co_u64_u32 v[56:57], null, v6, 0x100, v[4:5]
        v_mov_b32 v6, v64
        v_mad_co_u64_u32 v[64:65], null, v6, 0x100, v[4:5]
        v_mov_b32 v6, v72
        v_mad_co_u64_u32 v[72:73], null, v6, 0x100, v[4:5]
        v_mov_b32 v6, v80
        v_mad_co_u64_u32 v[80:81], null, v6, 0x100, v[4:5]
        v_mov_b32 v6, v88
        v_mad_co_u64_u32 v[88:89], null, v6, 0x100, v[4:5]
        // the query in halves, four registers for eight columns
        global_load_dwordx4 v[16:19], v3, s[4:5] offset:0
        global_load_dwordx4 v[20:23], v3, s[4:5] offset:16
        global_load_dwordx4 v[24:27], v3, s[4:5] offset:32
        global_load_dwordx4 v[28:31], v3, s[4:5] offset:48
        global_load_dwordx4 v[160:163], v3, s[4:5] offset:64
        global_load_dwordx4 v[164:167], v3, s[4:5] offset:80
        global_load_dwordx4 v[168:171], v3, s[4:5] offset:96
        global_load_dwordx4 v[172:175], v3, s[4:5] offset:112
        global_load_dwordx4 v[176:179], v3, s[4:5] offset:128
        global_load_dwordx4 v[180:183], v3, s[4:5] offset:144
        global_load_dwordx4 v[184:187], v3, s[4:5] offset:160
        global_load_dwordx4 v[188:191], v3, s[4:5] offset:176
        s_wait_loadcnt 0x8
        v_add_nc_u32 v16, s61, v16
        v_add_nc_u32 v17, s61, v17
        v_add_nc_u32 v18, s61, v18
        v_add_nc_u32 v19, s61, v19
        v_add_nc_u32 v20, s61, v20
        v_add_nc_u32 v21, s61, v21
        v_add_nc_u32 v22, s61, v22
        v_add_nc_u32 v23, s61, v23
        v_perm_b32 v96, v17, v16, s60
        v_perm_b32 v97, v19, v18, s60
        v_perm_b32 v98, v21, v20, s60
        v_perm_b32 v99, v23, v22, s60
        v_add_nc_u32 v24, s61, v24
        v_add_nc_u32 v25, s61, v25
        v_add_nc_u32 v26, s61, v26
        v_add_nc_u32 v27, s61, v27
        v_add_nc_u32 v28, s61, v28
        v_add_nc_u32 v29, s61, v29
        v_add_nc_u32 v30, s61, v30
        v_add_nc_u32 v31, s61, v31
        v_perm_b32 v100, v25, v24, s60
        v_perm_b32 v101, v27, v26, s60
        v_perm_b32 v102, v29, v28, s60
        v_perm_b32 v103, v31, v30, s60
        global_load_dwordx4 v[16:19], v3, s[4:5] offset:192
        global_load_dwordx4 v[20:23], v3, s[4:5] offset:208
        global_load_dwordx4 v[24:27], v3, s[4:5] offset:224
        global_load_dwordx4 v[28:31], v3, s[4:5] offset:240
        s_wait_loadcnt 0x8
        v_add_nc_u32 v160, s61, v160
        v_add_nc_u32 v161, s61, v161
        v_add_nc_u32 v162, s61, v162
        v_add_nc_u32 v163, s61, v163
        v_add_nc_u32 v164, s61, v164
        v_add_nc_u32 v165, s61, v165
        v_add_nc_u32 v166, s61, v166
        v_add_nc_u32 v167, s61, v167
        v_perm_b32 v104, v161, v160, s60
        v_perm_b32 v105, v163, v162, s60
        v_perm_b32 v106, v165, v164, s60
        v_perm_b32 v107, v167, v166, s60
        v_add_nc_u32 v168, s61, v168
        v_add_nc_u32 v169, s61, v169
        v_add_nc_u32 v170, s61, v170
        v_add_nc_u32 v171, s61, v171
        v_add_nc_u32 v172, s61, v172
        v_add_nc_u32 v173, s61, v173
        v_add_nc_u32 v174, s61, v174
        v_add_nc_u32 v175, s61, v175
        v_perm_b32 v108, v169, v168, s60
        v_perm_b32 v109, v171, v170, s60
        v_perm_b32 v110, v173, v172, s60
        v_perm_b32 v111, v175, v174, s60
        global_load_dwordx4 v[160:163], v3, s[4:5] offset:256
        global_load_dwordx4 v[164:167], v3, s[4:5] offset:272
        global_load_dwordx4 v[168:171], v3, s[4:5] offset:288
        global_load_dwordx4 v[172:175], v3, s[4:5] offset:304
        s_wait_loadcnt 0x8
        v_add_nc_u32 v176, s61, v176
        v_add_nc_u32 v177, s61, v177
        v_add_nc_u32 v178, s61, v178
        v_add_nc_u32 v179, s61, v179
        v_add_nc_u32 v180, s61, v180
        v_add_nc_u32 v181, s61, v181
        v_add_nc_u32 v182, s61, v182
        v_add_nc_u32 v183, s61, v183
        v_perm_b32 v112, v177, v176, s60
        v_perm_b32 v113, v179, v178, s60
        v_perm_b32 v114, v181, v180, s60
        v_perm_b32 v115, v183, v182, s60
        v_add_nc_u32 v184, s61, v184
        v_add_nc_u32 v185, s61, v185
        v_add_nc_u32 v186, s61, v186
        v_add_nc_u32 v187, s61, v187
        v_add_nc_u32 v188, s61, v188
        v_add_nc_u32 v189, s61, v189
        v_add_nc_u32 v190, s61, v190
        v_add_nc_u32 v191, s61, v191
        v_perm_b32 v116, v185, v184, s60
        v_perm_b32 v117, v187, v186, s60
        v_perm_b32 v118, v189, v188, s60
        v_perm_b32 v119, v191, v190, s60
        global_load_dwordx4 v[176:179], v3, s[4:5] offset:320
        global_load_dwordx4 v[180:183], v3, s[4:5] offset:336
        global_load_dwordx4 v[184:187], v3, s[4:5] offset:352
        global_load_dwordx4 v[188:191], v3, s[4:5] offset:368
        s_wait_loadcnt 0x8
        v_add_nc_u32 v16, s61, v16
        v_add_nc_u32 v17, s61, v17
        v_add_nc_u32 v18, s61, v18
        v_add_nc_u32 v19, s61, v19
        v_add_nc_u32 v20, s61, v20
        v_add_nc_u32 v21, s61, v21
        v_add_nc_u32 v22, s61, v22
        v_add_nc_u32 v23, s61, v23
        v_perm_b32 v120, v17, v16, s60
        v_perm_b32 v121, v19, v18, s60
        v_perm_b32 v122, v21, v20, s60
        v_perm_b32 v123, v23, v22, s60
        v_add_nc_u32 v24, s61, v24
        v_add_nc_u32 v25, s61, v25
        v_add_nc_u32 v26, s61, v26
        v_add_nc_u32 v27, s61, v27
        v_add_nc_u32 v28, s61, v28
        v_add_nc_u32 v29, s61, v29
        v_add_nc_u32 v30, s61, v30
        v_add_nc_u32 v31, s61, v31
        v_perm_b32 v124, v25, v24, s60
        v_perm_b32 v125, v27, v26, s60
        v_perm_b32 v126, v29, v28, s60
        v_perm_b32 v127, v31, v30, s60
        global_load_dwordx4 v[16:19], v3, s[4:5] offset:384
        global_load_dwordx4 v[20:23], v3, s[4:5] offset:400
        global_load_dwordx4 v[24:27], v3, s[4:5] offset:416
        global_load_dwordx4 v[28:31], v3, s[4:5] offset:432
        s_wait_loadcnt 0x8
        v_add_nc_u32 v160, s61, v160
        v_add_nc_u32 v161, s61, v161
        v_add_nc_u32 v162, s61, v162
        v_add_nc_u32 v163, s61, v163
        v_add_nc_u32 v164, s61, v164
        v_add_nc_u32 v165, s61, v165
        v_add_nc_u32 v166, s61, v166
        v_add_nc_u32 v167, s61, v167
        v_perm_b32 v128, v161, v160, s60
        v_perm_b32 v129, v163, v162, s60
        v_perm_b32 v130, v165, v164, s60
        v_perm_b32 v131, v167, v166, s60
        v_add_nc_u32 v168, s61, v168
        v_add_nc_u32 v169, s61, v169
        v_add_nc_u32 v170, s61, v170
        v_add_nc_u32 v171, s61, v171
        v_add_nc_u32 v172, s61, v172
        v_add_nc_u32 v173, s61, v173
        v_add_nc_u32 v174, s61, v174
        v_add_nc_u32 v175, s61, v175
        v_perm_b32 v132, v169, v168, s60
        v_perm_b32 v133, v171, v170, s60
        v_perm_b32 v134, v173, v172, s60
        v_perm_b32 v135, v175, v174, s60
        global_load_dwordx4 v[160:163], v3, s[4:5] offset:448
        global_load_dwordx4 v[164:167], v3, s[4:5] offset:464
        global_load_dwordx4 v[168:171], v3, s[4:5] offset:480
        global_load_dwordx4 v[172:175], v3, s[4:5] offset:496
        s_wait_loadcnt 0x8
        v_add_nc_u32 v176, s61, v176
        v_add_nc_u32 v177, s61, v177
        v_add_nc_u32 v178, s61, v178
        v_add_nc_u32 v179, s61, v179
        v_add_nc_u32 v180, s61, v180
        v_add_nc_u32 v181, s61, v181
        v_add_nc_u32 v182, s61, v182
        v_add_nc_u32 v183, s61, v183
        v_perm_b32 v136, v177, v176, s60
        v_perm_b32 v137, v179, v178, s60
        v_perm_b32 v138, v181, v180, s60
        v_perm_b32 v139, v183, v182, s60
        v_add_nc_u32 v184, s61, v184
        v_add_nc_u32 v185, s61, v185
        v_add_nc_u32 v186, s61, v186
        v_add_nc_u32 v187, s61, v187
        v_add_nc_u32 v188, s61, v188
        v_add_nc_u32 v189, s61, v189
        v_add_nc_u32 v190, s61, v190
        v_add_nc_u32 v191, s61, v191
        v_perm_b32 v140, v185, v184, s60
        v_perm_b32 v141, v187, v186, s60
        v_perm_b32 v142, v189, v188, s60
        v_perm_b32 v143, v191, v190, s60
        s_wait_loadcnt 0x4
        v_add_nc_u32 v16, s61, v16
        v_add_nc_u32 v17, s61, v17
        v_add_nc_u32 v18, s61, v18
        v_add_nc_u32 v19, s61, v19
        v_add_nc_u32 v20, s61, v20
        v_add_nc_u32 v21, s61, v21
        v_add_nc_u32 v22, s61, v22
        v_add_nc_u32 v23, s61, v23
        v_perm_b32 v144, v17, v16, s60
        v_perm_b32 v145, v19, v18, s60
        v_perm_b32 v146, v21, v20, s60
        v_perm_b32 v147, v23, v22, s60
        v_add_nc_u32 v24, s61, v24
        v_add_nc_u32 v25, s61, v25
        v_add_nc_u32 v26, s61, v26
        v_add_nc_u32 v27, s61, v27
        v_add_nc_u32 v28, s61, v28
        v_add_nc_u32 v29, s61, v29
        v_add_nc_u32 v30, s61, v30
        v_add_nc_u32 v31, s61, v31
        v_perm_b32 v148, v25, v24, s60
        v_perm_b32 v149, v27, v26, s60
        v_perm_b32 v150, v29, v28, s60
        v_perm_b32 v151, v31, v30, s60
        s_wait_loadcnt 0x0
        v_add_nc_u32 v160, s61, v160
        v_add_nc_u32 v161, s61, v161
        v_add_nc_u32 v162, s61, v162
        v_add_nc_u32 v163, s61, v163
        v_add_nc_u32 v164, s61, v164
        v_add_nc_u32 v165, s61, v165
        v_add_nc_u32 v166, s61, v166
        v_add_nc_u32 v167, s61, v167
        v_perm_b32 v152, v161, v160, s60
        v_perm_b32 v153, v163, v162, s60
        v_perm_b32 v154, v165, v164, s60
        v_perm_b32 v155, v167, v166, s60
        v_add_nc_u32 v168, s61, v168
        v_add_nc_u32 v169, s61, v169
        v_add_nc_u32 v170, s61, v170
        v_add_nc_u32 v171, s61, v171
        v_add_nc_u32 v172, s61, v172
        v_add_nc_u32 v173, s61, v173
        v_add_nc_u32 v174, s61, v174
        v_add_nc_u32 v175, s61, v175
        v_perm_b32 v156, v169, v168, s60
        v_perm_b32 v157, v171, v170, s60
        v_perm_b32 v158, v173, v172, s60
        v_perm_b32 v159, v175, v174, s60
        // a tile after the other, so that a line of the keys is read as one
        global_load_dwordx4 v[16:19], v[32:33], off offset:0
        global_load_dwordx4 v[20:23], v[32:33], off offset:16
        global_load_dwordx4 v[24:27], v[32:33], off offset:32
        global_load_dwordx4 v[28:31], v[32:33], off offset:48
        global_load_dwordx4 v[160:163], v[32:33], off offset:64
        global_load_dwordx4 v[164:167], v[32:33], off offset:80
        global_load_dwordx4 v[168:171], v[32:33], off offset:96
        global_load_dwordx4 v[172:175], v[32:33], off offset:112
        global_load_dwordx4 v[176:179], v[40:41], off offset:0
        global_load_dwordx4 v[180:183], v[40:41], off offset:16
        global_load_dwordx4 v[184:187], v[40:41], off offset:32
        global_load_dwordx4 v[188:191], v[40:41], off offset:48
        v_dual_mov_b32 v32, 0 :: v_dual_mov_b32 v33, 0
        v_dual_mov_b32 v34, 0 :: v_dual_mov_b32 v35, 0
        v_dual_mov_b32 v36, 0 :: v_dual_mov_b32 v37, 0
        v_dual_mov_b32 v38, 0 :: v_dual_mov_b32 v39, 0
        s_wait_loadcnt 0x8
        v_cvt_pk_f32_fp8 v[8:9], v16 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v16 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v17 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v17 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[96:99], v[32:39]
        v_cvt_pk_f32_fp8 v[8:9], v18 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v18 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v19 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v19 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[100:103], v[32:39]
        v_cvt_pk_f32_fp8 v[8:9], v20 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v20 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v21 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v21 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[104:107], v[32:39]
        v_cvt_pk_f32_fp8 v[8:9], v22 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v22 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v23 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v23 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[108:111], v[32:39]
        v_cvt_pk_f32_fp8 v[8:9], v24 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v24 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v25 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v25 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[112:115], v[32:39]
        v_cvt_pk_f32_fp8 v[8:9], v26 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v26 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v27 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v27 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[116:119], v[32:39]
        v_cvt_pk_f32_fp8 v[8:9], v28 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v28 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v29 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v29 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[120:123], v[32:39]
        v_cvt_pk_f32_fp8 v[8:9], v30 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v30 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v31 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v31 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[124:127], v[32:39]
        global_load_dwordx4 v[16:19], v[40:41], off offset:64
        global_load_dwordx4 v[20:23], v[40:41], off offset:80
        global_load_dwordx4 v[24:27], v[40:41], off offset:96
        global_load_dwordx4 v[28:31], v[40:41], off offset:112
        s_wait_loadcnt 0x8
        v_cvt_pk_f32_fp8 v[8:9], v160 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v160 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v161 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v161 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[128:131], v[32:39]
        v_cvt_pk_f32_fp8 v[8:9], v162 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v162 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v163 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v163 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_cvt_pk_f32_fp8 v[8:9], v164 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v164 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v165 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v165 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[136:139], v[32:39]
        v_cvt_pk_f32_fp8 v[8:9], v166 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v166 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v167 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v167 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[140:143], v[32:39]
        v_cvt_pk_f32_fp8 v[8:9], v168 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v168 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v169 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v169 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[144:147], v[32:39]
        v_cvt_pk_f32_fp8 v[8:9], v170 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v170 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v171 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v171 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[148:151], v[32:39]
        v_cvt_pk_f32_fp8 v[8:9], v172 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v172 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v173 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v173 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[152:155], v[32:39]
        v_cvt_pk_f32_fp8 v[8:9], v174 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v174 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v175 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v175 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[8:11], v[156:159], v[32:39]
        global_load_dwordx4 v[160:163], v[48:49], off offset:0
        global_load_dwordx4 v[164:167], v[48:49], off offset:16
        global_load_dwordx4 v[168:171], v[48:49], off offset:32
        global_load_dwordx4 v[172:175], v[48:49], off offset:48
        v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
        v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
        v_dual_mov_b32 v44, 0 :: v_dual_mov_b32 v45, 0
        v_dual_mov_b32 v46, 0 :: v_dual_mov_b32 v47, 0
        s_wait_loadcnt 0x8
        v_cvt_pk_f32_fp8 v[8:9], v176 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v176 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v177 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v177 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[96:99], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v178 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v178 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v179 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v179 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[100:103], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v180 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v180 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v181 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v181 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[104:107], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v182 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v182 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v183 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v183 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[108:111], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v184 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v184 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v185 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v185 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[112:115], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v186 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v186 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v187 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v187 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[116:119], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v188 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v188 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v189 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v189 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[120:123], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v190 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v190 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v191 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v191 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[124:127], v[40:47]
        global_load_dwordx4 v[176:179], v[48:49], off offset:64
        global_load_dwordx4 v[180:183], v[48:49], off offset:80
        global_load_dwordx4 v[184:187], v[48:49], off offset:96
        global_load_dwordx4 v[188:191], v[48:49], off offset:112
        s_wait_loadcnt 0x8
        v_cvt_pk_f32_fp8 v[8:9], v16 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v16 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v17 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v17 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[128:131], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v18 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v18 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v19 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v19 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[132:135], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v20 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v20 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v21 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v21 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v22 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v22 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v23 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v23 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[140:143], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v24 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v24 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v25 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v25 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[144:147], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v26 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v26 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v27 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v27 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[148:151], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v28 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v28 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v29 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v29 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[152:155], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v30 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v30 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v31 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v31 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[8:11], v[156:159], v[40:47]
        global_load_dwordx4 v[16:19], v[56:57], off offset:0
        global_load_dwordx4 v[20:23], v[56:57], off offset:16
        global_load_dwordx4 v[24:27], v[56:57], off offset:32
        global_load_dwordx4 v[28:31], v[56:57], off offset:48
        v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
        v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v51, 0
        v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v53, 0
        v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v55, 0
        s_wait_loadcnt 0x8
        v_cvt_pk_f32_fp8 v[8:9], v160 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v160 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v161 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v161 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[96:99], v[48:55]
        v_cvt_pk_f32_fp8 v[8:9], v162 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v162 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v163 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v163 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[100:103], v[48:55]
        v_cvt_pk_f32_fp8 v[8:9], v164 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v164 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v165 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v165 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[104:107], v[48:55]
        v_cvt_pk_f32_fp8 v[8:9], v166 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v166 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v167 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v167 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[108:111], v[48:55]
        v_cvt_pk_f32_fp8 v[8:9], v168 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v168 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v169 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v169 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[112:115], v[48:55]
        v_cvt_pk_f32_fp8 v[8:9], v170 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v170 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v171 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v171 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[116:119], v[48:55]
        v_cvt_pk_f32_fp8 v[8:9], v172 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v172 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v173 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v173 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[120:123], v[48:55]
        v_cvt_pk_f32_fp8 v[8:9], v174 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v174 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v175 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v175 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[124:127], v[48:55]
        global_load_dwordx4 v[160:163], v[56:57], off offset:64
        global_load_dwordx4 v[164:167], v[56:57], off offset:80
        global_load_dwordx4 v[168:171], v[56:57], off offset:96
        global_load_dwordx4 v[172:175], v[56:57], off offset:112
        s_wait_loadcnt 0x8
        v_cvt_pk_f32_fp8 v[8:9], v176 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v176 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v177 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v177 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[128:131], v[48:55]
        v_cvt_pk_f32_fp8 v[8:9], v178 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v178 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v179 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v179 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[132:135], v[48:55]
        v_cvt_pk_f32_fp8 v[8:9], v180 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v180 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v181 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v181 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[136:139], v[48:55]
        v_cvt_pk_f32_fp8 v[8:9], v182 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v182 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v183 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v183 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_cvt_pk_f32_fp8 v[8:9], v184 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v184 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v185 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v185 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[144:147], v[48:55]
        v_cvt_pk_f32_fp8 v[8:9], v186 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v186 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v187 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v187 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[148:151], v[48:55]
        v_cvt_pk_f32_fp8 v[8:9], v188 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v188 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v189 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v189 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[152:155], v[48:55]
        v_cvt_pk_f32_fp8 v[8:9], v190 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v190 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v191 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v191 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[8:11], v[156:159], v[48:55]
        global_load_dwordx4 v[176:179], v[64:65], off offset:0
        global_load_dwordx4 v[180:183], v[64:65], off offset:16
        global_load_dwordx4 v[184:187], v[64:65], off offset:32
        global_load_dwordx4 v[188:191], v[64:65], off offset:48
        v_dual_mov_b32 v56, 0 :: v_dual_mov_b32 v57, 0
        v_dual_mov_b32 v58, 0 :: v_dual_mov_b32 v59, 0
        v_dual_mov_b32 v60, 0 :: v_dual_mov_b32 v61, 0
        v_dual_mov_b32 v62, 0 :: v_dual_mov_b32 v63, 0
        s_wait_loadcnt 0x8
        v_cvt_pk_f32_fp8 v[8:9], v16 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v16 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v17 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v17 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[96:99], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v18 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v18 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v19 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v19 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[100:103], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v20 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v20 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v21 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v21 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[104:107], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v22 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v22 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v23 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v23 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[108:111], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v24 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v24 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v25 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v25 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[112:115], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v26 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v26 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v27 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v27 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[116:119], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v28 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v28 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v29 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v29 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[120:123], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v30 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v30 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v31 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v31 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[124:127], v[56:63]
        global_load_dwordx4 v[16:19], v[64:65], off offset:64
        global_load_dwordx4 v[20:23], v[64:65], off offset:80
        global_load_dwordx4 v[24:27], v[64:65], off offset:96
        global_load_dwordx4 v[28:31], v[64:65], off offset:112
        s_wait_loadcnt 0x8
        v_cvt_pk_f32_fp8 v[8:9], v160 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v160 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v161 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v161 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[128:131], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v162 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v162 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v163 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v163 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[132:135], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v164 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v164 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v165 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v165 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[136:139], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v166 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v166 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v167 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v167 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[140:143], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v168 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v168 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v169 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v169 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v170 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v170 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v171 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v171 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[148:151], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v172 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v172 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v173 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v173 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[152:155], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v174 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v174 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v175 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v175 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[8:11], v[156:159], v[56:63]
        global_load_dwordx4 v[160:163], v[72:73], off offset:0
        global_load_dwordx4 v[164:167], v[72:73], off offset:16
        global_load_dwordx4 v[168:171], v[72:73], off offset:32
        global_load_dwordx4 v[172:175], v[72:73], off offset:48
        v_dual_mov_b32 v64, 0 :: v_dual_mov_b32 v65, 0
        v_dual_mov_b32 v66, 0 :: v_dual_mov_b32 v67, 0
        v_dual_mov_b32 v68, 0 :: v_dual_mov_b32 v69, 0
        v_dual_mov_b32 v70, 0 :: v_dual_mov_b32 v71, 0
        s_wait_loadcnt 0x8
        v_cvt_pk_f32_fp8 v[8:9], v176 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v176 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v177 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v177 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[96:99], v[64:71]
        v_cvt_pk_f32_fp8 v[8:9], v178 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v178 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v179 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v179 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[100:103], v[64:71]
        v_cvt_pk_f32_fp8 v[8:9], v180 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v180 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v181 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v181 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[104:107], v[64:71]
        v_cvt_pk_f32_fp8 v[8:9], v182 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v182 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v183 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v183 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[108:111], v[64:71]
        v_cvt_pk_f32_fp8 v[8:9], v184 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v184 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v185 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v185 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[112:115], v[64:71]
        v_cvt_pk_f32_fp8 v[8:9], v186 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v186 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v187 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v187 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[116:119], v[64:71]
        v_cvt_pk_f32_fp8 v[8:9], v188 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v188 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v189 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v189 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[120:123], v[64:71]
        v_cvt_pk_f32_fp8 v[8:9], v190 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v190 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v191 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v191 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[124:127], v[64:71]
        global_load_dwordx4 v[176:179], v[72:73], off offset:64
        global_load_dwordx4 v[180:183], v[72:73], off offset:80
        global_load_dwordx4 v[184:187], v[72:73], off offset:96
        global_load_dwordx4 v[188:191], v[72:73], off offset:112
        s_wait_loadcnt 0x8
        v_cvt_pk_f32_fp8 v[8:9], v16 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v16 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v17 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v17 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[128:131], v[64:71]
        v_cvt_pk_f32_fp8 v[8:9], v18 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v18 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v19 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v19 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[132:135], v[64:71]
        v_cvt_pk_f32_fp8 v[8:9], v20 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v20 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v21 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v21 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[136:139], v[64:71]
        v_cvt_pk_f32_fp8 v[8:9], v22 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v22 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v23 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v23 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[140:143], v[64:71]
        v_cvt_pk_f32_fp8 v[8:9], v24 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v24 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v25 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v25 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[144:147], v[64:71]
        v_cvt_pk_f32_fp8 v[8:9], v26 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v26 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v27 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v27 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[148:151], v[64:71]
        v_cvt_pk_f32_fp8 v[8:9], v28 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v28 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v29 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v29 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[152:155], v[64:71]
        v_cvt_pk_f32_fp8 v[8:9], v30 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v30 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v31 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v31 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[8:11], v[156:159], v[64:71]
        global_load_dwordx4 v[16:19], v[80:81], off offset:0
        global_load_dwordx4 v[20:23], v[80:81], off offset:16
        global_load_dwordx4 v[24:27], v[80:81], off offset:32
        global_load_dwordx4 v[28:31], v[80:81], off offset:48
        v_dual_mov_b32 v72, 0 :: v_dual_mov_b32 v73, 0
        v_dual_mov_b32 v74, 0 :: v_dual_mov_b32 v75, 0
        v_dual_mov_b32 v76, 0 :: v_dual_mov_b32 v77, 0
        v_dual_mov_b32 v78, 0 :: v_dual_mov_b32 v79, 0
        s_wait_loadcnt 0x8
        v_cvt_pk_f32_fp8 v[8:9], v160 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v160 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v161 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v161 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[96:99], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v162 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v162 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v163 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v163 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[100:103], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v164 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v164 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v165 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v165 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[104:107], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v166 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v166 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v167 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v167 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[108:111], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v168 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v168 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v169 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v169 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[112:115], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v170 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v170 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v171 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v171 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[116:119], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v172 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v172 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v173 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v173 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[120:123], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v174 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v174 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v175 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v175 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[124:127], v[72:79]
        global_load_dwordx4 v[160:163], v[80:81], off offset:64
        global_load_dwordx4 v[164:167], v[80:81], off offset:80
        global_load_dwordx4 v[168:171], v[80:81], off offset:96
        global_load_dwordx4 v[172:175], v[80:81], off offset:112
        s_wait_loadcnt 0x8
        v_cvt_pk_f32_fp8 v[8:9], v176 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v176 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v177 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v177 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[128:131], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v178 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v178 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v179 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v179 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[132:135], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v180 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v180 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v181 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v181 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[136:139], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v182 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v182 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v183 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v183 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[140:143], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v184 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v184 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v185 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v185 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[144:147], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v186 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v186 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v187 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v187 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[148:151], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v188 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v188 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v189 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v189 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[152:155], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v190 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v190 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v191 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v191 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[8:11], v[156:159], v[72:79]
        global_load_dwordx4 v[176:179], v[88:89], off offset:0
        global_load_dwordx4 v[180:183], v[88:89], off offset:16
        global_load_dwordx4 v[184:187], v[88:89], off offset:32
        global_load_dwordx4 v[188:191], v[88:89], off offset:48
        v_dual_mov_b32 v80, 0 :: v_dual_mov_b32 v81, 0
        v_dual_mov_b32 v82, 0 :: v_dual_mov_b32 v83, 0
        v_dual_mov_b32 v84, 0 :: v_dual_mov_b32 v85, 0
        v_dual_mov_b32 v86, 0 :: v_dual_mov_b32 v87, 0
        s_wait_loadcnt 0x8
        v_cvt_pk_f32_fp8 v[8:9], v16 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v16 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v17 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v17 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[96:99], v[80:87]
        v_cvt_pk_f32_fp8 v[8:9], v18 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v18 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v19 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v19 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[100:103], v[80:87]
        v_cvt_pk_f32_fp8 v[8:9], v20 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v20 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v21 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v21 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[104:107], v[80:87]
        v_cvt_pk_f32_fp8 v[8:9], v22 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v22 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v23 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v23 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[108:111], v[80:87]
        v_cvt_pk_f32_fp8 v[8:9], v24 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v24 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v25 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v25 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[112:115], v[80:87]
        v_cvt_pk_f32_fp8 v[8:9], v26 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v26 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v27 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v27 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[116:119], v[80:87]
        v_cvt_pk_f32_fp8 v[8:9], v28 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v28 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v29 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v29 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[120:123], v[80:87]
        v_cvt_pk_f32_fp8 v[8:9], v30 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v30 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v31 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v31 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[124:127], v[80:87]
        global_load_dwordx4 v[16:19], v[88:89], off offset:64
        global_load_dwordx4 v[20:23], v[88:89], off offset:80
        global_load_dwordx4 v[24:27], v[88:89], off offset:96
        global_load_dwordx4 v[28:31], v[88:89], off offset:112
        s_wait_loadcnt 0x8
        v_cvt_pk_f32_fp8 v[8:9], v160 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v160 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v161 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v161 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[128:131], v[80:87]
        v_cvt_pk_f32_fp8 v[8:9], v162 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v162 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v163 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v163 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[132:135], v[80:87]
        v_cvt_pk_f32_fp8 v[8:9], v164 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v164 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v165 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v165 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[136:139], v[80:87]
        v_cvt_pk_f32_fp8 v[8:9], v166 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v166 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v167 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v167 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[140:143], v[80:87]
        v_cvt_pk_f32_fp8 v[8:9], v168 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v168 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v169 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v169 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[144:147], v[80:87]
        v_cvt_pk_f32_fp8 v[8:9], v170 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v170 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v171 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v171 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[148:151], v[80:87]
        v_cvt_pk_f32_fp8 v[8:9], v172 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v172 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v173 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v173 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[152:155], v[80:87]
        v_cvt_pk_f32_fp8 v[8:9], v174 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v174 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v175 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v175 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[8:11], v[156:159], v[80:87]
        v_dual_mov_b32 v88, 0 :: v_dual_mov_b32 v89, 0
        v_dual_mov_b32 v90, 0 :: v_dual_mov_b32 v91, 0
        v_dual_mov_b32 v92, 0 :: v_dual_mov_b32 v93, 0
        v_dual_mov_b32 v94, 0 :: v_dual_mov_b32 v95, 0
        s_wait_loadcnt 0x4
        v_cvt_pk_f32_fp8 v[8:9], v176 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v176 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v177 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v177 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[96:99], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v178 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v178 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v179 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v179 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[100:103], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v180 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v180 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v181 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v181 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[104:107], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v182 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v182 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v183 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v183 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[108:111], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v184 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v184 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v185 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v185 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[112:115], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v186 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v186 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v187 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v187 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[116:119], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v188 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v188 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v189 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v189 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[120:123], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v190 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v190 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v191 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v191 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[124:127], v[88:95]
        s_wait_loadcnt 0x0
        v_cvt_pk_f32_fp8 v[8:9], v16 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v16 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v17 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v17 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[128:131], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v18 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v18 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v19 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v19 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[132:135], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v20 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v20 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v21 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v21 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[136:139], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v22 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v22 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v23 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v23 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[140:143], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v24 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v24 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v25 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v25 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[144:147], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v26 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v26 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v27 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v27 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[148:151], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v28 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v28 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v29 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v29 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[152:155], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v30 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v30 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v31 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v31 op_sel:[1,0]
        v_perm_b32 v8, v9, v8, s60
        v_perm_b32 v9, v11, v10, s60
        v_perm_b32 v10, v13, v12, s60
        v_perm_b32 v11, v15, v14, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[8:11], v[156:159], v[88:95]
        // a place behind the last position weighs nothing: v4 the lane's first place in a tile
        v_lshlrev_b32 v4, 3, v2
        s_cmp_ge_u32 s21, 128
        s_cbranch_scc1 .Lpeak
        v_add_nc_u32 v5, 112, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v88, s27, v88, vcc_lo
        v_add_nc_u32 v5, 113, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v89, s27, v89, vcc_lo
        v_add_nc_u32 v5, 114, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v90, s27, v90, vcc_lo
        v_add_nc_u32 v5, 115, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v91, s27, v91, vcc_lo
        v_add_nc_u32 v5, 116, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v92, s27, v92, vcc_lo
        v_add_nc_u32 v5, 117, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v93, s27, v93, vcc_lo
        v_add_nc_u32 v5, 118, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v94, s27, v94, vcc_lo
        v_add_nc_u32 v5, 119, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v95, s27, v95, vcc_lo
        s_cmp_ge_u32 s21, 112
        s_cbranch_scc1 .Lpeak
        v_add_nc_u32 v5, 96, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v80, s27, v80, vcc_lo
        v_add_nc_u32 v5, 97, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v81, s27, v81, vcc_lo
        v_add_nc_u32 v5, 98, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v82, s27, v82, vcc_lo
        v_add_nc_u32 v5, 99, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v83, s27, v83, vcc_lo
        v_add_nc_u32 v5, 100, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v84, s27, v84, vcc_lo
        v_add_nc_u32 v5, 101, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v85, s27, v85, vcc_lo
        v_add_nc_u32 v5, 102, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v86, s27, v86, vcc_lo
        v_add_nc_u32 v5, 103, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v87, s27, v87, vcc_lo
        s_cmp_ge_u32 s21, 96
        s_cbranch_scc1 .Lpeak
        v_add_nc_u32 v5, 80, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v72, s27, v72, vcc_lo
        v_add_nc_u32 v5, 81, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v73, s27, v73, vcc_lo
        v_add_nc_u32 v5, 82, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, s27, v74, vcc_lo
        v_add_nc_u32 v5, 83, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, s27, v75, vcc_lo
        v_add_nc_u32 v5, 84, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v76, s27, v76, vcc_lo
        v_add_nc_u32 v5, 85, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v77, s27, v77, vcc_lo
        v_add_nc_u32 v5, 86, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v78, s27, v78, vcc_lo
        v_add_nc_u32 v5, 87, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, s27, v79, vcc_lo
        s_cmp_ge_u32 s21, 80
        s_cbranch_scc1 .Lpeak
        v_add_nc_u32 v5, 64, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v64, s27, v64, vcc_lo
        v_add_nc_u32 v5, 65, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v65, s27, v65, vcc_lo
        v_add_nc_u32 v5, 66, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, s27, v66, vcc_lo
        v_add_nc_u32 v5, 67, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, s27, v67, vcc_lo
        v_add_nc_u32 v5, 68, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v68, s27, v68, vcc_lo
        v_add_nc_u32 v5, 69, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v69, s27, v69, vcc_lo
        v_add_nc_u32 v5, 70, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v70, s27, v70, vcc_lo
        v_add_nc_u32 v5, 71, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, s27, v71, vcc_lo
        s_cmp_ge_u32 s21, 64
        s_cbranch_scc1 .Lpeak
        v_add_nc_u32 v5, 48, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v56, s27, v56, vcc_lo
        v_add_nc_u32 v5, 49, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v57, s27, v57, vcc_lo
        v_add_nc_u32 v5, 50, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v58, s27, v58, vcc_lo
        v_add_nc_u32 v5, 51, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, s27, v59, vcc_lo
        v_add_nc_u32 v5, 52, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v60, s27, v60, vcc_lo
        v_add_nc_u32 v5, 53, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v61, s27, v61, vcc_lo
        v_add_nc_u32 v5, 54, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v62, s27, v62, vcc_lo
        v_add_nc_u32 v5, 55, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v63, s27, v63, vcc_lo
        s_cmp_ge_u32 s21, 48
        s_cbranch_scc1 .Lpeak
        v_add_nc_u32 v5, 32, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v48, s27, v48, vcc_lo
        v_add_nc_u32 v5, 33, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v49, s27, v49, vcc_lo
        v_add_nc_u32 v5, 34, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v50, s27, v50, vcc_lo
        v_add_nc_u32 v5, 35, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v51, s27, v51, vcc_lo
        v_add_nc_u32 v5, 36, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v52, s27, v52, vcc_lo
        v_add_nc_u32 v5, 37, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v53, s27, v53, vcc_lo
        v_add_nc_u32 v5, 38, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v54, s27, v54, vcc_lo
        v_add_nc_u32 v5, 39, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v55, s27, v55, vcc_lo
        s_cmp_ge_u32 s21, 32
        s_cbranch_scc1 .Lpeak
        v_add_nc_u32 v5, 16, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v40, s27, v40, vcc_lo
        v_add_nc_u32 v5, 17, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v41, s27, v41, vcc_lo
        v_add_nc_u32 v5, 18, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v42, s27, v42, vcc_lo
        v_add_nc_u32 v5, 19, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, s27, v43, vcc_lo
        v_add_nc_u32 v5, 20, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v44, s27, v44, vcc_lo
        v_add_nc_u32 v5, 21, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, s27, v45, vcc_lo
        v_add_nc_u32 v5, 22, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, s27, v46, vcc_lo
        v_add_nc_u32 v5, 23, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, s27, v47, vcc_lo
        s_cmp_ge_u32 s21, 16
        s_cbranch_scc1 .Lpeak
        v_add_nc_u32 v5, 0, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, s27, v32, vcc_lo
        v_add_nc_u32 v5, 1, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v33, s27, v33, vcc_lo
        v_add_nc_u32 v5, 2, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v34, s27, v34, vcc_lo
        v_add_nc_u32 v5, 3, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v35, s27, v35, vcc_lo
        v_add_nc_u32 v5, 4, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, s27, v36, vcc_lo
        v_add_nc_u32 v5, 5, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v37, s27, v37, vcc_lo
        v_add_nc_u32 v5, 6, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, s27, v38, vcc_lo
        v_add_nc_u32 v5, 7, v4
        v_cmp_gt_u32 vcc_lo, s21, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, s27, v39, vcc_lo
        s_branch .Lpeak
.Lempty:
        v_dual_mov_b32 v32, s27 :: v_dual_mov_b32 v33, s27
        v_dual_mov_b32 v34, s27 :: v_dual_mov_b32 v35, s27
        v_dual_mov_b32 v36, s27 :: v_dual_mov_b32 v37, s27
        v_dual_mov_b32 v38, s27 :: v_dual_mov_b32 v39, s27
        v_dual_mov_b32 v40, s27 :: v_dual_mov_b32 v41, s27
        v_dual_mov_b32 v42, s27 :: v_dual_mov_b32 v43, s27
        v_dual_mov_b32 v44, s27 :: v_dual_mov_b32 v45, s27
        v_dual_mov_b32 v46, s27 :: v_dual_mov_b32 v47, s27
        v_dual_mov_b32 v48, s27 :: v_dual_mov_b32 v49, s27
        v_dual_mov_b32 v50, s27 :: v_dual_mov_b32 v51, s27
        v_dual_mov_b32 v52, s27 :: v_dual_mov_b32 v53, s27
        v_dual_mov_b32 v54, s27 :: v_dual_mov_b32 v55, s27
        v_dual_mov_b32 v56, s27 :: v_dual_mov_b32 v57, s27
        v_dual_mov_b32 v58, s27 :: v_dual_mov_b32 v59, s27
        v_dual_mov_b32 v60, s27 :: v_dual_mov_b32 v61, s27
        v_dual_mov_b32 v62, s27 :: v_dual_mov_b32 v63, s27
        v_dual_mov_b32 v64, s27 :: v_dual_mov_b32 v65, s27
        v_dual_mov_b32 v66, s27 :: v_dual_mov_b32 v67, s27
        v_dual_mov_b32 v68, s27 :: v_dual_mov_b32 v69, s27
        v_dual_mov_b32 v70, s27 :: v_dual_mov_b32 v71, s27
        v_dual_mov_b32 v72, s27 :: v_dual_mov_b32 v73, s27
        v_dual_mov_b32 v74, s27 :: v_dual_mov_b32 v75, s27
        v_dual_mov_b32 v76, s27 :: v_dual_mov_b32 v77, s27
        v_dual_mov_b32 v78, s27 :: v_dual_mov_b32 v79, s27
        v_dual_mov_b32 v80, s27 :: v_dual_mov_b32 v81, s27
        v_dual_mov_b32 v82, s27 :: v_dual_mov_b32 v83, s27
        v_dual_mov_b32 v84, s27 :: v_dual_mov_b32 v85, s27
        v_dual_mov_b32 v86, s27 :: v_dual_mov_b32 v87, s27
        v_dual_mov_b32 v88, s27 :: v_dual_mov_b32 v89, s27
        v_dual_mov_b32 v90, s27 :: v_dual_mov_b32 v91, s27
        v_dual_mov_b32 v92, s27 :: v_dual_mov_b32 v93, s27
        v_dual_mov_b32 v94, s27 :: v_dual_mov_b32 v95, s27
.Lpeak:
        v_maximum_f32 v96, v32, v33
        v_maximum3_f32 v96, v96, v34, v35
        v_maximum3_f32 v96, v96, v36, v37
        v_maximum3_f32 v96, v96, v38, v39
        v_maximum3_f32 v96, v96, v40, v41
        v_maximum3_f32 v96, v96, v42, v43
        v_maximum3_f32 v96, v96, v44, v45
        v_maximum3_f32 v96, v96, v46, v47
        v_maximum3_f32 v96, v96, v48, v49
        v_maximum3_f32 v96, v96, v50, v51
        v_maximum3_f32 v96, v96, v52, v53
        v_maximum3_f32 v96, v96, v54, v55
        v_maximum3_f32 v96, v96, v56, v57
        v_maximum3_f32 v96, v96, v58, v59
        v_maximum3_f32 v96, v96, v60, v61
        v_maximum3_f32 v96, v96, v62, v63
        v_maximum3_f32 v96, v96, v64, v65
        v_maximum3_f32 v96, v96, v66, v67
        v_maximum3_f32 v96, v96, v68, v69
        v_maximum3_f32 v96, v96, v70, v71
        v_maximum3_f32 v96, v96, v72, v73
        v_maximum3_f32 v96, v96, v74, v75
        v_maximum3_f32 v96, v96, v76, v77
        v_maximum3_f32 v96, v96, v78, v79
        v_maximum3_f32 v96, v96, v80, v81
        v_maximum3_f32 v96, v96, v82, v83
        v_maximum3_f32 v96, v96, v84, v85
        v_maximum3_f32 v96, v96, v86, v87
        v_maximum3_f32 v96, v96, v88, v89
        v_maximum3_f32 v96, v96, v90, v91
        v_maximum3_f32 v96, v96, v92, v93
        v_maximum3_f32 v96, v96, v94, v95
        v_permlanex16_b32 v97, v96, s24, s25
        v_maximum_f32 v96, v96, v97
        v_lshlrev_b32 v5, 6, v1
        v_lshl_add_u32 v6, s29, 2, v5
        s_mov_b32 exec_lo, 0xffff
        ds_store_b32 v6, v96 offset:0
        s_mov_b32 exec_lo, -1
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_lshl_add_u32 v5, v2, 5, v5
        ds_load_b128 v[104:107], v5 offset:0
        ds_load_b128 v[108:111], v5 offset:16
        v_lshlrev_b32 v6, 3, v2
        s_wait_dscnt 0x0
        v_add_nc_u32 v5, 0, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v104, s27, v104, vcc_lo
        v_add_nc_u32 v5, 1, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, s27, v105, vcc_lo
        v_add_nc_u32 v5, 2, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v106, s27, v106, vcc_lo
        v_add_nc_u32 v5, 3, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, s27, v107, vcc_lo
        v_add_nc_u32 v5, 4, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v108, s27, v108, vcc_lo
        v_add_nc_u32 v5, 5, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v109, s27, v109, vcc_lo
        v_add_nc_u32 v5, 6, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v110, s27, v110, vcc_lo
        v_add_nc_u32 v5, 7, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, s27, v111, vcc_lo
        v_maximum_f32 v104, v104, v108
        v_maximum_f32 v105, v105, v109
        v_maximum_f32 v106, v106, v110
        v_maximum_f32 v107, v107, v111
        v_maximum_f32 v104, v104, v106
        v_maximum_f32 v105, v105, v107
        v_maximum_f32 v104, v104, v105
        v_permlanex16_b32 v96, v104, s24, s25
        v_maximum_f32 v96, v96, v104
        v_mov_b32 v98, v96
        s_mov_b32 s26, 0x3db8aa3b
        v_dual_sub_f32 v32, v32, v98 :: v_dual_sub_f32 v33, v33, v98
        v_dual_sub_f32 v34, v34, v98 :: v_dual_sub_f32 v35, v35, v98
        v_dual_sub_f32 v36, v36, v98 :: v_dual_sub_f32 v37, v37, v98
        v_dual_sub_f32 v38, v38, v98 :: v_dual_sub_f32 v39, v39, v98
        v_dual_sub_f32 v40, v40, v98 :: v_dual_sub_f32 v41, v41, v98
        v_dual_sub_f32 v42, v42, v98 :: v_dual_sub_f32 v43, v43, v98
        v_dual_sub_f32 v44, v44, v98 :: v_dual_sub_f32 v45, v45, v98
        v_dual_sub_f32 v46, v46, v98 :: v_dual_sub_f32 v47, v47, v98
        v_dual_sub_f32 v48, v48, v98 :: v_dual_sub_f32 v49, v49, v98
        v_dual_sub_f32 v50, v50, v98 :: v_dual_sub_f32 v51, v51, v98
        v_dual_sub_f32 v52, v52, v98 :: v_dual_sub_f32 v53, v53, v98
        v_dual_sub_f32 v54, v54, v98 :: v_dual_sub_f32 v55, v55, v98
        v_dual_sub_f32 v56, v56, v98 :: v_dual_sub_f32 v57, v57, v98
        v_dual_sub_f32 v58, v58, v98 :: v_dual_sub_f32 v59, v59, v98
        v_dual_sub_f32 v60, v60, v98 :: v_dual_sub_f32 v61, v61, v98
        v_dual_sub_f32 v62, v62, v98 :: v_dual_sub_f32 v63, v63, v98
        v_dual_sub_f32 v64, v64, v98 :: v_dual_sub_f32 v65, v65, v98
        v_dual_sub_f32 v66, v66, v98 :: v_dual_sub_f32 v67, v67, v98
        v_dual_sub_f32 v68, v68, v98 :: v_dual_sub_f32 v69, v69, v98
        v_dual_sub_f32 v70, v70, v98 :: v_dual_sub_f32 v71, v71, v98
        v_dual_sub_f32 v72, v72, v98 :: v_dual_sub_f32 v73, v73, v98
        v_dual_sub_f32 v74, v74, v98 :: v_dual_sub_f32 v75, v75, v98
        v_dual_sub_f32 v76, v76, v98 :: v_dual_sub_f32 v77, v77, v98
        v_dual_sub_f32 v78, v78, v98 :: v_dual_sub_f32 v79, v79, v98
        v_dual_sub_f32 v80, v80, v98 :: v_dual_sub_f32 v81, v81, v98
        v_dual_sub_f32 v82, v82, v98 :: v_dual_sub_f32 v83, v83, v98
        v_dual_sub_f32 v84, v84, v98 :: v_dual_sub_f32 v85, v85, v98
        v_dual_sub_f32 v86, v86, v98 :: v_dual_sub_f32 v87, v87, v98
        v_dual_sub_f32 v88, v88, v98 :: v_dual_sub_f32 v89, v89, v98
        v_dual_sub_f32 v90, v90, v98 :: v_dual_sub_f32 v91, v91, v98
        v_dual_sub_f32 v92, v92, v98 :: v_dual_sub_f32 v93, v93, v98
        v_dual_sub_f32 v94, v94, v98 :: v_dual_sub_f32 v95, v95, v98
        s_wait_alu 0xfffe
        v_dual_mul_f32 v32, s26, v32 :: v_dual_mul_f32 v33, s26, v33
        v_dual_mul_f32 v34, s26, v34 :: v_dual_mul_f32 v35, s26, v35
        v_dual_mul_f32 v36, s26, v36 :: v_dual_mul_f32 v37, s26, v37
        v_dual_mul_f32 v38, s26, v38 :: v_dual_mul_f32 v39, s26, v39
        v_dual_mul_f32 v40, s26, v40 :: v_dual_mul_f32 v41, s26, v41
        v_dual_mul_f32 v42, s26, v42 :: v_dual_mul_f32 v43, s26, v43
        v_dual_mul_f32 v44, s26, v44 :: v_dual_mul_f32 v45, s26, v45
        v_dual_mul_f32 v46, s26, v46 :: v_dual_mul_f32 v47, s26, v47
        v_dual_mul_f32 v48, s26, v48 :: v_dual_mul_f32 v49, s26, v49
        v_dual_mul_f32 v50, s26, v50 :: v_dual_mul_f32 v51, s26, v51
        v_dual_mul_f32 v52, s26, v52 :: v_dual_mul_f32 v53, s26, v53
        v_dual_mul_f32 v54, s26, v54 :: v_dual_mul_f32 v55, s26, v55
        v_dual_mul_f32 v56, s26, v56 :: v_dual_mul_f32 v57, s26, v57
        v_dual_mul_f32 v58, s26, v58 :: v_dual_mul_f32 v59, s26, v59
        v_dual_mul_f32 v60, s26, v60 :: v_dual_mul_f32 v61, s26, v61
        v_dual_mul_f32 v62, s26, v62 :: v_dual_mul_f32 v63, s26, v63
        v_dual_mul_f32 v64, s26, v64 :: v_dual_mul_f32 v65, s26, v65
        v_dual_mul_f32 v66, s26, v66 :: v_dual_mul_f32 v67, s26, v67
        v_dual_mul_f32 v68, s26, v68 :: v_dual_mul_f32 v69, s26, v69
        v_dual_mul_f32 v70, s26, v70 :: v_dual_mul_f32 v71, s26, v71
        v_dual_mul_f32 v72, s26, v72 :: v_dual_mul_f32 v73, s26, v73
        v_dual_mul_f32 v74, s26, v74 :: v_dual_mul_f32 v75, s26, v75
        v_dual_mul_f32 v76, s26, v76 :: v_dual_mul_f32 v77, s26, v77
        v_dual_mul_f32 v78, s26, v78 :: v_dual_mul_f32 v79, s26, v79
        v_dual_mul_f32 v80, s26, v80 :: v_dual_mul_f32 v81, s26, v81
        v_dual_mul_f32 v82, s26, v82 :: v_dual_mul_f32 v83, s26, v83
        v_dual_mul_f32 v84, s26, v84 :: v_dual_mul_f32 v85, s26, v85
        v_dual_mul_f32 v86, s26, v86 :: v_dual_mul_f32 v87, s26, v87
        v_dual_mul_f32 v88, s26, v88 :: v_dual_mul_f32 v89, s26, v89
        v_dual_mul_f32 v90, s26, v90 :: v_dual_mul_f32 v91, s26, v91
        v_dual_mul_f32 v92, s26, v92 :: v_dual_mul_f32 v93, s26, v93
        v_dual_mul_f32 v94, s26, v94 :: v_dual_mul_f32 v95, s26, v95
        v_exp_f32 v32, v32
        v_exp_f32 v33, v33
        v_exp_f32 v34, v34
        v_exp_f32 v35, v35
        v_exp_f32 v36, v36
        v_exp_f32 v37, v37
        v_exp_f32 v38, v38
        v_exp_f32 v39, v39
        v_exp_f32 v40, v40
        v_exp_f32 v41, v41
        v_exp_f32 v42, v42
        v_exp_f32 v43, v43
        v_exp_f32 v44, v44
        v_exp_f32 v45, v45
        v_exp_f32 v46, v46
        v_exp_f32 v47, v47
        v_exp_f32 v48, v48
        v_exp_f32 v49, v49
        v_exp_f32 v50, v50
        v_exp_f32 v51, v51
        v_exp_f32 v52, v52
        v_exp_f32 v53, v53
        v_exp_f32 v54, v54
        v_exp_f32 v55, v55
        v_exp_f32 v56, v56
        v_exp_f32 v57, v57
        v_exp_f32 v58, v58
        v_exp_f32 v59, v59
        v_exp_f32 v60, v60
        v_exp_f32 v61, v61
        v_exp_f32 v62, v62
        v_exp_f32 v63, v63
        v_exp_f32 v64, v64
        v_exp_f32 v65, v65
        v_exp_f32 v66, v66
        v_exp_f32 v67, v67
        v_exp_f32 v68, v68
        v_exp_f32 v69, v69
        v_exp_f32 v70, v70
        v_exp_f32 v71, v71
        v_exp_f32 v72, v72
        v_exp_f32 v73, v73
        v_exp_f32 v74, v74
        v_exp_f32 v75, v75
        v_exp_f32 v76, v76
        v_exp_f32 v77, v77
        v_exp_f32 v78, v78
        v_exp_f32 v79, v79
        v_exp_f32 v80, v80
        v_exp_f32 v81, v81
        v_exp_f32 v82, v82
        v_exp_f32 v83, v83
        v_exp_f32 v84, v84
        v_exp_f32 v85, v85
        v_exp_f32 v86, v86
        v_exp_f32 v87, v87
        v_exp_f32 v88, v88
        v_exp_f32 v89, v89
        v_exp_f32 v90, v90
        v_exp_f32 v91, v91
        v_exp_f32 v92, v92
        v_exp_f32 v93, v93
        v_exp_f32 v94, v94
        v_exp_f32 v95, v95
        v_dual_mov_b32 v96, 0 :: v_dual_mov_b32 v97, 0
        v_dual_add_f32 v96, v96, v32 :: v_dual_add_f32 v97, v97, v33
        v_dual_add_f32 v96, v96, v34 :: v_dual_add_f32 v97, v97, v35
        v_dual_add_f32 v96, v96, v36 :: v_dual_add_f32 v97, v97, v37
        v_dual_add_f32 v96, v96, v38 :: v_dual_add_f32 v97, v97, v39
        v_dual_add_f32 v96, v96, v40 :: v_dual_add_f32 v97, v97, v41
        v_dual_add_f32 v96, v96, v42 :: v_dual_add_f32 v97, v97, v43
        v_dual_add_f32 v96, v96, v44 :: v_dual_add_f32 v97, v97, v45
        v_dual_add_f32 v96, v96, v46 :: v_dual_add_f32 v97, v97, v47
        v_dual_add_f32 v96, v96, v48 :: v_dual_add_f32 v97, v97, v49
        v_dual_add_f32 v96, v96, v50 :: v_dual_add_f32 v97, v97, v51
        v_dual_add_f32 v96, v96, v52 :: v_dual_add_f32 v97, v97, v53
        v_dual_add_f32 v96, v96, v54 :: v_dual_add_f32 v97, v97, v55
        v_dual_add_f32 v96, v96, v56 :: v_dual_add_f32 v97, v97, v57
        v_dual_add_f32 v96, v96, v58 :: v_dual_add_f32 v97, v97, v59
        v_dual_add_f32 v96, v96, v60 :: v_dual_add_f32 v97, v97, v61
        v_dual_add_f32 v96, v96, v62 :: v_dual_add_f32 v97, v97, v63
        v_dual_add_f32 v96, v96, v64 :: v_dual_add_f32 v97, v97, v65
        v_dual_add_f32 v96, v96, v66 :: v_dual_add_f32 v97, v97, v67
        v_dual_add_f32 v96, v96, v68 :: v_dual_add_f32 v97, v97, v69
        v_dual_add_f32 v96, v96, v70 :: v_dual_add_f32 v97, v97, v71
        v_dual_add_f32 v96, v96, v72 :: v_dual_add_f32 v97, v97, v73
        v_dual_add_f32 v96, v96, v74 :: v_dual_add_f32 v97, v97, v75
        v_dual_add_f32 v96, v96, v76 :: v_dual_add_f32 v97, v97, v77
        v_dual_add_f32 v96, v96, v78 :: v_dual_add_f32 v97, v97, v79
        v_dual_add_f32 v96, v96, v80 :: v_dual_add_f32 v97, v97, v81
        v_dual_add_f32 v96, v96, v82 :: v_dual_add_f32 v97, v97, v83
        v_dual_add_f32 v96, v96, v84 :: v_dual_add_f32 v97, v97, v85
        v_dual_add_f32 v96, v96, v86 :: v_dual_add_f32 v97, v97, v87
        v_dual_add_f32 v96, v96, v88 :: v_dual_add_f32 v97, v97, v89
        v_dual_add_f32 v96, v96, v90 :: v_dual_add_f32 v97, v97, v91
        v_dual_add_f32 v96, v96, v92 :: v_dual_add_f32 v97, v97, v93
        v_dual_add_f32 v96, v96, v94 :: v_dual_add_f32 v97, v97, v95
        v_add_f32 v96, v96, v97
        v_permlanex16_b32 v97, v96, s24, s25
        v_add_f32 v96, v96, v97
        v_lshlrev_b32 v5, 6, v1
        v_lshl_add_u32 v6, s29, 2, v5
        s_mov_b32 exec_lo, 0xffff
        ds_store_b32 v6, v96 offset:1024
        s_mov_b32 exec_lo, -1
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_lshl_add_u32 v5, v2, 5, v5
        ds_load_b128 v[104:107], v5 offset:1024
        ds_load_b128 v[108:111], v5 offset:1040
        v_lshlrev_b32 v6, 3, v2
        s_wait_dscnt 0x0
        v_add_nc_u32 v5, 0, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v104, 0, v104, vcc_lo
        v_add_nc_u32 v5, 1, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, 0, v105, vcc_lo
        v_add_nc_u32 v5, 2, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v106, 0, v106, vcc_lo
        v_add_nc_u32 v5, 3, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, 0, v107, vcc_lo
        v_add_nc_u32 v5, 4, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v108, 0, v108, vcc_lo
        v_add_nc_u32 v5, 5, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v109, 0, v109, vcc_lo
        v_add_nc_u32 v5, 6, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v110, 0, v110, vcc_lo
        v_add_nc_u32 v5, 7, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, 0, v111, vcc_lo
        v_add_f32 v104, v104, v108
        v_add_f32 v105, v105, v109
        v_add_f32 v106, v106, v110
        v_add_f32 v107, v107, v111
        v_add_f32 v104, v104, v106
        v_add_f32 v105, v105, v107
        v_add_f32 v104, v104, v105
        v_permlanex16_b32 v96, v104, s24, s25
        v_add_f32 v96, v96, v104
        s_cmp_ge_u32 s29, s22
        s_cbranch_scc1 .Ldone
        s_lshl_b32 s30, s20, 5
        v_lshlrev_b32 v5, 5, v1
        v_lshl_add_u32 v5, v2, 4, v5
        v_add_nc_u32 v5, s30, v5
        v_add_nc_u32 v32, s61, v32
        v_add_nc_u32 v33, s61, v33
        v_add_nc_u32 v34, s61, v34
        v_add_nc_u32 v35, s61, v35
        v_add_nc_u32 v36, s61, v36
        v_add_nc_u32 v37, s61, v37
        v_add_nc_u32 v38, s61, v38
        v_add_nc_u32 v39, s61, v39
        v_perm_b32 v32, v33, v32, s60
        v_perm_b32 v33, v35, v34, s60
        v_perm_b32 v34, v37, v36, s60
        v_perm_b32 v35, v39, v38, s60
        global_store_dwordx4 v5, v[32:35], s[12:13] offset:0
        v_add_nc_u32 v40, s61, v40
        v_add_nc_u32 v41, s61, v41
        v_add_nc_u32 v42, s61, v42
        v_add_nc_u32 v43, s61, v43
        v_add_nc_u32 v44, s61, v44
        v_add_nc_u32 v45, s61, v45
        v_add_nc_u32 v46, s61, v46
        v_add_nc_u32 v47, s61, v47
        v_perm_b32 v40, v41, v40, s60
        v_perm_b32 v41, v43, v42, s60
        v_perm_b32 v42, v45, v44, s60
        v_perm_b32 v43, v47, v46, s60
        global_store_dwordx4 v5, v[40:43], s[12:13] offset:512
        v_add_nc_u32 v48, s61, v48
        v_add_nc_u32 v49, s61, v49
        v_add_nc_u32 v50, s61, v50
        v_add_nc_u32 v51, s61, v51
        v_add_nc_u32 v52, s61, v52
        v_add_nc_u32 v53, s61, v53
        v_add_nc_u32 v54, s61, v54
        v_add_nc_u32 v55, s61, v55
        v_perm_b32 v48, v49, v48, s60
        v_perm_b32 v49, v51, v50, s60
        v_perm_b32 v50, v53, v52, s60
        v_perm_b32 v51, v55, v54, s60
        global_store_dwordx4 v5, v[48:51], s[12:13] offset:1024
        v_add_nc_u32 v56, s61, v56
        v_add_nc_u32 v57, s61, v57
        v_add_nc_u32 v58, s61, v58
        v_add_nc_u32 v59, s61, v59
        v_add_nc_u32 v60, s61, v60
        v_add_nc_u32 v61, s61, v61
        v_add_nc_u32 v62, s61, v62
        v_add_nc_u32 v63, s61, v63
        v_perm_b32 v56, v57, v56, s60
        v_perm_b32 v57, v59, v58, s60
        v_perm_b32 v58, v61, v60, s60
        v_perm_b32 v59, v63, v62, s60
        global_store_dwordx4 v5, v[56:59], s[12:13] offset:1536
        v_add_nc_u32 v64, s61, v64
        v_add_nc_u32 v65, s61, v65
        v_add_nc_u32 v66, s61, v66
        v_add_nc_u32 v67, s61, v67
        v_add_nc_u32 v68, s61, v68
        v_add_nc_u32 v69, s61, v69
        v_add_nc_u32 v70, s61, v70
        v_add_nc_u32 v71, s61, v71
        v_perm_b32 v64, v65, v64, s60
        v_perm_b32 v65, v67, v66, s60
        v_perm_b32 v66, v69, v68, s60
        v_perm_b32 v67, v71, v70, s60
        global_store_dwordx4 v5, v[64:67], s[12:13] offset:2048
        v_add_nc_u32 v72, s61, v72
        v_add_nc_u32 v73, s61, v73
        v_add_nc_u32 v74, s61, v74
        v_add_nc_u32 v75, s61, v75
        v_add_nc_u32 v76, s61, v76
        v_add_nc_u32 v77, s61, v77
        v_add_nc_u32 v78, s61, v78
        v_add_nc_u32 v79, s61, v79
        v_perm_b32 v72, v73, v72, s60
        v_perm_b32 v73, v75, v74, s60
        v_perm_b32 v74, v77, v76, s60
        v_perm_b32 v75, v79, v78, s60
        global_store_dwordx4 v5, v[72:75], s[12:13] offset:2560
        v_add_nc_u32 v80, s61, v80
        v_add_nc_u32 v81, s61, v81
        v_add_nc_u32 v82, s61, v82
        v_add_nc_u32 v83, s61, v83
        v_add_nc_u32 v84, s61, v84
        v_add_nc_u32 v85, s61, v85
        v_add_nc_u32 v86, s61, v86
        v_add_nc_u32 v87, s61, v87
        v_perm_b32 v80, v81, v80, s60
        v_perm_b32 v81, v83, v82, s60
        v_perm_b32 v82, v85, v84, s60
        v_perm_b32 v83, v87, v86, s60
        global_store_dwordx4 v5, v[80:83], s[12:13] offset:3072
        v_add_nc_u32 v88, s61, v88
        v_add_nc_u32 v89, s61, v89
        v_add_nc_u32 v90, s61, v90
        v_add_nc_u32 v91, s61, v91
        v_add_nc_u32 v92, s61, v92
        v_add_nc_u32 v93, s61, v93
        v_add_nc_u32 v94, s61, v94
        v_add_nc_u32 v95, s61, v95
        v_perm_b32 v88, v89, v88, s60
        v_perm_b32 v89, v91, v90, s60
        v_perm_b32 v90, v93, v92, s60
        v_perm_b32 v91, v95, v94, s60
        global_store_dwordx4 v5, v[88:91], s[12:13] offset:3584
        s_cmp_eq_u32 s29, 0
        s_cbranch_scc0 .Ldone
        v_mul_f32 v98, 0x3d800000, v98
        v_mov_b32 v99, v96
        s_branch .Lmarks
.Lnone:
        s_cmp_eq_u32 s29, 0
        s_cbranch_scc0 .Ldone
        v_mov_b32 v98, s27
        v_mov_b32 v99, 0
.Lmarks:
        v_lshlrev_b32 v5, 3, v1
        s_mov_b32 exec_lo, 0xffff
        global_store_dwordx2 v5, v[98:99], s[14:15]
.Ldone:
        s_endpgm
