// =============================================================================
// File: qsa_index_scores_gfx1201_v1.s
// Description: Project-owned gfx1201 QSA block scores of the qwen4exp family (ADR-0068): a workgroup a tile of up to sixteen rows of one seat and 256 blocks, a thread a block whose half-precision key it holds widened, two rows at a time with their queries as scalar operands, each row's score the four index heads' fused multiply-add chains over the 128 widened elements from +0, each clamped at zero and added in head order from +0.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj qsa_index_scores_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] turned queries, s[6:7] index layer, s[8:9] the table row, s[10:11] scores, s12 first
        // position, s13 seated, s14 stride, s15 the layer's offset, s16 chunks, s17 a block's bytes
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_load_dwordx4 s[60:63], s[0:1], 0x40
        s_wait_kmcnt 0x0
        s_mov_b32 s19, 0
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s18, ttmp9
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s96, 1, s62
        s_sub_u32 s96, s96, 1
        s_and_b32 s97, ttmp9, s96
        s_lshr_b32 s18, ttmp9, s62
        s_cmp_lt_u32 s97, s63
        s_cbranch_scc1 .Lrow
        s_endpgm
.Lrow:
        s_lshl_b32 s97, s97, 7
        s_add_u32 s60, s60, s97
        s_addc_u32 s61, s61, 0
        s_load_dwordx16 s[64:79], s[60:61], 0x0
        s_load_dwordx16 s[80:95], s[60:61], 0x40
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s8, s8, s66
        s_addc_u32 s9, s9, s67
        s_add_u32 s12, s12, s64
        s_add_u32 s19, s19, s70
.Lunfolded:
        // s20 the tile, s21 the chunk
        v_mov_b32 v1, s18
        v_mov_b32 v2, s16
        v_mov_b32 v5, v1
        v_cvt_f32_u32 v3, v2
        v_rcp_iflag_f32 v3, v3
        s_nop 1
        v_mul_f32 v3, 0x3f7ffffc, v3
        v_cvt_f32_u32 v4, v5
        v_mul_f32 v3, v4, v3
        v_trunc_f32 v3, v3
        v_cvt_u32_f32 v3, v3
        v_mul_lo_u32 v4, v2, v3
        v_sub_u32 v4, v5, v4
        v_cmp_ge_u32 vcc_lo, v4, v2
        v_mov_b32 v5, v2
        v_cndmask_b32 v5, 0, v5, vcc_lo
        v_sub_u32 v4, v4, v5
        v_mov_b32 v5, 1
        v_cndmask_b32 v5, 0, v5, vcc_lo
        v_add_u32 v3, v3, v5
        v_readfirstlane_b32 s20, v3
        v_readfirstlane_b32 s21, v4
        // s22 the tile's first index in its seat, s23 its rows, s24 its first row of the dispatch
        s_mul_i32 s22, s20, 16
        s_sub_u32 s23, s13, s22
        s_min_u32 s23, s23, 16
        s_cmp_gt_u32 s13, 1
        s_cselect_b32 s22, s22, 0
        s_add_u32 s24, s19, s22
        // s25 the position of the tile's first row, s26 the blocks its last row sees
        s_add_u32 s25, s12, s22
        s_add_u32 s26, s25, s23
        s_lshr_b32 s26, s26, 2
        // v1 this thread's block; a chunk past the last row's blocks has nothing to score
        s_lshl_b32 s27, s21, 8
        s_cmp_ge_u32 s27, s26
        s_cbranch_scc1 .Ldone
        v_add_u32 v1, s27, v0
        // this thread's key: 64 words of halves; a block past the last row's has none
        v_cmp_gt_u32 vcc_lo, s26, v1
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lscored
        v_lshrrev_b32 v3, 2, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v4, v3, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_lo_u32 v4, s17, v4
        v_and_b32 v5, 3, v1
        v_lshlrev_b32 v5, 8, v5
        v_add3_u32 v4, v4, v5, s15
        global_load_dwordx4 v[128:131], v4, s[6:7] offset:0
        global_load_dwordx4 v[132:135], v4, s[6:7] offset:16
        global_load_dwordx4 v[136:139], v4, s[6:7] offset:32
        global_load_dwordx4 v[140:143], v4, s[6:7] offset:48
        global_load_dwordx4 v[144:147], v4, s[6:7] offset:64
        global_load_dwordx4 v[148:151], v4, s[6:7] offset:80
        global_load_dwordx4 v[152:155], v4, s[6:7] offset:96
        global_load_dwordx4 v[156:159], v4, s[6:7] offset:112
        global_load_dwordx4 v[160:163], v4, s[6:7] offset:128
        global_load_dwordx4 v[164:167], v4, s[6:7] offset:144
        global_load_dwordx4 v[168:171], v4, s[6:7] offset:160
        global_load_dwordx4 v[172:175], v4, s[6:7] offset:176
        global_load_dwordx4 v[176:179], v4, s[6:7] offset:192
        global_load_dwordx4 v[180:183], v4, s[6:7] offset:208
        global_load_dwordx4 v[184:187], v4, s[6:7] offset:224
        global_load_dwordx4 v[188:191], v4, s[6:7] offset:240
        s_wait_loadcnt 0x0
        // the key widened once, element e into v[64 + e] (exact: every half is an f32), each word read before it is overwritten
        v_cvt_f32_f16 v64, v128.l
        v_cvt_f32_f16 v65, v128.h
        v_cvt_f32_f16 v66, v129.l
        v_cvt_f32_f16 v67, v129.h
        v_cvt_f32_f16 v68, v130.l
        v_cvt_f32_f16 v69, v130.h
        v_cvt_f32_f16 v70, v131.l
        v_cvt_f32_f16 v71, v131.h
        v_cvt_f32_f16 v72, v132.l
        v_cvt_f32_f16 v73, v132.h
        v_cvt_f32_f16 v74, v133.l
        v_cvt_f32_f16 v75, v133.h
        v_cvt_f32_f16 v76, v134.l
        v_cvt_f32_f16 v77, v134.h
        v_cvt_f32_f16 v78, v135.l
        v_cvt_f32_f16 v79, v135.h
        v_cvt_f32_f16 v80, v136.l
        v_cvt_f32_f16 v81, v136.h
        v_cvt_f32_f16 v82, v137.l
        v_cvt_f32_f16 v83, v137.h
        v_cvt_f32_f16 v84, v138.l
        v_cvt_f32_f16 v85, v138.h
        v_cvt_f32_f16 v86, v139.l
        v_cvt_f32_f16 v87, v139.h
        v_cvt_f32_f16 v88, v140.l
        v_cvt_f32_f16 v89, v140.h
        v_cvt_f32_f16 v90, v141.l
        v_cvt_f32_f16 v91, v141.h
        v_cvt_f32_f16 v92, v142.l
        v_cvt_f32_f16 v93, v142.h
        v_cvt_f32_f16 v94, v143.l
        v_cvt_f32_f16 v95, v143.h
        v_cvt_f32_f16 v96, v144.l
        v_cvt_f32_f16 v97, v144.h
        v_cvt_f32_f16 v98, v145.l
        v_cvt_f32_f16 v99, v145.h
        v_cvt_f32_f16 v100, v146.l
        v_cvt_f32_f16 v101, v146.h
        v_cvt_f32_f16 v102, v147.l
        v_cvt_f32_f16 v103, v147.h
        v_cvt_f32_f16 v104, v148.l
        v_cvt_f32_f16 v105, v148.h
        v_cvt_f32_f16 v106, v149.l
        v_cvt_f32_f16 v107, v149.h
        v_cvt_f32_f16 v108, v150.l
        v_cvt_f32_f16 v109, v150.h
        v_cvt_f32_f16 v110, v151.l
        v_cvt_f32_f16 v111, v151.h
        v_cvt_f32_f16 v112, v152.l
        v_cvt_f32_f16 v113, v152.h
        v_cvt_f32_f16 v114, v153.l
        v_cvt_f32_f16 v115, v153.h
        v_cvt_f32_f16 v116, v154.l
        v_cvt_f32_f16 v117, v154.h
        v_cvt_f32_f16 v118, v155.l
        v_cvt_f32_f16 v119, v155.h
        v_cvt_f32_f16 v120, v156.l
        v_cvt_f32_f16 v121, v156.h
        v_cvt_f32_f16 v122, v157.l
        v_cvt_f32_f16 v123, v157.h
        v_cvt_f32_f16 v124, v158.l
        v_cvt_f32_f16 v125, v158.h
        v_cvt_f32_f16 v126, v159.l
        v_cvt_f32_f16 v127, v159.h
        v_cvt_f32_f16 v128, v160.l
        v_cvt_f32_f16 v129, v160.h
        v_cvt_f32_f16 v130, v161.l
        v_cvt_f32_f16 v131, v161.h
        v_cvt_f32_f16 v132, v162.l
        v_cvt_f32_f16 v133, v162.h
        v_cvt_f32_f16 v134, v163.l
        v_cvt_f32_f16 v135, v163.h
        v_cvt_f32_f16 v136, v164.l
        v_cvt_f32_f16 v137, v164.h
        v_cvt_f32_f16 v138, v165.l
        v_cvt_f32_f16 v139, v165.h
        v_cvt_f32_f16 v140, v166.l
        v_cvt_f32_f16 v141, v166.h
        v_cvt_f32_f16 v142, v167.l
        v_cvt_f32_f16 v143, v167.h
        v_cvt_f32_f16 v144, v168.l
        v_cvt_f32_f16 v145, v168.h
        v_cvt_f32_f16 v146, v169.l
        v_cvt_f32_f16 v147, v169.h
        v_cvt_f32_f16 v148, v170.l
        v_cvt_f32_f16 v149, v170.h
        v_cvt_f32_f16 v150, v171.l
        v_cvt_f32_f16 v151, v171.h
        v_cvt_f32_f16 v152, v172.l
        v_cvt_f32_f16 v153, v172.h
        v_cvt_f32_f16 v154, v173.l
        v_cvt_f32_f16 v155, v173.h
        v_cvt_f32_f16 v156, v174.l
        v_cvt_f32_f16 v157, v174.h
        v_cvt_f32_f16 v158, v175.l
        v_cvt_f32_f16 v159, v175.h
        v_cvt_f32_f16 v160, v176.l
        v_cvt_f32_f16 v161, v176.h
        v_cvt_f32_f16 v162, v177.l
        v_cvt_f32_f16 v163, v177.h
        v_cvt_f32_f16 v164, v178.l
        v_cvt_f32_f16 v165, v178.h
        v_cvt_f32_f16 v166, v179.l
        v_cvt_f32_f16 v167, v179.h
        v_cvt_f32_f16 v168, v180.l
        v_cvt_f32_f16 v169, v180.h
        v_cvt_f32_f16 v170, v181.l
        v_cvt_f32_f16 v171, v181.h
        v_cvt_f32_f16 v172, v182.l
        v_cvt_f32_f16 v173, v182.h
        v_cvt_f32_f16 v174, v183.l
        v_cvt_f32_f16 v175, v183.h
        v_cvt_f32_f16 v176, v184.l
        v_cvt_f32_f16 v177, v184.h
        v_cvt_f32_f16 v178, v185.l
        v_cvt_f32_f16 v179, v185.h
        v_cvt_f32_f16 v180, v186.l
        v_cvt_f32_f16 v181, v186.h
        v_cvt_f32_f16 v182, v187.l
        v_cvt_f32_f16 v183, v187.h
        v_cvt_f32_f16 v184, v188.l
        v_cvt_f32_f16 v185, v188.h
        v_cvt_f32_f16 v186, v189.l
        v_cvt_f32_f16 v187, v189.h
        v_cvt_f32_f16 v188, v190.l
        v_cvt_f32_f16 v189, v190.h
        v_cvt_f32_f16 v190, v191.l
        v_cvt_f32_f16 v191, v191.h
        // 2 rows at once: s31 the tile's first of them, the next ones clamped to the tile's last row (s33), s32 the blocks a row's position sees
        s_sub_u32 s33, s23, 1
        s_mov_b32 s31, 0
.Ltilerow:
        s_add_u32 s20, s31, 1
        s_min_u32 s20, s20, s33
        // the last row sees every block the others see
        s_add_u32 s32, s25, s20
        s_wait_alu 0xfffe
        s_add_u32 s32, s32, 1
        s_wait_alu 0xfffe
        s_lshr_b32 s32, s32, 2
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s32, v1
        s_and_saveexec_b32 s34, vcc_lo
        s_cbranch_execz .Lnext
        s_add_u32 s36, s24, s31
        s_lshl_b32 s36, s36, 11
        s_add_u32 s36, s4, s36
        s_addc_u32 s37, s5, 0
        s_add_u32 s38, s24, s20
        s_lshl_b32 s38, s38, 11
        s_add_u32 s38, s4, s38
        s_addc_u32 s39, s5, 0
        // the rows' queries as scalar operands, a stage of 4 elements of each head of each row ahead of the products (s[40:71] even stages, s[72:103] odd ones, 16 a row)
        s_load_b128 s[40:43], s[36:37], 0x0
        s_load_b128 s[44:47], s[36:37], 0x200
        s_load_b128 s[48:51], s[36:37], 0x400
        s_load_b128 s[52:55], s[36:37], 0x600
        s_load_b128 s[56:59], s[38:39], 0x0
        s_load_b128 s[60:63], s[38:39], 0x200
        s_load_b128 s[64:67], s[38:39], 0x400
        s_load_b128 s[68:71], s[38:39], 0x600
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0x10
        s_load_b128 s[76:79], s[36:37], 0x210
        s_load_b128 s[80:83], s[36:37], 0x410
        s_load_b128 s[84:87], s[36:37], 0x610
        s_load_b128 s[88:91], s[38:39], 0x10
        s_load_b128 s[92:95], s[38:39], 0x210
        s_load_b128 s[96:99], s[38:39], 0x410
        s_load_b128 s[100:103], s[38:39], 0x610
        v_dual_fmac_f32 v12, s40, v64 :: v_dual_fmac_f32 v13, s44, v64
        v_dual_fmac_f32 v14, s48, v64 :: v_dual_fmac_f32 v15, s52, v64
        v_dual_fmac_f32 v16, s56, v64 :: v_dual_fmac_f32 v17, s60, v64
        v_dual_fmac_f32 v18, s64, v64 :: v_dual_fmac_f32 v19, s68, v64
        v_dual_fmac_f32 v12, s41, v65 :: v_dual_fmac_f32 v13, s45, v65
        v_dual_fmac_f32 v14, s49, v65 :: v_dual_fmac_f32 v15, s53, v65
        v_dual_fmac_f32 v16, s57, v65 :: v_dual_fmac_f32 v17, s61, v65
        v_dual_fmac_f32 v18, s65, v65 :: v_dual_fmac_f32 v19, s69, v65
        v_dual_fmac_f32 v12, s42, v66 :: v_dual_fmac_f32 v13, s46, v66
        v_dual_fmac_f32 v14, s50, v66 :: v_dual_fmac_f32 v15, s54, v66
        v_dual_fmac_f32 v16, s58, v66 :: v_dual_fmac_f32 v17, s62, v66
        v_dual_fmac_f32 v18, s66, v66 :: v_dual_fmac_f32 v19, s70, v66
        v_dual_fmac_f32 v12, s43, v67 :: v_dual_fmac_f32 v13, s47, v67
        v_dual_fmac_f32 v14, s51, v67 :: v_dual_fmac_f32 v15, s55, v67
        v_dual_fmac_f32 v16, s59, v67 :: v_dual_fmac_f32 v17, s63, v67
        v_dual_fmac_f32 v18, s67, v67 :: v_dual_fmac_f32 v19, s71, v67
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0x20
        s_load_b128 s[44:47], s[36:37], 0x220
        s_load_b128 s[48:51], s[36:37], 0x420
        s_load_b128 s[52:55], s[36:37], 0x620
        s_load_b128 s[56:59], s[38:39], 0x20
        s_load_b128 s[60:63], s[38:39], 0x220
        s_load_b128 s[64:67], s[38:39], 0x420
        s_load_b128 s[68:71], s[38:39], 0x620
        v_dual_fmac_f32 v12, s72, v68 :: v_dual_fmac_f32 v13, s76, v68
        v_dual_fmac_f32 v14, s80, v68 :: v_dual_fmac_f32 v15, s84, v68
        v_dual_fmac_f32 v16, s88, v68 :: v_dual_fmac_f32 v17, s92, v68
        v_dual_fmac_f32 v18, s96, v68 :: v_dual_fmac_f32 v19, s100, v68
        v_dual_fmac_f32 v12, s73, v69 :: v_dual_fmac_f32 v13, s77, v69
        v_dual_fmac_f32 v14, s81, v69 :: v_dual_fmac_f32 v15, s85, v69
        v_dual_fmac_f32 v16, s89, v69 :: v_dual_fmac_f32 v17, s93, v69
        v_dual_fmac_f32 v18, s97, v69 :: v_dual_fmac_f32 v19, s101, v69
        v_dual_fmac_f32 v12, s74, v70 :: v_dual_fmac_f32 v13, s78, v70
        v_dual_fmac_f32 v14, s82, v70 :: v_dual_fmac_f32 v15, s86, v70
        v_dual_fmac_f32 v16, s90, v70 :: v_dual_fmac_f32 v17, s94, v70
        v_dual_fmac_f32 v18, s98, v70 :: v_dual_fmac_f32 v19, s102, v70
        v_dual_fmac_f32 v12, s75, v71 :: v_dual_fmac_f32 v13, s79, v71
        v_dual_fmac_f32 v14, s83, v71 :: v_dual_fmac_f32 v15, s87, v71
        v_dual_fmac_f32 v16, s91, v71 :: v_dual_fmac_f32 v17, s95, v71
        v_dual_fmac_f32 v18, s99, v71 :: v_dual_fmac_f32 v19, s103, v71
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0x30
        s_load_b128 s[76:79], s[36:37], 0x230
        s_load_b128 s[80:83], s[36:37], 0x430
        s_load_b128 s[84:87], s[36:37], 0x630
        s_load_b128 s[88:91], s[38:39], 0x30
        s_load_b128 s[92:95], s[38:39], 0x230
        s_load_b128 s[96:99], s[38:39], 0x430
        s_load_b128 s[100:103], s[38:39], 0x630
        v_dual_fmac_f32 v12, s40, v72 :: v_dual_fmac_f32 v13, s44, v72
        v_dual_fmac_f32 v14, s48, v72 :: v_dual_fmac_f32 v15, s52, v72
        v_dual_fmac_f32 v16, s56, v72 :: v_dual_fmac_f32 v17, s60, v72
        v_dual_fmac_f32 v18, s64, v72 :: v_dual_fmac_f32 v19, s68, v72
        v_dual_fmac_f32 v12, s41, v73 :: v_dual_fmac_f32 v13, s45, v73
        v_dual_fmac_f32 v14, s49, v73 :: v_dual_fmac_f32 v15, s53, v73
        v_dual_fmac_f32 v16, s57, v73 :: v_dual_fmac_f32 v17, s61, v73
        v_dual_fmac_f32 v18, s65, v73 :: v_dual_fmac_f32 v19, s69, v73
        v_dual_fmac_f32 v12, s42, v74 :: v_dual_fmac_f32 v13, s46, v74
        v_dual_fmac_f32 v14, s50, v74 :: v_dual_fmac_f32 v15, s54, v74
        v_dual_fmac_f32 v16, s58, v74 :: v_dual_fmac_f32 v17, s62, v74
        v_dual_fmac_f32 v18, s66, v74 :: v_dual_fmac_f32 v19, s70, v74
        v_dual_fmac_f32 v12, s43, v75 :: v_dual_fmac_f32 v13, s47, v75
        v_dual_fmac_f32 v14, s51, v75 :: v_dual_fmac_f32 v15, s55, v75
        v_dual_fmac_f32 v16, s59, v75 :: v_dual_fmac_f32 v17, s63, v75
        v_dual_fmac_f32 v18, s67, v75 :: v_dual_fmac_f32 v19, s71, v75
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0x40
        s_load_b128 s[44:47], s[36:37], 0x240
        s_load_b128 s[48:51], s[36:37], 0x440
        s_load_b128 s[52:55], s[36:37], 0x640
        s_load_b128 s[56:59], s[38:39], 0x40
        s_load_b128 s[60:63], s[38:39], 0x240
        s_load_b128 s[64:67], s[38:39], 0x440
        s_load_b128 s[68:71], s[38:39], 0x640
        v_dual_fmac_f32 v12, s72, v76 :: v_dual_fmac_f32 v13, s76, v76
        v_dual_fmac_f32 v14, s80, v76 :: v_dual_fmac_f32 v15, s84, v76
        v_dual_fmac_f32 v16, s88, v76 :: v_dual_fmac_f32 v17, s92, v76
        v_dual_fmac_f32 v18, s96, v76 :: v_dual_fmac_f32 v19, s100, v76
        v_dual_fmac_f32 v12, s73, v77 :: v_dual_fmac_f32 v13, s77, v77
        v_dual_fmac_f32 v14, s81, v77 :: v_dual_fmac_f32 v15, s85, v77
        v_dual_fmac_f32 v16, s89, v77 :: v_dual_fmac_f32 v17, s93, v77
        v_dual_fmac_f32 v18, s97, v77 :: v_dual_fmac_f32 v19, s101, v77
        v_dual_fmac_f32 v12, s74, v78 :: v_dual_fmac_f32 v13, s78, v78
        v_dual_fmac_f32 v14, s82, v78 :: v_dual_fmac_f32 v15, s86, v78
        v_dual_fmac_f32 v16, s90, v78 :: v_dual_fmac_f32 v17, s94, v78
        v_dual_fmac_f32 v18, s98, v78 :: v_dual_fmac_f32 v19, s102, v78
        v_dual_fmac_f32 v12, s75, v79 :: v_dual_fmac_f32 v13, s79, v79
        v_dual_fmac_f32 v14, s83, v79 :: v_dual_fmac_f32 v15, s87, v79
        v_dual_fmac_f32 v16, s91, v79 :: v_dual_fmac_f32 v17, s95, v79
        v_dual_fmac_f32 v18, s99, v79 :: v_dual_fmac_f32 v19, s103, v79
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0x50
        s_load_b128 s[76:79], s[36:37], 0x250
        s_load_b128 s[80:83], s[36:37], 0x450
        s_load_b128 s[84:87], s[36:37], 0x650
        s_load_b128 s[88:91], s[38:39], 0x50
        s_load_b128 s[92:95], s[38:39], 0x250
        s_load_b128 s[96:99], s[38:39], 0x450
        s_load_b128 s[100:103], s[38:39], 0x650
        v_dual_fmac_f32 v12, s40, v80 :: v_dual_fmac_f32 v13, s44, v80
        v_dual_fmac_f32 v14, s48, v80 :: v_dual_fmac_f32 v15, s52, v80
        v_dual_fmac_f32 v16, s56, v80 :: v_dual_fmac_f32 v17, s60, v80
        v_dual_fmac_f32 v18, s64, v80 :: v_dual_fmac_f32 v19, s68, v80
        v_dual_fmac_f32 v12, s41, v81 :: v_dual_fmac_f32 v13, s45, v81
        v_dual_fmac_f32 v14, s49, v81 :: v_dual_fmac_f32 v15, s53, v81
        v_dual_fmac_f32 v16, s57, v81 :: v_dual_fmac_f32 v17, s61, v81
        v_dual_fmac_f32 v18, s65, v81 :: v_dual_fmac_f32 v19, s69, v81
        v_dual_fmac_f32 v12, s42, v82 :: v_dual_fmac_f32 v13, s46, v82
        v_dual_fmac_f32 v14, s50, v82 :: v_dual_fmac_f32 v15, s54, v82
        v_dual_fmac_f32 v16, s58, v82 :: v_dual_fmac_f32 v17, s62, v82
        v_dual_fmac_f32 v18, s66, v82 :: v_dual_fmac_f32 v19, s70, v82
        v_dual_fmac_f32 v12, s43, v83 :: v_dual_fmac_f32 v13, s47, v83
        v_dual_fmac_f32 v14, s51, v83 :: v_dual_fmac_f32 v15, s55, v83
        v_dual_fmac_f32 v16, s59, v83 :: v_dual_fmac_f32 v17, s63, v83
        v_dual_fmac_f32 v18, s67, v83 :: v_dual_fmac_f32 v19, s71, v83
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0x60
        s_load_b128 s[44:47], s[36:37], 0x260
        s_load_b128 s[48:51], s[36:37], 0x460
        s_load_b128 s[52:55], s[36:37], 0x660
        s_load_b128 s[56:59], s[38:39], 0x60
        s_load_b128 s[60:63], s[38:39], 0x260
        s_load_b128 s[64:67], s[38:39], 0x460
        s_load_b128 s[68:71], s[38:39], 0x660
        v_dual_fmac_f32 v12, s72, v84 :: v_dual_fmac_f32 v13, s76, v84
        v_dual_fmac_f32 v14, s80, v84 :: v_dual_fmac_f32 v15, s84, v84
        v_dual_fmac_f32 v16, s88, v84 :: v_dual_fmac_f32 v17, s92, v84
        v_dual_fmac_f32 v18, s96, v84 :: v_dual_fmac_f32 v19, s100, v84
        v_dual_fmac_f32 v12, s73, v85 :: v_dual_fmac_f32 v13, s77, v85
        v_dual_fmac_f32 v14, s81, v85 :: v_dual_fmac_f32 v15, s85, v85
        v_dual_fmac_f32 v16, s89, v85 :: v_dual_fmac_f32 v17, s93, v85
        v_dual_fmac_f32 v18, s97, v85 :: v_dual_fmac_f32 v19, s101, v85
        v_dual_fmac_f32 v12, s74, v86 :: v_dual_fmac_f32 v13, s78, v86
        v_dual_fmac_f32 v14, s82, v86 :: v_dual_fmac_f32 v15, s86, v86
        v_dual_fmac_f32 v16, s90, v86 :: v_dual_fmac_f32 v17, s94, v86
        v_dual_fmac_f32 v18, s98, v86 :: v_dual_fmac_f32 v19, s102, v86
        v_dual_fmac_f32 v12, s75, v87 :: v_dual_fmac_f32 v13, s79, v87
        v_dual_fmac_f32 v14, s83, v87 :: v_dual_fmac_f32 v15, s87, v87
        v_dual_fmac_f32 v16, s91, v87 :: v_dual_fmac_f32 v17, s95, v87
        v_dual_fmac_f32 v18, s99, v87 :: v_dual_fmac_f32 v19, s103, v87
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0x70
        s_load_b128 s[76:79], s[36:37], 0x270
        s_load_b128 s[80:83], s[36:37], 0x470
        s_load_b128 s[84:87], s[36:37], 0x670
        s_load_b128 s[88:91], s[38:39], 0x70
        s_load_b128 s[92:95], s[38:39], 0x270
        s_load_b128 s[96:99], s[38:39], 0x470
        s_load_b128 s[100:103], s[38:39], 0x670
        v_dual_fmac_f32 v12, s40, v88 :: v_dual_fmac_f32 v13, s44, v88
        v_dual_fmac_f32 v14, s48, v88 :: v_dual_fmac_f32 v15, s52, v88
        v_dual_fmac_f32 v16, s56, v88 :: v_dual_fmac_f32 v17, s60, v88
        v_dual_fmac_f32 v18, s64, v88 :: v_dual_fmac_f32 v19, s68, v88
        v_dual_fmac_f32 v12, s41, v89 :: v_dual_fmac_f32 v13, s45, v89
        v_dual_fmac_f32 v14, s49, v89 :: v_dual_fmac_f32 v15, s53, v89
        v_dual_fmac_f32 v16, s57, v89 :: v_dual_fmac_f32 v17, s61, v89
        v_dual_fmac_f32 v18, s65, v89 :: v_dual_fmac_f32 v19, s69, v89
        v_dual_fmac_f32 v12, s42, v90 :: v_dual_fmac_f32 v13, s46, v90
        v_dual_fmac_f32 v14, s50, v90 :: v_dual_fmac_f32 v15, s54, v90
        v_dual_fmac_f32 v16, s58, v90 :: v_dual_fmac_f32 v17, s62, v90
        v_dual_fmac_f32 v18, s66, v90 :: v_dual_fmac_f32 v19, s70, v90
        v_dual_fmac_f32 v12, s43, v91 :: v_dual_fmac_f32 v13, s47, v91
        v_dual_fmac_f32 v14, s51, v91 :: v_dual_fmac_f32 v15, s55, v91
        v_dual_fmac_f32 v16, s59, v91 :: v_dual_fmac_f32 v17, s63, v91
        v_dual_fmac_f32 v18, s67, v91 :: v_dual_fmac_f32 v19, s71, v91
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0x80
        s_load_b128 s[44:47], s[36:37], 0x280
        s_load_b128 s[48:51], s[36:37], 0x480
        s_load_b128 s[52:55], s[36:37], 0x680
        s_load_b128 s[56:59], s[38:39], 0x80
        s_load_b128 s[60:63], s[38:39], 0x280
        s_load_b128 s[64:67], s[38:39], 0x480
        s_load_b128 s[68:71], s[38:39], 0x680
        v_dual_fmac_f32 v12, s72, v92 :: v_dual_fmac_f32 v13, s76, v92
        v_dual_fmac_f32 v14, s80, v92 :: v_dual_fmac_f32 v15, s84, v92
        v_dual_fmac_f32 v16, s88, v92 :: v_dual_fmac_f32 v17, s92, v92
        v_dual_fmac_f32 v18, s96, v92 :: v_dual_fmac_f32 v19, s100, v92
        v_dual_fmac_f32 v12, s73, v93 :: v_dual_fmac_f32 v13, s77, v93
        v_dual_fmac_f32 v14, s81, v93 :: v_dual_fmac_f32 v15, s85, v93
        v_dual_fmac_f32 v16, s89, v93 :: v_dual_fmac_f32 v17, s93, v93
        v_dual_fmac_f32 v18, s97, v93 :: v_dual_fmac_f32 v19, s101, v93
        v_dual_fmac_f32 v12, s74, v94 :: v_dual_fmac_f32 v13, s78, v94
        v_dual_fmac_f32 v14, s82, v94 :: v_dual_fmac_f32 v15, s86, v94
        v_dual_fmac_f32 v16, s90, v94 :: v_dual_fmac_f32 v17, s94, v94
        v_dual_fmac_f32 v18, s98, v94 :: v_dual_fmac_f32 v19, s102, v94
        v_dual_fmac_f32 v12, s75, v95 :: v_dual_fmac_f32 v13, s79, v95
        v_dual_fmac_f32 v14, s83, v95 :: v_dual_fmac_f32 v15, s87, v95
        v_dual_fmac_f32 v16, s91, v95 :: v_dual_fmac_f32 v17, s95, v95
        v_dual_fmac_f32 v18, s99, v95 :: v_dual_fmac_f32 v19, s103, v95
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0x90
        s_load_b128 s[76:79], s[36:37], 0x290
        s_load_b128 s[80:83], s[36:37], 0x490
        s_load_b128 s[84:87], s[36:37], 0x690
        s_load_b128 s[88:91], s[38:39], 0x90
        s_load_b128 s[92:95], s[38:39], 0x290
        s_load_b128 s[96:99], s[38:39], 0x490
        s_load_b128 s[100:103], s[38:39], 0x690
        v_dual_fmac_f32 v12, s40, v96 :: v_dual_fmac_f32 v13, s44, v96
        v_dual_fmac_f32 v14, s48, v96 :: v_dual_fmac_f32 v15, s52, v96
        v_dual_fmac_f32 v16, s56, v96 :: v_dual_fmac_f32 v17, s60, v96
        v_dual_fmac_f32 v18, s64, v96 :: v_dual_fmac_f32 v19, s68, v96
        v_dual_fmac_f32 v12, s41, v97 :: v_dual_fmac_f32 v13, s45, v97
        v_dual_fmac_f32 v14, s49, v97 :: v_dual_fmac_f32 v15, s53, v97
        v_dual_fmac_f32 v16, s57, v97 :: v_dual_fmac_f32 v17, s61, v97
        v_dual_fmac_f32 v18, s65, v97 :: v_dual_fmac_f32 v19, s69, v97
        v_dual_fmac_f32 v12, s42, v98 :: v_dual_fmac_f32 v13, s46, v98
        v_dual_fmac_f32 v14, s50, v98 :: v_dual_fmac_f32 v15, s54, v98
        v_dual_fmac_f32 v16, s58, v98 :: v_dual_fmac_f32 v17, s62, v98
        v_dual_fmac_f32 v18, s66, v98 :: v_dual_fmac_f32 v19, s70, v98
        v_dual_fmac_f32 v12, s43, v99 :: v_dual_fmac_f32 v13, s47, v99
        v_dual_fmac_f32 v14, s51, v99 :: v_dual_fmac_f32 v15, s55, v99
        v_dual_fmac_f32 v16, s59, v99 :: v_dual_fmac_f32 v17, s63, v99
        v_dual_fmac_f32 v18, s67, v99 :: v_dual_fmac_f32 v19, s71, v99
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0xa0
        s_load_b128 s[44:47], s[36:37], 0x2a0
        s_load_b128 s[48:51], s[36:37], 0x4a0
        s_load_b128 s[52:55], s[36:37], 0x6a0
        s_load_b128 s[56:59], s[38:39], 0xa0
        s_load_b128 s[60:63], s[38:39], 0x2a0
        s_load_b128 s[64:67], s[38:39], 0x4a0
        s_load_b128 s[68:71], s[38:39], 0x6a0
        v_dual_fmac_f32 v12, s72, v100 :: v_dual_fmac_f32 v13, s76, v100
        v_dual_fmac_f32 v14, s80, v100 :: v_dual_fmac_f32 v15, s84, v100
        v_dual_fmac_f32 v16, s88, v100 :: v_dual_fmac_f32 v17, s92, v100
        v_dual_fmac_f32 v18, s96, v100 :: v_dual_fmac_f32 v19, s100, v100
        v_dual_fmac_f32 v12, s73, v101 :: v_dual_fmac_f32 v13, s77, v101
        v_dual_fmac_f32 v14, s81, v101 :: v_dual_fmac_f32 v15, s85, v101
        v_dual_fmac_f32 v16, s89, v101 :: v_dual_fmac_f32 v17, s93, v101
        v_dual_fmac_f32 v18, s97, v101 :: v_dual_fmac_f32 v19, s101, v101
        v_dual_fmac_f32 v12, s74, v102 :: v_dual_fmac_f32 v13, s78, v102
        v_dual_fmac_f32 v14, s82, v102 :: v_dual_fmac_f32 v15, s86, v102
        v_dual_fmac_f32 v16, s90, v102 :: v_dual_fmac_f32 v17, s94, v102
        v_dual_fmac_f32 v18, s98, v102 :: v_dual_fmac_f32 v19, s102, v102
        v_dual_fmac_f32 v12, s75, v103 :: v_dual_fmac_f32 v13, s79, v103
        v_dual_fmac_f32 v14, s83, v103 :: v_dual_fmac_f32 v15, s87, v103
        v_dual_fmac_f32 v16, s91, v103 :: v_dual_fmac_f32 v17, s95, v103
        v_dual_fmac_f32 v18, s99, v103 :: v_dual_fmac_f32 v19, s103, v103
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0xb0
        s_load_b128 s[76:79], s[36:37], 0x2b0
        s_load_b128 s[80:83], s[36:37], 0x4b0
        s_load_b128 s[84:87], s[36:37], 0x6b0
        s_load_b128 s[88:91], s[38:39], 0xb0
        s_load_b128 s[92:95], s[38:39], 0x2b0
        s_load_b128 s[96:99], s[38:39], 0x4b0
        s_load_b128 s[100:103], s[38:39], 0x6b0
        v_dual_fmac_f32 v12, s40, v104 :: v_dual_fmac_f32 v13, s44, v104
        v_dual_fmac_f32 v14, s48, v104 :: v_dual_fmac_f32 v15, s52, v104
        v_dual_fmac_f32 v16, s56, v104 :: v_dual_fmac_f32 v17, s60, v104
        v_dual_fmac_f32 v18, s64, v104 :: v_dual_fmac_f32 v19, s68, v104
        v_dual_fmac_f32 v12, s41, v105 :: v_dual_fmac_f32 v13, s45, v105
        v_dual_fmac_f32 v14, s49, v105 :: v_dual_fmac_f32 v15, s53, v105
        v_dual_fmac_f32 v16, s57, v105 :: v_dual_fmac_f32 v17, s61, v105
        v_dual_fmac_f32 v18, s65, v105 :: v_dual_fmac_f32 v19, s69, v105
        v_dual_fmac_f32 v12, s42, v106 :: v_dual_fmac_f32 v13, s46, v106
        v_dual_fmac_f32 v14, s50, v106 :: v_dual_fmac_f32 v15, s54, v106
        v_dual_fmac_f32 v16, s58, v106 :: v_dual_fmac_f32 v17, s62, v106
        v_dual_fmac_f32 v18, s66, v106 :: v_dual_fmac_f32 v19, s70, v106
        v_dual_fmac_f32 v12, s43, v107 :: v_dual_fmac_f32 v13, s47, v107
        v_dual_fmac_f32 v14, s51, v107 :: v_dual_fmac_f32 v15, s55, v107
        v_dual_fmac_f32 v16, s59, v107 :: v_dual_fmac_f32 v17, s63, v107
        v_dual_fmac_f32 v18, s67, v107 :: v_dual_fmac_f32 v19, s71, v107
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0xc0
        s_load_b128 s[44:47], s[36:37], 0x2c0
        s_load_b128 s[48:51], s[36:37], 0x4c0
        s_load_b128 s[52:55], s[36:37], 0x6c0
        s_load_b128 s[56:59], s[38:39], 0xc0
        s_load_b128 s[60:63], s[38:39], 0x2c0
        s_load_b128 s[64:67], s[38:39], 0x4c0
        s_load_b128 s[68:71], s[38:39], 0x6c0
        v_dual_fmac_f32 v12, s72, v108 :: v_dual_fmac_f32 v13, s76, v108
        v_dual_fmac_f32 v14, s80, v108 :: v_dual_fmac_f32 v15, s84, v108
        v_dual_fmac_f32 v16, s88, v108 :: v_dual_fmac_f32 v17, s92, v108
        v_dual_fmac_f32 v18, s96, v108 :: v_dual_fmac_f32 v19, s100, v108
        v_dual_fmac_f32 v12, s73, v109 :: v_dual_fmac_f32 v13, s77, v109
        v_dual_fmac_f32 v14, s81, v109 :: v_dual_fmac_f32 v15, s85, v109
        v_dual_fmac_f32 v16, s89, v109 :: v_dual_fmac_f32 v17, s93, v109
        v_dual_fmac_f32 v18, s97, v109 :: v_dual_fmac_f32 v19, s101, v109
        v_dual_fmac_f32 v12, s74, v110 :: v_dual_fmac_f32 v13, s78, v110
        v_dual_fmac_f32 v14, s82, v110 :: v_dual_fmac_f32 v15, s86, v110
        v_dual_fmac_f32 v16, s90, v110 :: v_dual_fmac_f32 v17, s94, v110
        v_dual_fmac_f32 v18, s98, v110 :: v_dual_fmac_f32 v19, s102, v110
        v_dual_fmac_f32 v12, s75, v111 :: v_dual_fmac_f32 v13, s79, v111
        v_dual_fmac_f32 v14, s83, v111 :: v_dual_fmac_f32 v15, s87, v111
        v_dual_fmac_f32 v16, s91, v111 :: v_dual_fmac_f32 v17, s95, v111
        v_dual_fmac_f32 v18, s99, v111 :: v_dual_fmac_f32 v19, s103, v111
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0xd0
        s_load_b128 s[76:79], s[36:37], 0x2d0
        s_load_b128 s[80:83], s[36:37], 0x4d0
        s_load_b128 s[84:87], s[36:37], 0x6d0
        s_load_b128 s[88:91], s[38:39], 0xd0
        s_load_b128 s[92:95], s[38:39], 0x2d0
        s_load_b128 s[96:99], s[38:39], 0x4d0
        s_load_b128 s[100:103], s[38:39], 0x6d0
        v_dual_fmac_f32 v12, s40, v112 :: v_dual_fmac_f32 v13, s44, v112
        v_dual_fmac_f32 v14, s48, v112 :: v_dual_fmac_f32 v15, s52, v112
        v_dual_fmac_f32 v16, s56, v112 :: v_dual_fmac_f32 v17, s60, v112
        v_dual_fmac_f32 v18, s64, v112 :: v_dual_fmac_f32 v19, s68, v112
        v_dual_fmac_f32 v12, s41, v113 :: v_dual_fmac_f32 v13, s45, v113
        v_dual_fmac_f32 v14, s49, v113 :: v_dual_fmac_f32 v15, s53, v113
        v_dual_fmac_f32 v16, s57, v113 :: v_dual_fmac_f32 v17, s61, v113
        v_dual_fmac_f32 v18, s65, v113 :: v_dual_fmac_f32 v19, s69, v113
        v_dual_fmac_f32 v12, s42, v114 :: v_dual_fmac_f32 v13, s46, v114
        v_dual_fmac_f32 v14, s50, v114 :: v_dual_fmac_f32 v15, s54, v114
        v_dual_fmac_f32 v16, s58, v114 :: v_dual_fmac_f32 v17, s62, v114
        v_dual_fmac_f32 v18, s66, v114 :: v_dual_fmac_f32 v19, s70, v114
        v_dual_fmac_f32 v12, s43, v115 :: v_dual_fmac_f32 v13, s47, v115
        v_dual_fmac_f32 v14, s51, v115 :: v_dual_fmac_f32 v15, s55, v115
        v_dual_fmac_f32 v16, s59, v115 :: v_dual_fmac_f32 v17, s63, v115
        v_dual_fmac_f32 v18, s67, v115 :: v_dual_fmac_f32 v19, s71, v115
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0xe0
        s_load_b128 s[44:47], s[36:37], 0x2e0
        s_load_b128 s[48:51], s[36:37], 0x4e0
        s_load_b128 s[52:55], s[36:37], 0x6e0
        s_load_b128 s[56:59], s[38:39], 0xe0
        s_load_b128 s[60:63], s[38:39], 0x2e0
        s_load_b128 s[64:67], s[38:39], 0x4e0
        s_load_b128 s[68:71], s[38:39], 0x6e0
        v_dual_fmac_f32 v12, s72, v116 :: v_dual_fmac_f32 v13, s76, v116
        v_dual_fmac_f32 v14, s80, v116 :: v_dual_fmac_f32 v15, s84, v116
        v_dual_fmac_f32 v16, s88, v116 :: v_dual_fmac_f32 v17, s92, v116
        v_dual_fmac_f32 v18, s96, v116 :: v_dual_fmac_f32 v19, s100, v116
        v_dual_fmac_f32 v12, s73, v117 :: v_dual_fmac_f32 v13, s77, v117
        v_dual_fmac_f32 v14, s81, v117 :: v_dual_fmac_f32 v15, s85, v117
        v_dual_fmac_f32 v16, s89, v117 :: v_dual_fmac_f32 v17, s93, v117
        v_dual_fmac_f32 v18, s97, v117 :: v_dual_fmac_f32 v19, s101, v117
        v_dual_fmac_f32 v12, s74, v118 :: v_dual_fmac_f32 v13, s78, v118
        v_dual_fmac_f32 v14, s82, v118 :: v_dual_fmac_f32 v15, s86, v118
        v_dual_fmac_f32 v16, s90, v118 :: v_dual_fmac_f32 v17, s94, v118
        v_dual_fmac_f32 v18, s98, v118 :: v_dual_fmac_f32 v19, s102, v118
        v_dual_fmac_f32 v12, s75, v119 :: v_dual_fmac_f32 v13, s79, v119
        v_dual_fmac_f32 v14, s83, v119 :: v_dual_fmac_f32 v15, s87, v119
        v_dual_fmac_f32 v16, s91, v119 :: v_dual_fmac_f32 v17, s95, v119
        v_dual_fmac_f32 v18, s99, v119 :: v_dual_fmac_f32 v19, s103, v119
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0xf0
        s_load_b128 s[76:79], s[36:37], 0x2f0
        s_load_b128 s[80:83], s[36:37], 0x4f0
        s_load_b128 s[84:87], s[36:37], 0x6f0
        s_load_b128 s[88:91], s[38:39], 0xf0
        s_load_b128 s[92:95], s[38:39], 0x2f0
        s_load_b128 s[96:99], s[38:39], 0x4f0
        s_load_b128 s[100:103], s[38:39], 0x6f0
        v_dual_fmac_f32 v12, s40, v120 :: v_dual_fmac_f32 v13, s44, v120
        v_dual_fmac_f32 v14, s48, v120 :: v_dual_fmac_f32 v15, s52, v120
        v_dual_fmac_f32 v16, s56, v120 :: v_dual_fmac_f32 v17, s60, v120
        v_dual_fmac_f32 v18, s64, v120 :: v_dual_fmac_f32 v19, s68, v120
        v_dual_fmac_f32 v12, s41, v121 :: v_dual_fmac_f32 v13, s45, v121
        v_dual_fmac_f32 v14, s49, v121 :: v_dual_fmac_f32 v15, s53, v121
        v_dual_fmac_f32 v16, s57, v121 :: v_dual_fmac_f32 v17, s61, v121
        v_dual_fmac_f32 v18, s65, v121 :: v_dual_fmac_f32 v19, s69, v121
        v_dual_fmac_f32 v12, s42, v122 :: v_dual_fmac_f32 v13, s46, v122
        v_dual_fmac_f32 v14, s50, v122 :: v_dual_fmac_f32 v15, s54, v122
        v_dual_fmac_f32 v16, s58, v122 :: v_dual_fmac_f32 v17, s62, v122
        v_dual_fmac_f32 v18, s66, v122 :: v_dual_fmac_f32 v19, s70, v122
        v_dual_fmac_f32 v12, s43, v123 :: v_dual_fmac_f32 v13, s47, v123
        v_dual_fmac_f32 v14, s51, v123 :: v_dual_fmac_f32 v15, s55, v123
        v_dual_fmac_f32 v16, s59, v123 :: v_dual_fmac_f32 v17, s63, v123
        v_dual_fmac_f32 v18, s67, v123 :: v_dual_fmac_f32 v19, s71, v123
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0x100
        s_load_b128 s[44:47], s[36:37], 0x300
        s_load_b128 s[48:51], s[36:37], 0x500
        s_load_b128 s[52:55], s[36:37], 0x700
        s_load_b128 s[56:59], s[38:39], 0x100
        s_load_b128 s[60:63], s[38:39], 0x300
        s_load_b128 s[64:67], s[38:39], 0x500
        s_load_b128 s[68:71], s[38:39], 0x700
        v_dual_fmac_f32 v12, s72, v124 :: v_dual_fmac_f32 v13, s76, v124
        v_dual_fmac_f32 v14, s80, v124 :: v_dual_fmac_f32 v15, s84, v124
        v_dual_fmac_f32 v16, s88, v124 :: v_dual_fmac_f32 v17, s92, v124
        v_dual_fmac_f32 v18, s96, v124 :: v_dual_fmac_f32 v19, s100, v124
        v_dual_fmac_f32 v12, s73, v125 :: v_dual_fmac_f32 v13, s77, v125
        v_dual_fmac_f32 v14, s81, v125 :: v_dual_fmac_f32 v15, s85, v125
        v_dual_fmac_f32 v16, s89, v125 :: v_dual_fmac_f32 v17, s93, v125
        v_dual_fmac_f32 v18, s97, v125 :: v_dual_fmac_f32 v19, s101, v125
        v_dual_fmac_f32 v12, s74, v126 :: v_dual_fmac_f32 v13, s78, v126
        v_dual_fmac_f32 v14, s82, v126 :: v_dual_fmac_f32 v15, s86, v126
        v_dual_fmac_f32 v16, s90, v126 :: v_dual_fmac_f32 v17, s94, v126
        v_dual_fmac_f32 v18, s98, v126 :: v_dual_fmac_f32 v19, s102, v126
        v_dual_fmac_f32 v12, s75, v127 :: v_dual_fmac_f32 v13, s79, v127
        v_dual_fmac_f32 v14, s83, v127 :: v_dual_fmac_f32 v15, s87, v127
        v_dual_fmac_f32 v16, s91, v127 :: v_dual_fmac_f32 v17, s95, v127
        v_dual_fmac_f32 v18, s99, v127 :: v_dual_fmac_f32 v19, s103, v127
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0x110
        s_load_b128 s[76:79], s[36:37], 0x310
        s_load_b128 s[80:83], s[36:37], 0x510
        s_load_b128 s[84:87], s[36:37], 0x710
        s_load_b128 s[88:91], s[38:39], 0x110
        s_load_b128 s[92:95], s[38:39], 0x310
        s_load_b128 s[96:99], s[38:39], 0x510
        s_load_b128 s[100:103], s[38:39], 0x710
        v_dual_fmac_f32 v12, s40, v128 :: v_dual_fmac_f32 v13, s44, v128
        v_dual_fmac_f32 v14, s48, v128 :: v_dual_fmac_f32 v15, s52, v128
        v_dual_fmac_f32 v16, s56, v128 :: v_dual_fmac_f32 v17, s60, v128
        v_dual_fmac_f32 v18, s64, v128 :: v_dual_fmac_f32 v19, s68, v128
        v_dual_fmac_f32 v12, s41, v129 :: v_dual_fmac_f32 v13, s45, v129
        v_dual_fmac_f32 v14, s49, v129 :: v_dual_fmac_f32 v15, s53, v129
        v_dual_fmac_f32 v16, s57, v129 :: v_dual_fmac_f32 v17, s61, v129
        v_dual_fmac_f32 v18, s65, v129 :: v_dual_fmac_f32 v19, s69, v129
        v_dual_fmac_f32 v12, s42, v130 :: v_dual_fmac_f32 v13, s46, v130
        v_dual_fmac_f32 v14, s50, v130 :: v_dual_fmac_f32 v15, s54, v130
        v_dual_fmac_f32 v16, s58, v130 :: v_dual_fmac_f32 v17, s62, v130
        v_dual_fmac_f32 v18, s66, v130 :: v_dual_fmac_f32 v19, s70, v130
        v_dual_fmac_f32 v12, s43, v131 :: v_dual_fmac_f32 v13, s47, v131
        v_dual_fmac_f32 v14, s51, v131 :: v_dual_fmac_f32 v15, s55, v131
        v_dual_fmac_f32 v16, s59, v131 :: v_dual_fmac_f32 v17, s63, v131
        v_dual_fmac_f32 v18, s67, v131 :: v_dual_fmac_f32 v19, s71, v131
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0x120
        s_load_b128 s[44:47], s[36:37], 0x320
        s_load_b128 s[48:51], s[36:37], 0x520
        s_load_b128 s[52:55], s[36:37], 0x720
        s_load_b128 s[56:59], s[38:39], 0x120
        s_load_b128 s[60:63], s[38:39], 0x320
        s_load_b128 s[64:67], s[38:39], 0x520
        s_load_b128 s[68:71], s[38:39], 0x720
        v_dual_fmac_f32 v12, s72, v132 :: v_dual_fmac_f32 v13, s76, v132
        v_dual_fmac_f32 v14, s80, v132 :: v_dual_fmac_f32 v15, s84, v132
        v_dual_fmac_f32 v16, s88, v132 :: v_dual_fmac_f32 v17, s92, v132
        v_dual_fmac_f32 v18, s96, v132 :: v_dual_fmac_f32 v19, s100, v132
        v_dual_fmac_f32 v12, s73, v133 :: v_dual_fmac_f32 v13, s77, v133
        v_dual_fmac_f32 v14, s81, v133 :: v_dual_fmac_f32 v15, s85, v133
        v_dual_fmac_f32 v16, s89, v133 :: v_dual_fmac_f32 v17, s93, v133
        v_dual_fmac_f32 v18, s97, v133 :: v_dual_fmac_f32 v19, s101, v133
        v_dual_fmac_f32 v12, s74, v134 :: v_dual_fmac_f32 v13, s78, v134
        v_dual_fmac_f32 v14, s82, v134 :: v_dual_fmac_f32 v15, s86, v134
        v_dual_fmac_f32 v16, s90, v134 :: v_dual_fmac_f32 v17, s94, v134
        v_dual_fmac_f32 v18, s98, v134 :: v_dual_fmac_f32 v19, s102, v134
        v_dual_fmac_f32 v12, s75, v135 :: v_dual_fmac_f32 v13, s79, v135
        v_dual_fmac_f32 v14, s83, v135 :: v_dual_fmac_f32 v15, s87, v135
        v_dual_fmac_f32 v16, s91, v135 :: v_dual_fmac_f32 v17, s95, v135
        v_dual_fmac_f32 v18, s99, v135 :: v_dual_fmac_f32 v19, s103, v135
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0x130
        s_load_b128 s[76:79], s[36:37], 0x330
        s_load_b128 s[80:83], s[36:37], 0x530
        s_load_b128 s[84:87], s[36:37], 0x730
        s_load_b128 s[88:91], s[38:39], 0x130
        s_load_b128 s[92:95], s[38:39], 0x330
        s_load_b128 s[96:99], s[38:39], 0x530
        s_load_b128 s[100:103], s[38:39], 0x730
        v_dual_fmac_f32 v12, s40, v136 :: v_dual_fmac_f32 v13, s44, v136
        v_dual_fmac_f32 v14, s48, v136 :: v_dual_fmac_f32 v15, s52, v136
        v_dual_fmac_f32 v16, s56, v136 :: v_dual_fmac_f32 v17, s60, v136
        v_dual_fmac_f32 v18, s64, v136 :: v_dual_fmac_f32 v19, s68, v136
        v_dual_fmac_f32 v12, s41, v137 :: v_dual_fmac_f32 v13, s45, v137
        v_dual_fmac_f32 v14, s49, v137 :: v_dual_fmac_f32 v15, s53, v137
        v_dual_fmac_f32 v16, s57, v137 :: v_dual_fmac_f32 v17, s61, v137
        v_dual_fmac_f32 v18, s65, v137 :: v_dual_fmac_f32 v19, s69, v137
        v_dual_fmac_f32 v12, s42, v138 :: v_dual_fmac_f32 v13, s46, v138
        v_dual_fmac_f32 v14, s50, v138 :: v_dual_fmac_f32 v15, s54, v138
        v_dual_fmac_f32 v16, s58, v138 :: v_dual_fmac_f32 v17, s62, v138
        v_dual_fmac_f32 v18, s66, v138 :: v_dual_fmac_f32 v19, s70, v138
        v_dual_fmac_f32 v12, s43, v139 :: v_dual_fmac_f32 v13, s47, v139
        v_dual_fmac_f32 v14, s51, v139 :: v_dual_fmac_f32 v15, s55, v139
        v_dual_fmac_f32 v16, s59, v139 :: v_dual_fmac_f32 v17, s63, v139
        v_dual_fmac_f32 v18, s67, v139 :: v_dual_fmac_f32 v19, s71, v139
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0x140
        s_load_b128 s[44:47], s[36:37], 0x340
        s_load_b128 s[48:51], s[36:37], 0x540
        s_load_b128 s[52:55], s[36:37], 0x740
        s_load_b128 s[56:59], s[38:39], 0x140
        s_load_b128 s[60:63], s[38:39], 0x340
        s_load_b128 s[64:67], s[38:39], 0x540
        s_load_b128 s[68:71], s[38:39], 0x740
        v_dual_fmac_f32 v12, s72, v140 :: v_dual_fmac_f32 v13, s76, v140
        v_dual_fmac_f32 v14, s80, v140 :: v_dual_fmac_f32 v15, s84, v140
        v_dual_fmac_f32 v16, s88, v140 :: v_dual_fmac_f32 v17, s92, v140
        v_dual_fmac_f32 v18, s96, v140 :: v_dual_fmac_f32 v19, s100, v140
        v_dual_fmac_f32 v12, s73, v141 :: v_dual_fmac_f32 v13, s77, v141
        v_dual_fmac_f32 v14, s81, v141 :: v_dual_fmac_f32 v15, s85, v141
        v_dual_fmac_f32 v16, s89, v141 :: v_dual_fmac_f32 v17, s93, v141
        v_dual_fmac_f32 v18, s97, v141 :: v_dual_fmac_f32 v19, s101, v141
        v_dual_fmac_f32 v12, s74, v142 :: v_dual_fmac_f32 v13, s78, v142
        v_dual_fmac_f32 v14, s82, v142 :: v_dual_fmac_f32 v15, s86, v142
        v_dual_fmac_f32 v16, s90, v142 :: v_dual_fmac_f32 v17, s94, v142
        v_dual_fmac_f32 v18, s98, v142 :: v_dual_fmac_f32 v19, s102, v142
        v_dual_fmac_f32 v12, s75, v143 :: v_dual_fmac_f32 v13, s79, v143
        v_dual_fmac_f32 v14, s83, v143 :: v_dual_fmac_f32 v15, s87, v143
        v_dual_fmac_f32 v16, s91, v143 :: v_dual_fmac_f32 v17, s95, v143
        v_dual_fmac_f32 v18, s99, v143 :: v_dual_fmac_f32 v19, s103, v143
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0x150
        s_load_b128 s[76:79], s[36:37], 0x350
        s_load_b128 s[80:83], s[36:37], 0x550
        s_load_b128 s[84:87], s[36:37], 0x750
        s_load_b128 s[88:91], s[38:39], 0x150
        s_load_b128 s[92:95], s[38:39], 0x350
        s_load_b128 s[96:99], s[38:39], 0x550
        s_load_b128 s[100:103], s[38:39], 0x750
        v_dual_fmac_f32 v12, s40, v144 :: v_dual_fmac_f32 v13, s44, v144
        v_dual_fmac_f32 v14, s48, v144 :: v_dual_fmac_f32 v15, s52, v144
        v_dual_fmac_f32 v16, s56, v144 :: v_dual_fmac_f32 v17, s60, v144
        v_dual_fmac_f32 v18, s64, v144 :: v_dual_fmac_f32 v19, s68, v144
        v_dual_fmac_f32 v12, s41, v145 :: v_dual_fmac_f32 v13, s45, v145
        v_dual_fmac_f32 v14, s49, v145 :: v_dual_fmac_f32 v15, s53, v145
        v_dual_fmac_f32 v16, s57, v145 :: v_dual_fmac_f32 v17, s61, v145
        v_dual_fmac_f32 v18, s65, v145 :: v_dual_fmac_f32 v19, s69, v145
        v_dual_fmac_f32 v12, s42, v146 :: v_dual_fmac_f32 v13, s46, v146
        v_dual_fmac_f32 v14, s50, v146 :: v_dual_fmac_f32 v15, s54, v146
        v_dual_fmac_f32 v16, s58, v146 :: v_dual_fmac_f32 v17, s62, v146
        v_dual_fmac_f32 v18, s66, v146 :: v_dual_fmac_f32 v19, s70, v146
        v_dual_fmac_f32 v12, s43, v147 :: v_dual_fmac_f32 v13, s47, v147
        v_dual_fmac_f32 v14, s51, v147 :: v_dual_fmac_f32 v15, s55, v147
        v_dual_fmac_f32 v16, s59, v147 :: v_dual_fmac_f32 v17, s63, v147
        v_dual_fmac_f32 v18, s67, v147 :: v_dual_fmac_f32 v19, s71, v147
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0x160
        s_load_b128 s[44:47], s[36:37], 0x360
        s_load_b128 s[48:51], s[36:37], 0x560
        s_load_b128 s[52:55], s[36:37], 0x760
        s_load_b128 s[56:59], s[38:39], 0x160
        s_load_b128 s[60:63], s[38:39], 0x360
        s_load_b128 s[64:67], s[38:39], 0x560
        s_load_b128 s[68:71], s[38:39], 0x760
        v_dual_fmac_f32 v12, s72, v148 :: v_dual_fmac_f32 v13, s76, v148
        v_dual_fmac_f32 v14, s80, v148 :: v_dual_fmac_f32 v15, s84, v148
        v_dual_fmac_f32 v16, s88, v148 :: v_dual_fmac_f32 v17, s92, v148
        v_dual_fmac_f32 v18, s96, v148 :: v_dual_fmac_f32 v19, s100, v148
        v_dual_fmac_f32 v12, s73, v149 :: v_dual_fmac_f32 v13, s77, v149
        v_dual_fmac_f32 v14, s81, v149 :: v_dual_fmac_f32 v15, s85, v149
        v_dual_fmac_f32 v16, s89, v149 :: v_dual_fmac_f32 v17, s93, v149
        v_dual_fmac_f32 v18, s97, v149 :: v_dual_fmac_f32 v19, s101, v149
        v_dual_fmac_f32 v12, s74, v150 :: v_dual_fmac_f32 v13, s78, v150
        v_dual_fmac_f32 v14, s82, v150 :: v_dual_fmac_f32 v15, s86, v150
        v_dual_fmac_f32 v16, s90, v150 :: v_dual_fmac_f32 v17, s94, v150
        v_dual_fmac_f32 v18, s98, v150 :: v_dual_fmac_f32 v19, s102, v150
        v_dual_fmac_f32 v12, s75, v151 :: v_dual_fmac_f32 v13, s79, v151
        v_dual_fmac_f32 v14, s83, v151 :: v_dual_fmac_f32 v15, s87, v151
        v_dual_fmac_f32 v16, s91, v151 :: v_dual_fmac_f32 v17, s95, v151
        v_dual_fmac_f32 v18, s99, v151 :: v_dual_fmac_f32 v19, s103, v151
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0x170
        s_load_b128 s[76:79], s[36:37], 0x370
        s_load_b128 s[80:83], s[36:37], 0x570
        s_load_b128 s[84:87], s[36:37], 0x770
        s_load_b128 s[88:91], s[38:39], 0x170
        s_load_b128 s[92:95], s[38:39], 0x370
        s_load_b128 s[96:99], s[38:39], 0x570
        s_load_b128 s[100:103], s[38:39], 0x770
        v_dual_fmac_f32 v12, s40, v152 :: v_dual_fmac_f32 v13, s44, v152
        v_dual_fmac_f32 v14, s48, v152 :: v_dual_fmac_f32 v15, s52, v152
        v_dual_fmac_f32 v16, s56, v152 :: v_dual_fmac_f32 v17, s60, v152
        v_dual_fmac_f32 v18, s64, v152 :: v_dual_fmac_f32 v19, s68, v152
        v_dual_fmac_f32 v12, s41, v153 :: v_dual_fmac_f32 v13, s45, v153
        v_dual_fmac_f32 v14, s49, v153 :: v_dual_fmac_f32 v15, s53, v153
        v_dual_fmac_f32 v16, s57, v153 :: v_dual_fmac_f32 v17, s61, v153
        v_dual_fmac_f32 v18, s65, v153 :: v_dual_fmac_f32 v19, s69, v153
        v_dual_fmac_f32 v12, s42, v154 :: v_dual_fmac_f32 v13, s46, v154
        v_dual_fmac_f32 v14, s50, v154 :: v_dual_fmac_f32 v15, s54, v154
        v_dual_fmac_f32 v16, s58, v154 :: v_dual_fmac_f32 v17, s62, v154
        v_dual_fmac_f32 v18, s66, v154 :: v_dual_fmac_f32 v19, s70, v154
        v_dual_fmac_f32 v12, s43, v155 :: v_dual_fmac_f32 v13, s47, v155
        v_dual_fmac_f32 v14, s51, v155 :: v_dual_fmac_f32 v15, s55, v155
        v_dual_fmac_f32 v16, s59, v155 :: v_dual_fmac_f32 v17, s63, v155
        v_dual_fmac_f32 v18, s67, v155 :: v_dual_fmac_f32 v19, s71, v155
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0x180
        s_load_b128 s[44:47], s[36:37], 0x380
        s_load_b128 s[48:51], s[36:37], 0x580
        s_load_b128 s[52:55], s[36:37], 0x780
        s_load_b128 s[56:59], s[38:39], 0x180
        s_load_b128 s[60:63], s[38:39], 0x380
        s_load_b128 s[64:67], s[38:39], 0x580
        s_load_b128 s[68:71], s[38:39], 0x780
        v_dual_fmac_f32 v12, s72, v156 :: v_dual_fmac_f32 v13, s76, v156
        v_dual_fmac_f32 v14, s80, v156 :: v_dual_fmac_f32 v15, s84, v156
        v_dual_fmac_f32 v16, s88, v156 :: v_dual_fmac_f32 v17, s92, v156
        v_dual_fmac_f32 v18, s96, v156 :: v_dual_fmac_f32 v19, s100, v156
        v_dual_fmac_f32 v12, s73, v157 :: v_dual_fmac_f32 v13, s77, v157
        v_dual_fmac_f32 v14, s81, v157 :: v_dual_fmac_f32 v15, s85, v157
        v_dual_fmac_f32 v16, s89, v157 :: v_dual_fmac_f32 v17, s93, v157
        v_dual_fmac_f32 v18, s97, v157 :: v_dual_fmac_f32 v19, s101, v157
        v_dual_fmac_f32 v12, s74, v158 :: v_dual_fmac_f32 v13, s78, v158
        v_dual_fmac_f32 v14, s82, v158 :: v_dual_fmac_f32 v15, s86, v158
        v_dual_fmac_f32 v16, s90, v158 :: v_dual_fmac_f32 v17, s94, v158
        v_dual_fmac_f32 v18, s98, v158 :: v_dual_fmac_f32 v19, s102, v158
        v_dual_fmac_f32 v12, s75, v159 :: v_dual_fmac_f32 v13, s79, v159
        v_dual_fmac_f32 v14, s83, v159 :: v_dual_fmac_f32 v15, s87, v159
        v_dual_fmac_f32 v16, s91, v159 :: v_dual_fmac_f32 v17, s95, v159
        v_dual_fmac_f32 v18, s99, v159 :: v_dual_fmac_f32 v19, s103, v159
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0x190
        s_load_b128 s[76:79], s[36:37], 0x390
        s_load_b128 s[80:83], s[36:37], 0x590
        s_load_b128 s[84:87], s[36:37], 0x790
        s_load_b128 s[88:91], s[38:39], 0x190
        s_load_b128 s[92:95], s[38:39], 0x390
        s_load_b128 s[96:99], s[38:39], 0x590
        s_load_b128 s[100:103], s[38:39], 0x790
        v_dual_fmac_f32 v12, s40, v160 :: v_dual_fmac_f32 v13, s44, v160
        v_dual_fmac_f32 v14, s48, v160 :: v_dual_fmac_f32 v15, s52, v160
        v_dual_fmac_f32 v16, s56, v160 :: v_dual_fmac_f32 v17, s60, v160
        v_dual_fmac_f32 v18, s64, v160 :: v_dual_fmac_f32 v19, s68, v160
        v_dual_fmac_f32 v12, s41, v161 :: v_dual_fmac_f32 v13, s45, v161
        v_dual_fmac_f32 v14, s49, v161 :: v_dual_fmac_f32 v15, s53, v161
        v_dual_fmac_f32 v16, s57, v161 :: v_dual_fmac_f32 v17, s61, v161
        v_dual_fmac_f32 v18, s65, v161 :: v_dual_fmac_f32 v19, s69, v161
        v_dual_fmac_f32 v12, s42, v162 :: v_dual_fmac_f32 v13, s46, v162
        v_dual_fmac_f32 v14, s50, v162 :: v_dual_fmac_f32 v15, s54, v162
        v_dual_fmac_f32 v16, s58, v162 :: v_dual_fmac_f32 v17, s62, v162
        v_dual_fmac_f32 v18, s66, v162 :: v_dual_fmac_f32 v19, s70, v162
        v_dual_fmac_f32 v12, s43, v163 :: v_dual_fmac_f32 v13, s47, v163
        v_dual_fmac_f32 v14, s51, v163 :: v_dual_fmac_f32 v15, s55, v163
        v_dual_fmac_f32 v16, s59, v163 :: v_dual_fmac_f32 v17, s63, v163
        v_dual_fmac_f32 v18, s67, v163 :: v_dual_fmac_f32 v19, s71, v163
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0x1a0
        s_load_b128 s[44:47], s[36:37], 0x3a0
        s_load_b128 s[48:51], s[36:37], 0x5a0
        s_load_b128 s[52:55], s[36:37], 0x7a0
        s_load_b128 s[56:59], s[38:39], 0x1a0
        s_load_b128 s[60:63], s[38:39], 0x3a0
        s_load_b128 s[64:67], s[38:39], 0x5a0
        s_load_b128 s[68:71], s[38:39], 0x7a0
        v_dual_fmac_f32 v12, s72, v164 :: v_dual_fmac_f32 v13, s76, v164
        v_dual_fmac_f32 v14, s80, v164 :: v_dual_fmac_f32 v15, s84, v164
        v_dual_fmac_f32 v16, s88, v164 :: v_dual_fmac_f32 v17, s92, v164
        v_dual_fmac_f32 v18, s96, v164 :: v_dual_fmac_f32 v19, s100, v164
        v_dual_fmac_f32 v12, s73, v165 :: v_dual_fmac_f32 v13, s77, v165
        v_dual_fmac_f32 v14, s81, v165 :: v_dual_fmac_f32 v15, s85, v165
        v_dual_fmac_f32 v16, s89, v165 :: v_dual_fmac_f32 v17, s93, v165
        v_dual_fmac_f32 v18, s97, v165 :: v_dual_fmac_f32 v19, s101, v165
        v_dual_fmac_f32 v12, s74, v166 :: v_dual_fmac_f32 v13, s78, v166
        v_dual_fmac_f32 v14, s82, v166 :: v_dual_fmac_f32 v15, s86, v166
        v_dual_fmac_f32 v16, s90, v166 :: v_dual_fmac_f32 v17, s94, v166
        v_dual_fmac_f32 v18, s98, v166 :: v_dual_fmac_f32 v19, s102, v166
        v_dual_fmac_f32 v12, s75, v167 :: v_dual_fmac_f32 v13, s79, v167
        v_dual_fmac_f32 v14, s83, v167 :: v_dual_fmac_f32 v15, s87, v167
        v_dual_fmac_f32 v16, s91, v167 :: v_dual_fmac_f32 v17, s95, v167
        v_dual_fmac_f32 v18, s99, v167 :: v_dual_fmac_f32 v19, s103, v167
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0x1b0
        s_load_b128 s[76:79], s[36:37], 0x3b0
        s_load_b128 s[80:83], s[36:37], 0x5b0
        s_load_b128 s[84:87], s[36:37], 0x7b0
        s_load_b128 s[88:91], s[38:39], 0x1b0
        s_load_b128 s[92:95], s[38:39], 0x3b0
        s_load_b128 s[96:99], s[38:39], 0x5b0
        s_load_b128 s[100:103], s[38:39], 0x7b0
        v_dual_fmac_f32 v12, s40, v168 :: v_dual_fmac_f32 v13, s44, v168
        v_dual_fmac_f32 v14, s48, v168 :: v_dual_fmac_f32 v15, s52, v168
        v_dual_fmac_f32 v16, s56, v168 :: v_dual_fmac_f32 v17, s60, v168
        v_dual_fmac_f32 v18, s64, v168 :: v_dual_fmac_f32 v19, s68, v168
        v_dual_fmac_f32 v12, s41, v169 :: v_dual_fmac_f32 v13, s45, v169
        v_dual_fmac_f32 v14, s49, v169 :: v_dual_fmac_f32 v15, s53, v169
        v_dual_fmac_f32 v16, s57, v169 :: v_dual_fmac_f32 v17, s61, v169
        v_dual_fmac_f32 v18, s65, v169 :: v_dual_fmac_f32 v19, s69, v169
        v_dual_fmac_f32 v12, s42, v170 :: v_dual_fmac_f32 v13, s46, v170
        v_dual_fmac_f32 v14, s50, v170 :: v_dual_fmac_f32 v15, s54, v170
        v_dual_fmac_f32 v16, s58, v170 :: v_dual_fmac_f32 v17, s62, v170
        v_dual_fmac_f32 v18, s66, v170 :: v_dual_fmac_f32 v19, s70, v170
        v_dual_fmac_f32 v12, s43, v171 :: v_dual_fmac_f32 v13, s47, v171
        v_dual_fmac_f32 v14, s51, v171 :: v_dual_fmac_f32 v15, s55, v171
        v_dual_fmac_f32 v16, s59, v171 :: v_dual_fmac_f32 v17, s63, v171
        v_dual_fmac_f32 v18, s67, v171 :: v_dual_fmac_f32 v19, s71, v171
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0x1c0
        s_load_b128 s[44:47], s[36:37], 0x3c0
        s_load_b128 s[48:51], s[36:37], 0x5c0
        s_load_b128 s[52:55], s[36:37], 0x7c0
        s_load_b128 s[56:59], s[38:39], 0x1c0
        s_load_b128 s[60:63], s[38:39], 0x3c0
        s_load_b128 s[64:67], s[38:39], 0x5c0
        s_load_b128 s[68:71], s[38:39], 0x7c0
        v_dual_fmac_f32 v12, s72, v172 :: v_dual_fmac_f32 v13, s76, v172
        v_dual_fmac_f32 v14, s80, v172 :: v_dual_fmac_f32 v15, s84, v172
        v_dual_fmac_f32 v16, s88, v172 :: v_dual_fmac_f32 v17, s92, v172
        v_dual_fmac_f32 v18, s96, v172 :: v_dual_fmac_f32 v19, s100, v172
        v_dual_fmac_f32 v12, s73, v173 :: v_dual_fmac_f32 v13, s77, v173
        v_dual_fmac_f32 v14, s81, v173 :: v_dual_fmac_f32 v15, s85, v173
        v_dual_fmac_f32 v16, s89, v173 :: v_dual_fmac_f32 v17, s93, v173
        v_dual_fmac_f32 v18, s97, v173 :: v_dual_fmac_f32 v19, s101, v173
        v_dual_fmac_f32 v12, s74, v174 :: v_dual_fmac_f32 v13, s78, v174
        v_dual_fmac_f32 v14, s82, v174 :: v_dual_fmac_f32 v15, s86, v174
        v_dual_fmac_f32 v16, s90, v174 :: v_dual_fmac_f32 v17, s94, v174
        v_dual_fmac_f32 v18, s98, v174 :: v_dual_fmac_f32 v19, s102, v174
        v_dual_fmac_f32 v12, s75, v175 :: v_dual_fmac_f32 v13, s79, v175
        v_dual_fmac_f32 v14, s83, v175 :: v_dual_fmac_f32 v15, s87, v175
        v_dual_fmac_f32 v16, s91, v175 :: v_dual_fmac_f32 v17, s95, v175
        v_dual_fmac_f32 v18, s99, v175 :: v_dual_fmac_f32 v19, s103, v175
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0x1d0
        s_load_b128 s[76:79], s[36:37], 0x3d0
        s_load_b128 s[80:83], s[36:37], 0x5d0
        s_load_b128 s[84:87], s[36:37], 0x7d0
        s_load_b128 s[88:91], s[38:39], 0x1d0
        s_load_b128 s[92:95], s[38:39], 0x3d0
        s_load_b128 s[96:99], s[38:39], 0x5d0
        s_load_b128 s[100:103], s[38:39], 0x7d0
        v_dual_fmac_f32 v12, s40, v176 :: v_dual_fmac_f32 v13, s44, v176
        v_dual_fmac_f32 v14, s48, v176 :: v_dual_fmac_f32 v15, s52, v176
        v_dual_fmac_f32 v16, s56, v176 :: v_dual_fmac_f32 v17, s60, v176
        v_dual_fmac_f32 v18, s64, v176 :: v_dual_fmac_f32 v19, s68, v176
        v_dual_fmac_f32 v12, s41, v177 :: v_dual_fmac_f32 v13, s45, v177
        v_dual_fmac_f32 v14, s49, v177 :: v_dual_fmac_f32 v15, s53, v177
        v_dual_fmac_f32 v16, s57, v177 :: v_dual_fmac_f32 v17, s61, v177
        v_dual_fmac_f32 v18, s65, v177 :: v_dual_fmac_f32 v19, s69, v177
        v_dual_fmac_f32 v12, s42, v178 :: v_dual_fmac_f32 v13, s46, v178
        v_dual_fmac_f32 v14, s50, v178 :: v_dual_fmac_f32 v15, s54, v178
        v_dual_fmac_f32 v16, s58, v178 :: v_dual_fmac_f32 v17, s62, v178
        v_dual_fmac_f32 v18, s66, v178 :: v_dual_fmac_f32 v19, s70, v178
        v_dual_fmac_f32 v12, s43, v179 :: v_dual_fmac_f32 v13, s47, v179
        v_dual_fmac_f32 v14, s51, v179 :: v_dual_fmac_f32 v15, s55, v179
        v_dual_fmac_f32 v16, s59, v179 :: v_dual_fmac_f32 v17, s63, v179
        v_dual_fmac_f32 v18, s67, v179 :: v_dual_fmac_f32 v19, s71, v179
        s_wait_kmcnt 0x0
        s_load_b128 s[40:43], s[36:37], 0x1e0
        s_load_b128 s[44:47], s[36:37], 0x3e0
        s_load_b128 s[48:51], s[36:37], 0x5e0
        s_load_b128 s[52:55], s[36:37], 0x7e0
        s_load_b128 s[56:59], s[38:39], 0x1e0
        s_load_b128 s[60:63], s[38:39], 0x3e0
        s_load_b128 s[64:67], s[38:39], 0x5e0
        s_load_b128 s[68:71], s[38:39], 0x7e0
        v_dual_fmac_f32 v12, s72, v180 :: v_dual_fmac_f32 v13, s76, v180
        v_dual_fmac_f32 v14, s80, v180 :: v_dual_fmac_f32 v15, s84, v180
        v_dual_fmac_f32 v16, s88, v180 :: v_dual_fmac_f32 v17, s92, v180
        v_dual_fmac_f32 v18, s96, v180 :: v_dual_fmac_f32 v19, s100, v180
        v_dual_fmac_f32 v12, s73, v181 :: v_dual_fmac_f32 v13, s77, v181
        v_dual_fmac_f32 v14, s81, v181 :: v_dual_fmac_f32 v15, s85, v181
        v_dual_fmac_f32 v16, s89, v181 :: v_dual_fmac_f32 v17, s93, v181
        v_dual_fmac_f32 v18, s97, v181 :: v_dual_fmac_f32 v19, s101, v181
        v_dual_fmac_f32 v12, s74, v182 :: v_dual_fmac_f32 v13, s78, v182
        v_dual_fmac_f32 v14, s82, v182 :: v_dual_fmac_f32 v15, s86, v182
        v_dual_fmac_f32 v16, s90, v182 :: v_dual_fmac_f32 v17, s94, v182
        v_dual_fmac_f32 v18, s98, v182 :: v_dual_fmac_f32 v19, s102, v182
        v_dual_fmac_f32 v12, s75, v183 :: v_dual_fmac_f32 v13, s79, v183
        v_dual_fmac_f32 v14, s83, v183 :: v_dual_fmac_f32 v15, s87, v183
        v_dual_fmac_f32 v16, s91, v183 :: v_dual_fmac_f32 v17, s95, v183
        v_dual_fmac_f32 v18, s99, v183 :: v_dual_fmac_f32 v19, s103, v183
        s_wait_kmcnt 0x0
        s_load_b128 s[72:75], s[36:37], 0x1f0
        s_load_b128 s[76:79], s[36:37], 0x3f0
        s_load_b128 s[80:83], s[36:37], 0x5f0
        s_load_b128 s[84:87], s[36:37], 0x7f0
        s_load_b128 s[88:91], s[38:39], 0x1f0
        s_load_b128 s[92:95], s[38:39], 0x3f0
        s_load_b128 s[96:99], s[38:39], 0x5f0
        s_load_b128 s[100:103], s[38:39], 0x7f0
        v_dual_fmac_f32 v12, s40, v184 :: v_dual_fmac_f32 v13, s44, v184
        v_dual_fmac_f32 v14, s48, v184 :: v_dual_fmac_f32 v15, s52, v184
        v_dual_fmac_f32 v16, s56, v184 :: v_dual_fmac_f32 v17, s60, v184
        v_dual_fmac_f32 v18, s64, v184 :: v_dual_fmac_f32 v19, s68, v184
        v_dual_fmac_f32 v12, s41, v185 :: v_dual_fmac_f32 v13, s45, v185
        v_dual_fmac_f32 v14, s49, v185 :: v_dual_fmac_f32 v15, s53, v185
        v_dual_fmac_f32 v16, s57, v185 :: v_dual_fmac_f32 v17, s61, v185
        v_dual_fmac_f32 v18, s65, v185 :: v_dual_fmac_f32 v19, s69, v185
        v_dual_fmac_f32 v12, s42, v186 :: v_dual_fmac_f32 v13, s46, v186
        v_dual_fmac_f32 v14, s50, v186 :: v_dual_fmac_f32 v15, s54, v186
        v_dual_fmac_f32 v16, s58, v186 :: v_dual_fmac_f32 v17, s62, v186
        v_dual_fmac_f32 v18, s66, v186 :: v_dual_fmac_f32 v19, s70, v186
        v_dual_fmac_f32 v12, s43, v187 :: v_dual_fmac_f32 v13, s47, v187
        v_dual_fmac_f32 v14, s51, v187 :: v_dual_fmac_f32 v15, s55, v187
        v_dual_fmac_f32 v16, s59, v187 :: v_dual_fmac_f32 v17, s63, v187
        v_dual_fmac_f32 v18, s67, v187 :: v_dual_fmac_f32 v19, s71, v187
        s_wait_kmcnt 0x0
        v_dual_fmac_f32 v12, s72, v188 :: v_dual_fmac_f32 v13, s76, v188
        v_dual_fmac_f32 v14, s80, v188 :: v_dual_fmac_f32 v15, s84, v188
        v_dual_fmac_f32 v16, s88, v188 :: v_dual_fmac_f32 v17, s92, v188
        v_dual_fmac_f32 v18, s96, v188 :: v_dual_fmac_f32 v19, s100, v188
        v_dual_fmac_f32 v12, s73, v189 :: v_dual_fmac_f32 v13, s77, v189
        v_dual_fmac_f32 v14, s81, v189 :: v_dual_fmac_f32 v15, s85, v189
        v_dual_fmac_f32 v16, s89, v189 :: v_dual_fmac_f32 v17, s93, v189
        v_dual_fmac_f32 v18, s97, v189 :: v_dual_fmac_f32 v19, s101, v189
        v_dual_fmac_f32 v12, s74, v190 :: v_dual_fmac_f32 v13, s78, v190
        v_dual_fmac_f32 v14, s82, v190 :: v_dual_fmac_f32 v15, s86, v190
        v_dual_fmac_f32 v16, s90, v190 :: v_dual_fmac_f32 v17, s94, v190
        v_dual_fmac_f32 v18, s98, v190 :: v_dual_fmac_f32 v19, s102, v190
        v_dual_fmac_f32 v12, s75, v191 :: v_dual_fmac_f32 v13, s79, v191
        v_dual_fmac_f32 v14, s83, v191 :: v_dual_fmac_f32 v15, s87, v191
        v_dual_fmac_f32 v16, s91, v191 :: v_dual_fmac_f32 v17, s95, v191
        v_dual_fmac_f32 v18, s99, v191 :: v_dual_fmac_f32 v19, s103, v191
        // each row's clamped dots added in head order from +0
        v_max_num_f32 v12, 0, v12
        v_max_num_f32 v13, 0, v13
        v_max_num_f32 v14, 0, v14
        v_max_num_f32 v15, 0, v15
        v_max_num_f32 v16, 0, v16
        v_max_num_f32 v17, 0, v17
        v_max_num_f32 v18, 0, v18
        v_max_num_f32 v19, 0, v19
        v_add_f32 v7, 0, v12
        v_add_f32 v7, v7, v13
        v_add_f32 v7, v7, v14
        v_add_f32 v7, v7, v15
        v_add_f32 v9, 0, v16
        v_add_f32 v9, v9, v17
        v_add_f32 v9, v9, v18
        v_add_f32 v9, v9, v19
        // scores[(first row + row) * stride + block], the last row first, each over the blocks its row sees
        s_add_u32 s35, s24, s20
        s_wait_alu 0xfffe
        s_mul_i32 s35, s35, s14
        s_wait_alu 0xfffe
        v_add_u32 v10, s35, v1
        v_lshlrev_b32 v10, 2, v10
        global_store_dword v10, v9, s[10:11]
        s_add_u32 s32, s25, s31
        s_wait_alu 0xfffe
        s_add_u32 s32, s32, 1
        s_wait_alu 0xfffe
        s_lshr_b32 s32, s32, 2
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s32, v1
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_add_u32 s35, s24, s31
        s_wait_alu 0xfffe
        s_mul_i32 s35, s35, s14
        s_wait_alu 0xfffe
        v_add_u32 v8, s35, v1
        v_lshlrev_b32 v8, 2, v8
        global_store_dword v8, v7, s[10:11]
.Lnext:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s34
        s_add_u32 s31, s31, 2
        s_cmp_lt_u32 s31, s23
        s_cbranch_scc1 .Ltilerow
.Lscored:
        s_mov_b32 exec_lo, s30
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
