// =============================================================================
// File: post_norm_attention_gfx1201_v1.s
// Description: gfx1201 post-norm f32 bidirectional attention of one 64-wide head over its own sequence: a lane a query, 32 queries a one-wave workgroup; keys and values in tiles of 32 rows from the sequence's first row read by scalar loads; a score one fma a dimension ascending from +0, an exact tile maximum, v_exp_f32 weights with an online rescale, the sum and the weighted values key by key ascending, the output times rcp of the sum.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj post_norm_attention_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] q, s[8:9] k, s[10:11] v, s[12:13] the blocks
        // s16 the q/k/v row stride, s17 the out row stride (values), s18 c, s19 the heads' shift
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x28
        s_wait_kmcnt 0x0
        s_mov_b32 s38, exec_lo
        // s20 = the head, s21 = the block; s[24:27] = its sequence's first row, length, first query
        s_lshl_b32 s22, 1, s19
        s_sub_u32 s22, s22, 1
        s_and_b32 s20, ttmp9, s22
        s_lshr_b32 s21, ttmp9, s19
        s_lshl_b32 s22, s21, 4
        s_load_dwordx4 s[24:27], s[12:13], s22 offset:0x0
        s_wait_kmcnt 0x0
        // s28 = the row's bytes, s36 = the head's bytes
        s_lshl_b32 s28, s16, 2
        s_lshl_b32 s36, s20, 8
        // v1 = the lane's query row: first + min(first query + lane, length - 1)
        v_and_b32 v2, 31, v0
        v_add_nc_u32 v2, s26, v2
        s_sub_u32 s22, s25, 1
        v_min_u32 v1, s22, v2
        v_add_nc_u32 v1, s24, v1
        // v3 = the query's bytes in q: row stride + head
        v_mul_lo_u32 v3, v1, s28
        v_add_nc_u32 v3, s36, v3
        global_load_b128 v[32:35], v3, s[6:7] offset:0
        global_load_b128 v[36:39], v3, s[6:7] offset:16
        global_load_b128 v[40:43], v3, s[6:7] offset:32
        global_load_b128 v[44:47], v3, s[6:7] offset:48
        global_load_b128 v[48:51], v3, s[6:7] offset:64
        global_load_b128 v[52:55], v3, s[6:7] offset:80
        global_load_b128 v[56:59], v3, s[6:7] offset:96
        global_load_b128 v[60:63], v3, s[6:7] offset:112
        global_load_b128 v[64:67], v3, s[6:7] offset:128
        global_load_b128 v[68:71], v3, s[6:7] offset:144
        global_load_b128 v[72:75], v3, s[6:7] offset:160
        global_load_b128 v[76:79], v3, s[6:7] offset:176
        global_load_b128 v[80:83], v3, s[6:7] offset:192
        global_load_b128 v[84:87], v3, s[6:7] offset:208
        global_load_b128 v[88:91], v3, s[6:7] offset:224
        global_load_b128 v[92:95], v3, s[6:7] offset:240
        // the output and the sum from +0, the running maximum -inf
        v_dual_mov_b32 v96, 0 :: v_dual_mov_b32 v97, 0
        v_dual_mov_b32 v98, 0 :: v_dual_mov_b32 v99, 0
        v_dual_mov_b32 v100, 0 :: v_dual_mov_b32 v101, 0
        v_dual_mov_b32 v102, 0 :: v_dual_mov_b32 v103, 0
        v_dual_mov_b32 v104, 0 :: v_dual_mov_b32 v105, 0
        v_dual_mov_b32 v106, 0 :: v_dual_mov_b32 v107, 0
        v_dual_mov_b32 v108, 0 :: v_dual_mov_b32 v109, 0
        v_dual_mov_b32 v110, 0 :: v_dual_mov_b32 v111, 0
        v_dual_mov_b32 v112, 0 :: v_dual_mov_b32 v113, 0
        v_dual_mov_b32 v114, 0 :: v_dual_mov_b32 v115, 0
        v_dual_mov_b32 v116, 0 :: v_dual_mov_b32 v117, 0
        v_dual_mov_b32 v118, 0 :: v_dual_mov_b32 v119, 0
        v_dual_mov_b32 v120, 0 :: v_dual_mov_b32 v121, 0
        v_dual_mov_b32 v122, 0 :: v_dual_mov_b32 v123, 0
        v_dual_mov_b32 v124, 0 :: v_dual_mov_b32 v125, 0
        v_dual_mov_b32 v126, 0 :: v_dual_mov_b32 v127, 0
        v_dual_mov_b32 v128, 0 :: v_dual_mov_b32 v129, 0
        v_dual_mov_b32 v130, 0 :: v_dual_mov_b32 v131, 0
        v_dual_mov_b32 v132, 0 :: v_dual_mov_b32 v133, 0
        v_dual_mov_b32 v134, 0 :: v_dual_mov_b32 v135, 0
        v_dual_mov_b32 v136, 0 :: v_dual_mov_b32 v137, 0
        v_dual_mov_b32 v138, 0 :: v_dual_mov_b32 v139, 0
        v_dual_mov_b32 v140, 0 :: v_dual_mov_b32 v141, 0
        v_dual_mov_b32 v142, 0 :: v_dual_mov_b32 v143, 0
        v_dual_mov_b32 v144, 0 :: v_dual_mov_b32 v145, 0
        v_dual_mov_b32 v146, 0 :: v_dual_mov_b32 v147, 0
        v_dual_mov_b32 v148, 0 :: v_dual_mov_b32 v149, 0
        v_dual_mov_b32 v150, 0 :: v_dual_mov_b32 v151, 0
        v_dual_mov_b32 v152, 0 :: v_dual_mov_b32 v153, 0
        v_dual_mov_b32 v154, 0 :: v_dual_mov_b32 v155, 0
        v_dual_mov_b32 v156, 0 :: v_dual_mov_b32 v157, 0
        v_dual_mov_b32 v158, 0 :: v_dual_mov_b32 v159, 0
        v_mov_b32 v192, 0xff800000
        v_mov_b32 v193, 0
        s_wait_loadcnt 0x0
        s_mov_b32 s29, 0
.Ltile:
        // s30 = the keys left; s[32:33] = the tile's first key, s[34:35] its first value
        s_wait_alu 0xfffe
        s_sub_u32 s30, s25, s29
        s_add_u32 s22, s24, s29
        s_wait_alu 0xfffe
        s_mul_i32 s22, s22, s28
        s_wait_alu 0xfffe
        s_add_u32 s22, s22, s36
        s_wait_alu 0xfffe
        s_add_u32 s32, s8, s22
        s_addc_u32 s33, s9, 0
        s_add_u32 s34, s10, s22
        s_addc_u32 s35, s11, 0
        // the scores from +0
        v_dual_mov_b32 v160, 0 :: v_dual_mov_b32 v161, 0
        v_dual_mov_b32 v162, 0 :: v_dual_mov_b32 v163, 0
        v_dual_mov_b32 v164, 0 :: v_dual_mov_b32 v165, 0
        v_dual_mov_b32 v166, 0 :: v_dual_mov_b32 v167, 0
        v_dual_mov_b32 v168, 0 :: v_dual_mov_b32 v169, 0
        v_dual_mov_b32 v170, 0 :: v_dual_mov_b32 v171, 0
        v_dual_mov_b32 v172, 0 :: v_dual_mov_b32 v173, 0
        v_dual_mov_b32 v174, 0 :: v_dual_mov_b32 v175, 0
        v_dual_mov_b32 v176, 0 :: v_dual_mov_b32 v177, 0
        v_dual_mov_b32 v178, 0 :: v_dual_mov_b32 v179, 0
        v_dual_mov_b32 v180, 0 :: v_dual_mov_b32 v181, 0
        v_dual_mov_b32 v182, 0 :: v_dual_mov_b32 v183, 0
        v_dual_mov_b32 v184, 0 :: v_dual_mov_b32 v185, 0
        v_dual_mov_b32 v186, 0 :: v_dual_mov_b32 v187, 0
        v_dual_mov_b32 v188, 0 :: v_dual_mov_b32 v189, 0
        v_dual_mov_b32 v190, 0 :: v_dual_mov_b32 v191, 0
        s_mul_i32 s0, s28, 0
        s_mul_i32 s1, s28, 1
        s_mul_i32 s2, s28, 2
        s_mul_i32 s3, s28, 3
        s_load_b256 s[40:47], s[32:33], s0 offset:0
        s_load_b256 s[48:55], s[32:33], s1 offset:0
        s_load_b256 s[56:63], s[32:33], s2 offset:0
        s_load_b256 s[64:71], s[32:33], s3 offset:0
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:32
        s_load_b256 s[80:87], s[32:33], s1 offset:32
        s_load_b256 s[88:95], s[32:33], s2 offset:32
        s_load_b256 s[96:103], s[32:33], s3 offset:32
        v_dual_fmac_f32 v160, s40, v32 :: v_dual_fmac_f32 v161, s48, v32
        v_dual_fmac_f32 v162, s56, v32 :: v_dual_fmac_f32 v163, s64, v32
        v_dual_fmac_f32 v160, s41, v33 :: v_dual_fmac_f32 v161, s49, v33
        v_dual_fmac_f32 v162, s57, v33 :: v_dual_fmac_f32 v163, s65, v33
        v_dual_fmac_f32 v160, s42, v34 :: v_dual_fmac_f32 v161, s50, v34
        v_dual_fmac_f32 v162, s58, v34 :: v_dual_fmac_f32 v163, s66, v34
        v_dual_fmac_f32 v160, s43, v35 :: v_dual_fmac_f32 v161, s51, v35
        v_dual_fmac_f32 v162, s59, v35 :: v_dual_fmac_f32 v163, s67, v35
        v_dual_fmac_f32 v160, s44, v36 :: v_dual_fmac_f32 v161, s52, v36
        v_dual_fmac_f32 v162, s60, v36 :: v_dual_fmac_f32 v163, s68, v36
        v_dual_fmac_f32 v160, s45, v37 :: v_dual_fmac_f32 v161, s53, v37
        v_dual_fmac_f32 v162, s61, v37 :: v_dual_fmac_f32 v163, s69, v37
        v_dual_fmac_f32 v160, s46, v38 :: v_dual_fmac_f32 v161, s54, v38
        v_dual_fmac_f32 v162, s62, v38 :: v_dual_fmac_f32 v163, s70, v38
        v_dual_fmac_f32 v160, s47, v39 :: v_dual_fmac_f32 v161, s55, v39
        v_dual_fmac_f32 v162, s63, v39 :: v_dual_fmac_f32 v163, s71, v39
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:64
        s_load_b256 s[48:55], s[32:33], s1 offset:64
        s_load_b256 s[56:63], s[32:33], s2 offset:64
        s_load_b256 s[64:71], s[32:33], s3 offset:64
        v_dual_fmac_f32 v160, s72, v40 :: v_dual_fmac_f32 v161, s80, v40
        v_dual_fmac_f32 v162, s88, v40 :: v_dual_fmac_f32 v163, s96, v40
        v_dual_fmac_f32 v160, s73, v41 :: v_dual_fmac_f32 v161, s81, v41
        v_dual_fmac_f32 v162, s89, v41 :: v_dual_fmac_f32 v163, s97, v41
        v_dual_fmac_f32 v160, s74, v42 :: v_dual_fmac_f32 v161, s82, v42
        v_dual_fmac_f32 v162, s90, v42 :: v_dual_fmac_f32 v163, s98, v42
        v_dual_fmac_f32 v160, s75, v43 :: v_dual_fmac_f32 v161, s83, v43
        v_dual_fmac_f32 v162, s91, v43 :: v_dual_fmac_f32 v163, s99, v43
        v_dual_fmac_f32 v160, s76, v44 :: v_dual_fmac_f32 v161, s84, v44
        v_dual_fmac_f32 v162, s92, v44 :: v_dual_fmac_f32 v163, s100, v44
        v_dual_fmac_f32 v160, s77, v45 :: v_dual_fmac_f32 v161, s85, v45
        v_dual_fmac_f32 v162, s93, v45 :: v_dual_fmac_f32 v163, s101, v45
        v_dual_fmac_f32 v160, s78, v46 :: v_dual_fmac_f32 v161, s86, v46
        v_dual_fmac_f32 v162, s94, v46 :: v_dual_fmac_f32 v163, s102, v46
        v_dual_fmac_f32 v160, s79, v47 :: v_dual_fmac_f32 v161, s87, v47
        v_dual_fmac_f32 v162, s95, v47 :: v_dual_fmac_f32 v163, s103, v47
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:96
        s_load_b256 s[80:87], s[32:33], s1 offset:96
        s_load_b256 s[88:95], s[32:33], s2 offset:96
        s_load_b256 s[96:103], s[32:33], s3 offset:96
        v_dual_fmac_f32 v160, s40, v48 :: v_dual_fmac_f32 v161, s48, v48
        v_dual_fmac_f32 v162, s56, v48 :: v_dual_fmac_f32 v163, s64, v48
        v_dual_fmac_f32 v160, s41, v49 :: v_dual_fmac_f32 v161, s49, v49
        v_dual_fmac_f32 v162, s57, v49 :: v_dual_fmac_f32 v163, s65, v49
        v_dual_fmac_f32 v160, s42, v50 :: v_dual_fmac_f32 v161, s50, v50
        v_dual_fmac_f32 v162, s58, v50 :: v_dual_fmac_f32 v163, s66, v50
        v_dual_fmac_f32 v160, s43, v51 :: v_dual_fmac_f32 v161, s51, v51
        v_dual_fmac_f32 v162, s59, v51 :: v_dual_fmac_f32 v163, s67, v51
        v_dual_fmac_f32 v160, s44, v52 :: v_dual_fmac_f32 v161, s52, v52
        v_dual_fmac_f32 v162, s60, v52 :: v_dual_fmac_f32 v163, s68, v52
        v_dual_fmac_f32 v160, s45, v53 :: v_dual_fmac_f32 v161, s53, v53
        v_dual_fmac_f32 v162, s61, v53 :: v_dual_fmac_f32 v163, s69, v53
        v_dual_fmac_f32 v160, s46, v54 :: v_dual_fmac_f32 v161, s54, v54
        v_dual_fmac_f32 v162, s62, v54 :: v_dual_fmac_f32 v163, s70, v54
        v_dual_fmac_f32 v160, s47, v55 :: v_dual_fmac_f32 v161, s55, v55
        v_dual_fmac_f32 v162, s63, v55 :: v_dual_fmac_f32 v163, s71, v55
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:128
        s_load_b256 s[48:55], s[32:33], s1 offset:128
        s_load_b256 s[56:63], s[32:33], s2 offset:128
        s_load_b256 s[64:71], s[32:33], s3 offset:128
        v_dual_fmac_f32 v160, s72, v56 :: v_dual_fmac_f32 v161, s80, v56
        v_dual_fmac_f32 v162, s88, v56 :: v_dual_fmac_f32 v163, s96, v56
        v_dual_fmac_f32 v160, s73, v57 :: v_dual_fmac_f32 v161, s81, v57
        v_dual_fmac_f32 v162, s89, v57 :: v_dual_fmac_f32 v163, s97, v57
        v_dual_fmac_f32 v160, s74, v58 :: v_dual_fmac_f32 v161, s82, v58
        v_dual_fmac_f32 v162, s90, v58 :: v_dual_fmac_f32 v163, s98, v58
        v_dual_fmac_f32 v160, s75, v59 :: v_dual_fmac_f32 v161, s83, v59
        v_dual_fmac_f32 v162, s91, v59 :: v_dual_fmac_f32 v163, s99, v59
        v_dual_fmac_f32 v160, s76, v60 :: v_dual_fmac_f32 v161, s84, v60
        v_dual_fmac_f32 v162, s92, v60 :: v_dual_fmac_f32 v163, s100, v60
        v_dual_fmac_f32 v160, s77, v61 :: v_dual_fmac_f32 v161, s85, v61
        v_dual_fmac_f32 v162, s93, v61 :: v_dual_fmac_f32 v163, s101, v61
        v_dual_fmac_f32 v160, s78, v62 :: v_dual_fmac_f32 v161, s86, v62
        v_dual_fmac_f32 v162, s94, v62 :: v_dual_fmac_f32 v163, s102, v62
        v_dual_fmac_f32 v160, s79, v63 :: v_dual_fmac_f32 v161, s87, v63
        v_dual_fmac_f32 v162, s95, v63 :: v_dual_fmac_f32 v163, s103, v63
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:160
        s_load_b256 s[80:87], s[32:33], s1 offset:160
        s_load_b256 s[88:95], s[32:33], s2 offset:160
        s_load_b256 s[96:103], s[32:33], s3 offset:160
        v_dual_fmac_f32 v160, s40, v64 :: v_dual_fmac_f32 v161, s48, v64
        v_dual_fmac_f32 v162, s56, v64 :: v_dual_fmac_f32 v163, s64, v64
        v_dual_fmac_f32 v160, s41, v65 :: v_dual_fmac_f32 v161, s49, v65
        v_dual_fmac_f32 v162, s57, v65 :: v_dual_fmac_f32 v163, s65, v65
        v_dual_fmac_f32 v160, s42, v66 :: v_dual_fmac_f32 v161, s50, v66
        v_dual_fmac_f32 v162, s58, v66 :: v_dual_fmac_f32 v163, s66, v66
        v_dual_fmac_f32 v160, s43, v67 :: v_dual_fmac_f32 v161, s51, v67
        v_dual_fmac_f32 v162, s59, v67 :: v_dual_fmac_f32 v163, s67, v67
        v_dual_fmac_f32 v160, s44, v68 :: v_dual_fmac_f32 v161, s52, v68
        v_dual_fmac_f32 v162, s60, v68 :: v_dual_fmac_f32 v163, s68, v68
        v_dual_fmac_f32 v160, s45, v69 :: v_dual_fmac_f32 v161, s53, v69
        v_dual_fmac_f32 v162, s61, v69 :: v_dual_fmac_f32 v163, s69, v69
        v_dual_fmac_f32 v160, s46, v70 :: v_dual_fmac_f32 v161, s54, v70
        v_dual_fmac_f32 v162, s62, v70 :: v_dual_fmac_f32 v163, s70, v70
        v_dual_fmac_f32 v160, s47, v71 :: v_dual_fmac_f32 v161, s55, v71
        v_dual_fmac_f32 v162, s63, v71 :: v_dual_fmac_f32 v163, s71, v71
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:192
        s_load_b256 s[48:55], s[32:33], s1 offset:192
        s_load_b256 s[56:63], s[32:33], s2 offset:192
        s_load_b256 s[64:71], s[32:33], s3 offset:192
        v_dual_fmac_f32 v160, s72, v72 :: v_dual_fmac_f32 v161, s80, v72
        v_dual_fmac_f32 v162, s88, v72 :: v_dual_fmac_f32 v163, s96, v72
        v_dual_fmac_f32 v160, s73, v73 :: v_dual_fmac_f32 v161, s81, v73
        v_dual_fmac_f32 v162, s89, v73 :: v_dual_fmac_f32 v163, s97, v73
        v_dual_fmac_f32 v160, s74, v74 :: v_dual_fmac_f32 v161, s82, v74
        v_dual_fmac_f32 v162, s90, v74 :: v_dual_fmac_f32 v163, s98, v74
        v_dual_fmac_f32 v160, s75, v75 :: v_dual_fmac_f32 v161, s83, v75
        v_dual_fmac_f32 v162, s91, v75 :: v_dual_fmac_f32 v163, s99, v75
        v_dual_fmac_f32 v160, s76, v76 :: v_dual_fmac_f32 v161, s84, v76
        v_dual_fmac_f32 v162, s92, v76 :: v_dual_fmac_f32 v163, s100, v76
        v_dual_fmac_f32 v160, s77, v77 :: v_dual_fmac_f32 v161, s85, v77
        v_dual_fmac_f32 v162, s93, v77 :: v_dual_fmac_f32 v163, s101, v77
        v_dual_fmac_f32 v160, s78, v78 :: v_dual_fmac_f32 v161, s86, v78
        v_dual_fmac_f32 v162, s94, v78 :: v_dual_fmac_f32 v163, s102, v78
        v_dual_fmac_f32 v160, s79, v79 :: v_dual_fmac_f32 v161, s87, v79
        v_dual_fmac_f32 v162, s95, v79 :: v_dual_fmac_f32 v163, s103, v79
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:224
        s_load_b256 s[80:87], s[32:33], s1 offset:224
        s_load_b256 s[88:95], s[32:33], s2 offset:224
        s_load_b256 s[96:103], s[32:33], s3 offset:224
        v_dual_fmac_f32 v160, s40, v80 :: v_dual_fmac_f32 v161, s48, v80
        v_dual_fmac_f32 v162, s56, v80 :: v_dual_fmac_f32 v163, s64, v80
        v_dual_fmac_f32 v160, s41, v81 :: v_dual_fmac_f32 v161, s49, v81
        v_dual_fmac_f32 v162, s57, v81 :: v_dual_fmac_f32 v163, s65, v81
        v_dual_fmac_f32 v160, s42, v82 :: v_dual_fmac_f32 v161, s50, v82
        v_dual_fmac_f32 v162, s58, v82 :: v_dual_fmac_f32 v163, s66, v82
        v_dual_fmac_f32 v160, s43, v83 :: v_dual_fmac_f32 v161, s51, v83
        v_dual_fmac_f32 v162, s59, v83 :: v_dual_fmac_f32 v163, s67, v83
        v_dual_fmac_f32 v160, s44, v84 :: v_dual_fmac_f32 v161, s52, v84
        v_dual_fmac_f32 v162, s60, v84 :: v_dual_fmac_f32 v163, s68, v84
        v_dual_fmac_f32 v160, s45, v85 :: v_dual_fmac_f32 v161, s53, v85
        v_dual_fmac_f32 v162, s61, v85 :: v_dual_fmac_f32 v163, s69, v85
        v_dual_fmac_f32 v160, s46, v86 :: v_dual_fmac_f32 v161, s54, v86
        v_dual_fmac_f32 v162, s62, v86 :: v_dual_fmac_f32 v163, s70, v86
        v_dual_fmac_f32 v160, s47, v87 :: v_dual_fmac_f32 v161, s55, v87
        v_dual_fmac_f32 v162, s63, v87 :: v_dual_fmac_f32 v163, s71, v87
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 4, s30
        s_cbranch_scc1 .Lscore_7
        s_mul_i32 s0, s28, 4
        s_mul_i32 s1, s28, 5
        s_mul_i32 s2, s28, 6
        s_mul_i32 s3, s28, 7
        s_load_b256 s[40:47], s[32:33], s0 offset:0
        s_load_b256 s[48:55], s[32:33], s1 offset:0
        s_load_b256 s[56:63], s[32:33], s2 offset:0
        s_load_b256 s[64:71], s[32:33], s3 offset:0
.Lscore_7:
        v_dual_fmac_f32 v160, s72, v88 :: v_dual_fmac_f32 v161, s80, v88
        v_dual_fmac_f32 v162, s88, v88 :: v_dual_fmac_f32 v163, s96, v88
        v_dual_fmac_f32 v160, s73, v89 :: v_dual_fmac_f32 v161, s81, v89
        v_dual_fmac_f32 v162, s89, v89 :: v_dual_fmac_f32 v163, s97, v89
        v_dual_fmac_f32 v160, s74, v90 :: v_dual_fmac_f32 v161, s82, v90
        v_dual_fmac_f32 v162, s90, v90 :: v_dual_fmac_f32 v163, s98, v90
        v_dual_fmac_f32 v160, s75, v91 :: v_dual_fmac_f32 v161, s83, v91
        v_dual_fmac_f32 v162, s91, v91 :: v_dual_fmac_f32 v163, s99, v91
        v_dual_fmac_f32 v160, s76, v92 :: v_dual_fmac_f32 v161, s84, v92
        v_dual_fmac_f32 v162, s92, v92 :: v_dual_fmac_f32 v163, s100, v92
        v_dual_fmac_f32 v160, s77, v93 :: v_dual_fmac_f32 v161, s85, v93
        v_dual_fmac_f32 v162, s93, v93 :: v_dual_fmac_f32 v163, s101, v93
        v_dual_fmac_f32 v160, s78, v94 :: v_dual_fmac_f32 v161, s86, v94
        v_dual_fmac_f32 v162, s94, v94 :: v_dual_fmac_f32 v163, s102, v94
        v_dual_fmac_f32 v160, s79, v95 :: v_dual_fmac_f32 v161, s87, v95
        v_dual_fmac_f32 v162, s95, v95 :: v_dual_fmac_f32 v163, s103, v95
        s_cmp_ge_u32 4, s30
        s_cbranch_scc1 .Lscored
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:32
        s_load_b256 s[80:87], s[32:33], s1 offset:32
        s_load_b256 s[88:95], s[32:33], s2 offset:32
        s_load_b256 s[96:103], s[32:33], s3 offset:32
        v_dual_fmac_f32 v164, s40, v32 :: v_dual_fmac_f32 v165, s48, v32
        v_dual_fmac_f32 v166, s56, v32 :: v_dual_fmac_f32 v167, s64, v32
        v_dual_fmac_f32 v164, s41, v33 :: v_dual_fmac_f32 v165, s49, v33
        v_dual_fmac_f32 v166, s57, v33 :: v_dual_fmac_f32 v167, s65, v33
        v_dual_fmac_f32 v164, s42, v34 :: v_dual_fmac_f32 v165, s50, v34
        v_dual_fmac_f32 v166, s58, v34 :: v_dual_fmac_f32 v167, s66, v34
        v_dual_fmac_f32 v164, s43, v35 :: v_dual_fmac_f32 v165, s51, v35
        v_dual_fmac_f32 v166, s59, v35 :: v_dual_fmac_f32 v167, s67, v35
        v_dual_fmac_f32 v164, s44, v36 :: v_dual_fmac_f32 v165, s52, v36
        v_dual_fmac_f32 v166, s60, v36 :: v_dual_fmac_f32 v167, s68, v36
        v_dual_fmac_f32 v164, s45, v37 :: v_dual_fmac_f32 v165, s53, v37
        v_dual_fmac_f32 v166, s61, v37 :: v_dual_fmac_f32 v167, s69, v37
        v_dual_fmac_f32 v164, s46, v38 :: v_dual_fmac_f32 v165, s54, v38
        v_dual_fmac_f32 v166, s62, v38 :: v_dual_fmac_f32 v167, s70, v38
        v_dual_fmac_f32 v164, s47, v39 :: v_dual_fmac_f32 v165, s55, v39
        v_dual_fmac_f32 v166, s63, v39 :: v_dual_fmac_f32 v167, s71, v39
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:64
        s_load_b256 s[48:55], s[32:33], s1 offset:64
        s_load_b256 s[56:63], s[32:33], s2 offset:64
        s_load_b256 s[64:71], s[32:33], s3 offset:64
        v_dual_fmac_f32 v164, s72, v40 :: v_dual_fmac_f32 v165, s80, v40
        v_dual_fmac_f32 v166, s88, v40 :: v_dual_fmac_f32 v167, s96, v40
        v_dual_fmac_f32 v164, s73, v41 :: v_dual_fmac_f32 v165, s81, v41
        v_dual_fmac_f32 v166, s89, v41 :: v_dual_fmac_f32 v167, s97, v41
        v_dual_fmac_f32 v164, s74, v42 :: v_dual_fmac_f32 v165, s82, v42
        v_dual_fmac_f32 v166, s90, v42 :: v_dual_fmac_f32 v167, s98, v42
        v_dual_fmac_f32 v164, s75, v43 :: v_dual_fmac_f32 v165, s83, v43
        v_dual_fmac_f32 v166, s91, v43 :: v_dual_fmac_f32 v167, s99, v43
        v_dual_fmac_f32 v164, s76, v44 :: v_dual_fmac_f32 v165, s84, v44
        v_dual_fmac_f32 v166, s92, v44 :: v_dual_fmac_f32 v167, s100, v44
        v_dual_fmac_f32 v164, s77, v45 :: v_dual_fmac_f32 v165, s85, v45
        v_dual_fmac_f32 v166, s93, v45 :: v_dual_fmac_f32 v167, s101, v45
        v_dual_fmac_f32 v164, s78, v46 :: v_dual_fmac_f32 v165, s86, v46
        v_dual_fmac_f32 v166, s94, v46 :: v_dual_fmac_f32 v167, s102, v46
        v_dual_fmac_f32 v164, s79, v47 :: v_dual_fmac_f32 v165, s87, v47
        v_dual_fmac_f32 v166, s95, v47 :: v_dual_fmac_f32 v167, s103, v47
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:96
        s_load_b256 s[80:87], s[32:33], s1 offset:96
        s_load_b256 s[88:95], s[32:33], s2 offset:96
        s_load_b256 s[96:103], s[32:33], s3 offset:96
        v_dual_fmac_f32 v164, s40, v48 :: v_dual_fmac_f32 v165, s48, v48
        v_dual_fmac_f32 v166, s56, v48 :: v_dual_fmac_f32 v167, s64, v48
        v_dual_fmac_f32 v164, s41, v49 :: v_dual_fmac_f32 v165, s49, v49
        v_dual_fmac_f32 v166, s57, v49 :: v_dual_fmac_f32 v167, s65, v49
        v_dual_fmac_f32 v164, s42, v50 :: v_dual_fmac_f32 v165, s50, v50
        v_dual_fmac_f32 v166, s58, v50 :: v_dual_fmac_f32 v167, s66, v50
        v_dual_fmac_f32 v164, s43, v51 :: v_dual_fmac_f32 v165, s51, v51
        v_dual_fmac_f32 v166, s59, v51 :: v_dual_fmac_f32 v167, s67, v51
        v_dual_fmac_f32 v164, s44, v52 :: v_dual_fmac_f32 v165, s52, v52
        v_dual_fmac_f32 v166, s60, v52 :: v_dual_fmac_f32 v167, s68, v52
        v_dual_fmac_f32 v164, s45, v53 :: v_dual_fmac_f32 v165, s53, v53
        v_dual_fmac_f32 v166, s61, v53 :: v_dual_fmac_f32 v167, s69, v53
        v_dual_fmac_f32 v164, s46, v54 :: v_dual_fmac_f32 v165, s54, v54
        v_dual_fmac_f32 v166, s62, v54 :: v_dual_fmac_f32 v167, s70, v54
        v_dual_fmac_f32 v164, s47, v55 :: v_dual_fmac_f32 v165, s55, v55
        v_dual_fmac_f32 v166, s63, v55 :: v_dual_fmac_f32 v167, s71, v55
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:128
        s_load_b256 s[48:55], s[32:33], s1 offset:128
        s_load_b256 s[56:63], s[32:33], s2 offset:128
        s_load_b256 s[64:71], s[32:33], s3 offset:128
        v_dual_fmac_f32 v164, s72, v56 :: v_dual_fmac_f32 v165, s80, v56
        v_dual_fmac_f32 v166, s88, v56 :: v_dual_fmac_f32 v167, s96, v56
        v_dual_fmac_f32 v164, s73, v57 :: v_dual_fmac_f32 v165, s81, v57
        v_dual_fmac_f32 v166, s89, v57 :: v_dual_fmac_f32 v167, s97, v57
        v_dual_fmac_f32 v164, s74, v58 :: v_dual_fmac_f32 v165, s82, v58
        v_dual_fmac_f32 v166, s90, v58 :: v_dual_fmac_f32 v167, s98, v58
        v_dual_fmac_f32 v164, s75, v59 :: v_dual_fmac_f32 v165, s83, v59
        v_dual_fmac_f32 v166, s91, v59 :: v_dual_fmac_f32 v167, s99, v59
        v_dual_fmac_f32 v164, s76, v60 :: v_dual_fmac_f32 v165, s84, v60
        v_dual_fmac_f32 v166, s92, v60 :: v_dual_fmac_f32 v167, s100, v60
        v_dual_fmac_f32 v164, s77, v61 :: v_dual_fmac_f32 v165, s85, v61
        v_dual_fmac_f32 v166, s93, v61 :: v_dual_fmac_f32 v167, s101, v61
        v_dual_fmac_f32 v164, s78, v62 :: v_dual_fmac_f32 v165, s86, v62
        v_dual_fmac_f32 v166, s94, v62 :: v_dual_fmac_f32 v167, s102, v62
        v_dual_fmac_f32 v164, s79, v63 :: v_dual_fmac_f32 v165, s87, v63
        v_dual_fmac_f32 v166, s95, v63 :: v_dual_fmac_f32 v167, s103, v63
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:160
        s_load_b256 s[80:87], s[32:33], s1 offset:160
        s_load_b256 s[88:95], s[32:33], s2 offset:160
        s_load_b256 s[96:103], s[32:33], s3 offset:160
        v_dual_fmac_f32 v164, s40, v64 :: v_dual_fmac_f32 v165, s48, v64
        v_dual_fmac_f32 v166, s56, v64 :: v_dual_fmac_f32 v167, s64, v64
        v_dual_fmac_f32 v164, s41, v65 :: v_dual_fmac_f32 v165, s49, v65
        v_dual_fmac_f32 v166, s57, v65 :: v_dual_fmac_f32 v167, s65, v65
        v_dual_fmac_f32 v164, s42, v66 :: v_dual_fmac_f32 v165, s50, v66
        v_dual_fmac_f32 v166, s58, v66 :: v_dual_fmac_f32 v167, s66, v66
        v_dual_fmac_f32 v164, s43, v67 :: v_dual_fmac_f32 v165, s51, v67
        v_dual_fmac_f32 v166, s59, v67 :: v_dual_fmac_f32 v167, s67, v67
        v_dual_fmac_f32 v164, s44, v68 :: v_dual_fmac_f32 v165, s52, v68
        v_dual_fmac_f32 v166, s60, v68 :: v_dual_fmac_f32 v167, s68, v68
        v_dual_fmac_f32 v164, s45, v69 :: v_dual_fmac_f32 v165, s53, v69
        v_dual_fmac_f32 v166, s61, v69 :: v_dual_fmac_f32 v167, s69, v69
        v_dual_fmac_f32 v164, s46, v70 :: v_dual_fmac_f32 v165, s54, v70
        v_dual_fmac_f32 v166, s62, v70 :: v_dual_fmac_f32 v167, s70, v70
        v_dual_fmac_f32 v164, s47, v71 :: v_dual_fmac_f32 v165, s55, v71
        v_dual_fmac_f32 v166, s63, v71 :: v_dual_fmac_f32 v167, s71, v71
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:192
        s_load_b256 s[48:55], s[32:33], s1 offset:192
        s_load_b256 s[56:63], s[32:33], s2 offset:192
        s_load_b256 s[64:71], s[32:33], s3 offset:192
        v_dual_fmac_f32 v164, s72, v72 :: v_dual_fmac_f32 v165, s80, v72
        v_dual_fmac_f32 v166, s88, v72 :: v_dual_fmac_f32 v167, s96, v72
        v_dual_fmac_f32 v164, s73, v73 :: v_dual_fmac_f32 v165, s81, v73
        v_dual_fmac_f32 v166, s89, v73 :: v_dual_fmac_f32 v167, s97, v73
        v_dual_fmac_f32 v164, s74, v74 :: v_dual_fmac_f32 v165, s82, v74
        v_dual_fmac_f32 v166, s90, v74 :: v_dual_fmac_f32 v167, s98, v74
        v_dual_fmac_f32 v164, s75, v75 :: v_dual_fmac_f32 v165, s83, v75
        v_dual_fmac_f32 v166, s91, v75 :: v_dual_fmac_f32 v167, s99, v75
        v_dual_fmac_f32 v164, s76, v76 :: v_dual_fmac_f32 v165, s84, v76
        v_dual_fmac_f32 v166, s92, v76 :: v_dual_fmac_f32 v167, s100, v76
        v_dual_fmac_f32 v164, s77, v77 :: v_dual_fmac_f32 v165, s85, v77
        v_dual_fmac_f32 v166, s93, v77 :: v_dual_fmac_f32 v167, s101, v77
        v_dual_fmac_f32 v164, s78, v78 :: v_dual_fmac_f32 v165, s86, v78
        v_dual_fmac_f32 v166, s94, v78 :: v_dual_fmac_f32 v167, s102, v78
        v_dual_fmac_f32 v164, s79, v79 :: v_dual_fmac_f32 v165, s87, v79
        v_dual_fmac_f32 v166, s95, v79 :: v_dual_fmac_f32 v167, s103, v79
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:224
        s_load_b256 s[80:87], s[32:33], s1 offset:224
        s_load_b256 s[88:95], s[32:33], s2 offset:224
        s_load_b256 s[96:103], s[32:33], s3 offset:224
        v_dual_fmac_f32 v164, s40, v80 :: v_dual_fmac_f32 v165, s48, v80
        v_dual_fmac_f32 v166, s56, v80 :: v_dual_fmac_f32 v167, s64, v80
        v_dual_fmac_f32 v164, s41, v81 :: v_dual_fmac_f32 v165, s49, v81
        v_dual_fmac_f32 v166, s57, v81 :: v_dual_fmac_f32 v167, s65, v81
        v_dual_fmac_f32 v164, s42, v82 :: v_dual_fmac_f32 v165, s50, v82
        v_dual_fmac_f32 v166, s58, v82 :: v_dual_fmac_f32 v167, s66, v82
        v_dual_fmac_f32 v164, s43, v83 :: v_dual_fmac_f32 v165, s51, v83
        v_dual_fmac_f32 v166, s59, v83 :: v_dual_fmac_f32 v167, s67, v83
        v_dual_fmac_f32 v164, s44, v84 :: v_dual_fmac_f32 v165, s52, v84
        v_dual_fmac_f32 v166, s60, v84 :: v_dual_fmac_f32 v167, s68, v84
        v_dual_fmac_f32 v164, s45, v85 :: v_dual_fmac_f32 v165, s53, v85
        v_dual_fmac_f32 v166, s61, v85 :: v_dual_fmac_f32 v167, s69, v85
        v_dual_fmac_f32 v164, s46, v86 :: v_dual_fmac_f32 v165, s54, v86
        v_dual_fmac_f32 v166, s62, v86 :: v_dual_fmac_f32 v167, s70, v86
        v_dual_fmac_f32 v164, s47, v87 :: v_dual_fmac_f32 v165, s55, v87
        v_dual_fmac_f32 v166, s63, v87 :: v_dual_fmac_f32 v167, s71, v87
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 8, s30
        s_cbranch_scc1 .Lscore_15
        s_mul_i32 s0, s28, 8
        s_mul_i32 s1, s28, 9
        s_mul_i32 s2, s28, 10
        s_mul_i32 s3, s28, 11
        s_load_b256 s[40:47], s[32:33], s0 offset:0
        s_load_b256 s[48:55], s[32:33], s1 offset:0
        s_load_b256 s[56:63], s[32:33], s2 offset:0
        s_load_b256 s[64:71], s[32:33], s3 offset:0
.Lscore_15:
        v_dual_fmac_f32 v164, s72, v88 :: v_dual_fmac_f32 v165, s80, v88
        v_dual_fmac_f32 v166, s88, v88 :: v_dual_fmac_f32 v167, s96, v88
        v_dual_fmac_f32 v164, s73, v89 :: v_dual_fmac_f32 v165, s81, v89
        v_dual_fmac_f32 v166, s89, v89 :: v_dual_fmac_f32 v167, s97, v89
        v_dual_fmac_f32 v164, s74, v90 :: v_dual_fmac_f32 v165, s82, v90
        v_dual_fmac_f32 v166, s90, v90 :: v_dual_fmac_f32 v167, s98, v90
        v_dual_fmac_f32 v164, s75, v91 :: v_dual_fmac_f32 v165, s83, v91
        v_dual_fmac_f32 v166, s91, v91 :: v_dual_fmac_f32 v167, s99, v91
        v_dual_fmac_f32 v164, s76, v92 :: v_dual_fmac_f32 v165, s84, v92
        v_dual_fmac_f32 v166, s92, v92 :: v_dual_fmac_f32 v167, s100, v92
        v_dual_fmac_f32 v164, s77, v93 :: v_dual_fmac_f32 v165, s85, v93
        v_dual_fmac_f32 v166, s93, v93 :: v_dual_fmac_f32 v167, s101, v93
        v_dual_fmac_f32 v164, s78, v94 :: v_dual_fmac_f32 v165, s86, v94
        v_dual_fmac_f32 v166, s94, v94 :: v_dual_fmac_f32 v167, s102, v94
        v_dual_fmac_f32 v164, s79, v95 :: v_dual_fmac_f32 v165, s87, v95
        v_dual_fmac_f32 v166, s95, v95 :: v_dual_fmac_f32 v167, s103, v95
        s_cmp_ge_u32 8, s30
        s_cbranch_scc1 .Lscored
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:32
        s_load_b256 s[80:87], s[32:33], s1 offset:32
        s_load_b256 s[88:95], s[32:33], s2 offset:32
        s_load_b256 s[96:103], s[32:33], s3 offset:32
        v_dual_fmac_f32 v168, s40, v32 :: v_dual_fmac_f32 v169, s48, v32
        v_dual_fmac_f32 v170, s56, v32 :: v_dual_fmac_f32 v171, s64, v32
        v_dual_fmac_f32 v168, s41, v33 :: v_dual_fmac_f32 v169, s49, v33
        v_dual_fmac_f32 v170, s57, v33 :: v_dual_fmac_f32 v171, s65, v33
        v_dual_fmac_f32 v168, s42, v34 :: v_dual_fmac_f32 v169, s50, v34
        v_dual_fmac_f32 v170, s58, v34 :: v_dual_fmac_f32 v171, s66, v34
        v_dual_fmac_f32 v168, s43, v35 :: v_dual_fmac_f32 v169, s51, v35
        v_dual_fmac_f32 v170, s59, v35 :: v_dual_fmac_f32 v171, s67, v35
        v_dual_fmac_f32 v168, s44, v36 :: v_dual_fmac_f32 v169, s52, v36
        v_dual_fmac_f32 v170, s60, v36 :: v_dual_fmac_f32 v171, s68, v36
        v_dual_fmac_f32 v168, s45, v37 :: v_dual_fmac_f32 v169, s53, v37
        v_dual_fmac_f32 v170, s61, v37 :: v_dual_fmac_f32 v171, s69, v37
        v_dual_fmac_f32 v168, s46, v38 :: v_dual_fmac_f32 v169, s54, v38
        v_dual_fmac_f32 v170, s62, v38 :: v_dual_fmac_f32 v171, s70, v38
        v_dual_fmac_f32 v168, s47, v39 :: v_dual_fmac_f32 v169, s55, v39
        v_dual_fmac_f32 v170, s63, v39 :: v_dual_fmac_f32 v171, s71, v39
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:64
        s_load_b256 s[48:55], s[32:33], s1 offset:64
        s_load_b256 s[56:63], s[32:33], s2 offset:64
        s_load_b256 s[64:71], s[32:33], s3 offset:64
        v_dual_fmac_f32 v168, s72, v40 :: v_dual_fmac_f32 v169, s80, v40
        v_dual_fmac_f32 v170, s88, v40 :: v_dual_fmac_f32 v171, s96, v40
        v_dual_fmac_f32 v168, s73, v41 :: v_dual_fmac_f32 v169, s81, v41
        v_dual_fmac_f32 v170, s89, v41 :: v_dual_fmac_f32 v171, s97, v41
        v_dual_fmac_f32 v168, s74, v42 :: v_dual_fmac_f32 v169, s82, v42
        v_dual_fmac_f32 v170, s90, v42 :: v_dual_fmac_f32 v171, s98, v42
        v_dual_fmac_f32 v168, s75, v43 :: v_dual_fmac_f32 v169, s83, v43
        v_dual_fmac_f32 v170, s91, v43 :: v_dual_fmac_f32 v171, s99, v43
        v_dual_fmac_f32 v168, s76, v44 :: v_dual_fmac_f32 v169, s84, v44
        v_dual_fmac_f32 v170, s92, v44 :: v_dual_fmac_f32 v171, s100, v44
        v_dual_fmac_f32 v168, s77, v45 :: v_dual_fmac_f32 v169, s85, v45
        v_dual_fmac_f32 v170, s93, v45 :: v_dual_fmac_f32 v171, s101, v45
        v_dual_fmac_f32 v168, s78, v46 :: v_dual_fmac_f32 v169, s86, v46
        v_dual_fmac_f32 v170, s94, v46 :: v_dual_fmac_f32 v171, s102, v46
        v_dual_fmac_f32 v168, s79, v47 :: v_dual_fmac_f32 v169, s87, v47
        v_dual_fmac_f32 v170, s95, v47 :: v_dual_fmac_f32 v171, s103, v47
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:96
        s_load_b256 s[80:87], s[32:33], s1 offset:96
        s_load_b256 s[88:95], s[32:33], s2 offset:96
        s_load_b256 s[96:103], s[32:33], s3 offset:96
        v_dual_fmac_f32 v168, s40, v48 :: v_dual_fmac_f32 v169, s48, v48
        v_dual_fmac_f32 v170, s56, v48 :: v_dual_fmac_f32 v171, s64, v48
        v_dual_fmac_f32 v168, s41, v49 :: v_dual_fmac_f32 v169, s49, v49
        v_dual_fmac_f32 v170, s57, v49 :: v_dual_fmac_f32 v171, s65, v49
        v_dual_fmac_f32 v168, s42, v50 :: v_dual_fmac_f32 v169, s50, v50
        v_dual_fmac_f32 v170, s58, v50 :: v_dual_fmac_f32 v171, s66, v50
        v_dual_fmac_f32 v168, s43, v51 :: v_dual_fmac_f32 v169, s51, v51
        v_dual_fmac_f32 v170, s59, v51 :: v_dual_fmac_f32 v171, s67, v51
        v_dual_fmac_f32 v168, s44, v52 :: v_dual_fmac_f32 v169, s52, v52
        v_dual_fmac_f32 v170, s60, v52 :: v_dual_fmac_f32 v171, s68, v52
        v_dual_fmac_f32 v168, s45, v53 :: v_dual_fmac_f32 v169, s53, v53
        v_dual_fmac_f32 v170, s61, v53 :: v_dual_fmac_f32 v171, s69, v53
        v_dual_fmac_f32 v168, s46, v54 :: v_dual_fmac_f32 v169, s54, v54
        v_dual_fmac_f32 v170, s62, v54 :: v_dual_fmac_f32 v171, s70, v54
        v_dual_fmac_f32 v168, s47, v55 :: v_dual_fmac_f32 v169, s55, v55
        v_dual_fmac_f32 v170, s63, v55 :: v_dual_fmac_f32 v171, s71, v55
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:128
        s_load_b256 s[48:55], s[32:33], s1 offset:128
        s_load_b256 s[56:63], s[32:33], s2 offset:128
        s_load_b256 s[64:71], s[32:33], s3 offset:128
        v_dual_fmac_f32 v168, s72, v56 :: v_dual_fmac_f32 v169, s80, v56
        v_dual_fmac_f32 v170, s88, v56 :: v_dual_fmac_f32 v171, s96, v56
        v_dual_fmac_f32 v168, s73, v57 :: v_dual_fmac_f32 v169, s81, v57
        v_dual_fmac_f32 v170, s89, v57 :: v_dual_fmac_f32 v171, s97, v57
        v_dual_fmac_f32 v168, s74, v58 :: v_dual_fmac_f32 v169, s82, v58
        v_dual_fmac_f32 v170, s90, v58 :: v_dual_fmac_f32 v171, s98, v58
        v_dual_fmac_f32 v168, s75, v59 :: v_dual_fmac_f32 v169, s83, v59
        v_dual_fmac_f32 v170, s91, v59 :: v_dual_fmac_f32 v171, s99, v59
        v_dual_fmac_f32 v168, s76, v60 :: v_dual_fmac_f32 v169, s84, v60
        v_dual_fmac_f32 v170, s92, v60 :: v_dual_fmac_f32 v171, s100, v60
        v_dual_fmac_f32 v168, s77, v61 :: v_dual_fmac_f32 v169, s85, v61
        v_dual_fmac_f32 v170, s93, v61 :: v_dual_fmac_f32 v171, s101, v61
        v_dual_fmac_f32 v168, s78, v62 :: v_dual_fmac_f32 v169, s86, v62
        v_dual_fmac_f32 v170, s94, v62 :: v_dual_fmac_f32 v171, s102, v62
        v_dual_fmac_f32 v168, s79, v63 :: v_dual_fmac_f32 v169, s87, v63
        v_dual_fmac_f32 v170, s95, v63 :: v_dual_fmac_f32 v171, s103, v63
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:160
        s_load_b256 s[80:87], s[32:33], s1 offset:160
        s_load_b256 s[88:95], s[32:33], s2 offset:160
        s_load_b256 s[96:103], s[32:33], s3 offset:160
        v_dual_fmac_f32 v168, s40, v64 :: v_dual_fmac_f32 v169, s48, v64
        v_dual_fmac_f32 v170, s56, v64 :: v_dual_fmac_f32 v171, s64, v64
        v_dual_fmac_f32 v168, s41, v65 :: v_dual_fmac_f32 v169, s49, v65
        v_dual_fmac_f32 v170, s57, v65 :: v_dual_fmac_f32 v171, s65, v65
        v_dual_fmac_f32 v168, s42, v66 :: v_dual_fmac_f32 v169, s50, v66
        v_dual_fmac_f32 v170, s58, v66 :: v_dual_fmac_f32 v171, s66, v66
        v_dual_fmac_f32 v168, s43, v67 :: v_dual_fmac_f32 v169, s51, v67
        v_dual_fmac_f32 v170, s59, v67 :: v_dual_fmac_f32 v171, s67, v67
        v_dual_fmac_f32 v168, s44, v68 :: v_dual_fmac_f32 v169, s52, v68
        v_dual_fmac_f32 v170, s60, v68 :: v_dual_fmac_f32 v171, s68, v68
        v_dual_fmac_f32 v168, s45, v69 :: v_dual_fmac_f32 v169, s53, v69
        v_dual_fmac_f32 v170, s61, v69 :: v_dual_fmac_f32 v171, s69, v69
        v_dual_fmac_f32 v168, s46, v70 :: v_dual_fmac_f32 v169, s54, v70
        v_dual_fmac_f32 v170, s62, v70 :: v_dual_fmac_f32 v171, s70, v70
        v_dual_fmac_f32 v168, s47, v71 :: v_dual_fmac_f32 v169, s55, v71
        v_dual_fmac_f32 v170, s63, v71 :: v_dual_fmac_f32 v171, s71, v71
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:192
        s_load_b256 s[48:55], s[32:33], s1 offset:192
        s_load_b256 s[56:63], s[32:33], s2 offset:192
        s_load_b256 s[64:71], s[32:33], s3 offset:192
        v_dual_fmac_f32 v168, s72, v72 :: v_dual_fmac_f32 v169, s80, v72
        v_dual_fmac_f32 v170, s88, v72 :: v_dual_fmac_f32 v171, s96, v72
        v_dual_fmac_f32 v168, s73, v73 :: v_dual_fmac_f32 v169, s81, v73
        v_dual_fmac_f32 v170, s89, v73 :: v_dual_fmac_f32 v171, s97, v73
        v_dual_fmac_f32 v168, s74, v74 :: v_dual_fmac_f32 v169, s82, v74
        v_dual_fmac_f32 v170, s90, v74 :: v_dual_fmac_f32 v171, s98, v74
        v_dual_fmac_f32 v168, s75, v75 :: v_dual_fmac_f32 v169, s83, v75
        v_dual_fmac_f32 v170, s91, v75 :: v_dual_fmac_f32 v171, s99, v75
        v_dual_fmac_f32 v168, s76, v76 :: v_dual_fmac_f32 v169, s84, v76
        v_dual_fmac_f32 v170, s92, v76 :: v_dual_fmac_f32 v171, s100, v76
        v_dual_fmac_f32 v168, s77, v77 :: v_dual_fmac_f32 v169, s85, v77
        v_dual_fmac_f32 v170, s93, v77 :: v_dual_fmac_f32 v171, s101, v77
        v_dual_fmac_f32 v168, s78, v78 :: v_dual_fmac_f32 v169, s86, v78
        v_dual_fmac_f32 v170, s94, v78 :: v_dual_fmac_f32 v171, s102, v78
        v_dual_fmac_f32 v168, s79, v79 :: v_dual_fmac_f32 v169, s87, v79
        v_dual_fmac_f32 v170, s95, v79 :: v_dual_fmac_f32 v171, s103, v79
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:224
        s_load_b256 s[80:87], s[32:33], s1 offset:224
        s_load_b256 s[88:95], s[32:33], s2 offset:224
        s_load_b256 s[96:103], s[32:33], s3 offset:224
        v_dual_fmac_f32 v168, s40, v80 :: v_dual_fmac_f32 v169, s48, v80
        v_dual_fmac_f32 v170, s56, v80 :: v_dual_fmac_f32 v171, s64, v80
        v_dual_fmac_f32 v168, s41, v81 :: v_dual_fmac_f32 v169, s49, v81
        v_dual_fmac_f32 v170, s57, v81 :: v_dual_fmac_f32 v171, s65, v81
        v_dual_fmac_f32 v168, s42, v82 :: v_dual_fmac_f32 v169, s50, v82
        v_dual_fmac_f32 v170, s58, v82 :: v_dual_fmac_f32 v171, s66, v82
        v_dual_fmac_f32 v168, s43, v83 :: v_dual_fmac_f32 v169, s51, v83
        v_dual_fmac_f32 v170, s59, v83 :: v_dual_fmac_f32 v171, s67, v83
        v_dual_fmac_f32 v168, s44, v84 :: v_dual_fmac_f32 v169, s52, v84
        v_dual_fmac_f32 v170, s60, v84 :: v_dual_fmac_f32 v171, s68, v84
        v_dual_fmac_f32 v168, s45, v85 :: v_dual_fmac_f32 v169, s53, v85
        v_dual_fmac_f32 v170, s61, v85 :: v_dual_fmac_f32 v171, s69, v85
        v_dual_fmac_f32 v168, s46, v86 :: v_dual_fmac_f32 v169, s54, v86
        v_dual_fmac_f32 v170, s62, v86 :: v_dual_fmac_f32 v171, s70, v86
        v_dual_fmac_f32 v168, s47, v87 :: v_dual_fmac_f32 v169, s55, v87
        v_dual_fmac_f32 v170, s63, v87 :: v_dual_fmac_f32 v171, s71, v87
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 12, s30
        s_cbranch_scc1 .Lscore_23
        s_mul_i32 s0, s28, 12
        s_mul_i32 s1, s28, 13
        s_mul_i32 s2, s28, 14
        s_mul_i32 s3, s28, 15
        s_load_b256 s[40:47], s[32:33], s0 offset:0
        s_load_b256 s[48:55], s[32:33], s1 offset:0
        s_load_b256 s[56:63], s[32:33], s2 offset:0
        s_load_b256 s[64:71], s[32:33], s3 offset:0
.Lscore_23:
        v_dual_fmac_f32 v168, s72, v88 :: v_dual_fmac_f32 v169, s80, v88
        v_dual_fmac_f32 v170, s88, v88 :: v_dual_fmac_f32 v171, s96, v88
        v_dual_fmac_f32 v168, s73, v89 :: v_dual_fmac_f32 v169, s81, v89
        v_dual_fmac_f32 v170, s89, v89 :: v_dual_fmac_f32 v171, s97, v89
        v_dual_fmac_f32 v168, s74, v90 :: v_dual_fmac_f32 v169, s82, v90
        v_dual_fmac_f32 v170, s90, v90 :: v_dual_fmac_f32 v171, s98, v90
        v_dual_fmac_f32 v168, s75, v91 :: v_dual_fmac_f32 v169, s83, v91
        v_dual_fmac_f32 v170, s91, v91 :: v_dual_fmac_f32 v171, s99, v91
        v_dual_fmac_f32 v168, s76, v92 :: v_dual_fmac_f32 v169, s84, v92
        v_dual_fmac_f32 v170, s92, v92 :: v_dual_fmac_f32 v171, s100, v92
        v_dual_fmac_f32 v168, s77, v93 :: v_dual_fmac_f32 v169, s85, v93
        v_dual_fmac_f32 v170, s93, v93 :: v_dual_fmac_f32 v171, s101, v93
        v_dual_fmac_f32 v168, s78, v94 :: v_dual_fmac_f32 v169, s86, v94
        v_dual_fmac_f32 v170, s94, v94 :: v_dual_fmac_f32 v171, s102, v94
        v_dual_fmac_f32 v168, s79, v95 :: v_dual_fmac_f32 v169, s87, v95
        v_dual_fmac_f32 v170, s95, v95 :: v_dual_fmac_f32 v171, s103, v95
        s_cmp_ge_u32 12, s30
        s_cbranch_scc1 .Lscored
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:32
        s_load_b256 s[80:87], s[32:33], s1 offset:32
        s_load_b256 s[88:95], s[32:33], s2 offset:32
        s_load_b256 s[96:103], s[32:33], s3 offset:32
        v_dual_fmac_f32 v172, s40, v32 :: v_dual_fmac_f32 v173, s48, v32
        v_dual_fmac_f32 v174, s56, v32 :: v_dual_fmac_f32 v175, s64, v32
        v_dual_fmac_f32 v172, s41, v33 :: v_dual_fmac_f32 v173, s49, v33
        v_dual_fmac_f32 v174, s57, v33 :: v_dual_fmac_f32 v175, s65, v33
        v_dual_fmac_f32 v172, s42, v34 :: v_dual_fmac_f32 v173, s50, v34
        v_dual_fmac_f32 v174, s58, v34 :: v_dual_fmac_f32 v175, s66, v34
        v_dual_fmac_f32 v172, s43, v35 :: v_dual_fmac_f32 v173, s51, v35
        v_dual_fmac_f32 v174, s59, v35 :: v_dual_fmac_f32 v175, s67, v35
        v_dual_fmac_f32 v172, s44, v36 :: v_dual_fmac_f32 v173, s52, v36
        v_dual_fmac_f32 v174, s60, v36 :: v_dual_fmac_f32 v175, s68, v36
        v_dual_fmac_f32 v172, s45, v37 :: v_dual_fmac_f32 v173, s53, v37
        v_dual_fmac_f32 v174, s61, v37 :: v_dual_fmac_f32 v175, s69, v37
        v_dual_fmac_f32 v172, s46, v38 :: v_dual_fmac_f32 v173, s54, v38
        v_dual_fmac_f32 v174, s62, v38 :: v_dual_fmac_f32 v175, s70, v38
        v_dual_fmac_f32 v172, s47, v39 :: v_dual_fmac_f32 v173, s55, v39
        v_dual_fmac_f32 v174, s63, v39 :: v_dual_fmac_f32 v175, s71, v39
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:64
        s_load_b256 s[48:55], s[32:33], s1 offset:64
        s_load_b256 s[56:63], s[32:33], s2 offset:64
        s_load_b256 s[64:71], s[32:33], s3 offset:64
        v_dual_fmac_f32 v172, s72, v40 :: v_dual_fmac_f32 v173, s80, v40
        v_dual_fmac_f32 v174, s88, v40 :: v_dual_fmac_f32 v175, s96, v40
        v_dual_fmac_f32 v172, s73, v41 :: v_dual_fmac_f32 v173, s81, v41
        v_dual_fmac_f32 v174, s89, v41 :: v_dual_fmac_f32 v175, s97, v41
        v_dual_fmac_f32 v172, s74, v42 :: v_dual_fmac_f32 v173, s82, v42
        v_dual_fmac_f32 v174, s90, v42 :: v_dual_fmac_f32 v175, s98, v42
        v_dual_fmac_f32 v172, s75, v43 :: v_dual_fmac_f32 v173, s83, v43
        v_dual_fmac_f32 v174, s91, v43 :: v_dual_fmac_f32 v175, s99, v43
        v_dual_fmac_f32 v172, s76, v44 :: v_dual_fmac_f32 v173, s84, v44
        v_dual_fmac_f32 v174, s92, v44 :: v_dual_fmac_f32 v175, s100, v44
        v_dual_fmac_f32 v172, s77, v45 :: v_dual_fmac_f32 v173, s85, v45
        v_dual_fmac_f32 v174, s93, v45 :: v_dual_fmac_f32 v175, s101, v45
        v_dual_fmac_f32 v172, s78, v46 :: v_dual_fmac_f32 v173, s86, v46
        v_dual_fmac_f32 v174, s94, v46 :: v_dual_fmac_f32 v175, s102, v46
        v_dual_fmac_f32 v172, s79, v47 :: v_dual_fmac_f32 v173, s87, v47
        v_dual_fmac_f32 v174, s95, v47 :: v_dual_fmac_f32 v175, s103, v47
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:96
        s_load_b256 s[80:87], s[32:33], s1 offset:96
        s_load_b256 s[88:95], s[32:33], s2 offset:96
        s_load_b256 s[96:103], s[32:33], s3 offset:96
        v_dual_fmac_f32 v172, s40, v48 :: v_dual_fmac_f32 v173, s48, v48
        v_dual_fmac_f32 v174, s56, v48 :: v_dual_fmac_f32 v175, s64, v48
        v_dual_fmac_f32 v172, s41, v49 :: v_dual_fmac_f32 v173, s49, v49
        v_dual_fmac_f32 v174, s57, v49 :: v_dual_fmac_f32 v175, s65, v49
        v_dual_fmac_f32 v172, s42, v50 :: v_dual_fmac_f32 v173, s50, v50
        v_dual_fmac_f32 v174, s58, v50 :: v_dual_fmac_f32 v175, s66, v50
        v_dual_fmac_f32 v172, s43, v51 :: v_dual_fmac_f32 v173, s51, v51
        v_dual_fmac_f32 v174, s59, v51 :: v_dual_fmac_f32 v175, s67, v51
        v_dual_fmac_f32 v172, s44, v52 :: v_dual_fmac_f32 v173, s52, v52
        v_dual_fmac_f32 v174, s60, v52 :: v_dual_fmac_f32 v175, s68, v52
        v_dual_fmac_f32 v172, s45, v53 :: v_dual_fmac_f32 v173, s53, v53
        v_dual_fmac_f32 v174, s61, v53 :: v_dual_fmac_f32 v175, s69, v53
        v_dual_fmac_f32 v172, s46, v54 :: v_dual_fmac_f32 v173, s54, v54
        v_dual_fmac_f32 v174, s62, v54 :: v_dual_fmac_f32 v175, s70, v54
        v_dual_fmac_f32 v172, s47, v55 :: v_dual_fmac_f32 v173, s55, v55
        v_dual_fmac_f32 v174, s63, v55 :: v_dual_fmac_f32 v175, s71, v55
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:128
        s_load_b256 s[48:55], s[32:33], s1 offset:128
        s_load_b256 s[56:63], s[32:33], s2 offset:128
        s_load_b256 s[64:71], s[32:33], s3 offset:128
        v_dual_fmac_f32 v172, s72, v56 :: v_dual_fmac_f32 v173, s80, v56
        v_dual_fmac_f32 v174, s88, v56 :: v_dual_fmac_f32 v175, s96, v56
        v_dual_fmac_f32 v172, s73, v57 :: v_dual_fmac_f32 v173, s81, v57
        v_dual_fmac_f32 v174, s89, v57 :: v_dual_fmac_f32 v175, s97, v57
        v_dual_fmac_f32 v172, s74, v58 :: v_dual_fmac_f32 v173, s82, v58
        v_dual_fmac_f32 v174, s90, v58 :: v_dual_fmac_f32 v175, s98, v58
        v_dual_fmac_f32 v172, s75, v59 :: v_dual_fmac_f32 v173, s83, v59
        v_dual_fmac_f32 v174, s91, v59 :: v_dual_fmac_f32 v175, s99, v59
        v_dual_fmac_f32 v172, s76, v60 :: v_dual_fmac_f32 v173, s84, v60
        v_dual_fmac_f32 v174, s92, v60 :: v_dual_fmac_f32 v175, s100, v60
        v_dual_fmac_f32 v172, s77, v61 :: v_dual_fmac_f32 v173, s85, v61
        v_dual_fmac_f32 v174, s93, v61 :: v_dual_fmac_f32 v175, s101, v61
        v_dual_fmac_f32 v172, s78, v62 :: v_dual_fmac_f32 v173, s86, v62
        v_dual_fmac_f32 v174, s94, v62 :: v_dual_fmac_f32 v175, s102, v62
        v_dual_fmac_f32 v172, s79, v63 :: v_dual_fmac_f32 v173, s87, v63
        v_dual_fmac_f32 v174, s95, v63 :: v_dual_fmac_f32 v175, s103, v63
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:160
        s_load_b256 s[80:87], s[32:33], s1 offset:160
        s_load_b256 s[88:95], s[32:33], s2 offset:160
        s_load_b256 s[96:103], s[32:33], s3 offset:160
        v_dual_fmac_f32 v172, s40, v64 :: v_dual_fmac_f32 v173, s48, v64
        v_dual_fmac_f32 v174, s56, v64 :: v_dual_fmac_f32 v175, s64, v64
        v_dual_fmac_f32 v172, s41, v65 :: v_dual_fmac_f32 v173, s49, v65
        v_dual_fmac_f32 v174, s57, v65 :: v_dual_fmac_f32 v175, s65, v65
        v_dual_fmac_f32 v172, s42, v66 :: v_dual_fmac_f32 v173, s50, v66
        v_dual_fmac_f32 v174, s58, v66 :: v_dual_fmac_f32 v175, s66, v66
        v_dual_fmac_f32 v172, s43, v67 :: v_dual_fmac_f32 v173, s51, v67
        v_dual_fmac_f32 v174, s59, v67 :: v_dual_fmac_f32 v175, s67, v67
        v_dual_fmac_f32 v172, s44, v68 :: v_dual_fmac_f32 v173, s52, v68
        v_dual_fmac_f32 v174, s60, v68 :: v_dual_fmac_f32 v175, s68, v68
        v_dual_fmac_f32 v172, s45, v69 :: v_dual_fmac_f32 v173, s53, v69
        v_dual_fmac_f32 v174, s61, v69 :: v_dual_fmac_f32 v175, s69, v69
        v_dual_fmac_f32 v172, s46, v70 :: v_dual_fmac_f32 v173, s54, v70
        v_dual_fmac_f32 v174, s62, v70 :: v_dual_fmac_f32 v175, s70, v70
        v_dual_fmac_f32 v172, s47, v71 :: v_dual_fmac_f32 v173, s55, v71
        v_dual_fmac_f32 v174, s63, v71 :: v_dual_fmac_f32 v175, s71, v71
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:192
        s_load_b256 s[48:55], s[32:33], s1 offset:192
        s_load_b256 s[56:63], s[32:33], s2 offset:192
        s_load_b256 s[64:71], s[32:33], s3 offset:192
        v_dual_fmac_f32 v172, s72, v72 :: v_dual_fmac_f32 v173, s80, v72
        v_dual_fmac_f32 v174, s88, v72 :: v_dual_fmac_f32 v175, s96, v72
        v_dual_fmac_f32 v172, s73, v73 :: v_dual_fmac_f32 v173, s81, v73
        v_dual_fmac_f32 v174, s89, v73 :: v_dual_fmac_f32 v175, s97, v73
        v_dual_fmac_f32 v172, s74, v74 :: v_dual_fmac_f32 v173, s82, v74
        v_dual_fmac_f32 v174, s90, v74 :: v_dual_fmac_f32 v175, s98, v74
        v_dual_fmac_f32 v172, s75, v75 :: v_dual_fmac_f32 v173, s83, v75
        v_dual_fmac_f32 v174, s91, v75 :: v_dual_fmac_f32 v175, s99, v75
        v_dual_fmac_f32 v172, s76, v76 :: v_dual_fmac_f32 v173, s84, v76
        v_dual_fmac_f32 v174, s92, v76 :: v_dual_fmac_f32 v175, s100, v76
        v_dual_fmac_f32 v172, s77, v77 :: v_dual_fmac_f32 v173, s85, v77
        v_dual_fmac_f32 v174, s93, v77 :: v_dual_fmac_f32 v175, s101, v77
        v_dual_fmac_f32 v172, s78, v78 :: v_dual_fmac_f32 v173, s86, v78
        v_dual_fmac_f32 v174, s94, v78 :: v_dual_fmac_f32 v175, s102, v78
        v_dual_fmac_f32 v172, s79, v79 :: v_dual_fmac_f32 v173, s87, v79
        v_dual_fmac_f32 v174, s95, v79 :: v_dual_fmac_f32 v175, s103, v79
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:224
        s_load_b256 s[80:87], s[32:33], s1 offset:224
        s_load_b256 s[88:95], s[32:33], s2 offset:224
        s_load_b256 s[96:103], s[32:33], s3 offset:224
        v_dual_fmac_f32 v172, s40, v80 :: v_dual_fmac_f32 v173, s48, v80
        v_dual_fmac_f32 v174, s56, v80 :: v_dual_fmac_f32 v175, s64, v80
        v_dual_fmac_f32 v172, s41, v81 :: v_dual_fmac_f32 v173, s49, v81
        v_dual_fmac_f32 v174, s57, v81 :: v_dual_fmac_f32 v175, s65, v81
        v_dual_fmac_f32 v172, s42, v82 :: v_dual_fmac_f32 v173, s50, v82
        v_dual_fmac_f32 v174, s58, v82 :: v_dual_fmac_f32 v175, s66, v82
        v_dual_fmac_f32 v172, s43, v83 :: v_dual_fmac_f32 v173, s51, v83
        v_dual_fmac_f32 v174, s59, v83 :: v_dual_fmac_f32 v175, s67, v83
        v_dual_fmac_f32 v172, s44, v84 :: v_dual_fmac_f32 v173, s52, v84
        v_dual_fmac_f32 v174, s60, v84 :: v_dual_fmac_f32 v175, s68, v84
        v_dual_fmac_f32 v172, s45, v85 :: v_dual_fmac_f32 v173, s53, v85
        v_dual_fmac_f32 v174, s61, v85 :: v_dual_fmac_f32 v175, s69, v85
        v_dual_fmac_f32 v172, s46, v86 :: v_dual_fmac_f32 v173, s54, v86
        v_dual_fmac_f32 v174, s62, v86 :: v_dual_fmac_f32 v175, s70, v86
        v_dual_fmac_f32 v172, s47, v87 :: v_dual_fmac_f32 v173, s55, v87
        v_dual_fmac_f32 v174, s63, v87 :: v_dual_fmac_f32 v175, s71, v87
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 16, s30
        s_cbranch_scc1 .Lscore_31
        s_mul_i32 s0, s28, 16
        s_mul_i32 s1, s28, 17
        s_mul_i32 s2, s28, 18
        s_mul_i32 s3, s28, 19
        s_load_b256 s[40:47], s[32:33], s0 offset:0
        s_load_b256 s[48:55], s[32:33], s1 offset:0
        s_load_b256 s[56:63], s[32:33], s2 offset:0
        s_load_b256 s[64:71], s[32:33], s3 offset:0
.Lscore_31:
        v_dual_fmac_f32 v172, s72, v88 :: v_dual_fmac_f32 v173, s80, v88
        v_dual_fmac_f32 v174, s88, v88 :: v_dual_fmac_f32 v175, s96, v88
        v_dual_fmac_f32 v172, s73, v89 :: v_dual_fmac_f32 v173, s81, v89
        v_dual_fmac_f32 v174, s89, v89 :: v_dual_fmac_f32 v175, s97, v89
        v_dual_fmac_f32 v172, s74, v90 :: v_dual_fmac_f32 v173, s82, v90
        v_dual_fmac_f32 v174, s90, v90 :: v_dual_fmac_f32 v175, s98, v90
        v_dual_fmac_f32 v172, s75, v91 :: v_dual_fmac_f32 v173, s83, v91
        v_dual_fmac_f32 v174, s91, v91 :: v_dual_fmac_f32 v175, s99, v91
        v_dual_fmac_f32 v172, s76, v92 :: v_dual_fmac_f32 v173, s84, v92
        v_dual_fmac_f32 v174, s92, v92 :: v_dual_fmac_f32 v175, s100, v92
        v_dual_fmac_f32 v172, s77, v93 :: v_dual_fmac_f32 v173, s85, v93
        v_dual_fmac_f32 v174, s93, v93 :: v_dual_fmac_f32 v175, s101, v93
        v_dual_fmac_f32 v172, s78, v94 :: v_dual_fmac_f32 v173, s86, v94
        v_dual_fmac_f32 v174, s94, v94 :: v_dual_fmac_f32 v175, s102, v94
        v_dual_fmac_f32 v172, s79, v95 :: v_dual_fmac_f32 v173, s87, v95
        v_dual_fmac_f32 v174, s95, v95 :: v_dual_fmac_f32 v175, s103, v95
        s_cmp_ge_u32 16, s30
        s_cbranch_scc1 .Lscored
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:32
        s_load_b256 s[80:87], s[32:33], s1 offset:32
        s_load_b256 s[88:95], s[32:33], s2 offset:32
        s_load_b256 s[96:103], s[32:33], s3 offset:32
        v_dual_fmac_f32 v176, s40, v32 :: v_dual_fmac_f32 v177, s48, v32
        v_dual_fmac_f32 v178, s56, v32 :: v_dual_fmac_f32 v179, s64, v32
        v_dual_fmac_f32 v176, s41, v33 :: v_dual_fmac_f32 v177, s49, v33
        v_dual_fmac_f32 v178, s57, v33 :: v_dual_fmac_f32 v179, s65, v33
        v_dual_fmac_f32 v176, s42, v34 :: v_dual_fmac_f32 v177, s50, v34
        v_dual_fmac_f32 v178, s58, v34 :: v_dual_fmac_f32 v179, s66, v34
        v_dual_fmac_f32 v176, s43, v35 :: v_dual_fmac_f32 v177, s51, v35
        v_dual_fmac_f32 v178, s59, v35 :: v_dual_fmac_f32 v179, s67, v35
        v_dual_fmac_f32 v176, s44, v36 :: v_dual_fmac_f32 v177, s52, v36
        v_dual_fmac_f32 v178, s60, v36 :: v_dual_fmac_f32 v179, s68, v36
        v_dual_fmac_f32 v176, s45, v37 :: v_dual_fmac_f32 v177, s53, v37
        v_dual_fmac_f32 v178, s61, v37 :: v_dual_fmac_f32 v179, s69, v37
        v_dual_fmac_f32 v176, s46, v38 :: v_dual_fmac_f32 v177, s54, v38
        v_dual_fmac_f32 v178, s62, v38 :: v_dual_fmac_f32 v179, s70, v38
        v_dual_fmac_f32 v176, s47, v39 :: v_dual_fmac_f32 v177, s55, v39
        v_dual_fmac_f32 v178, s63, v39 :: v_dual_fmac_f32 v179, s71, v39
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:64
        s_load_b256 s[48:55], s[32:33], s1 offset:64
        s_load_b256 s[56:63], s[32:33], s2 offset:64
        s_load_b256 s[64:71], s[32:33], s3 offset:64
        v_dual_fmac_f32 v176, s72, v40 :: v_dual_fmac_f32 v177, s80, v40
        v_dual_fmac_f32 v178, s88, v40 :: v_dual_fmac_f32 v179, s96, v40
        v_dual_fmac_f32 v176, s73, v41 :: v_dual_fmac_f32 v177, s81, v41
        v_dual_fmac_f32 v178, s89, v41 :: v_dual_fmac_f32 v179, s97, v41
        v_dual_fmac_f32 v176, s74, v42 :: v_dual_fmac_f32 v177, s82, v42
        v_dual_fmac_f32 v178, s90, v42 :: v_dual_fmac_f32 v179, s98, v42
        v_dual_fmac_f32 v176, s75, v43 :: v_dual_fmac_f32 v177, s83, v43
        v_dual_fmac_f32 v178, s91, v43 :: v_dual_fmac_f32 v179, s99, v43
        v_dual_fmac_f32 v176, s76, v44 :: v_dual_fmac_f32 v177, s84, v44
        v_dual_fmac_f32 v178, s92, v44 :: v_dual_fmac_f32 v179, s100, v44
        v_dual_fmac_f32 v176, s77, v45 :: v_dual_fmac_f32 v177, s85, v45
        v_dual_fmac_f32 v178, s93, v45 :: v_dual_fmac_f32 v179, s101, v45
        v_dual_fmac_f32 v176, s78, v46 :: v_dual_fmac_f32 v177, s86, v46
        v_dual_fmac_f32 v178, s94, v46 :: v_dual_fmac_f32 v179, s102, v46
        v_dual_fmac_f32 v176, s79, v47 :: v_dual_fmac_f32 v177, s87, v47
        v_dual_fmac_f32 v178, s95, v47 :: v_dual_fmac_f32 v179, s103, v47
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:96
        s_load_b256 s[80:87], s[32:33], s1 offset:96
        s_load_b256 s[88:95], s[32:33], s2 offset:96
        s_load_b256 s[96:103], s[32:33], s3 offset:96
        v_dual_fmac_f32 v176, s40, v48 :: v_dual_fmac_f32 v177, s48, v48
        v_dual_fmac_f32 v178, s56, v48 :: v_dual_fmac_f32 v179, s64, v48
        v_dual_fmac_f32 v176, s41, v49 :: v_dual_fmac_f32 v177, s49, v49
        v_dual_fmac_f32 v178, s57, v49 :: v_dual_fmac_f32 v179, s65, v49
        v_dual_fmac_f32 v176, s42, v50 :: v_dual_fmac_f32 v177, s50, v50
        v_dual_fmac_f32 v178, s58, v50 :: v_dual_fmac_f32 v179, s66, v50
        v_dual_fmac_f32 v176, s43, v51 :: v_dual_fmac_f32 v177, s51, v51
        v_dual_fmac_f32 v178, s59, v51 :: v_dual_fmac_f32 v179, s67, v51
        v_dual_fmac_f32 v176, s44, v52 :: v_dual_fmac_f32 v177, s52, v52
        v_dual_fmac_f32 v178, s60, v52 :: v_dual_fmac_f32 v179, s68, v52
        v_dual_fmac_f32 v176, s45, v53 :: v_dual_fmac_f32 v177, s53, v53
        v_dual_fmac_f32 v178, s61, v53 :: v_dual_fmac_f32 v179, s69, v53
        v_dual_fmac_f32 v176, s46, v54 :: v_dual_fmac_f32 v177, s54, v54
        v_dual_fmac_f32 v178, s62, v54 :: v_dual_fmac_f32 v179, s70, v54
        v_dual_fmac_f32 v176, s47, v55 :: v_dual_fmac_f32 v177, s55, v55
        v_dual_fmac_f32 v178, s63, v55 :: v_dual_fmac_f32 v179, s71, v55
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:128
        s_load_b256 s[48:55], s[32:33], s1 offset:128
        s_load_b256 s[56:63], s[32:33], s2 offset:128
        s_load_b256 s[64:71], s[32:33], s3 offset:128
        v_dual_fmac_f32 v176, s72, v56 :: v_dual_fmac_f32 v177, s80, v56
        v_dual_fmac_f32 v178, s88, v56 :: v_dual_fmac_f32 v179, s96, v56
        v_dual_fmac_f32 v176, s73, v57 :: v_dual_fmac_f32 v177, s81, v57
        v_dual_fmac_f32 v178, s89, v57 :: v_dual_fmac_f32 v179, s97, v57
        v_dual_fmac_f32 v176, s74, v58 :: v_dual_fmac_f32 v177, s82, v58
        v_dual_fmac_f32 v178, s90, v58 :: v_dual_fmac_f32 v179, s98, v58
        v_dual_fmac_f32 v176, s75, v59 :: v_dual_fmac_f32 v177, s83, v59
        v_dual_fmac_f32 v178, s91, v59 :: v_dual_fmac_f32 v179, s99, v59
        v_dual_fmac_f32 v176, s76, v60 :: v_dual_fmac_f32 v177, s84, v60
        v_dual_fmac_f32 v178, s92, v60 :: v_dual_fmac_f32 v179, s100, v60
        v_dual_fmac_f32 v176, s77, v61 :: v_dual_fmac_f32 v177, s85, v61
        v_dual_fmac_f32 v178, s93, v61 :: v_dual_fmac_f32 v179, s101, v61
        v_dual_fmac_f32 v176, s78, v62 :: v_dual_fmac_f32 v177, s86, v62
        v_dual_fmac_f32 v178, s94, v62 :: v_dual_fmac_f32 v179, s102, v62
        v_dual_fmac_f32 v176, s79, v63 :: v_dual_fmac_f32 v177, s87, v63
        v_dual_fmac_f32 v178, s95, v63 :: v_dual_fmac_f32 v179, s103, v63
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:160
        s_load_b256 s[80:87], s[32:33], s1 offset:160
        s_load_b256 s[88:95], s[32:33], s2 offset:160
        s_load_b256 s[96:103], s[32:33], s3 offset:160
        v_dual_fmac_f32 v176, s40, v64 :: v_dual_fmac_f32 v177, s48, v64
        v_dual_fmac_f32 v178, s56, v64 :: v_dual_fmac_f32 v179, s64, v64
        v_dual_fmac_f32 v176, s41, v65 :: v_dual_fmac_f32 v177, s49, v65
        v_dual_fmac_f32 v178, s57, v65 :: v_dual_fmac_f32 v179, s65, v65
        v_dual_fmac_f32 v176, s42, v66 :: v_dual_fmac_f32 v177, s50, v66
        v_dual_fmac_f32 v178, s58, v66 :: v_dual_fmac_f32 v179, s66, v66
        v_dual_fmac_f32 v176, s43, v67 :: v_dual_fmac_f32 v177, s51, v67
        v_dual_fmac_f32 v178, s59, v67 :: v_dual_fmac_f32 v179, s67, v67
        v_dual_fmac_f32 v176, s44, v68 :: v_dual_fmac_f32 v177, s52, v68
        v_dual_fmac_f32 v178, s60, v68 :: v_dual_fmac_f32 v179, s68, v68
        v_dual_fmac_f32 v176, s45, v69 :: v_dual_fmac_f32 v177, s53, v69
        v_dual_fmac_f32 v178, s61, v69 :: v_dual_fmac_f32 v179, s69, v69
        v_dual_fmac_f32 v176, s46, v70 :: v_dual_fmac_f32 v177, s54, v70
        v_dual_fmac_f32 v178, s62, v70 :: v_dual_fmac_f32 v179, s70, v70
        v_dual_fmac_f32 v176, s47, v71 :: v_dual_fmac_f32 v177, s55, v71
        v_dual_fmac_f32 v178, s63, v71 :: v_dual_fmac_f32 v179, s71, v71
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:192
        s_load_b256 s[48:55], s[32:33], s1 offset:192
        s_load_b256 s[56:63], s[32:33], s2 offset:192
        s_load_b256 s[64:71], s[32:33], s3 offset:192
        v_dual_fmac_f32 v176, s72, v72 :: v_dual_fmac_f32 v177, s80, v72
        v_dual_fmac_f32 v178, s88, v72 :: v_dual_fmac_f32 v179, s96, v72
        v_dual_fmac_f32 v176, s73, v73 :: v_dual_fmac_f32 v177, s81, v73
        v_dual_fmac_f32 v178, s89, v73 :: v_dual_fmac_f32 v179, s97, v73
        v_dual_fmac_f32 v176, s74, v74 :: v_dual_fmac_f32 v177, s82, v74
        v_dual_fmac_f32 v178, s90, v74 :: v_dual_fmac_f32 v179, s98, v74
        v_dual_fmac_f32 v176, s75, v75 :: v_dual_fmac_f32 v177, s83, v75
        v_dual_fmac_f32 v178, s91, v75 :: v_dual_fmac_f32 v179, s99, v75
        v_dual_fmac_f32 v176, s76, v76 :: v_dual_fmac_f32 v177, s84, v76
        v_dual_fmac_f32 v178, s92, v76 :: v_dual_fmac_f32 v179, s100, v76
        v_dual_fmac_f32 v176, s77, v77 :: v_dual_fmac_f32 v177, s85, v77
        v_dual_fmac_f32 v178, s93, v77 :: v_dual_fmac_f32 v179, s101, v77
        v_dual_fmac_f32 v176, s78, v78 :: v_dual_fmac_f32 v177, s86, v78
        v_dual_fmac_f32 v178, s94, v78 :: v_dual_fmac_f32 v179, s102, v78
        v_dual_fmac_f32 v176, s79, v79 :: v_dual_fmac_f32 v177, s87, v79
        v_dual_fmac_f32 v178, s95, v79 :: v_dual_fmac_f32 v179, s103, v79
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:224
        s_load_b256 s[80:87], s[32:33], s1 offset:224
        s_load_b256 s[88:95], s[32:33], s2 offset:224
        s_load_b256 s[96:103], s[32:33], s3 offset:224
        v_dual_fmac_f32 v176, s40, v80 :: v_dual_fmac_f32 v177, s48, v80
        v_dual_fmac_f32 v178, s56, v80 :: v_dual_fmac_f32 v179, s64, v80
        v_dual_fmac_f32 v176, s41, v81 :: v_dual_fmac_f32 v177, s49, v81
        v_dual_fmac_f32 v178, s57, v81 :: v_dual_fmac_f32 v179, s65, v81
        v_dual_fmac_f32 v176, s42, v82 :: v_dual_fmac_f32 v177, s50, v82
        v_dual_fmac_f32 v178, s58, v82 :: v_dual_fmac_f32 v179, s66, v82
        v_dual_fmac_f32 v176, s43, v83 :: v_dual_fmac_f32 v177, s51, v83
        v_dual_fmac_f32 v178, s59, v83 :: v_dual_fmac_f32 v179, s67, v83
        v_dual_fmac_f32 v176, s44, v84 :: v_dual_fmac_f32 v177, s52, v84
        v_dual_fmac_f32 v178, s60, v84 :: v_dual_fmac_f32 v179, s68, v84
        v_dual_fmac_f32 v176, s45, v85 :: v_dual_fmac_f32 v177, s53, v85
        v_dual_fmac_f32 v178, s61, v85 :: v_dual_fmac_f32 v179, s69, v85
        v_dual_fmac_f32 v176, s46, v86 :: v_dual_fmac_f32 v177, s54, v86
        v_dual_fmac_f32 v178, s62, v86 :: v_dual_fmac_f32 v179, s70, v86
        v_dual_fmac_f32 v176, s47, v87 :: v_dual_fmac_f32 v177, s55, v87
        v_dual_fmac_f32 v178, s63, v87 :: v_dual_fmac_f32 v179, s71, v87
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 20, s30
        s_cbranch_scc1 .Lscore_39
        s_mul_i32 s0, s28, 20
        s_mul_i32 s1, s28, 21
        s_mul_i32 s2, s28, 22
        s_mul_i32 s3, s28, 23
        s_load_b256 s[40:47], s[32:33], s0 offset:0
        s_load_b256 s[48:55], s[32:33], s1 offset:0
        s_load_b256 s[56:63], s[32:33], s2 offset:0
        s_load_b256 s[64:71], s[32:33], s3 offset:0
.Lscore_39:
        v_dual_fmac_f32 v176, s72, v88 :: v_dual_fmac_f32 v177, s80, v88
        v_dual_fmac_f32 v178, s88, v88 :: v_dual_fmac_f32 v179, s96, v88
        v_dual_fmac_f32 v176, s73, v89 :: v_dual_fmac_f32 v177, s81, v89
        v_dual_fmac_f32 v178, s89, v89 :: v_dual_fmac_f32 v179, s97, v89
        v_dual_fmac_f32 v176, s74, v90 :: v_dual_fmac_f32 v177, s82, v90
        v_dual_fmac_f32 v178, s90, v90 :: v_dual_fmac_f32 v179, s98, v90
        v_dual_fmac_f32 v176, s75, v91 :: v_dual_fmac_f32 v177, s83, v91
        v_dual_fmac_f32 v178, s91, v91 :: v_dual_fmac_f32 v179, s99, v91
        v_dual_fmac_f32 v176, s76, v92 :: v_dual_fmac_f32 v177, s84, v92
        v_dual_fmac_f32 v178, s92, v92 :: v_dual_fmac_f32 v179, s100, v92
        v_dual_fmac_f32 v176, s77, v93 :: v_dual_fmac_f32 v177, s85, v93
        v_dual_fmac_f32 v178, s93, v93 :: v_dual_fmac_f32 v179, s101, v93
        v_dual_fmac_f32 v176, s78, v94 :: v_dual_fmac_f32 v177, s86, v94
        v_dual_fmac_f32 v178, s94, v94 :: v_dual_fmac_f32 v179, s102, v94
        v_dual_fmac_f32 v176, s79, v95 :: v_dual_fmac_f32 v177, s87, v95
        v_dual_fmac_f32 v178, s95, v95 :: v_dual_fmac_f32 v179, s103, v95
        s_cmp_ge_u32 20, s30
        s_cbranch_scc1 .Lscored
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:32
        s_load_b256 s[80:87], s[32:33], s1 offset:32
        s_load_b256 s[88:95], s[32:33], s2 offset:32
        s_load_b256 s[96:103], s[32:33], s3 offset:32
        v_dual_fmac_f32 v180, s40, v32 :: v_dual_fmac_f32 v181, s48, v32
        v_dual_fmac_f32 v182, s56, v32 :: v_dual_fmac_f32 v183, s64, v32
        v_dual_fmac_f32 v180, s41, v33 :: v_dual_fmac_f32 v181, s49, v33
        v_dual_fmac_f32 v182, s57, v33 :: v_dual_fmac_f32 v183, s65, v33
        v_dual_fmac_f32 v180, s42, v34 :: v_dual_fmac_f32 v181, s50, v34
        v_dual_fmac_f32 v182, s58, v34 :: v_dual_fmac_f32 v183, s66, v34
        v_dual_fmac_f32 v180, s43, v35 :: v_dual_fmac_f32 v181, s51, v35
        v_dual_fmac_f32 v182, s59, v35 :: v_dual_fmac_f32 v183, s67, v35
        v_dual_fmac_f32 v180, s44, v36 :: v_dual_fmac_f32 v181, s52, v36
        v_dual_fmac_f32 v182, s60, v36 :: v_dual_fmac_f32 v183, s68, v36
        v_dual_fmac_f32 v180, s45, v37 :: v_dual_fmac_f32 v181, s53, v37
        v_dual_fmac_f32 v182, s61, v37 :: v_dual_fmac_f32 v183, s69, v37
        v_dual_fmac_f32 v180, s46, v38 :: v_dual_fmac_f32 v181, s54, v38
        v_dual_fmac_f32 v182, s62, v38 :: v_dual_fmac_f32 v183, s70, v38
        v_dual_fmac_f32 v180, s47, v39 :: v_dual_fmac_f32 v181, s55, v39
        v_dual_fmac_f32 v182, s63, v39 :: v_dual_fmac_f32 v183, s71, v39
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:64
        s_load_b256 s[48:55], s[32:33], s1 offset:64
        s_load_b256 s[56:63], s[32:33], s2 offset:64
        s_load_b256 s[64:71], s[32:33], s3 offset:64
        v_dual_fmac_f32 v180, s72, v40 :: v_dual_fmac_f32 v181, s80, v40
        v_dual_fmac_f32 v182, s88, v40 :: v_dual_fmac_f32 v183, s96, v40
        v_dual_fmac_f32 v180, s73, v41 :: v_dual_fmac_f32 v181, s81, v41
        v_dual_fmac_f32 v182, s89, v41 :: v_dual_fmac_f32 v183, s97, v41
        v_dual_fmac_f32 v180, s74, v42 :: v_dual_fmac_f32 v181, s82, v42
        v_dual_fmac_f32 v182, s90, v42 :: v_dual_fmac_f32 v183, s98, v42
        v_dual_fmac_f32 v180, s75, v43 :: v_dual_fmac_f32 v181, s83, v43
        v_dual_fmac_f32 v182, s91, v43 :: v_dual_fmac_f32 v183, s99, v43
        v_dual_fmac_f32 v180, s76, v44 :: v_dual_fmac_f32 v181, s84, v44
        v_dual_fmac_f32 v182, s92, v44 :: v_dual_fmac_f32 v183, s100, v44
        v_dual_fmac_f32 v180, s77, v45 :: v_dual_fmac_f32 v181, s85, v45
        v_dual_fmac_f32 v182, s93, v45 :: v_dual_fmac_f32 v183, s101, v45
        v_dual_fmac_f32 v180, s78, v46 :: v_dual_fmac_f32 v181, s86, v46
        v_dual_fmac_f32 v182, s94, v46 :: v_dual_fmac_f32 v183, s102, v46
        v_dual_fmac_f32 v180, s79, v47 :: v_dual_fmac_f32 v181, s87, v47
        v_dual_fmac_f32 v182, s95, v47 :: v_dual_fmac_f32 v183, s103, v47
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:96
        s_load_b256 s[80:87], s[32:33], s1 offset:96
        s_load_b256 s[88:95], s[32:33], s2 offset:96
        s_load_b256 s[96:103], s[32:33], s3 offset:96
        v_dual_fmac_f32 v180, s40, v48 :: v_dual_fmac_f32 v181, s48, v48
        v_dual_fmac_f32 v182, s56, v48 :: v_dual_fmac_f32 v183, s64, v48
        v_dual_fmac_f32 v180, s41, v49 :: v_dual_fmac_f32 v181, s49, v49
        v_dual_fmac_f32 v182, s57, v49 :: v_dual_fmac_f32 v183, s65, v49
        v_dual_fmac_f32 v180, s42, v50 :: v_dual_fmac_f32 v181, s50, v50
        v_dual_fmac_f32 v182, s58, v50 :: v_dual_fmac_f32 v183, s66, v50
        v_dual_fmac_f32 v180, s43, v51 :: v_dual_fmac_f32 v181, s51, v51
        v_dual_fmac_f32 v182, s59, v51 :: v_dual_fmac_f32 v183, s67, v51
        v_dual_fmac_f32 v180, s44, v52 :: v_dual_fmac_f32 v181, s52, v52
        v_dual_fmac_f32 v182, s60, v52 :: v_dual_fmac_f32 v183, s68, v52
        v_dual_fmac_f32 v180, s45, v53 :: v_dual_fmac_f32 v181, s53, v53
        v_dual_fmac_f32 v182, s61, v53 :: v_dual_fmac_f32 v183, s69, v53
        v_dual_fmac_f32 v180, s46, v54 :: v_dual_fmac_f32 v181, s54, v54
        v_dual_fmac_f32 v182, s62, v54 :: v_dual_fmac_f32 v183, s70, v54
        v_dual_fmac_f32 v180, s47, v55 :: v_dual_fmac_f32 v181, s55, v55
        v_dual_fmac_f32 v182, s63, v55 :: v_dual_fmac_f32 v183, s71, v55
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:128
        s_load_b256 s[48:55], s[32:33], s1 offset:128
        s_load_b256 s[56:63], s[32:33], s2 offset:128
        s_load_b256 s[64:71], s[32:33], s3 offset:128
        v_dual_fmac_f32 v180, s72, v56 :: v_dual_fmac_f32 v181, s80, v56
        v_dual_fmac_f32 v182, s88, v56 :: v_dual_fmac_f32 v183, s96, v56
        v_dual_fmac_f32 v180, s73, v57 :: v_dual_fmac_f32 v181, s81, v57
        v_dual_fmac_f32 v182, s89, v57 :: v_dual_fmac_f32 v183, s97, v57
        v_dual_fmac_f32 v180, s74, v58 :: v_dual_fmac_f32 v181, s82, v58
        v_dual_fmac_f32 v182, s90, v58 :: v_dual_fmac_f32 v183, s98, v58
        v_dual_fmac_f32 v180, s75, v59 :: v_dual_fmac_f32 v181, s83, v59
        v_dual_fmac_f32 v182, s91, v59 :: v_dual_fmac_f32 v183, s99, v59
        v_dual_fmac_f32 v180, s76, v60 :: v_dual_fmac_f32 v181, s84, v60
        v_dual_fmac_f32 v182, s92, v60 :: v_dual_fmac_f32 v183, s100, v60
        v_dual_fmac_f32 v180, s77, v61 :: v_dual_fmac_f32 v181, s85, v61
        v_dual_fmac_f32 v182, s93, v61 :: v_dual_fmac_f32 v183, s101, v61
        v_dual_fmac_f32 v180, s78, v62 :: v_dual_fmac_f32 v181, s86, v62
        v_dual_fmac_f32 v182, s94, v62 :: v_dual_fmac_f32 v183, s102, v62
        v_dual_fmac_f32 v180, s79, v63 :: v_dual_fmac_f32 v181, s87, v63
        v_dual_fmac_f32 v182, s95, v63 :: v_dual_fmac_f32 v183, s103, v63
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:160
        s_load_b256 s[80:87], s[32:33], s1 offset:160
        s_load_b256 s[88:95], s[32:33], s2 offset:160
        s_load_b256 s[96:103], s[32:33], s3 offset:160
        v_dual_fmac_f32 v180, s40, v64 :: v_dual_fmac_f32 v181, s48, v64
        v_dual_fmac_f32 v182, s56, v64 :: v_dual_fmac_f32 v183, s64, v64
        v_dual_fmac_f32 v180, s41, v65 :: v_dual_fmac_f32 v181, s49, v65
        v_dual_fmac_f32 v182, s57, v65 :: v_dual_fmac_f32 v183, s65, v65
        v_dual_fmac_f32 v180, s42, v66 :: v_dual_fmac_f32 v181, s50, v66
        v_dual_fmac_f32 v182, s58, v66 :: v_dual_fmac_f32 v183, s66, v66
        v_dual_fmac_f32 v180, s43, v67 :: v_dual_fmac_f32 v181, s51, v67
        v_dual_fmac_f32 v182, s59, v67 :: v_dual_fmac_f32 v183, s67, v67
        v_dual_fmac_f32 v180, s44, v68 :: v_dual_fmac_f32 v181, s52, v68
        v_dual_fmac_f32 v182, s60, v68 :: v_dual_fmac_f32 v183, s68, v68
        v_dual_fmac_f32 v180, s45, v69 :: v_dual_fmac_f32 v181, s53, v69
        v_dual_fmac_f32 v182, s61, v69 :: v_dual_fmac_f32 v183, s69, v69
        v_dual_fmac_f32 v180, s46, v70 :: v_dual_fmac_f32 v181, s54, v70
        v_dual_fmac_f32 v182, s62, v70 :: v_dual_fmac_f32 v183, s70, v70
        v_dual_fmac_f32 v180, s47, v71 :: v_dual_fmac_f32 v181, s55, v71
        v_dual_fmac_f32 v182, s63, v71 :: v_dual_fmac_f32 v183, s71, v71
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:192
        s_load_b256 s[48:55], s[32:33], s1 offset:192
        s_load_b256 s[56:63], s[32:33], s2 offset:192
        s_load_b256 s[64:71], s[32:33], s3 offset:192
        v_dual_fmac_f32 v180, s72, v72 :: v_dual_fmac_f32 v181, s80, v72
        v_dual_fmac_f32 v182, s88, v72 :: v_dual_fmac_f32 v183, s96, v72
        v_dual_fmac_f32 v180, s73, v73 :: v_dual_fmac_f32 v181, s81, v73
        v_dual_fmac_f32 v182, s89, v73 :: v_dual_fmac_f32 v183, s97, v73
        v_dual_fmac_f32 v180, s74, v74 :: v_dual_fmac_f32 v181, s82, v74
        v_dual_fmac_f32 v182, s90, v74 :: v_dual_fmac_f32 v183, s98, v74
        v_dual_fmac_f32 v180, s75, v75 :: v_dual_fmac_f32 v181, s83, v75
        v_dual_fmac_f32 v182, s91, v75 :: v_dual_fmac_f32 v183, s99, v75
        v_dual_fmac_f32 v180, s76, v76 :: v_dual_fmac_f32 v181, s84, v76
        v_dual_fmac_f32 v182, s92, v76 :: v_dual_fmac_f32 v183, s100, v76
        v_dual_fmac_f32 v180, s77, v77 :: v_dual_fmac_f32 v181, s85, v77
        v_dual_fmac_f32 v182, s93, v77 :: v_dual_fmac_f32 v183, s101, v77
        v_dual_fmac_f32 v180, s78, v78 :: v_dual_fmac_f32 v181, s86, v78
        v_dual_fmac_f32 v182, s94, v78 :: v_dual_fmac_f32 v183, s102, v78
        v_dual_fmac_f32 v180, s79, v79 :: v_dual_fmac_f32 v181, s87, v79
        v_dual_fmac_f32 v182, s95, v79 :: v_dual_fmac_f32 v183, s103, v79
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:224
        s_load_b256 s[80:87], s[32:33], s1 offset:224
        s_load_b256 s[88:95], s[32:33], s2 offset:224
        s_load_b256 s[96:103], s[32:33], s3 offset:224
        v_dual_fmac_f32 v180, s40, v80 :: v_dual_fmac_f32 v181, s48, v80
        v_dual_fmac_f32 v182, s56, v80 :: v_dual_fmac_f32 v183, s64, v80
        v_dual_fmac_f32 v180, s41, v81 :: v_dual_fmac_f32 v181, s49, v81
        v_dual_fmac_f32 v182, s57, v81 :: v_dual_fmac_f32 v183, s65, v81
        v_dual_fmac_f32 v180, s42, v82 :: v_dual_fmac_f32 v181, s50, v82
        v_dual_fmac_f32 v182, s58, v82 :: v_dual_fmac_f32 v183, s66, v82
        v_dual_fmac_f32 v180, s43, v83 :: v_dual_fmac_f32 v181, s51, v83
        v_dual_fmac_f32 v182, s59, v83 :: v_dual_fmac_f32 v183, s67, v83
        v_dual_fmac_f32 v180, s44, v84 :: v_dual_fmac_f32 v181, s52, v84
        v_dual_fmac_f32 v182, s60, v84 :: v_dual_fmac_f32 v183, s68, v84
        v_dual_fmac_f32 v180, s45, v85 :: v_dual_fmac_f32 v181, s53, v85
        v_dual_fmac_f32 v182, s61, v85 :: v_dual_fmac_f32 v183, s69, v85
        v_dual_fmac_f32 v180, s46, v86 :: v_dual_fmac_f32 v181, s54, v86
        v_dual_fmac_f32 v182, s62, v86 :: v_dual_fmac_f32 v183, s70, v86
        v_dual_fmac_f32 v180, s47, v87 :: v_dual_fmac_f32 v181, s55, v87
        v_dual_fmac_f32 v182, s63, v87 :: v_dual_fmac_f32 v183, s71, v87
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 24, s30
        s_cbranch_scc1 .Lscore_47
        s_mul_i32 s0, s28, 24
        s_mul_i32 s1, s28, 25
        s_mul_i32 s2, s28, 26
        s_mul_i32 s3, s28, 27
        s_load_b256 s[40:47], s[32:33], s0 offset:0
        s_load_b256 s[48:55], s[32:33], s1 offset:0
        s_load_b256 s[56:63], s[32:33], s2 offset:0
        s_load_b256 s[64:71], s[32:33], s3 offset:0
.Lscore_47:
        v_dual_fmac_f32 v180, s72, v88 :: v_dual_fmac_f32 v181, s80, v88
        v_dual_fmac_f32 v182, s88, v88 :: v_dual_fmac_f32 v183, s96, v88
        v_dual_fmac_f32 v180, s73, v89 :: v_dual_fmac_f32 v181, s81, v89
        v_dual_fmac_f32 v182, s89, v89 :: v_dual_fmac_f32 v183, s97, v89
        v_dual_fmac_f32 v180, s74, v90 :: v_dual_fmac_f32 v181, s82, v90
        v_dual_fmac_f32 v182, s90, v90 :: v_dual_fmac_f32 v183, s98, v90
        v_dual_fmac_f32 v180, s75, v91 :: v_dual_fmac_f32 v181, s83, v91
        v_dual_fmac_f32 v182, s91, v91 :: v_dual_fmac_f32 v183, s99, v91
        v_dual_fmac_f32 v180, s76, v92 :: v_dual_fmac_f32 v181, s84, v92
        v_dual_fmac_f32 v182, s92, v92 :: v_dual_fmac_f32 v183, s100, v92
        v_dual_fmac_f32 v180, s77, v93 :: v_dual_fmac_f32 v181, s85, v93
        v_dual_fmac_f32 v182, s93, v93 :: v_dual_fmac_f32 v183, s101, v93
        v_dual_fmac_f32 v180, s78, v94 :: v_dual_fmac_f32 v181, s86, v94
        v_dual_fmac_f32 v182, s94, v94 :: v_dual_fmac_f32 v183, s102, v94
        v_dual_fmac_f32 v180, s79, v95 :: v_dual_fmac_f32 v181, s87, v95
        v_dual_fmac_f32 v182, s95, v95 :: v_dual_fmac_f32 v183, s103, v95
        s_cmp_ge_u32 24, s30
        s_cbranch_scc1 .Lscored
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:32
        s_load_b256 s[80:87], s[32:33], s1 offset:32
        s_load_b256 s[88:95], s[32:33], s2 offset:32
        s_load_b256 s[96:103], s[32:33], s3 offset:32
        v_dual_fmac_f32 v184, s40, v32 :: v_dual_fmac_f32 v185, s48, v32
        v_dual_fmac_f32 v186, s56, v32 :: v_dual_fmac_f32 v187, s64, v32
        v_dual_fmac_f32 v184, s41, v33 :: v_dual_fmac_f32 v185, s49, v33
        v_dual_fmac_f32 v186, s57, v33 :: v_dual_fmac_f32 v187, s65, v33
        v_dual_fmac_f32 v184, s42, v34 :: v_dual_fmac_f32 v185, s50, v34
        v_dual_fmac_f32 v186, s58, v34 :: v_dual_fmac_f32 v187, s66, v34
        v_dual_fmac_f32 v184, s43, v35 :: v_dual_fmac_f32 v185, s51, v35
        v_dual_fmac_f32 v186, s59, v35 :: v_dual_fmac_f32 v187, s67, v35
        v_dual_fmac_f32 v184, s44, v36 :: v_dual_fmac_f32 v185, s52, v36
        v_dual_fmac_f32 v186, s60, v36 :: v_dual_fmac_f32 v187, s68, v36
        v_dual_fmac_f32 v184, s45, v37 :: v_dual_fmac_f32 v185, s53, v37
        v_dual_fmac_f32 v186, s61, v37 :: v_dual_fmac_f32 v187, s69, v37
        v_dual_fmac_f32 v184, s46, v38 :: v_dual_fmac_f32 v185, s54, v38
        v_dual_fmac_f32 v186, s62, v38 :: v_dual_fmac_f32 v187, s70, v38
        v_dual_fmac_f32 v184, s47, v39 :: v_dual_fmac_f32 v185, s55, v39
        v_dual_fmac_f32 v186, s63, v39 :: v_dual_fmac_f32 v187, s71, v39
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:64
        s_load_b256 s[48:55], s[32:33], s1 offset:64
        s_load_b256 s[56:63], s[32:33], s2 offset:64
        s_load_b256 s[64:71], s[32:33], s3 offset:64
        v_dual_fmac_f32 v184, s72, v40 :: v_dual_fmac_f32 v185, s80, v40
        v_dual_fmac_f32 v186, s88, v40 :: v_dual_fmac_f32 v187, s96, v40
        v_dual_fmac_f32 v184, s73, v41 :: v_dual_fmac_f32 v185, s81, v41
        v_dual_fmac_f32 v186, s89, v41 :: v_dual_fmac_f32 v187, s97, v41
        v_dual_fmac_f32 v184, s74, v42 :: v_dual_fmac_f32 v185, s82, v42
        v_dual_fmac_f32 v186, s90, v42 :: v_dual_fmac_f32 v187, s98, v42
        v_dual_fmac_f32 v184, s75, v43 :: v_dual_fmac_f32 v185, s83, v43
        v_dual_fmac_f32 v186, s91, v43 :: v_dual_fmac_f32 v187, s99, v43
        v_dual_fmac_f32 v184, s76, v44 :: v_dual_fmac_f32 v185, s84, v44
        v_dual_fmac_f32 v186, s92, v44 :: v_dual_fmac_f32 v187, s100, v44
        v_dual_fmac_f32 v184, s77, v45 :: v_dual_fmac_f32 v185, s85, v45
        v_dual_fmac_f32 v186, s93, v45 :: v_dual_fmac_f32 v187, s101, v45
        v_dual_fmac_f32 v184, s78, v46 :: v_dual_fmac_f32 v185, s86, v46
        v_dual_fmac_f32 v186, s94, v46 :: v_dual_fmac_f32 v187, s102, v46
        v_dual_fmac_f32 v184, s79, v47 :: v_dual_fmac_f32 v185, s87, v47
        v_dual_fmac_f32 v186, s95, v47 :: v_dual_fmac_f32 v187, s103, v47
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:96
        s_load_b256 s[80:87], s[32:33], s1 offset:96
        s_load_b256 s[88:95], s[32:33], s2 offset:96
        s_load_b256 s[96:103], s[32:33], s3 offset:96
        v_dual_fmac_f32 v184, s40, v48 :: v_dual_fmac_f32 v185, s48, v48
        v_dual_fmac_f32 v186, s56, v48 :: v_dual_fmac_f32 v187, s64, v48
        v_dual_fmac_f32 v184, s41, v49 :: v_dual_fmac_f32 v185, s49, v49
        v_dual_fmac_f32 v186, s57, v49 :: v_dual_fmac_f32 v187, s65, v49
        v_dual_fmac_f32 v184, s42, v50 :: v_dual_fmac_f32 v185, s50, v50
        v_dual_fmac_f32 v186, s58, v50 :: v_dual_fmac_f32 v187, s66, v50
        v_dual_fmac_f32 v184, s43, v51 :: v_dual_fmac_f32 v185, s51, v51
        v_dual_fmac_f32 v186, s59, v51 :: v_dual_fmac_f32 v187, s67, v51
        v_dual_fmac_f32 v184, s44, v52 :: v_dual_fmac_f32 v185, s52, v52
        v_dual_fmac_f32 v186, s60, v52 :: v_dual_fmac_f32 v187, s68, v52
        v_dual_fmac_f32 v184, s45, v53 :: v_dual_fmac_f32 v185, s53, v53
        v_dual_fmac_f32 v186, s61, v53 :: v_dual_fmac_f32 v187, s69, v53
        v_dual_fmac_f32 v184, s46, v54 :: v_dual_fmac_f32 v185, s54, v54
        v_dual_fmac_f32 v186, s62, v54 :: v_dual_fmac_f32 v187, s70, v54
        v_dual_fmac_f32 v184, s47, v55 :: v_dual_fmac_f32 v185, s55, v55
        v_dual_fmac_f32 v186, s63, v55 :: v_dual_fmac_f32 v187, s71, v55
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:128
        s_load_b256 s[48:55], s[32:33], s1 offset:128
        s_load_b256 s[56:63], s[32:33], s2 offset:128
        s_load_b256 s[64:71], s[32:33], s3 offset:128
        v_dual_fmac_f32 v184, s72, v56 :: v_dual_fmac_f32 v185, s80, v56
        v_dual_fmac_f32 v186, s88, v56 :: v_dual_fmac_f32 v187, s96, v56
        v_dual_fmac_f32 v184, s73, v57 :: v_dual_fmac_f32 v185, s81, v57
        v_dual_fmac_f32 v186, s89, v57 :: v_dual_fmac_f32 v187, s97, v57
        v_dual_fmac_f32 v184, s74, v58 :: v_dual_fmac_f32 v185, s82, v58
        v_dual_fmac_f32 v186, s90, v58 :: v_dual_fmac_f32 v187, s98, v58
        v_dual_fmac_f32 v184, s75, v59 :: v_dual_fmac_f32 v185, s83, v59
        v_dual_fmac_f32 v186, s91, v59 :: v_dual_fmac_f32 v187, s99, v59
        v_dual_fmac_f32 v184, s76, v60 :: v_dual_fmac_f32 v185, s84, v60
        v_dual_fmac_f32 v186, s92, v60 :: v_dual_fmac_f32 v187, s100, v60
        v_dual_fmac_f32 v184, s77, v61 :: v_dual_fmac_f32 v185, s85, v61
        v_dual_fmac_f32 v186, s93, v61 :: v_dual_fmac_f32 v187, s101, v61
        v_dual_fmac_f32 v184, s78, v62 :: v_dual_fmac_f32 v185, s86, v62
        v_dual_fmac_f32 v186, s94, v62 :: v_dual_fmac_f32 v187, s102, v62
        v_dual_fmac_f32 v184, s79, v63 :: v_dual_fmac_f32 v185, s87, v63
        v_dual_fmac_f32 v186, s95, v63 :: v_dual_fmac_f32 v187, s103, v63
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:160
        s_load_b256 s[80:87], s[32:33], s1 offset:160
        s_load_b256 s[88:95], s[32:33], s2 offset:160
        s_load_b256 s[96:103], s[32:33], s3 offset:160
        v_dual_fmac_f32 v184, s40, v64 :: v_dual_fmac_f32 v185, s48, v64
        v_dual_fmac_f32 v186, s56, v64 :: v_dual_fmac_f32 v187, s64, v64
        v_dual_fmac_f32 v184, s41, v65 :: v_dual_fmac_f32 v185, s49, v65
        v_dual_fmac_f32 v186, s57, v65 :: v_dual_fmac_f32 v187, s65, v65
        v_dual_fmac_f32 v184, s42, v66 :: v_dual_fmac_f32 v185, s50, v66
        v_dual_fmac_f32 v186, s58, v66 :: v_dual_fmac_f32 v187, s66, v66
        v_dual_fmac_f32 v184, s43, v67 :: v_dual_fmac_f32 v185, s51, v67
        v_dual_fmac_f32 v186, s59, v67 :: v_dual_fmac_f32 v187, s67, v67
        v_dual_fmac_f32 v184, s44, v68 :: v_dual_fmac_f32 v185, s52, v68
        v_dual_fmac_f32 v186, s60, v68 :: v_dual_fmac_f32 v187, s68, v68
        v_dual_fmac_f32 v184, s45, v69 :: v_dual_fmac_f32 v185, s53, v69
        v_dual_fmac_f32 v186, s61, v69 :: v_dual_fmac_f32 v187, s69, v69
        v_dual_fmac_f32 v184, s46, v70 :: v_dual_fmac_f32 v185, s54, v70
        v_dual_fmac_f32 v186, s62, v70 :: v_dual_fmac_f32 v187, s70, v70
        v_dual_fmac_f32 v184, s47, v71 :: v_dual_fmac_f32 v185, s55, v71
        v_dual_fmac_f32 v186, s63, v71 :: v_dual_fmac_f32 v187, s71, v71
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:192
        s_load_b256 s[48:55], s[32:33], s1 offset:192
        s_load_b256 s[56:63], s[32:33], s2 offset:192
        s_load_b256 s[64:71], s[32:33], s3 offset:192
        v_dual_fmac_f32 v184, s72, v72 :: v_dual_fmac_f32 v185, s80, v72
        v_dual_fmac_f32 v186, s88, v72 :: v_dual_fmac_f32 v187, s96, v72
        v_dual_fmac_f32 v184, s73, v73 :: v_dual_fmac_f32 v185, s81, v73
        v_dual_fmac_f32 v186, s89, v73 :: v_dual_fmac_f32 v187, s97, v73
        v_dual_fmac_f32 v184, s74, v74 :: v_dual_fmac_f32 v185, s82, v74
        v_dual_fmac_f32 v186, s90, v74 :: v_dual_fmac_f32 v187, s98, v74
        v_dual_fmac_f32 v184, s75, v75 :: v_dual_fmac_f32 v185, s83, v75
        v_dual_fmac_f32 v186, s91, v75 :: v_dual_fmac_f32 v187, s99, v75
        v_dual_fmac_f32 v184, s76, v76 :: v_dual_fmac_f32 v185, s84, v76
        v_dual_fmac_f32 v186, s92, v76 :: v_dual_fmac_f32 v187, s100, v76
        v_dual_fmac_f32 v184, s77, v77 :: v_dual_fmac_f32 v185, s85, v77
        v_dual_fmac_f32 v186, s93, v77 :: v_dual_fmac_f32 v187, s101, v77
        v_dual_fmac_f32 v184, s78, v78 :: v_dual_fmac_f32 v185, s86, v78
        v_dual_fmac_f32 v186, s94, v78 :: v_dual_fmac_f32 v187, s102, v78
        v_dual_fmac_f32 v184, s79, v79 :: v_dual_fmac_f32 v185, s87, v79
        v_dual_fmac_f32 v186, s95, v79 :: v_dual_fmac_f32 v187, s103, v79
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:224
        s_load_b256 s[80:87], s[32:33], s1 offset:224
        s_load_b256 s[88:95], s[32:33], s2 offset:224
        s_load_b256 s[96:103], s[32:33], s3 offset:224
        v_dual_fmac_f32 v184, s40, v80 :: v_dual_fmac_f32 v185, s48, v80
        v_dual_fmac_f32 v186, s56, v80 :: v_dual_fmac_f32 v187, s64, v80
        v_dual_fmac_f32 v184, s41, v81 :: v_dual_fmac_f32 v185, s49, v81
        v_dual_fmac_f32 v186, s57, v81 :: v_dual_fmac_f32 v187, s65, v81
        v_dual_fmac_f32 v184, s42, v82 :: v_dual_fmac_f32 v185, s50, v82
        v_dual_fmac_f32 v186, s58, v82 :: v_dual_fmac_f32 v187, s66, v82
        v_dual_fmac_f32 v184, s43, v83 :: v_dual_fmac_f32 v185, s51, v83
        v_dual_fmac_f32 v186, s59, v83 :: v_dual_fmac_f32 v187, s67, v83
        v_dual_fmac_f32 v184, s44, v84 :: v_dual_fmac_f32 v185, s52, v84
        v_dual_fmac_f32 v186, s60, v84 :: v_dual_fmac_f32 v187, s68, v84
        v_dual_fmac_f32 v184, s45, v85 :: v_dual_fmac_f32 v185, s53, v85
        v_dual_fmac_f32 v186, s61, v85 :: v_dual_fmac_f32 v187, s69, v85
        v_dual_fmac_f32 v184, s46, v86 :: v_dual_fmac_f32 v185, s54, v86
        v_dual_fmac_f32 v186, s62, v86 :: v_dual_fmac_f32 v187, s70, v86
        v_dual_fmac_f32 v184, s47, v87 :: v_dual_fmac_f32 v185, s55, v87
        v_dual_fmac_f32 v186, s63, v87 :: v_dual_fmac_f32 v187, s71, v87
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 28, s30
        s_cbranch_scc1 .Lscore_55
        s_mul_i32 s0, s28, 28
        s_mul_i32 s1, s28, 29
        s_mul_i32 s2, s28, 30
        s_mul_i32 s3, s28, 31
        s_load_b256 s[40:47], s[32:33], s0 offset:0
        s_load_b256 s[48:55], s[32:33], s1 offset:0
        s_load_b256 s[56:63], s[32:33], s2 offset:0
        s_load_b256 s[64:71], s[32:33], s3 offset:0
.Lscore_55:
        v_dual_fmac_f32 v184, s72, v88 :: v_dual_fmac_f32 v185, s80, v88
        v_dual_fmac_f32 v186, s88, v88 :: v_dual_fmac_f32 v187, s96, v88
        v_dual_fmac_f32 v184, s73, v89 :: v_dual_fmac_f32 v185, s81, v89
        v_dual_fmac_f32 v186, s89, v89 :: v_dual_fmac_f32 v187, s97, v89
        v_dual_fmac_f32 v184, s74, v90 :: v_dual_fmac_f32 v185, s82, v90
        v_dual_fmac_f32 v186, s90, v90 :: v_dual_fmac_f32 v187, s98, v90
        v_dual_fmac_f32 v184, s75, v91 :: v_dual_fmac_f32 v185, s83, v91
        v_dual_fmac_f32 v186, s91, v91 :: v_dual_fmac_f32 v187, s99, v91
        v_dual_fmac_f32 v184, s76, v92 :: v_dual_fmac_f32 v185, s84, v92
        v_dual_fmac_f32 v186, s92, v92 :: v_dual_fmac_f32 v187, s100, v92
        v_dual_fmac_f32 v184, s77, v93 :: v_dual_fmac_f32 v185, s85, v93
        v_dual_fmac_f32 v186, s93, v93 :: v_dual_fmac_f32 v187, s101, v93
        v_dual_fmac_f32 v184, s78, v94 :: v_dual_fmac_f32 v185, s86, v94
        v_dual_fmac_f32 v186, s94, v94 :: v_dual_fmac_f32 v187, s102, v94
        v_dual_fmac_f32 v184, s79, v95 :: v_dual_fmac_f32 v185, s87, v95
        v_dual_fmac_f32 v186, s95, v95 :: v_dual_fmac_f32 v187, s103, v95
        s_cmp_ge_u32 28, s30
        s_cbranch_scc1 .Lscored
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:32
        s_load_b256 s[80:87], s[32:33], s1 offset:32
        s_load_b256 s[88:95], s[32:33], s2 offset:32
        s_load_b256 s[96:103], s[32:33], s3 offset:32
        v_dual_fmac_f32 v188, s40, v32 :: v_dual_fmac_f32 v189, s48, v32
        v_dual_fmac_f32 v190, s56, v32 :: v_dual_fmac_f32 v191, s64, v32
        v_dual_fmac_f32 v188, s41, v33 :: v_dual_fmac_f32 v189, s49, v33
        v_dual_fmac_f32 v190, s57, v33 :: v_dual_fmac_f32 v191, s65, v33
        v_dual_fmac_f32 v188, s42, v34 :: v_dual_fmac_f32 v189, s50, v34
        v_dual_fmac_f32 v190, s58, v34 :: v_dual_fmac_f32 v191, s66, v34
        v_dual_fmac_f32 v188, s43, v35 :: v_dual_fmac_f32 v189, s51, v35
        v_dual_fmac_f32 v190, s59, v35 :: v_dual_fmac_f32 v191, s67, v35
        v_dual_fmac_f32 v188, s44, v36 :: v_dual_fmac_f32 v189, s52, v36
        v_dual_fmac_f32 v190, s60, v36 :: v_dual_fmac_f32 v191, s68, v36
        v_dual_fmac_f32 v188, s45, v37 :: v_dual_fmac_f32 v189, s53, v37
        v_dual_fmac_f32 v190, s61, v37 :: v_dual_fmac_f32 v191, s69, v37
        v_dual_fmac_f32 v188, s46, v38 :: v_dual_fmac_f32 v189, s54, v38
        v_dual_fmac_f32 v190, s62, v38 :: v_dual_fmac_f32 v191, s70, v38
        v_dual_fmac_f32 v188, s47, v39 :: v_dual_fmac_f32 v189, s55, v39
        v_dual_fmac_f32 v190, s63, v39 :: v_dual_fmac_f32 v191, s71, v39
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:64
        s_load_b256 s[48:55], s[32:33], s1 offset:64
        s_load_b256 s[56:63], s[32:33], s2 offset:64
        s_load_b256 s[64:71], s[32:33], s3 offset:64
        v_dual_fmac_f32 v188, s72, v40 :: v_dual_fmac_f32 v189, s80, v40
        v_dual_fmac_f32 v190, s88, v40 :: v_dual_fmac_f32 v191, s96, v40
        v_dual_fmac_f32 v188, s73, v41 :: v_dual_fmac_f32 v189, s81, v41
        v_dual_fmac_f32 v190, s89, v41 :: v_dual_fmac_f32 v191, s97, v41
        v_dual_fmac_f32 v188, s74, v42 :: v_dual_fmac_f32 v189, s82, v42
        v_dual_fmac_f32 v190, s90, v42 :: v_dual_fmac_f32 v191, s98, v42
        v_dual_fmac_f32 v188, s75, v43 :: v_dual_fmac_f32 v189, s83, v43
        v_dual_fmac_f32 v190, s91, v43 :: v_dual_fmac_f32 v191, s99, v43
        v_dual_fmac_f32 v188, s76, v44 :: v_dual_fmac_f32 v189, s84, v44
        v_dual_fmac_f32 v190, s92, v44 :: v_dual_fmac_f32 v191, s100, v44
        v_dual_fmac_f32 v188, s77, v45 :: v_dual_fmac_f32 v189, s85, v45
        v_dual_fmac_f32 v190, s93, v45 :: v_dual_fmac_f32 v191, s101, v45
        v_dual_fmac_f32 v188, s78, v46 :: v_dual_fmac_f32 v189, s86, v46
        v_dual_fmac_f32 v190, s94, v46 :: v_dual_fmac_f32 v191, s102, v46
        v_dual_fmac_f32 v188, s79, v47 :: v_dual_fmac_f32 v189, s87, v47
        v_dual_fmac_f32 v190, s95, v47 :: v_dual_fmac_f32 v191, s103, v47
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:96
        s_load_b256 s[80:87], s[32:33], s1 offset:96
        s_load_b256 s[88:95], s[32:33], s2 offset:96
        s_load_b256 s[96:103], s[32:33], s3 offset:96
        v_dual_fmac_f32 v188, s40, v48 :: v_dual_fmac_f32 v189, s48, v48
        v_dual_fmac_f32 v190, s56, v48 :: v_dual_fmac_f32 v191, s64, v48
        v_dual_fmac_f32 v188, s41, v49 :: v_dual_fmac_f32 v189, s49, v49
        v_dual_fmac_f32 v190, s57, v49 :: v_dual_fmac_f32 v191, s65, v49
        v_dual_fmac_f32 v188, s42, v50 :: v_dual_fmac_f32 v189, s50, v50
        v_dual_fmac_f32 v190, s58, v50 :: v_dual_fmac_f32 v191, s66, v50
        v_dual_fmac_f32 v188, s43, v51 :: v_dual_fmac_f32 v189, s51, v51
        v_dual_fmac_f32 v190, s59, v51 :: v_dual_fmac_f32 v191, s67, v51
        v_dual_fmac_f32 v188, s44, v52 :: v_dual_fmac_f32 v189, s52, v52
        v_dual_fmac_f32 v190, s60, v52 :: v_dual_fmac_f32 v191, s68, v52
        v_dual_fmac_f32 v188, s45, v53 :: v_dual_fmac_f32 v189, s53, v53
        v_dual_fmac_f32 v190, s61, v53 :: v_dual_fmac_f32 v191, s69, v53
        v_dual_fmac_f32 v188, s46, v54 :: v_dual_fmac_f32 v189, s54, v54
        v_dual_fmac_f32 v190, s62, v54 :: v_dual_fmac_f32 v191, s70, v54
        v_dual_fmac_f32 v188, s47, v55 :: v_dual_fmac_f32 v189, s55, v55
        v_dual_fmac_f32 v190, s63, v55 :: v_dual_fmac_f32 v191, s71, v55
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:128
        s_load_b256 s[48:55], s[32:33], s1 offset:128
        s_load_b256 s[56:63], s[32:33], s2 offset:128
        s_load_b256 s[64:71], s[32:33], s3 offset:128
        v_dual_fmac_f32 v188, s72, v56 :: v_dual_fmac_f32 v189, s80, v56
        v_dual_fmac_f32 v190, s88, v56 :: v_dual_fmac_f32 v191, s96, v56
        v_dual_fmac_f32 v188, s73, v57 :: v_dual_fmac_f32 v189, s81, v57
        v_dual_fmac_f32 v190, s89, v57 :: v_dual_fmac_f32 v191, s97, v57
        v_dual_fmac_f32 v188, s74, v58 :: v_dual_fmac_f32 v189, s82, v58
        v_dual_fmac_f32 v190, s90, v58 :: v_dual_fmac_f32 v191, s98, v58
        v_dual_fmac_f32 v188, s75, v59 :: v_dual_fmac_f32 v189, s83, v59
        v_dual_fmac_f32 v190, s91, v59 :: v_dual_fmac_f32 v191, s99, v59
        v_dual_fmac_f32 v188, s76, v60 :: v_dual_fmac_f32 v189, s84, v60
        v_dual_fmac_f32 v190, s92, v60 :: v_dual_fmac_f32 v191, s100, v60
        v_dual_fmac_f32 v188, s77, v61 :: v_dual_fmac_f32 v189, s85, v61
        v_dual_fmac_f32 v190, s93, v61 :: v_dual_fmac_f32 v191, s101, v61
        v_dual_fmac_f32 v188, s78, v62 :: v_dual_fmac_f32 v189, s86, v62
        v_dual_fmac_f32 v190, s94, v62 :: v_dual_fmac_f32 v191, s102, v62
        v_dual_fmac_f32 v188, s79, v63 :: v_dual_fmac_f32 v189, s87, v63
        v_dual_fmac_f32 v190, s95, v63 :: v_dual_fmac_f32 v191, s103, v63
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:160
        s_load_b256 s[80:87], s[32:33], s1 offset:160
        s_load_b256 s[88:95], s[32:33], s2 offset:160
        s_load_b256 s[96:103], s[32:33], s3 offset:160
        v_dual_fmac_f32 v188, s40, v64 :: v_dual_fmac_f32 v189, s48, v64
        v_dual_fmac_f32 v190, s56, v64 :: v_dual_fmac_f32 v191, s64, v64
        v_dual_fmac_f32 v188, s41, v65 :: v_dual_fmac_f32 v189, s49, v65
        v_dual_fmac_f32 v190, s57, v65 :: v_dual_fmac_f32 v191, s65, v65
        v_dual_fmac_f32 v188, s42, v66 :: v_dual_fmac_f32 v189, s50, v66
        v_dual_fmac_f32 v190, s58, v66 :: v_dual_fmac_f32 v191, s66, v66
        v_dual_fmac_f32 v188, s43, v67 :: v_dual_fmac_f32 v189, s51, v67
        v_dual_fmac_f32 v190, s59, v67 :: v_dual_fmac_f32 v191, s67, v67
        v_dual_fmac_f32 v188, s44, v68 :: v_dual_fmac_f32 v189, s52, v68
        v_dual_fmac_f32 v190, s60, v68 :: v_dual_fmac_f32 v191, s68, v68
        v_dual_fmac_f32 v188, s45, v69 :: v_dual_fmac_f32 v189, s53, v69
        v_dual_fmac_f32 v190, s61, v69 :: v_dual_fmac_f32 v191, s69, v69
        v_dual_fmac_f32 v188, s46, v70 :: v_dual_fmac_f32 v189, s54, v70
        v_dual_fmac_f32 v190, s62, v70 :: v_dual_fmac_f32 v191, s70, v70
        v_dual_fmac_f32 v188, s47, v71 :: v_dual_fmac_f32 v189, s55, v71
        v_dual_fmac_f32 v190, s63, v71 :: v_dual_fmac_f32 v191, s71, v71
        s_wait_kmcnt 0x0
        s_load_b256 s[40:47], s[32:33], s0 offset:192
        s_load_b256 s[48:55], s[32:33], s1 offset:192
        s_load_b256 s[56:63], s[32:33], s2 offset:192
        s_load_b256 s[64:71], s[32:33], s3 offset:192
        v_dual_fmac_f32 v188, s72, v72 :: v_dual_fmac_f32 v189, s80, v72
        v_dual_fmac_f32 v190, s88, v72 :: v_dual_fmac_f32 v191, s96, v72
        v_dual_fmac_f32 v188, s73, v73 :: v_dual_fmac_f32 v189, s81, v73
        v_dual_fmac_f32 v190, s89, v73 :: v_dual_fmac_f32 v191, s97, v73
        v_dual_fmac_f32 v188, s74, v74 :: v_dual_fmac_f32 v189, s82, v74
        v_dual_fmac_f32 v190, s90, v74 :: v_dual_fmac_f32 v191, s98, v74
        v_dual_fmac_f32 v188, s75, v75 :: v_dual_fmac_f32 v189, s83, v75
        v_dual_fmac_f32 v190, s91, v75 :: v_dual_fmac_f32 v191, s99, v75
        v_dual_fmac_f32 v188, s76, v76 :: v_dual_fmac_f32 v189, s84, v76
        v_dual_fmac_f32 v190, s92, v76 :: v_dual_fmac_f32 v191, s100, v76
        v_dual_fmac_f32 v188, s77, v77 :: v_dual_fmac_f32 v189, s85, v77
        v_dual_fmac_f32 v190, s93, v77 :: v_dual_fmac_f32 v191, s101, v77
        v_dual_fmac_f32 v188, s78, v78 :: v_dual_fmac_f32 v189, s86, v78
        v_dual_fmac_f32 v190, s94, v78 :: v_dual_fmac_f32 v191, s102, v78
        v_dual_fmac_f32 v188, s79, v79 :: v_dual_fmac_f32 v189, s87, v79
        v_dual_fmac_f32 v190, s95, v79 :: v_dual_fmac_f32 v191, s103, v79
        s_wait_kmcnt 0x0
        s_load_b256 s[72:79], s[32:33], s0 offset:224
        s_load_b256 s[80:87], s[32:33], s1 offset:224
        s_load_b256 s[88:95], s[32:33], s2 offset:224
        s_load_b256 s[96:103], s[32:33], s3 offset:224
        v_dual_fmac_f32 v188, s40, v80 :: v_dual_fmac_f32 v189, s48, v80
        v_dual_fmac_f32 v190, s56, v80 :: v_dual_fmac_f32 v191, s64, v80
        v_dual_fmac_f32 v188, s41, v81 :: v_dual_fmac_f32 v189, s49, v81
        v_dual_fmac_f32 v190, s57, v81 :: v_dual_fmac_f32 v191, s65, v81
        v_dual_fmac_f32 v188, s42, v82 :: v_dual_fmac_f32 v189, s50, v82
        v_dual_fmac_f32 v190, s58, v82 :: v_dual_fmac_f32 v191, s66, v82
        v_dual_fmac_f32 v188, s43, v83 :: v_dual_fmac_f32 v189, s51, v83
        v_dual_fmac_f32 v190, s59, v83 :: v_dual_fmac_f32 v191, s67, v83
        v_dual_fmac_f32 v188, s44, v84 :: v_dual_fmac_f32 v189, s52, v84
        v_dual_fmac_f32 v190, s60, v84 :: v_dual_fmac_f32 v191, s68, v84
        v_dual_fmac_f32 v188, s45, v85 :: v_dual_fmac_f32 v189, s53, v85
        v_dual_fmac_f32 v190, s61, v85 :: v_dual_fmac_f32 v191, s69, v85
        v_dual_fmac_f32 v188, s46, v86 :: v_dual_fmac_f32 v189, s54, v86
        v_dual_fmac_f32 v190, s62, v86 :: v_dual_fmac_f32 v191, s70, v86
        v_dual_fmac_f32 v188, s47, v87 :: v_dual_fmac_f32 v189, s55, v87
        v_dual_fmac_f32 v190, s63, v87 :: v_dual_fmac_f32 v191, s71, v87
        s_wait_kmcnt 0x0
        v_dual_fmac_f32 v188, s72, v88 :: v_dual_fmac_f32 v189, s80, v88
        v_dual_fmac_f32 v190, s88, v88 :: v_dual_fmac_f32 v191, s96, v88
        v_dual_fmac_f32 v188, s73, v89 :: v_dual_fmac_f32 v189, s81, v89
        v_dual_fmac_f32 v190, s89, v89 :: v_dual_fmac_f32 v191, s97, v89
        v_dual_fmac_f32 v188, s74, v90 :: v_dual_fmac_f32 v189, s82, v90
        v_dual_fmac_f32 v190, s90, v90 :: v_dual_fmac_f32 v191, s98, v90
        v_dual_fmac_f32 v188, s75, v91 :: v_dual_fmac_f32 v189, s83, v91
        v_dual_fmac_f32 v190, s91, v91 :: v_dual_fmac_f32 v191, s99, v91
        v_dual_fmac_f32 v188, s76, v92 :: v_dual_fmac_f32 v189, s84, v92
        v_dual_fmac_f32 v190, s92, v92 :: v_dual_fmac_f32 v191, s100, v92
        v_dual_fmac_f32 v188, s77, v93 :: v_dual_fmac_f32 v189, s85, v93
        v_dual_fmac_f32 v190, s93, v93 :: v_dual_fmac_f32 v191, s101, v93
        v_dual_fmac_f32 v188, s78, v94 :: v_dual_fmac_f32 v189, s86, v94
        v_dual_fmac_f32 v190, s94, v94 :: v_dual_fmac_f32 v191, s102, v94
        v_dual_fmac_f32 v188, s79, v95 :: v_dual_fmac_f32 v189, s87, v95
        v_dual_fmac_f32 v190, s95, v95 :: v_dual_fmac_f32 v191, s103, v95
.Lscored:
        s_wait_kmcnt 0x0
        // t = s c; a key past the sequence scores -inf (the last tile only)
        v_dual_mul_f32 v160, s18, v160 :: v_dual_mul_f32 v161, s18, v161
        v_dual_mul_f32 v162, s18, v162 :: v_dual_mul_f32 v163, s18, v163
        v_dual_mul_f32 v164, s18, v164 :: v_dual_mul_f32 v165, s18, v165
        v_dual_mul_f32 v166, s18, v166 :: v_dual_mul_f32 v167, s18, v167
        v_dual_mul_f32 v168, s18, v168 :: v_dual_mul_f32 v169, s18, v169
        v_dual_mul_f32 v170, s18, v170 :: v_dual_mul_f32 v171, s18, v171
        v_dual_mul_f32 v172, s18, v172 :: v_dual_mul_f32 v173, s18, v173
        v_dual_mul_f32 v174, s18, v174 :: v_dual_mul_f32 v175, s18, v175
        v_dual_mul_f32 v176, s18, v176 :: v_dual_mul_f32 v177, s18, v177
        v_dual_mul_f32 v178, s18, v178 :: v_dual_mul_f32 v179, s18, v179
        v_dual_mul_f32 v180, s18, v180 :: v_dual_mul_f32 v181, s18, v181
        v_dual_mul_f32 v182, s18, v182 :: v_dual_mul_f32 v183, s18, v183
        v_dual_mul_f32 v184, s18, v184 :: v_dual_mul_f32 v185, s18, v185
        v_dual_mul_f32 v186, s18, v186 :: v_dual_mul_f32 v187, s18, v187
        v_dual_mul_f32 v188, s18, v188 :: v_dual_mul_f32 v189, s18, v189
        v_dual_mul_f32 v190, s18, v190 :: v_dual_mul_f32 v191, s18, v191
        s_cmp_ge_u32 s30, 32
        s_cbranch_scc1 .Lwhole
        s_cmp_lt_u32 1, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v161, 0xff800000, v161, s37
        s_cmp_lt_u32 2, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v162, 0xff800000, v162, s37
        s_cmp_lt_u32 3, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v163, 0xff800000, v163, s37
        s_cmp_lt_u32 4, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v164, 0xff800000, v164, s37
        s_cmp_lt_u32 5, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v165, 0xff800000, v165, s37
        s_cmp_lt_u32 6, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v166, 0xff800000, v166, s37
        s_cmp_lt_u32 7, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v167, 0xff800000, v167, s37
        s_cmp_lt_u32 8, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v168, 0xff800000, v168, s37
        s_cmp_lt_u32 9, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v169, 0xff800000, v169, s37
        s_cmp_lt_u32 10, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v170, 0xff800000, v170, s37
        s_cmp_lt_u32 11, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v171, 0xff800000, v171, s37
        s_cmp_lt_u32 12, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v172, 0xff800000, v172, s37
        s_cmp_lt_u32 13, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v173, 0xff800000, v173, s37
        s_cmp_lt_u32 14, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v174, 0xff800000, v174, s37
        s_cmp_lt_u32 15, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v175, 0xff800000, v175, s37
        s_cmp_lt_u32 16, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v176, 0xff800000, v176, s37
        s_cmp_lt_u32 17, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v177, 0xff800000, v177, s37
        s_cmp_lt_u32 18, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v178, 0xff800000, v178, s37
        s_cmp_lt_u32 19, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v179, 0xff800000, v179, s37
        s_cmp_lt_u32 20, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v180, 0xff800000, v180, s37
        s_cmp_lt_u32 21, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v181, 0xff800000, v181, s37
        s_cmp_lt_u32 22, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v182, 0xff800000, v182, s37
        s_cmp_lt_u32 23, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v183, 0xff800000, v183, s37
        s_cmp_lt_u32 24, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v184, 0xff800000, v184, s37
        s_cmp_lt_u32 25, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v185, 0xff800000, v185, s37
        s_cmp_lt_u32 26, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v186, 0xff800000, v186, s37
        s_cmp_lt_u32 27, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v187, 0xff800000, v187, s37
        s_cmp_lt_u32 28, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v188, 0xff800000, v188, s37
        s_cmp_lt_u32 29, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v189, 0xff800000, v189, s37
        s_cmp_lt_u32 30, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v190, 0xff800000, v190, s37
        s_cmp_lt_u32 31, s30
        s_cselect_b32 s37, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v191, 0xff800000, v191, s37
.Lwhole:
        // v194 = the tile's maximum, a fixed tree; v195 = the running maximum m'
        v_max_num_f32 v196, v160, v161
        v_max_num_f32 v197, v162, v163
        v_max_num_f32 v198, v164, v165
        v_max_num_f32 v199, v166, v167
        v_max_num_f32 v200, v168, v169
        v_max_num_f32 v201, v170, v171
        v_max_num_f32 v202, v172, v173
        v_max_num_f32 v203, v174, v175
        v_max_num_f32 v204, v176, v177
        v_max_num_f32 v205, v178, v179
        v_max_num_f32 v206, v180, v181
        v_max_num_f32 v207, v182, v183
        v_max_num_f32 v208, v184, v185
        v_max_num_f32 v209, v186, v187
        v_max_num_f32 v210, v188, v189
        v_max_num_f32 v211, v190, v191
        v_max_num_f32 v212, v196, v197
        v_max_num_f32 v213, v198, v199
        v_max_num_f32 v214, v200, v201
        v_max_num_f32 v215, v202, v203
        v_max_num_f32 v216, v204, v205
        v_max_num_f32 v217, v206, v207
        v_max_num_f32 v218, v208, v209
        v_max_num_f32 v219, v210, v211
        v_max_num_f32 v196, v212, v213
        v_max_num_f32 v197, v214, v215
        v_max_num_f32 v198, v216, v217
        v_max_num_f32 v199, v218, v219
        v_max_num_f32 v212, v196, v197
        v_max_num_f32 v213, v198, v199
        v_max_num_f32 v196, v212, v213
        v_max_num_f32 v195, v192, v196
        // v194 = alpha = 2^(m - m'); m = m'
        v_sub_f32 v194, v192, v195
        v_exp_f32 v194, v194
        v_mov_b32 v192, v195
        // p = 2^(t - m')
        v_sub_f32 v160, v160, v195
        v_sub_f32 v161, v161, v195
        v_sub_f32 v162, v162, v195
        v_sub_f32 v163, v163, v195
        v_sub_f32 v164, v164, v195
        v_sub_f32 v165, v165, v195
        v_sub_f32 v166, v166, v195
        v_sub_f32 v167, v167, v195
        v_sub_f32 v168, v168, v195
        v_sub_f32 v169, v169, v195
        v_sub_f32 v170, v170, v195
        v_sub_f32 v171, v171, v195
        v_sub_f32 v172, v172, v195
        v_sub_f32 v173, v173, v195
        v_sub_f32 v174, v174, v195
        v_sub_f32 v175, v175, v195
        v_sub_f32 v176, v176, v195
        v_sub_f32 v177, v177, v195
        v_sub_f32 v178, v178, v195
        v_sub_f32 v179, v179, v195
        v_sub_f32 v180, v180, v195
        v_sub_f32 v181, v181, v195
        v_sub_f32 v182, v182, v195
        v_sub_f32 v183, v183, v195
        v_sub_f32 v184, v184, v195
        v_sub_f32 v185, v185, v195
        v_sub_f32 v186, v186, v195
        v_sub_f32 v187, v187, v195
        v_sub_f32 v188, v188, v195
        v_sub_f32 v189, v189, v195
        v_sub_f32 v190, v190, v195
        v_sub_f32 v191, v191, v195
        v_exp_f32 v160, v160
        v_exp_f32 v161, v161
        v_exp_f32 v162, v162
        v_exp_f32 v163, v163
        v_exp_f32 v164, v164
        v_exp_f32 v165, v165
        v_exp_f32 v166, v166
        v_exp_f32 v167, v167
        v_exp_f32 v168, v168
        v_exp_f32 v169, v169
        v_exp_f32 v170, v170
        v_exp_f32 v171, v171
        v_exp_f32 v172, v172
        v_exp_f32 v173, v173
        v_exp_f32 v174, v174
        v_exp_f32 v175, v175
        v_exp_f32 v176, v176
        v_exp_f32 v177, v177
        v_exp_f32 v178, v178
        v_exp_f32 v179, v179
        v_exp_f32 v180, v180
        v_exp_f32 v181, v181
        v_exp_f32 v182, v182
        v_exp_f32 v183, v183
        v_exp_f32 v184, v184
        v_exp_f32 v185, v185
        v_exp_f32 v186, v186
        v_exp_f32 v187, v187
        v_exp_f32 v188, v188
        v_exp_f32 v189, v189
        v_exp_f32 v190, v190
        v_exp_f32 v191, v191
        // l = l alpha, then + p key by key ascending (a key past the sequence weighs +0)
        v_mul_f32 v193, v193, v194
        v_add_f32 v193, v193, v160
        v_add_f32 v193, v193, v161
        v_add_f32 v193, v193, v162
        v_add_f32 v193, v193, v163
        v_add_f32 v193, v193, v164
        v_add_f32 v193, v193, v165
        v_add_f32 v193, v193, v166
        v_add_f32 v193, v193, v167
        v_add_f32 v193, v193, v168
        v_add_f32 v193, v193, v169
        v_add_f32 v193, v193, v170
        v_add_f32 v193, v193, v171
        v_add_f32 v193, v193, v172
        v_add_f32 v193, v193, v173
        v_add_f32 v193, v193, v174
        v_add_f32 v193, v193, v175
        v_add_f32 v193, v193, v176
        v_add_f32 v193, v193, v177
        v_add_f32 v193, v193, v178
        v_add_f32 v193, v193, v179
        v_add_f32 v193, v193, v180
        v_add_f32 v193, v193, v181
        v_add_f32 v193, v193, v182
        v_add_f32 v193, v193, v183
        v_add_f32 v193, v193, v184
        v_add_f32 v193, v193, v185
        v_add_f32 v193, v193, v186
        v_add_f32 v193, v193, v187
        v_add_f32 v193, v193, v188
        v_add_f32 v193, v193, v189
        v_add_f32 v193, v193, v190
        v_add_f32 v193, v193, v191
        // o = o alpha
        v_dual_mul_f32 v96, v194, v96 :: v_dual_mul_f32 v97, v194, v97
        v_dual_mul_f32 v98, v194, v98 :: v_dual_mul_f32 v99, v194, v99
        v_dual_mul_f32 v100, v194, v100 :: v_dual_mul_f32 v101, v194, v101
        v_dual_mul_f32 v102, v194, v102 :: v_dual_mul_f32 v103, v194, v103
        v_dual_mul_f32 v104, v194, v104 :: v_dual_mul_f32 v105, v194, v105
        v_dual_mul_f32 v106, v194, v106 :: v_dual_mul_f32 v107, v194, v107
        v_dual_mul_f32 v108, v194, v108 :: v_dual_mul_f32 v109, v194, v109
        v_dual_mul_f32 v110, v194, v110 :: v_dual_mul_f32 v111, v194, v111
        v_dual_mul_f32 v112, v194, v112 :: v_dual_mul_f32 v113, v194, v113
        v_dual_mul_f32 v114, v194, v114 :: v_dual_mul_f32 v115, v194, v115
        v_dual_mul_f32 v116, v194, v116 :: v_dual_mul_f32 v117, v194, v117
        v_dual_mul_f32 v118, v194, v118 :: v_dual_mul_f32 v119, v194, v119
        v_dual_mul_f32 v120, v194, v120 :: v_dual_mul_f32 v121, v194, v121
        v_dual_mul_f32 v122, v194, v122 :: v_dual_mul_f32 v123, v194, v123
        v_dual_mul_f32 v124, v194, v124 :: v_dual_mul_f32 v125, v194, v125
        v_dual_mul_f32 v126, v194, v126 :: v_dual_mul_f32 v127, v194, v127
        v_dual_mul_f32 v128, v194, v128 :: v_dual_mul_f32 v129, v194, v129
        v_dual_mul_f32 v130, v194, v130 :: v_dual_mul_f32 v131, v194, v131
        v_dual_mul_f32 v132, v194, v132 :: v_dual_mul_f32 v133, v194, v133
        v_dual_mul_f32 v134, v194, v134 :: v_dual_mul_f32 v135, v194, v135
        v_dual_mul_f32 v136, v194, v136 :: v_dual_mul_f32 v137, v194, v137
        v_dual_mul_f32 v138, v194, v138 :: v_dual_mul_f32 v139, v194, v139
        v_dual_mul_f32 v140, v194, v140 :: v_dual_mul_f32 v141, v194, v141
        v_dual_mul_f32 v142, v194, v142 :: v_dual_mul_f32 v143, v194, v143
        v_dual_mul_f32 v144, v194, v144 :: v_dual_mul_f32 v145, v194, v145
        v_dual_mul_f32 v146, v194, v146 :: v_dual_mul_f32 v147, v194, v147
        v_dual_mul_f32 v148, v194, v148 :: v_dual_mul_f32 v149, v194, v149
        v_dual_mul_f32 v150, v194, v150 :: v_dual_mul_f32 v151, v194, v151
        v_dual_mul_f32 v152, v194, v152 :: v_dual_mul_f32 v153, v194, v153
        v_dual_mul_f32 v154, v194, v154 :: v_dual_mul_f32 v155, v194, v155
        v_dual_mul_f32 v156, v194, v156 :: v_dual_mul_f32 v157, v194, v157
        v_dual_mul_f32 v158, v194, v158 :: v_dual_mul_f32 v159, v194, v159
        // the weighted values, key by key ascending; a key past the sequence is skipped
        s_mul_i32 s0, s28, 0
        s_mul_i32 s1, s28, 1
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v160 :: v_dual_fmac_f32 v97, s41, v160
        v_dual_fmac_f32 v98, s42, v160 :: v_dual_fmac_f32 v99, s43, v160
        v_dual_fmac_f32 v100, s44, v160 :: v_dual_fmac_f32 v101, s45, v160
        v_dual_fmac_f32 v102, s46, v160 :: v_dual_fmac_f32 v103, s47, v160
        v_dual_fmac_f32 v104, s48, v160 :: v_dual_fmac_f32 v105, s49, v160
        v_dual_fmac_f32 v106, s50, v160 :: v_dual_fmac_f32 v107, s51, v160
        v_dual_fmac_f32 v108, s52, v160 :: v_dual_fmac_f32 v109, s53, v160
        v_dual_fmac_f32 v110, s54, v160 :: v_dual_fmac_f32 v111, s55, v160
        s_cmp_ge_u32 1, s30
        s_cbranch_scc1 .Lsecond_0
        v_dual_fmac_f32 v96, s56, v161 :: v_dual_fmac_f32 v97, s57, v161
        v_dual_fmac_f32 v98, s58, v161 :: v_dual_fmac_f32 v99, s59, v161
        v_dual_fmac_f32 v100, s60, v161 :: v_dual_fmac_f32 v101, s61, v161
        v_dual_fmac_f32 v102, s62, v161 :: v_dual_fmac_f32 v103, s63, v161
        v_dual_fmac_f32 v104, s64, v161 :: v_dual_fmac_f32 v105, s65, v161
        v_dual_fmac_f32 v106, s66, v161 :: v_dual_fmac_f32 v107, s67, v161
        v_dual_fmac_f32 v108, s68, v161 :: v_dual_fmac_f32 v109, s69, v161
        v_dual_fmac_f32 v110, s70, v161 :: v_dual_fmac_f32 v111, s71, v161
.Lsecond_0:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v160 :: v_dual_fmac_f32 v113, s73, v160
        v_dual_fmac_f32 v114, s74, v160 :: v_dual_fmac_f32 v115, s75, v160
        v_dual_fmac_f32 v116, s76, v160 :: v_dual_fmac_f32 v117, s77, v160
        v_dual_fmac_f32 v118, s78, v160 :: v_dual_fmac_f32 v119, s79, v160
        v_dual_fmac_f32 v120, s80, v160 :: v_dual_fmac_f32 v121, s81, v160
        v_dual_fmac_f32 v122, s82, v160 :: v_dual_fmac_f32 v123, s83, v160
        v_dual_fmac_f32 v124, s84, v160 :: v_dual_fmac_f32 v125, s85, v160
        v_dual_fmac_f32 v126, s86, v160 :: v_dual_fmac_f32 v127, s87, v160
        s_cmp_ge_u32 1, s30
        s_cbranch_scc1 .Lsecond_1
        v_dual_fmac_f32 v112, s88, v161 :: v_dual_fmac_f32 v113, s89, v161
        v_dual_fmac_f32 v114, s90, v161 :: v_dual_fmac_f32 v115, s91, v161
        v_dual_fmac_f32 v116, s92, v161 :: v_dual_fmac_f32 v117, s93, v161
        v_dual_fmac_f32 v118, s94, v161 :: v_dual_fmac_f32 v119, s95, v161
        v_dual_fmac_f32 v120, s96, v161 :: v_dual_fmac_f32 v121, s97, v161
        v_dual_fmac_f32 v122, s98, v161 :: v_dual_fmac_f32 v123, s99, v161
        v_dual_fmac_f32 v124, s100, v161 :: v_dual_fmac_f32 v125, s101, v161
        v_dual_fmac_f32 v126, s102, v161 :: v_dual_fmac_f32 v127, s103, v161
.Lsecond_1:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v160 :: v_dual_fmac_f32 v129, s41, v160
        v_dual_fmac_f32 v130, s42, v160 :: v_dual_fmac_f32 v131, s43, v160
        v_dual_fmac_f32 v132, s44, v160 :: v_dual_fmac_f32 v133, s45, v160
        v_dual_fmac_f32 v134, s46, v160 :: v_dual_fmac_f32 v135, s47, v160
        v_dual_fmac_f32 v136, s48, v160 :: v_dual_fmac_f32 v137, s49, v160
        v_dual_fmac_f32 v138, s50, v160 :: v_dual_fmac_f32 v139, s51, v160
        v_dual_fmac_f32 v140, s52, v160 :: v_dual_fmac_f32 v141, s53, v160
        v_dual_fmac_f32 v142, s54, v160 :: v_dual_fmac_f32 v143, s55, v160
        s_cmp_ge_u32 1, s30
        s_cbranch_scc1 .Lsecond_2
        v_dual_fmac_f32 v128, s56, v161 :: v_dual_fmac_f32 v129, s57, v161
        v_dual_fmac_f32 v130, s58, v161 :: v_dual_fmac_f32 v131, s59, v161
        v_dual_fmac_f32 v132, s60, v161 :: v_dual_fmac_f32 v133, s61, v161
        v_dual_fmac_f32 v134, s62, v161 :: v_dual_fmac_f32 v135, s63, v161
        v_dual_fmac_f32 v136, s64, v161 :: v_dual_fmac_f32 v137, s65, v161
        v_dual_fmac_f32 v138, s66, v161 :: v_dual_fmac_f32 v139, s67, v161
        v_dual_fmac_f32 v140, s68, v161 :: v_dual_fmac_f32 v141, s69, v161
        v_dual_fmac_f32 v142, s70, v161 :: v_dual_fmac_f32 v143, s71, v161
.Lsecond_2:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 2, s30
        s_cbranch_scc1 .Lvalue_3
        s_mul_i32 s0, s28, 2
        s_mul_i32 s1, s28, 3
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_3:
        v_dual_fmac_f32 v144, s72, v160 :: v_dual_fmac_f32 v145, s73, v160
        v_dual_fmac_f32 v146, s74, v160 :: v_dual_fmac_f32 v147, s75, v160
        v_dual_fmac_f32 v148, s76, v160 :: v_dual_fmac_f32 v149, s77, v160
        v_dual_fmac_f32 v150, s78, v160 :: v_dual_fmac_f32 v151, s79, v160
        v_dual_fmac_f32 v152, s80, v160 :: v_dual_fmac_f32 v153, s81, v160
        v_dual_fmac_f32 v154, s82, v160 :: v_dual_fmac_f32 v155, s83, v160
        v_dual_fmac_f32 v156, s84, v160 :: v_dual_fmac_f32 v157, s85, v160
        v_dual_fmac_f32 v158, s86, v160 :: v_dual_fmac_f32 v159, s87, v160
        s_cmp_ge_u32 1, s30
        s_cbranch_scc1 .Lsecond_3
        v_dual_fmac_f32 v144, s88, v161 :: v_dual_fmac_f32 v145, s89, v161
        v_dual_fmac_f32 v146, s90, v161 :: v_dual_fmac_f32 v147, s91, v161
        v_dual_fmac_f32 v148, s92, v161 :: v_dual_fmac_f32 v149, s93, v161
        v_dual_fmac_f32 v150, s94, v161 :: v_dual_fmac_f32 v151, s95, v161
        v_dual_fmac_f32 v152, s96, v161 :: v_dual_fmac_f32 v153, s97, v161
        v_dual_fmac_f32 v154, s98, v161 :: v_dual_fmac_f32 v155, s99, v161
        v_dual_fmac_f32 v156, s100, v161 :: v_dual_fmac_f32 v157, s101, v161
        v_dual_fmac_f32 v158, s102, v161 :: v_dual_fmac_f32 v159, s103, v161
.Lsecond_3:
        s_cmp_ge_u32 2, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v162 :: v_dual_fmac_f32 v97, s41, v162
        v_dual_fmac_f32 v98, s42, v162 :: v_dual_fmac_f32 v99, s43, v162
        v_dual_fmac_f32 v100, s44, v162 :: v_dual_fmac_f32 v101, s45, v162
        v_dual_fmac_f32 v102, s46, v162 :: v_dual_fmac_f32 v103, s47, v162
        v_dual_fmac_f32 v104, s48, v162 :: v_dual_fmac_f32 v105, s49, v162
        v_dual_fmac_f32 v106, s50, v162 :: v_dual_fmac_f32 v107, s51, v162
        v_dual_fmac_f32 v108, s52, v162 :: v_dual_fmac_f32 v109, s53, v162
        v_dual_fmac_f32 v110, s54, v162 :: v_dual_fmac_f32 v111, s55, v162
        s_cmp_ge_u32 3, s30
        s_cbranch_scc1 .Lsecond_4
        v_dual_fmac_f32 v96, s56, v163 :: v_dual_fmac_f32 v97, s57, v163
        v_dual_fmac_f32 v98, s58, v163 :: v_dual_fmac_f32 v99, s59, v163
        v_dual_fmac_f32 v100, s60, v163 :: v_dual_fmac_f32 v101, s61, v163
        v_dual_fmac_f32 v102, s62, v163 :: v_dual_fmac_f32 v103, s63, v163
        v_dual_fmac_f32 v104, s64, v163 :: v_dual_fmac_f32 v105, s65, v163
        v_dual_fmac_f32 v106, s66, v163 :: v_dual_fmac_f32 v107, s67, v163
        v_dual_fmac_f32 v108, s68, v163 :: v_dual_fmac_f32 v109, s69, v163
        v_dual_fmac_f32 v110, s70, v163 :: v_dual_fmac_f32 v111, s71, v163
.Lsecond_4:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v162 :: v_dual_fmac_f32 v113, s73, v162
        v_dual_fmac_f32 v114, s74, v162 :: v_dual_fmac_f32 v115, s75, v162
        v_dual_fmac_f32 v116, s76, v162 :: v_dual_fmac_f32 v117, s77, v162
        v_dual_fmac_f32 v118, s78, v162 :: v_dual_fmac_f32 v119, s79, v162
        v_dual_fmac_f32 v120, s80, v162 :: v_dual_fmac_f32 v121, s81, v162
        v_dual_fmac_f32 v122, s82, v162 :: v_dual_fmac_f32 v123, s83, v162
        v_dual_fmac_f32 v124, s84, v162 :: v_dual_fmac_f32 v125, s85, v162
        v_dual_fmac_f32 v126, s86, v162 :: v_dual_fmac_f32 v127, s87, v162
        s_cmp_ge_u32 3, s30
        s_cbranch_scc1 .Lsecond_5
        v_dual_fmac_f32 v112, s88, v163 :: v_dual_fmac_f32 v113, s89, v163
        v_dual_fmac_f32 v114, s90, v163 :: v_dual_fmac_f32 v115, s91, v163
        v_dual_fmac_f32 v116, s92, v163 :: v_dual_fmac_f32 v117, s93, v163
        v_dual_fmac_f32 v118, s94, v163 :: v_dual_fmac_f32 v119, s95, v163
        v_dual_fmac_f32 v120, s96, v163 :: v_dual_fmac_f32 v121, s97, v163
        v_dual_fmac_f32 v122, s98, v163 :: v_dual_fmac_f32 v123, s99, v163
        v_dual_fmac_f32 v124, s100, v163 :: v_dual_fmac_f32 v125, s101, v163
        v_dual_fmac_f32 v126, s102, v163 :: v_dual_fmac_f32 v127, s103, v163
.Lsecond_5:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v162 :: v_dual_fmac_f32 v129, s41, v162
        v_dual_fmac_f32 v130, s42, v162 :: v_dual_fmac_f32 v131, s43, v162
        v_dual_fmac_f32 v132, s44, v162 :: v_dual_fmac_f32 v133, s45, v162
        v_dual_fmac_f32 v134, s46, v162 :: v_dual_fmac_f32 v135, s47, v162
        v_dual_fmac_f32 v136, s48, v162 :: v_dual_fmac_f32 v137, s49, v162
        v_dual_fmac_f32 v138, s50, v162 :: v_dual_fmac_f32 v139, s51, v162
        v_dual_fmac_f32 v140, s52, v162 :: v_dual_fmac_f32 v141, s53, v162
        v_dual_fmac_f32 v142, s54, v162 :: v_dual_fmac_f32 v143, s55, v162
        s_cmp_ge_u32 3, s30
        s_cbranch_scc1 .Lsecond_6
        v_dual_fmac_f32 v128, s56, v163 :: v_dual_fmac_f32 v129, s57, v163
        v_dual_fmac_f32 v130, s58, v163 :: v_dual_fmac_f32 v131, s59, v163
        v_dual_fmac_f32 v132, s60, v163 :: v_dual_fmac_f32 v133, s61, v163
        v_dual_fmac_f32 v134, s62, v163 :: v_dual_fmac_f32 v135, s63, v163
        v_dual_fmac_f32 v136, s64, v163 :: v_dual_fmac_f32 v137, s65, v163
        v_dual_fmac_f32 v138, s66, v163 :: v_dual_fmac_f32 v139, s67, v163
        v_dual_fmac_f32 v140, s68, v163 :: v_dual_fmac_f32 v141, s69, v163
        v_dual_fmac_f32 v142, s70, v163 :: v_dual_fmac_f32 v143, s71, v163
.Lsecond_6:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 4, s30
        s_cbranch_scc1 .Lvalue_7
        s_mul_i32 s0, s28, 4
        s_mul_i32 s1, s28, 5
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_7:
        v_dual_fmac_f32 v144, s72, v162 :: v_dual_fmac_f32 v145, s73, v162
        v_dual_fmac_f32 v146, s74, v162 :: v_dual_fmac_f32 v147, s75, v162
        v_dual_fmac_f32 v148, s76, v162 :: v_dual_fmac_f32 v149, s77, v162
        v_dual_fmac_f32 v150, s78, v162 :: v_dual_fmac_f32 v151, s79, v162
        v_dual_fmac_f32 v152, s80, v162 :: v_dual_fmac_f32 v153, s81, v162
        v_dual_fmac_f32 v154, s82, v162 :: v_dual_fmac_f32 v155, s83, v162
        v_dual_fmac_f32 v156, s84, v162 :: v_dual_fmac_f32 v157, s85, v162
        v_dual_fmac_f32 v158, s86, v162 :: v_dual_fmac_f32 v159, s87, v162
        s_cmp_ge_u32 3, s30
        s_cbranch_scc1 .Lsecond_7
        v_dual_fmac_f32 v144, s88, v163 :: v_dual_fmac_f32 v145, s89, v163
        v_dual_fmac_f32 v146, s90, v163 :: v_dual_fmac_f32 v147, s91, v163
        v_dual_fmac_f32 v148, s92, v163 :: v_dual_fmac_f32 v149, s93, v163
        v_dual_fmac_f32 v150, s94, v163 :: v_dual_fmac_f32 v151, s95, v163
        v_dual_fmac_f32 v152, s96, v163 :: v_dual_fmac_f32 v153, s97, v163
        v_dual_fmac_f32 v154, s98, v163 :: v_dual_fmac_f32 v155, s99, v163
        v_dual_fmac_f32 v156, s100, v163 :: v_dual_fmac_f32 v157, s101, v163
        v_dual_fmac_f32 v158, s102, v163 :: v_dual_fmac_f32 v159, s103, v163
.Lsecond_7:
        s_cmp_ge_u32 4, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v164 :: v_dual_fmac_f32 v97, s41, v164
        v_dual_fmac_f32 v98, s42, v164 :: v_dual_fmac_f32 v99, s43, v164
        v_dual_fmac_f32 v100, s44, v164 :: v_dual_fmac_f32 v101, s45, v164
        v_dual_fmac_f32 v102, s46, v164 :: v_dual_fmac_f32 v103, s47, v164
        v_dual_fmac_f32 v104, s48, v164 :: v_dual_fmac_f32 v105, s49, v164
        v_dual_fmac_f32 v106, s50, v164 :: v_dual_fmac_f32 v107, s51, v164
        v_dual_fmac_f32 v108, s52, v164 :: v_dual_fmac_f32 v109, s53, v164
        v_dual_fmac_f32 v110, s54, v164 :: v_dual_fmac_f32 v111, s55, v164
        s_cmp_ge_u32 5, s30
        s_cbranch_scc1 .Lsecond_8
        v_dual_fmac_f32 v96, s56, v165 :: v_dual_fmac_f32 v97, s57, v165
        v_dual_fmac_f32 v98, s58, v165 :: v_dual_fmac_f32 v99, s59, v165
        v_dual_fmac_f32 v100, s60, v165 :: v_dual_fmac_f32 v101, s61, v165
        v_dual_fmac_f32 v102, s62, v165 :: v_dual_fmac_f32 v103, s63, v165
        v_dual_fmac_f32 v104, s64, v165 :: v_dual_fmac_f32 v105, s65, v165
        v_dual_fmac_f32 v106, s66, v165 :: v_dual_fmac_f32 v107, s67, v165
        v_dual_fmac_f32 v108, s68, v165 :: v_dual_fmac_f32 v109, s69, v165
        v_dual_fmac_f32 v110, s70, v165 :: v_dual_fmac_f32 v111, s71, v165
.Lsecond_8:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v164 :: v_dual_fmac_f32 v113, s73, v164
        v_dual_fmac_f32 v114, s74, v164 :: v_dual_fmac_f32 v115, s75, v164
        v_dual_fmac_f32 v116, s76, v164 :: v_dual_fmac_f32 v117, s77, v164
        v_dual_fmac_f32 v118, s78, v164 :: v_dual_fmac_f32 v119, s79, v164
        v_dual_fmac_f32 v120, s80, v164 :: v_dual_fmac_f32 v121, s81, v164
        v_dual_fmac_f32 v122, s82, v164 :: v_dual_fmac_f32 v123, s83, v164
        v_dual_fmac_f32 v124, s84, v164 :: v_dual_fmac_f32 v125, s85, v164
        v_dual_fmac_f32 v126, s86, v164 :: v_dual_fmac_f32 v127, s87, v164
        s_cmp_ge_u32 5, s30
        s_cbranch_scc1 .Lsecond_9
        v_dual_fmac_f32 v112, s88, v165 :: v_dual_fmac_f32 v113, s89, v165
        v_dual_fmac_f32 v114, s90, v165 :: v_dual_fmac_f32 v115, s91, v165
        v_dual_fmac_f32 v116, s92, v165 :: v_dual_fmac_f32 v117, s93, v165
        v_dual_fmac_f32 v118, s94, v165 :: v_dual_fmac_f32 v119, s95, v165
        v_dual_fmac_f32 v120, s96, v165 :: v_dual_fmac_f32 v121, s97, v165
        v_dual_fmac_f32 v122, s98, v165 :: v_dual_fmac_f32 v123, s99, v165
        v_dual_fmac_f32 v124, s100, v165 :: v_dual_fmac_f32 v125, s101, v165
        v_dual_fmac_f32 v126, s102, v165 :: v_dual_fmac_f32 v127, s103, v165
.Lsecond_9:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v164 :: v_dual_fmac_f32 v129, s41, v164
        v_dual_fmac_f32 v130, s42, v164 :: v_dual_fmac_f32 v131, s43, v164
        v_dual_fmac_f32 v132, s44, v164 :: v_dual_fmac_f32 v133, s45, v164
        v_dual_fmac_f32 v134, s46, v164 :: v_dual_fmac_f32 v135, s47, v164
        v_dual_fmac_f32 v136, s48, v164 :: v_dual_fmac_f32 v137, s49, v164
        v_dual_fmac_f32 v138, s50, v164 :: v_dual_fmac_f32 v139, s51, v164
        v_dual_fmac_f32 v140, s52, v164 :: v_dual_fmac_f32 v141, s53, v164
        v_dual_fmac_f32 v142, s54, v164 :: v_dual_fmac_f32 v143, s55, v164
        s_cmp_ge_u32 5, s30
        s_cbranch_scc1 .Lsecond_10
        v_dual_fmac_f32 v128, s56, v165 :: v_dual_fmac_f32 v129, s57, v165
        v_dual_fmac_f32 v130, s58, v165 :: v_dual_fmac_f32 v131, s59, v165
        v_dual_fmac_f32 v132, s60, v165 :: v_dual_fmac_f32 v133, s61, v165
        v_dual_fmac_f32 v134, s62, v165 :: v_dual_fmac_f32 v135, s63, v165
        v_dual_fmac_f32 v136, s64, v165 :: v_dual_fmac_f32 v137, s65, v165
        v_dual_fmac_f32 v138, s66, v165 :: v_dual_fmac_f32 v139, s67, v165
        v_dual_fmac_f32 v140, s68, v165 :: v_dual_fmac_f32 v141, s69, v165
        v_dual_fmac_f32 v142, s70, v165 :: v_dual_fmac_f32 v143, s71, v165
.Lsecond_10:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 6, s30
        s_cbranch_scc1 .Lvalue_11
        s_mul_i32 s0, s28, 6
        s_mul_i32 s1, s28, 7
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_11:
        v_dual_fmac_f32 v144, s72, v164 :: v_dual_fmac_f32 v145, s73, v164
        v_dual_fmac_f32 v146, s74, v164 :: v_dual_fmac_f32 v147, s75, v164
        v_dual_fmac_f32 v148, s76, v164 :: v_dual_fmac_f32 v149, s77, v164
        v_dual_fmac_f32 v150, s78, v164 :: v_dual_fmac_f32 v151, s79, v164
        v_dual_fmac_f32 v152, s80, v164 :: v_dual_fmac_f32 v153, s81, v164
        v_dual_fmac_f32 v154, s82, v164 :: v_dual_fmac_f32 v155, s83, v164
        v_dual_fmac_f32 v156, s84, v164 :: v_dual_fmac_f32 v157, s85, v164
        v_dual_fmac_f32 v158, s86, v164 :: v_dual_fmac_f32 v159, s87, v164
        s_cmp_ge_u32 5, s30
        s_cbranch_scc1 .Lsecond_11
        v_dual_fmac_f32 v144, s88, v165 :: v_dual_fmac_f32 v145, s89, v165
        v_dual_fmac_f32 v146, s90, v165 :: v_dual_fmac_f32 v147, s91, v165
        v_dual_fmac_f32 v148, s92, v165 :: v_dual_fmac_f32 v149, s93, v165
        v_dual_fmac_f32 v150, s94, v165 :: v_dual_fmac_f32 v151, s95, v165
        v_dual_fmac_f32 v152, s96, v165 :: v_dual_fmac_f32 v153, s97, v165
        v_dual_fmac_f32 v154, s98, v165 :: v_dual_fmac_f32 v155, s99, v165
        v_dual_fmac_f32 v156, s100, v165 :: v_dual_fmac_f32 v157, s101, v165
        v_dual_fmac_f32 v158, s102, v165 :: v_dual_fmac_f32 v159, s103, v165
.Lsecond_11:
        s_cmp_ge_u32 6, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v166 :: v_dual_fmac_f32 v97, s41, v166
        v_dual_fmac_f32 v98, s42, v166 :: v_dual_fmac_f32 v99, s43, v166
        v_dual_fmac_f32 v100, s44, v166 :: v_dual_fmac_f32 v101, s45, v166
        v_dual_fmac_f32 v102, s46, v166 :: v_dual_fmac_f32 v103, s47, v166
        v_dual_fmac_f32 v104, s48, v166 :: v_dual_fmac_f32 v105, s49, v166
        v_dual_fmac_f32 v106, s50, v166 :: v_dual_fmac_f32 v107, s51, v166
        v_dual_fmac_f32 v108, s52, v166 :: v_dual_fmac_f32 v109, s53, v166
        v_dual_fmac_f32 v110, s54, v166 :: v_dual_fmac_f32 v111, s55, v166
        s_cmp_ge_u32 7, s30
        s_cbranch_scc1 .Lsecond_12
        v_dual_fmac_f32 v96, s56, v167 :: v_dual_fmac_f32 v97, s57, v167
        v_dual_fmac_f32 v98, s58, v167 :: v_dual_fmac_f32 v99, s59, v167
        v_dual_fmac_f32 v100, s60, v167 :: v_dual_fmac_f32 v101, s61, v167
        v_dual_fmac_f32 v102, s62, v167 :: v_dual_fmac_f32 v103, s63, v167
        v_dual_fmac_f32 v104, s64, v167 :: v_dual_fmac_f32 v105, s65, v167
        v_dual_fmac_f32 v106, s66, v167 :: v_dual_fmac_f32 v107, s67, v167
        v_dual_fmac_f32 v108, s68, v167 :: v_dual_fmac_f32 v109, s69, v167
        v_dual_fmac_f32 v110, s70, v167 :: v_dual_fmac_f32 v111, s71, v167
.Lsecond_12:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v166 :: v_dual_fmac_f32 v113, s73, v166
        v_dual_fmac_f32 v114, s74, v166 :: v_dual_fmac_f32 v115, s75, v166
        v_dual_fmac_f32 v116, s76, v166 :: v_dual_fmac_f32 v117, s77, v166
        v_dual_fmac_f32 v118, s78, v166 :: v_dual_fmac_f32 v119, s79, v166
        v_dual_fmac_f32 v120, s80, v166 :: v_dual_fmac_f32 v121, s81, v166
        v_dual_fmac_f32 v122, s82, v166 :: v_dual_fmac_f32 v123, s83, v166
        v_dual_fmac_f32 v124, s84, v166 :: v_dual_fmac_f32 v125, s85, v166
        v_dual_fmac_f32 v126, s86, v166 :: v_dual_fmac_f32 v127, s87, v166
        s_cmp_ge_u32 7, s30
        s_cbranch_scc1 .Lsecond_13
        v_dual_fmac_f32 v112, s88, v167 :: v_dual_fmac_f32 v113, s89, v167
        v_dual_fmac_f32 v114, s90, v167 :: v_dual_fmac_f32 v115, s91, v167
        v_dual_fmac_f32 v116, s92, v167 :: v_dual_fmac_f32 v117, s93, v167
        v_dual_fmac_f32 v118, s94, v167 :: v_dual_fmac_f32 v119, s95, v167
        v_dual_fmac_f32 v120, s96, v167 :: v_dual_fmac_f32 v121, s97, v167
        v_dual_fmac_f32 v122, s98, v167 :: v_dual_fmac_f32 v123, s99, v167
        v_dual_fmac_f32 v124, s100, v167 :: v_dual_fmac_f32 v125, s101, v167
        v_dual_fmac_f32 v126, s102, v167 :: v_dual_fmac_f32 v127, s103, v167
.Lsecond_13:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v166 :: v_dual_fmac_f32 v129, s41, v166
        v_dual_fmac_f32 v130, s42, v166 :: v_dual_fmac_f32 v131, s43, v166
        v_dual_fmac_f32 v132, s44, v166 :: v_dual_fmac_f32 v133, s45, v166
        v_dual_fmac_f32 v134, s46, v166 :: v_dual_fmac_f32 v135, s47, v166
        v_dual_fmac_f32 v136, s48, v166 :: v_dual_fmac_f32 v137, s49, v166
        v_dual_fmac_f32 v138, s50, v166 :: v_dual_fmac_f32 v139, s51, v166
        v_dual_fmac_f32 v140, s52, v166 :: v_dual_fmac_f32 v141, s53, v166
        v_dual_fmac_f32 v142, s54, v166 :: v_dual_fmac_f32 v143, s55, v166
        s_cmp_ge_u32 7, s30
        s_cbranch_scc1 .Lsecond_14
        v_dual_fmac_f32 v128, s56, v167 :: v_dual_fmac_f32 v129, s57, v167
        v_dual_fmac_f32 v130, s58, v167 :: v_dual_fmac_f32 v131, s59, v167
        v_dual_fmac_f32 v132, s60, v167 :: v_dual_fmac_f32 v133, s61, v167
        v_dual_fmac_f32 v134, s62, v167 :: v_dual_fmac_f32 v135, s63, v167
        v_dual_fmac_f32 v136, s64, v167 :: v_dual_fmac_f32 v137, s65, v167
        v_dual_fmac_f32 v138, s66, v167 :: v_dual_fmac_f32 v139, s67, v167
        v_dual_fmac_f32 v140, s68, v167 :: v_dual_fmac_f32 v141, s69, v167
        v_dual_fmac_f32 v142, s70, v167 :: v_dual_fmac_f32 v143, s71, v167
.Lsecond_14:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 8, s30
        s_cbranch_scc1 .Lvalue_15
        s_mul_i32 s0, s28, 8
        s_mul_i32 s1, s28, 9
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_15:
        v_dual_fmac_f32 v144, s72, v166 :: v_dual_fmac_f32 v145, s73, v166
        v_dual_fmac_f32 v146, s74, v166 :: v_dual_fmac_f32 v147, s75, v166
        v_dual_fmac_f32 v148, s76, v166 :: v_dual_fmac_f32 v149, s77, v166
        v_dual_fmac_f32 v150, s78, v166 :: v_dual_fmac_f32 v151, s79, v166
        v_dual_fmac_f32 v152, s80, v166 :: v_dual_fmac_f32 v153, s81, v166
        v_dual_fmac_f32 v154, s82, v166 :: v_dual_fmac_f32 v155, s83, v166
        v_dual_fmac_f32 v156, s84, v166 :: v_dual_fmac_f32 v157, s85, v166
        v_dual_fmac_f32 v158, s86, v166 :: v_dual_fmac_f32 v159, s87, v166
        s_cmp_ge_u32 7, s30
        s_cbranch_scc1 .Lsecond_15
        v_dual_fmac_f32 v144, s88, v167 :: v_dual_fmac_f32 v145, s89, v167
        v_dual_fmac_f32 v146, s90, v167 :: v_dual_fmac_f32 v147, s91, v167
        v_dual_fmac_f32 v148, s92, v167 :: v_dual_fmac_f32 v149, s93, v167
        v_dual_fmac_f32 v150, s94, v167 :: v_dual_fmac_f32 v151, s95, v167
        v_dual_fmac_f32 v152, s96, v167 :: v_dual_fmac_f32 v153, s97, v167
        v_dual_fmac_f32 v154, s98, v167 :: v_dual_fmac_f32 v155, s99, v167
        v_dual_fmac_f32 v156, s100, v167 :: v_dual_fmac_f32 v157, s101, v167
        v_dual_fmac_f32 v158, s102, v167 :: v_dual_fmac_f32 v159, s103, v167
.Lsecond_15:
        s_cmp_ge_u32 8, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v168 :: v_dual_fmac_f32 v97, s41, v168
        v_dual_fmac_f32 v98, s42, v168 :: v_dual_fmac_f32 v99, s43, v168
        v_dual_fmac_f32 v100, s44, v168 :: v_dual_fmac_f32 v101, s45, v168
        v_dual_fmac_f32 v102, s46, v168 :: v_dual_fmac_f32 v103, s47, v168
        v_dual_fmac_f32 v104, s48, v168 :: v_dual_fmac_f32 v105, s49, v168
        v_dual_fmac_f32 v106, s50, v168 :: v_dual_fmac_f32 v107, s51, v168
        v_dual_fmac_f32 v108, s52, v168 :: v_dual_fmac_f32 v109, s53, v168
        v_dual_fmac_f32 v110, s54, v168 :: v_dual_fmac_f32 v111, s55, v168
        s_cmp_ge_u32 9, s30
        s_cbranch_scc1 .Lsecond_16
        v_dual_fmac_f32 v96, s56, v169 :: v_dual_fmac_f32 v97, s57, v169
        v_dual_fmac_f32 v98, s58, v169 :: v_dual_fmac_f32 v99, s59, v169
        v_dual_fmac_f32 v100, s60, v169 :: v_dual_fmac_f32 v101, s61, v169
        v_dual_fmac_f32 v102, s62, v169 :: v_dual_fmac_f32 v103, s63, v169
        v_dual_fmac_f32 v104, s64, v169 :: v_dual_fmac_f32 v105, s65, v169
        v_dual_fmac_f32 v106, s66, v169 :: v_dual_fmac_f32 v107, s67, v169
        v_dual_fmac_f32 v108, s68, v169 :: v_dual_fmac_f32 v109, s69, v169
        v_dual_fmac_f32 v110, s70, v169 :: v_dual_fmac_f32 v111, s71, v169
.Lsecond_16:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v168 :: v_dual_fmac_f32 v113, s73, v168
        v_dual_fmac_f32 v114, s74, v168 :: v_dual_fmac_f32 v115, s75, v168
        v_dual_fmac_f32 v116, s76, v168 :: v_dual_fmac_f32 v117, s77, v168
        v_dual_fmac_f32 v118, s78, v168 :: v_dual_fmac_f32 v119, s79, v168
        v_dual_fmac_f32 v120, s80, v168 :: v_dual_fmac_f32 v121, s81, v168
        v_dual_fmac_f32 v122, s82, v168 :: v_dual_fmac_f32 v123, s83, v168
        v_dual_fmac_f32 v124, s84, v168 :: v_dual_fmac_f32 v125, s85, v168
        v_dual_fmac_f32 v126, s86, v168 :: v_dual_fmac_f32 v127, s87, v168
        s_cmp_ge_u32 9, s30
        s_cbranch_scc1 .Lsecond_17
        v_dual_fmac_f32 v112, s88, v169 :: v_dual_fmac_f32 v113, s89, v169
        v_dual_fmac_f32 v114, s90, v169 :: v_dual_fmac_f32 v115, s91, v169
        v_dual_fmac_f32 v116, s92, v169 :: v_dual_fmac_f32 v117, s93, v169
        v_dual_fmac_f32 v118, s94, v169 :: v_dual_fmac_f32 v119, s95, v169
        v_dual_fmac_f32 v120, s96, v169 :: v_dual_fmac_f32 v121, s97, v169
        v_dual_fmac_f32 v122, s98, v169 :: v_dual_fmac_f32 v123, s99, v169
        v_dual_fmac_f32 v124, s100, v169 :: v_dual_fmac_f32 v125, s101, v169
        v_dual_fmac_f32 v126, s102, v169 :: v_dual_fmac_f32 v127, s103, v169
.Lsecond_17:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v168 :: v_dual_fmac_f32 v129, s41, v168
        v_dual_fmac_f32 v130, s42, v168 :: v_dual_fmac_f32 v131, s43, v168
        v_dual_fmac_f32 v132, s44, v168 :: v_dual_fmac_f32 v133, s45, v168
        v_dual_fmac_f32 v134, s46, v168 :: v_dual_fmac_f32 v135, s47, v168
        v_dual_fmac_f32 v136, s48, v168 :: v_dual_fmac_f32 v137, s49, v168
        v_dual_fmac_f32 v138, s50, v168 :: v_dual_fmac_f32 v139, s51, v168
        v_dual_fmac_f32 v140, s52, v168 :: v_dual_fmac_f32 v141, s53, v168
        v_dual_fmac_f32 v142, s54, v168 :: v_dual_fmac_f32 v143, s55, v168
        s_cmp_ge_u32 9, s30
        s_cbranch_scc1 .Lsecond_18
        v_dual_fmac_f32 v128, s56, v169 :: v_dual_fmac_f32 v129, s57, v169
        v_dual_fmac_f32 v130, s58, v169 :: v_dual_fmac_f32 v131, s59, v169
        v_dual_fmac_f32 v132, s60, v169 :: v_dual_fmac_f32 v133, s61, v169
        v_dual_fmac_f32 v134, s62, v169 :: v_dual_fmac_f32 v135, s63, v169
        v_dual_fmac_f32 v136, s64, v169 :: v_dual_fmac_f32 v137, s65, v169
        v_dual_fmac_f32 v138, s66, v169 :: v_dual_fmac_f32 v139, s67, v169
        v_dual_fmac_f32 v140, s68, v169 :: v_dual_fmac_f32 v141, s69, v169
        v_dual_fmac_f32 v142, s70, v169 :: v_dual_fmac_f32 v143, s71, v169
.Lsecond_18:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 10, s30
        s_cbranch_scc1 .Lvalue_19
        s_mul_i32 s0, s28, 10
        s_mul_i32 s1, s28, 11
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_19:
        v_dual_fmac_f32 v144, s72, v168 :: v_dual_fmac_f32 v145, s73, v168
        v_dual_fmac_f32 v146, s74, v168 :: v_dual_fmac_f32 v147, s75, v168
        v_dual_fmac_f32 v148, s76, v168 :: v_dual_fmac_f32 v149, s77, v168
        v_dual_fmac_f32 v150, s78, v168 :: v_dual_fmac_f32 v151, s79, v168
        v_dual_fmac_f32 v152, s80, v168 :: v_dual_fmac_f32 v153, s81, v168
        v_dual_fmac_f32 v154, s82, v168 :: v_dual_fmac_f32 v155, s83, v168
        v_dual_fmac_f32 v156, s84, v168 :: v_dual_fmac_f32 v157, s85, v168
        v_dual_fmac_f32 v158, s86, v168 :: v_dual_fmac_f32 v159, s87, v168
        s_cmp_ge_u32 9, s30
        s_cbranch_scc1 .Lsecond_19
        v_dual_fmac_f32 v144, s88, v169 :: v_dual_fmac_f32 v145, s89, v169
        v_dual_fmac_f32 v146, s90, v169 :: v_dual_fmac_f32 v147, s91, v169
        v_dual_fmac_f32 v148, s92, v169 :: v_dual_fmac_f32 v149, s93, v169
        v_dual_fmac_f32 v150, s94, v169 :: v_dual_fmac_f32 v151, s95, v169
        v_dual_fmac_f32 v152, s96, v169 :: v_dual_fmac_f32 v153, s97, v169
        v_dual_fmac_f32 v154, s98, v169 :: v_dual_fmac_f32 v155, s99, v169
        v_dual_fmac_f32 v156, s100, v169 :: v_dual_fmac_f32 v157, s101, v169
        v_dual_fmac_f32 v158, s102, v169 :: v_dual_fmac_f32 v159, s103, v169
.Lsecond_19:
        s_cmp_ge_u32 10, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v170 :: v_dual_fmac_f32 v97, s41, v170
        v_dual_fmac_f32 v98, s42, v170 :: v_dual_fmac_f32 v99, s43, v170
        v_dual_fmac_f32 v100, s44, v170 :: v_dual_fmac_f32 v101, s45, v170
        v_dual_fmac_f32 v102, s46, v170 :: v_dual_fmac_f32 v103, s47, v170
        v_dual_fmac_f32 v104, s48, v170 :: v_dual_fmac_f32 v105, s49, v170
        v_dual_fmac_f32 v106, s50, v170 :: v_dual_fmac_f32 v107, s51, v170
        v_dual_fmac_f32 v108, s52, v170 :: v_dual_fmac_f32 v109, s53, v170
        v_dual_fmac_f32 v110, s54, v170 :: v_dual_fmac_f32 v111, s55, v170
        s_cmp_ge_u32 11, s30
        s_cbranch_scc1 .Lsecond_20
        v_dual_fmac_f32 v96, s56, v171 :: v_dual_fmac_f32 v97, s57, v171
        v_dual_fmac_f32 v98, s58, v171 :: v_dual_fmac_f32 v99, s59, v171
        v_dual_fmac_f32 v100, s60, v171 :: v_dual_fmac_f32 v101, s61, v171
        v_dual_fmac_f32 v102, s62, v171 :: v_dual_fmac_f32 v103, s63, v171
        v_dual_fmac_f32 v104, s64, v171 :: v_dual_fmac_f32 v105, s65, v171
        v_dual_fmac_f32 v106, s66, v171 :: v_dual_fmac_f32 v107, s67, v171
        v_dual_fmac_f32 v108, s68, v171 :: v_dual_fmac_f32 v109, s69, v171
        v_dual_fmac_f32 v110, s70, v171 :: v_dual_fmac_f32 v111, s71, v171
.Lsecond_20:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v170 :: v_dual_fmac_f32 v113, s73, v170
        v_dual_fmac_f32 v114, s74, v170 :: v_dual_fmac_f32 v115, s75, v170
        v_dual_fmac_f32 v116, s76, v170 :: v_dual_fmac_f32 v117, s77, v170
        v_dual_fmac_f32 v118, s78, v170 :: v_dual_fmac_f32 v119, s79, v170
        v_dual_fmac_f32 v120, s80, v170 :: v_dual_fmac_f32 v121, s81, v170
        v_dual_fmac_f32 v122, s82, v170 :: v_dual_fmac_f32 v123, s83, v170
        v_dual_fmac_f32 v124, s84, v170 :: v_dual_fmac_f32 v125, s85, v170
        v_dual_fmac_f32 v126, s86, v170 :: v_dual_fmac_f32 v127, s87, v170
        s_cmp_ge_u32 11, s30
        s_cbranch_scc1 .Lsecond_21
        v_dual_fmac_f32 v112, s88, v171 :: v_dual_fmac_f32 v113, s89, v171
        v_dual_fmac_f32 v114, s90, v171 :: v_dual_fmac_f32 v115, s91, v171
        v_dual_fmac_f32 v116, s92, v171 :: v_dual_fmac_f32 v117, s93, v171
        v_dual_fmac_f32 v118, s94, v171 :: v_dual_fmac_f32 v119, s95, v171
        v_dual_fmac_f32 v120, s96, v171 :: v_dual_fmac_f32 v121, s97, v171
        v_dual_fmac_f32 v122, s98, v171 :: v_dual_fmac_f32 v123, s99, v171
        v_dual_fmac_f32 v124, s100, v171 :: v_dual_fmac_f32 v125, s101, v171
        v_dual_fmac_f32 v126, s102, v171 :: v_dual_fmac_f32 v127, s103, v171
.Lsecond_21:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v170 :: v_dual_fmac_f32 v129, s41, v170
        v_dual_fmac_f32 v130, s42, v170 :: v_dual_fmac_f32 v131, s43, v170
        v_dual_fmac_f32 v132, s44, v170 :: v_dual_fmac_f32 v133, s45, v170
        v_dual_fmac_f32 v134, s46, v170 :: v_dual_fmac_f32 v135, s47, v170
        v_dual_fmac_f32 v136, s48, v170 :: v_dual_fmac_f32 v137, s49, v170
        v_dual_fmac_f32 v138, s50, v170 :: v_dual_fmac_f32 v139, s51, v170
        v_dual_fmac_f32 v140, s52, v170 :: v_dual_fmac_f32 v141, s53, v170
        v_dual_fmac_f32 v142, s54, v170 :: v_dual_fmac_f32 v143, s55, v170
        s_cmp_ge_u32 11, s30
        s_cbranch_scc1 .Lsecond_22
        v_dual_fmac_f32 v128, s56, v171 :: v_dual_fmac_f32 v129, s57, v171
        v_dual_fmac_f32 v130, s58, v171 :: v_dual_fmac_f32 v131, s59, v171
        v_dual_fmac_f32 v132, s60, v171 :: v_dual_fmac_f32 v133, s61, v171
        v_dual_fmac_f32 v134, s62, v171 :: v_dual_fmac_f32 v135, s63, v171
        v_dual_fmac_f32 v136, s64, v171 :: v_dual_fmac_f32 v137, s65, v171
        v_dual_fmac_f32 v138, s66, v171 :: v_dual_fmac_f32 v139, s67, v171
        v_dual_fmac_f32 v140, s68, v171 :: v_dual_fmac_f32 v141, s69, v171
        v_dual_fmac_f32 v142, s70, v171 :: v_dual_fmac_f32 v143, s71, v171
.Lsecond_22:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 12, s30
        s_cbranch_scc1 .Lvalue_23
        s_mul_i32 s0, s28, 12
        s_mul_i32 s1, s28, 13
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_23:
        v_dual_fmac_f32 v144, s72, v170 :: v_dual_fmac_f32 v145, s73, v170
        v_dual_fmac_f32 v146, s74, v170 :: v_dual_fmac_f32 v147, s75, v170
        v_dual_fmac_f32 v148, s76, v170 :: v_dual_fmac_f32 v149, s77, v170
        v_dual_fmac_f32 v150, s78, v170 :: v_dual_fmac_f32 v151, s79, v170
        v_dual_fmac_f32 v152, s80, v170 :: v_dual_fmac_f32 v153, s81, v170
        v_dual_fmac_f32 v154, s82, v170 :: v_dual_fmac_f32 v155, s83, v170
        v_dual_fmac_f32 v156, s84, v170 :: v_dual_fmac_f32 v157, s85, v170
        v_dual_fmac_f32 v158, s86, v170 :: v_dual_fmac_f32 v159, s87, v170
        s_cmp_ge_u32 11, s30
        s_cbranch_scc1 .Lsecond_23
        v_dual_fmac_f32 v144, s88, v171 :: v_dual_fmac_f32 v145, s89, v171
        v_dual_fmac_f32 v146, s90, v171 :: v_dual_fmac_f32 v147, s91, v171
        v_dual_fmac_f32 v148, s92, v171 :: v_dual_fmac_f32 v149, s93, v171
        v_dual_fmac_f32 v150, s94, v171 :: v_dual_fmac_f32 v151, s95, v171
        v_dual_fmac_f32 v152, s96, v171 :: v_dual_fmac_f32 v153, s97, v171
        v_dual_fmac_f32 v154, s98, v171 :: v_dual_fmac_f32 v155, s99, v171
        v_dual_fmac_f32 v156, s100, v171 :: v_dual_fmac_f32 v157, s101, v171
        v_dual_fmac_f32 v158, s102, v171 :: v_dual_fmac_f32 v159, s103, v171
.Lsecond_23:
        s_cmp_ge_u32 12, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v172 :: v_dual_fmac_f32 v97, s41, v172
        v_dual_fmac_f32 v98, s42, v172 :: v_dual_fmac_f32 v99, s43, v172
        v_dual_fmac_f32 v100, s44, v172 :: v_dual_fmac_f32 v101, s45, v172
        v_dual_fmac_f32 v102, s46, v172 :: v_dual_fmac_f32 v103, s47, v172
        v_dual_fmac_f32 v104, s48, v172 :: v_dual_fmac_f32 v105, s49, v172
        v_dual_fmac_f32 v106, s50, v172 :: v_dual_fmac_f32 v107, s51, v172
        v_dual_fmac_f32 v108, s52, v172 :: v_dual_fmac_f32 v109, s53, v172
        v_dual_fmac_f32 v110, s54, v172 :: v_dual_fmac_f32 v111, s55, v172
        s_cmp_ge_u32 13, s30
        s_cbranch_scc1 .Lsecond_24
        v_dual_fmac_f32 v96, s56, v173 :: v_dual_fmac_f32 v97, s57, v173
        v_dual_fmac_f32 v98, s58, v173 :: v_dual_fmac_f32 v99, s59, v173
        v_dual_fmac_f32 v100, s60, v173 :: v_dual_fmac_f32 v101, s61, v173
        v_dual_fmac_f32 v102, s62, v173 :: v_dual_fmac_f32 v103, s63, v173
        v_dual_fmac_f32 v104, s64, v173 :: v_dual_fmac_f32 v105, s65, v173
        v_dual_fmac_f32 v106, s66, v173 :: v_dual_fmac_f32 v107, s67, v173
        v_dual_fmac_f32 v108, s68, v173 :: v_dual_fmac_f32 v109, s69, v173
        v_dual_fmac_f32 v110, s70, v173 :: v_dual_fmac_f32 v111, s71, v173
.Lsecond_24:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v172 :: v_dual_fmac_f32 v113, s73, v172
        v_dual_fmac_f32 v114, s74, v172 :: v_dual_fmac_f32 v115, s75, v172
        v_dual_fmac_f32 v116, s76, v172 :: v_dual_fmac_f32 v117, s77, v172
        v_dual_fmac_f32 v118, s78, v172 :: v_dual_fmac_f32 v119, s79, v172
        v_dual_fmac_f32 v120, s80, v172 :: v_dual_fmac_f32 v121, s81, v172
        v_dual_fmac_f32 v122, s82, v172 :: v_dual_fmac_f32 v123, s83, v172
        v_dual_fmac_f32 v124, s84, v172 :: v_dual_fmac_f32 v125, s85, v172
        v_dual_fmac_f32 v126, s86, v172 :: v_dual_fmac_f32 v127, s87, v172
        s_cmp_ge_u32 13, s30
        s_cbranch_scc1 .Lsecond_25
        v_dual_fmac_f32 v112, s88, v173 :: v_dual_fmac_f32 v113, s89, v173
        v_dual_fmac_f32 v114, s90, v173 :: v_dual_fmac_f32 v115, s91, v173
        v_dual_fmac_f32 v116, s92, v173 :: v_dual_fmac_f32 v117, s93, v173
        v_dual_fmac_f32 v118, s94, v173 :: v_dual_fmac_f32 v119, s95, v173
        v_dual_fmac_f32 v120, s96, v173 :: v_dual_fmac_f32 v121, s97, v173
        v_dual_fmac_f32 v122, s98, v173 :: v_dual_fmac_f32 v123, s99, v173
        v_dual_fmac_f32 v124, s100, v173 :: v_dual_fmac_f32 v125, s101, v173
        v_dual_fmac_f32 v126, s102, v173 :: v_dual_fmac_f32 v127, s103, v173
.Lsecond_25:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v172 :: v_dual_fmac_f32 v129, s41, v172
        v_dual_fmac_f32 v130, s42, v172 :: v_dual_fmac_f32 v131, s43, v172
        v_dual_fmac_f32 v132, s44, v172 :: v_dual_fmac_f32 v133, s45, v172
        v_dual_fmac_f32 v134, s46, v172 :: v_dual_fmac_f32 v135, s47, v172
        v_dual_fmac_f32 v136, s48, v172 :: v_dual_fmac_f32 v137, s49, v172
        v_dual_fmac_f32 v138, s50, v172 :: v_dual_fmac_f32 v139, s51, v172
        v_dual_fmac_f32 v140, s52, v172 :: v_dual_fmac_f32 v141, s53, v172
        v_dual_fmac_f32 v142, s54, v172 :: v_dual_fmac_f32 v143, s55, v172
        s_cmp_ge_u32 13, s30
        s_cbranch_scc1 .Lsecond_26
        v_dual_fmac_f32 v128, s56, v173 :: v_dual_fmac_f32 v129, s57, v173
        v_dual_fmac_f32 v130, s58, v173 :: v_dual_fmac_f32 v131, s59, v173
        v_dual_fmac_f32 v132, s60, v173 :: v_dual_fmac_f32 v133, s61, v173
        v_dual_fmac_f32 v134, s62, v173 :: v_dual_fmac_f32 v135, s63, v173
        v_dual_fmac_f32 v136, s64, v173 :: v_dual_fmac_f32 v137, s65, v173
        v_dual_fmac_f32 v138, s66, v173 :: v_dual_fmac_f32 v139, s67, v173
        v_dual_fmac_f32 v140, s68, v173 :: v_dual_fmac_f32 v141, s69, v173
        v_dual_fmac_f32 v142, s70, v173 :: v_dual_fmac_f32 v143, s71, v173
.Lsecond_26:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 14, s30
        s_cbranch_scc1 .Lvalue_27
        s_mul_i32 s0, s28, 14
        s_mul_i32 s1, s28, 15
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_27:
        v_dual_fmac_f32 v144, s72, v172 :: v_dual_fmac_f32 v145, s73, v172
        v_dual_fmac_f32 v146, s74, v172 :: v_dual_fmac_f32 v147, s75, v172
        v_dual_fmac_f32 v148, s76, v172 :: v_dual_fmac_f32 v149, s77, v172
        v_dual_fmac_f32 v150, s78, v172 :: v_dual_fmac_f32 v151, s79, v172
        v_dual_fmac_f32 v152, s80, v172 :: v_dual_fmac_f32 v153, s81, v172
        v_dual_fmac_f32 v154, s82, v172 :: v_dual_fmac_f32 v155, s83, v172
        v_dual_fmac_f32 v156, s84, v172 :: v_dual_fmac_f32 v157, s85, v172
        v_dual_fmac_f32 v158, s86, v172 :: v_dual_fmac_f32 v159, s87, v172
        s_cmp_ge_u32 13, s30
        s_cbranch_scc1 .Lsecond_27
        v_dual_fmac_f32 v144, s88, v173 :: v_dual_fmac_f32 v145, s89, v173
        v_dual_fmac_f32 v146, s90, v173 :: v_dual_fmac_f32 v147, s91, v173
        v_dual_fmac_f32 v148, s92, v173 :: v_dual_fmac_f32 v149, s93, v173
        v_dual_fmac_f32 v150, s94, v173 :: v_dual_fmac_f32 v151, s95, v173
        v_dual_fmac_f32 v152, s96, v173 :: v_dual_fmac_f32 v153, s97, v173
        v_dual_fmac_f32 v154, s98, v173 :: v_dual_fmac_f32 v155, s99, v173
        v_dual_fmac_f32 v156, s100, v173 :: v_dual_fmac_f32 v157, s101, v173
        v_dual_fmac_f32 v158, s102, v173 :: v_dual_fmac_f32 v159, s103, v173
.Lsecond_27:
        s_cmp_ge_u32 14, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v174 :: v_dual_fmac_f32 v97, s41, v174
        v_dual_fmac_f32 v98, s42, v174 :: v_dual_fmac_f32 v99, s43, v174
        v_dual_fmac_f32 v100, s44, v174 :: v_dual_fmac_f32 v101, s45, v174
        v_dual_fmac_f32 v102, s46, v174 :: v_dual_fmac_f32 v103, s47, v174
        v_dual_fmac_f32 v104, s48, v174 :: v_dual_fmac_f32 v105, s49, v174
        v_dual_fmac_f32 v106, s50, v174 :: v_dual_fmac_f32 v107, s51, v174
        v_dual_fmac_f32 v108, s52, v174 :: v_dual_fmac_f32 v109, s53, v174
        v_dual_fmac_f32 v110, s54, v174 :: v_dual_fmac_f32 v111, s55, v174
        s_cmp_ge_u32 15, s30
        s_cbranch_scc1 .Lsecond_28
        v_dual_fmac_f32 v96, s56, v175 :: v_dual_fmac_f32 v97, s57, v175
        v_dual_fmac_f32 v98, s58, v175 :: v_dual_fmac_f32 v99, s59, v175
        v_dual_fmac_f32 v100, s60, v175 :: v_dual_fmac_f32 v101, s61, v175
        v_dual_fmac_f32 v102, s62, v175 :: v_dual_fmac_f32 v103, s63, v175
        v_dual_fmac_f32 v104, s64, v175 :: v_dual_fmac_f32 v105, s65, v175
        v_dual_fmac_f32 v106, s66, v175 :: v_dual_fmac_f32 v107, s67, v175
        v_dual_fmac_f32 v108, s68, v175 :: v_dual_fmac_f32 v109, s69, v175
        v_dual_fmac_f32 v110, s70, v175 :: v_dual_fmac_f32 v111, s71, v175
.Lsecond_28:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v174 :: v_dual_fmac_f32 v113, s73, v174
        v_dual_fmac_f32 v114, s74, v174 :: v_dual_fmac_f32 v115, s75, v174
        v_dual_fmac_f32 v116, s76, v174 :: v_dual_fmac_f32 v117, s77, v174
        v_dual_fmac_f32 v118, s78, v174 :: v_dual_fmac_f32 v119, s79, v174
        v_dual_fmac_f32 v120, s80, v174 :: v_dual_fmac_f32 v121, s81, v174
        v_dual_fmac_f32 v122, s82, v174 :: v_dual_fmac_f32 v123, s83, v174
        v_dual_fmac_f32 v124, s84, v174 :: v_dual_fmac_f32 v125, s85, v174
        v_dual_fmac_f32 v126, s86, v174 :: v_dual_fmac_f32 v127, s87, v174
        s_cmp_ge_u32 15, s30
        s_cbranch_scc1 .Lsecond_29
        v_dual_fmac_f32 v112, s88, v175 :: v_dual_fmac_f32 v113, s89, v175
        v_dual_fmac_f32 v114, s90, v175 :: v_dual_fmac_f32 v115, s91, v175
        v_dual_fmac_f32 v116, s92, v175 :: v_dual_fmac_f32 v117, s93, v175
        v_dual_fmac_f32 v118, s94, v175 :: v_dual_fmac_f32 v119, s95, v175
        v_dual_fmac_f32 v120, s96, v175 :: v_dual_fmac_f32 v121, s97, v175
        v_dual_fmac_f32 v122, s98, v175 :: v_dual_fmac_f32 v123, s99, v175
        v_dual_fmac_f32 v124, s100, v175 :: v_dual_fmac_f32 v125, s101, v175
        v_dual_fmac_f32 v126, s102, v175 :: v_dual_fmac_f32 v127, s103, v175
.Lsecond_29:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v174 :: v_dual_fmac_f32 v129, s41, v174
        v_dual_fmac_f32 v130, s42, v174 :: v_dual_fmac_f32 v131, s43, v174
        v_dual_fmac_f32 v132, s44, v174 :: v_dual_fmac_f32 v133, s45, v174
        v_dual_fmac_f32 v134, s46, v174 :: v_dual_fmac_f32 v135, s47, v174
        v_dual_fmac_f32 v136, s48, v174 :: v_dual_fmac_f32 v137, s49, v174
        v_dual_fmac_f32 v138, s50, v174 :: v_dual_fmac_f32 v139, s51, v174
        v_dual_fmac_f32 v140, s52, v174 :: v_dual_fmac_f32 v141, s53, v174
        v_dual_fmac_f32 v142, s54, v174 :: v_dual_fmac_f32 v143, s55, v174
        s_cmp_ge_u32 15, s30
        s_cbranch_scc1 .Lsecond_30
        v_dual_fmac_f32 v128, s56, v175 :: v_dual_fmac_f32 v129, s57, v175
        v_dual_fmac_f32 v130, s58, v175 :: v_dual_fmac_f32 v131, s59, v175
        v_dual_fmac_f32 v132, s60, v175 :: v_dual_fmac_f32 v133, s61, v175
        v_dual_fmac_f32 v134, s62, v175 :: v_dual_fmac_f32 v135, s63, v175
        v_dual_fmac_f32 v136, s64, v175 :: v_dual_fmac_f32 v137, s65, v175
        v_dual_fmac_f32 v138, s66, v175 :: v_dual_fmac_f32 v139, s67, v175
        v_dual_fmac_f32 v140, s68, v175 :: v_dual_fmac_f32 v141, s69, v175
        v_dual_fmac_f32 v142, s70, v175 :: v_dual_fmac_f32 v143, s71, v175
.Lsecond_30:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 16, s30
        s_cbranch_scc1 .Lvalue_31
        s_mul_i32 s0, s28, 16
        s_mul_i32 s1, s28, 17
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_31:
        v_dual_fmac_f32 v144, s72, v174 :: v_dual_fmac_f32 v145, s73, v174
        v_dual_fmac_f32 v146, s74, v174 :: v_dual_fmac_f32 v147, s75, v174
        v_dual_fmac_f32 v148, s76, v174 :: v_dual_fmac_f32 v149, s77, v174
        v_dual_fmac_f32 v150, s78, v174 :: v_dual_fmac_f32 v151, s79, v174
        v_dual_fmac_f32 v152, s80, v174 :: v_dual_fmac_f32 v153, s81, v174
        v_dual_fmac_f32 v154, s82, v174 :: v_dual_fmac_f32 v155, s83, v174
        v_dual_fmac_f32 v156, s84, v174 :: v_dual_fmac_f32 v157, s85, v174
        v_dual_fmac_f32 v158, s86, v174 :: v_dual_fmac_f32 v159, s87, v174
        s_cmp_ge_u32 15, s30
        s_cbranch_scc1 .Lsecond_31
        v_dual_fmac_f32 v144, s88, v175 :: v_dual_fmac_f32 v145, s89, v175
        v_dual_fmac_f32 v146, s90, v175 :: v_dual_fmac_f32 v147, s91, v175
        v_dual_fmac_f32 v148, s92, v175 :: v_dual_fmac_f32 v149, s93, v175
        v_dual_fmac_f32 v150, s94, v175 :: v_dual_fmac_f32 v151, s95, v175
        v_dual_fmac_f32 v152, s96, v175 :: v_dual_fmac_f32 v153, s97, v175
        v_dual_fmac_f32 v154, s98, v175 :: v_dual_fmac_f32 v155, s99, v175
        v_dual_fmac_f32 v156, s100, v175 :: v_dual_fmac_f32 v157, s101, v175
        v_dual_fmac_f32 v158, s102, v175 :: v_dual_fmac_f32 v159, s103, v175
.Lsecond_31:
        s_cmp_ge_u32 16, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v176 :: v_dual_fmac_f32 v97, s41, v176
        v_dual_fmac_f32 v98, s42, v176 :: v_dual_fmac_f32 v99, s43, v176
        v_dual_fmac_f32 v100, s44, v176 :: v_dual_fmac_f32 v101, s45, v176
        v_dual_fmac_f32 v102, s46, v176 :: v_dual_fmac_f32 v103, s47, v176
        v_dual_fmac_f32 v104, s48, v176 :: v_dual_fmac_f32 v105, s49, v176
        v_dual_fmac_f32 v106, s50, v176 :: v_dual_fmac_f32 v107, s51, v176
        v_dual_fmac_f32 v108, s52, v176 :: v_dual_fmac_f32 v109, s53, v176
        v_dual_fmac_f32 v110, s54, v176 :: v_dual_fmac_f32 v111, s55, v176
        s_cmp_ge_u32 17, s30
        s_cbranch_scc1 .Lsecond_32
        v_dual_fmac_f32 v96, s56, v177 :: v_dual_fmac_f32 v97, s57, v177
        v_dual_fmac_f32 v98, s58, v177 :: v_dual_fmac_f32 v99, s59, v177
        v_dual_fmac_f32 v100, s60, v177 :: v_dual_fmac_f32 v101, s61, v177
        v_dual_fmac_f32 v102, s62, v177 :: v_dual_fmac_f32 v103, s63, v177
        v_dual_fmac_f32 v104, s64, v177 :: v_dual_fmac_f32 v105, s65, v177
        v_dual_fmac_f32 v106, s66, v177 :: v_dual_fmac_f32 v107, s67, v177
        v_dual_fmac_f32 v108, s68, v177 :: v_dual_fmac_f32 v109, s69, v177
        v_dual_fmac_f32 v110, s70, v177 :: v_dual_fmac_f32 v111, s71, v177
.Lsecond_32:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v176 :: v_dual_fmac_f32 v113, s73, v176
        v_dual_fmac_f32 v114, s74, v176 :: v_dual_fmac_f32 v115, s75, v176
        v_dual_fmac_f32 v116, s76, v176 :: v_dual_fmac_f32 v117, s77, v176
        v_dual_fmac_f32 v118, s78, v176 :: v_dual_fmac_f32 v119, s79, v176
        v_dual_fmac_f32 v120, s80, v176 :: v_dual_fmac_f32 v121, s81, v176
        v_dual_fmac_f32 v122, s82, v176 :: v_dual_fmac_f32 v123, s83, v176
        v_dual_fmac_f32 v124, s84, v176 :: v_dual_fmac_f32 v125, s85, v176
        v_dual_fmac_f32 v126, s86, v176 :: v_dual_fmac_f32 v127, s87, v176
        s_cmp_ge_u32 17, s30
        s_cbranch_scc1 .Lsecond_33
        v_dual_fmac_f32 v112, s88, v177 :: v_dual_fmac_f32 v113, s89, v177
        v_dual_fmac_f32 v114, s90, v177 :: v_dual_fmac_f32 v115, s91, v177
        v_dual_fmac_f32 v116, s92, v177 :: v_dual_fmac_f32 v117, s93, v177
        v_dual_fmac_f32 v118, s94, v177 :: v_dual_fmac_f32 v119, s95, v177
        v_dual_fmac_f32 v120, s96, v177 :: v_dual_fmac_f32 v121, s97, v177
        v_dual_fmac_f32 v122, s98, v177 :: v_dual_fmac_f32 v123, s99, v177
        v_dual_fmac_f32 v124, s100, v177 :: v_dual_fmac_f32 v125, s101, v177
        v_dual_fmac_f32 v126, s102, v177 :: v_dual_fmac_f32 v127, s103, v177
.Lsecond_33:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v176 :: v_dual_fmac_f32 v129, s41, v176
        v_dual_fmac_f32 v130, s42, v176 :: v_dual_fmac_f32 v131, s43, v176
        v_dual_fmac_f32 v132, s44, v176 :: v_dual_fmac_f32 v133, s45, v176
        v_dual_fmac_f32 v134, s46, v176 :: v_dual_fmac_f32 v135, s47, v176
        v_dual_fmac_f32 v136, s48, v176 :: v_dual_fmac_f32 v137, s49, v176
        v_dual_fmac_f32 v138, s50, v176 :: v_dual_fmac_f32 v139, s51, v176
        v_dual_fmac_f32 v140, s52, v176 :: v_dual_fmac_f32 v141, s53, v176
        v_dual_fmac_f32 v142, s54, v176 :: v_dual_fmac_f32 v143, s55, v176
        s_cmp_ge_u32 17, s30
        s_cbranch_scc1 .Lsecond_34
        v_dual_fmac_f32 v128, s56, v177 :: v_dual_fmac_f32 v129, s57, v177
        v_dual_fmac_f32 v130, s58, v177 :: v_dual_fmac_f32 v131, s59, v177
        v_dual_fmac_f32 v132, s60, v177 :: v_dual_fmac_f32 v133, s61, v177
        v_dual_fmac_f32 v134, s62, v177 :: v_dual_fmac_f32 v135, s63, v177
        v_dual_fmac_f32 v136, s64, v177 :: v_dual_fmac_f32 v137, s65, v177
        v_dual_fmac_f32 v138, s66, v177 :: v_dual_fmac_f32 v139, s67, v177
        v_dual_fmac_f32 v140, s68, v177 :: v_dual_fmac_f32 v141, s69, v177
        v_dual_fmac_f32 v142, s70, v177 :: v_dual_fmac_f32 v143, s71, v177
.Lsecond_34:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 18, s30
        s_cbranch_scc1 .Lvalue_35
        s_mul_i32 s0, s28, 18
        s_mul_i32 s1, s28, 19
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_35:
        v_dual_fmac_f32 v144, s72, v176 :: v_dual_fmac_f32 v145, s73, v176
        v_dual_fmac_f32 v146, s74, v176 :: v_dual_fmac_f32 v147, s75, v176
        v_dual_fmac_f32 v148, s76, v176 :: v_dual_fmac_f32 v149, s77, v176
        v_dual_fmac_f32 v150, s78, v176 :: v_dual_fmac_f32 v151, s79, v176
        v_dual_fmac_f32 v152, s80, v176 :: v_dual_fmac_f32 v153, s81, v176
        v_dual_fmac_f32 v154, s82, v176 :: v_dual_fmac_f32 v155, s83, v176
        v_dual_fmac_f32 v156, s84, v176 :: v_dual_fmac_f32 v157, s85, v176
        v_dual_fmac_f32 v158, s86, v176 :: v_dual_fmac_f32 v159, s87, v176
        s_cmp_ge_u32 17, s30
        s_cbranch_scc1 .Lsecond_35
        v_dual_fmac_f32 v144, s88, v177 :: v_dual_fmac_f32 v145, s89, v177
        v_dual_fmac_f32 v146, s90, v177 :: v_dual_fmac_f32 v147, s91, v177
        v_dual_fmac_f32 v148, s92, v177 :: v_dual_fmac_f32 v149, s93, v177
        v_dual_fmac_f32 v150, s94, v177 :: v_dual_fmac_f32 v151, s95, v177
        v_dual_fmac_f32 v152, s96, v177 :: v_dual_fmac_f32 v153, s97, v177
        v_dual_fmac_f32 v154, s98, v177 :: v_dual_fmac_f32 v155, s99, v177
        v_dual_fmac_f32 v156, s100, v177 :: v_dual_fmac_f32 v157, s101, v177
        v_dual_fmac_f32 v158, s102, v177 :: v_dual_fmac_f32 v159, s103, v177
.Lsecond_35:
        s_cmp_ge_u32 18, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v178 :: v_dual_fmac_f32 v97, s41, v178
        v_dual_fmac_f32 v98, s42, v178 :: v_dual_fmac_f32 v99, s43, v178
        v_dual_fmac_f32 v100, s44, v178 :: v_dual_fmac_f32 v101, s45, v178
        v_dual_fmac_f32 v102, s46, v178 :: v_dual_fmac_f32 v103, s47, v178
        v_dual_fmac_f32 v104, s48, v178 :: v_dual_fmac_f32 v105, s49, v178
        v_dual_fmac_f32 v106, s50, v178 :: v_dual_fmac_f32 v107, s51, v178
        v_dual_fmac_f32 v108, s52, v178 :: v_dual_fmac_f32 v109, s53, v178
        v_dual_fmac_f32 v110, s54, v178 :: v_dual_fmac_f32 v111, s55, v178
        s_cmp_ge_u32 19, s30
        s_cbranch_scc1 .Lsecond_36
        v_dual_fmac_f32 v96, s56, v179 :: v_dual_fmac_f32 v97, s57, v179
        v_dual_fmac_f32 v98, s58, v179 :: v_dual_fmac_f32 v99, s59, v179
        v_dual_fmac_f32 v100, s60, v179 :: v_dual_fmac_f32 v101, s61, v179
        v_dual_fmac_f32 v102, s62, v179 :: v_dual_fmac_f32 v103, s63, v179
        v_dual_fmac_f32 v104, s64, v179 :: v_dual_fmac_f32 v105, s65, v179
        v_dual_fmac_f32 v106, s66, v179 :: v_dual_fmac_f32 v107, s67, v179
        v_dual_fmac_f32 v108, s68, v179 :: v_dual_fmac_f32 v109, s69, v179
        v_dual_fmac_f32 v110, s70, v179 :: v_dual_fmac_f32 v111, s71, v179
.Lsecond_36:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v178 :: v_dual_fmac_f32 v113, s73, v178
        v_dual_fmac_f32 v114, s74, v178 :: v_dual_fmac_f32 v115, s75, v178
        v_dual_fmac_f32 v116, s76, v178 :: v_dual_fmac_f32 v117, s77, v178
        v_dual_fmac_f32 v118, s78, v178 :: v_dual_fmac_f32 v119, s79, v178
        v_dual_fmac_f32 v120, s80, v178 :: v_dual_fmac_f32 v121, s81, v178
        v_dual_fmac_f32 v122, s82, v178 :: v_dual_fmac_f32 v123, s83, v178
        v_dual_fmac_f32 v124, s84, v178 :: v_dual_fmac_f32 v125, s85, v178
        v_dual_fmac_f32 v126, s86, v178 :: v_dual_fmac_f32 v127, s87, v178
        s_cmp_ge_u32 19, s30
        s_cbranch_scc1 .Lsecond_37
        v_dual_fmac_f32 v112, s88, v179 :: v_dual_fmac_f32 v113, s89, v179
        v_dual_fmac_f32 v114, s90, v179 :: v_dual_fmac_f32 v115, s91, v179
        v_dual_fmac_f32 v116, s92, v179 :: v_dual_fmac_f32 v117, s93, v179
        v_dual_fmac_f32 v118, s94, v179 :: v_dual_fmac_f32 v119, s95, v179
        v_dual_fmac_f32 v120, s96, v179 :: v_dual_fmac_f32 v121, s97, v179
        v_dual_fmac_f32 v122, s98, v179 :: v_dual_fmac_f32 v123, s99, v179
        v_dual_fmac_f32 v124, s100, v179 :: v_dual_fmac_f32 v125, s101, v179
        v_dual_fmac_f32 v126, s102, v179 :: v_dual_fmac_f32 v127, s103, v179
.Lsecond_37:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v178 :: v_dual_fmac_f32 v129, s41, v178
        v_dual_fmac_f32 v130, s42, v178 :: v_dual_fmac_f32 v131, s43, v178
        v_dual_fmac_f32 v132, s44, v178 :: v_dual_fmac_f32 v133, s45, v178
        v_dual_fmac_f32 v134, s46, v178 :: v_dual_fmac_f32 v135, s47, v178
        v_dual_fmac_f32 v136, s48, v178 :: v_dual_fmac_f32 v137, s49, v178
        v_dual_fmac_f32 v138, s50, v178 :: v_dual_fmac_f32 v139, s51, v178
        v_dual_fmac_f32 v140, s52, v178 :: v_dual_fmac_f32 v141, s53, v178
        v_dual_fmac_f32 v142, s54, v178 :: v_dual_fmac_f32 v143, s55, v178
        s_cmp_ge_u32 19, s30
        s_cbranch_scc1 .Lsecond_38
        v_dual_fmac_f32 v128, s56, v179 :: v_dual_fmac_f32 v129, s57, v179
        v_dual_fmac_f32 v130, s58, v179 :: v_dual_fmac_f32 v131, s59, v179
        v_dual_fmac_f32 v132, s60, v179 :: v_dual_fmac_f32 v133, s61, v179
        v_dual_fmac_f32 v134, s62, v179 :: v_dual_fmac_f32 v135, s63, v179
        v_dual_fmac_f32 v136, s64, v179 :: v_dual_fmac_f32 v137, s65, v179
        v_dual_fmac_f32 v138, s66, v179 :: v_dual_fmac_f32 v139, s67, v179
        v_dual_fmac_f32 v140, s68, v179 :: v_dual_fmac_f32 v141, s69, v179
        v_dual_fmac_f32 v142, s70, v179 :: v_dual_fmac_f32 v143, s71, v179
.Lsecond_38:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 20, s30
        s_cbranch_scc1 .Lvalue_39
        s_mul_i32 s0, s28, 20
        s_mul_i32 s1, s28, 21
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_39:
        v_dual_fmac_f32 v144, s72, v178 :: v_dual_fmac_f32 v145, s73, v178
        v_dual_fmac_f32 v146, s74, v178 :: v_dual_fmac_f32 v147, s75, v178
        v_dual_fmac_f32 v148, s76, v178 :: v_dual_fmac_f32 v149, s77, v178
        v_dual_fmac_f32 v150, s78, v178 :: v_dual_fmac_f32 v151, s79, v178
        v_dual_fmac_f32 v152, s80, v178 :: v_dual_fmac_f32 v153, s81, v178
        v_dual_fmac_f32 v154, s82, v178 :: v_dual_fmac_f32 v155, s83, v178
        v_dual_fmac_f32 v156, s84, v178 :: v_dual_fmac_f32 v157, s85, v178
        v_dual_fmac_f32 v158, s86, v178 :: v_dual_fmac_f32 v159, s87, v178
        s_cmp_ge_u32 19, s30
        s_cbranch_scc1 .Lsecond_39
        v_dual_fmac_f32 v144, s88, v179 :: v_dual_fmac_f32 v145, s89, v179
        v_dual_fmac_f32 v146, s90, v179 :: v_dual_fmac_f32 v147, s91, v179
        v_dual_fmac_f32 v148, s92, v179 :: v_dual_fmac_f32 v149, s93, v179
        v_dual_fmac_f32 v150, s94, v179 :: v_dual_fmac_f32 v151, s95, v179
        v_dual_fmac_f32 v152, s96, v179 :: v_dual_fmac_f32 v153, s97, v179
        v_dual_fmac_f32 v154, s98, v179 :: v_dual_fmac_f32 v155, s99, v179
        v_dual_fmac_f32 v156, s100, v179 :: v_dual_fmac_f32 v157, s101, v179
        v_dual_fmac_f32 v158, s102, v179 :: v_dual_fmac_f32 v159, s103, v179
.Lsecond_39:
        s_cmp_ge_u32 20, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v180 :: v_dual_fmac_f32 v97, s41, v180
        v_dual_fmac_f32 v98, s42, v180 :: v_dual_fmac_f32 v99, s43, v180
        v_dual_fmac_f32 v100, s44, v180 :: v_dual_fmac_f32 v101, s45, v180
        v_dual_fmac_f32 v102, s46, v180 :: v_dual_fmac_f32 v103, s47, v180
        v_dual_fmac_f32 v104, s48, v180 :: v_dual_fmac_f32 v105, s49, v180
        v_dual_fmac_f32 v106, s50, v180 :: v_dual_fmac_f32 v107, s51, v180
        v_dual_fmac_f32 v108, s52, v180 :: v_dual_fmac_f32 v109, s53, v180
        v_dual_fmac_f32 v110, s54, v180 :: v_dual_fmac_f32 v111, s55, v180
        s_cmp_ge_u32 21, s30
        s_cbranch_scc1 .Lsecond_40
        v_dual_fmac_f32 v96, s56, v181 :: v_dual_fmac_f32 v97, s57, v181
        v_dual_fmac_f32 v98, s58, v181 :: v_dual_fmac_f32 v99, s59, v181
        v_dual_fmac_f32 v100, s60, v181 :: v_dual_fmac_f32 v101, s61, v181
        v_dual_fmac_f32 v102, s62, v181 :: v_dual_fmac_f32 v103, s63, v181
        v_dual_fmac_f32 v104, s64, v181 :: v_dual_fmac_f32 v105, s65, v181
        v_dual_fmac_f32 v106, s66, v181 :: v_dual_fmac_f32 v107, s67, v181
        v_dual_fmac_f32 v108, s68, v181 :: v_dual_fmac_f32 v109, s69, v181
        v_dual_fmac_f32 v110, s70, v181 :: v_dual_fmac_f32 v111, s71, v181
.Lsecond_40:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v180 :: v_dual_fmac_f32 v113, s73, v180
        v_dual_fmac_f32 v114, s74, v180 :: v_dual_fmac_f32 v115, s75, v180
        v_dual_fmac_f32 v116, s76, v180 :: v_dual_fmac_f32 v117, s77, v180
        v_dual_fmac_f32 v118, s78, v180 :: v_dual_fmac_f32 v119, s79, v180
        v_dual_fmac_f32 v120, s80, v180 :: v_dual_fmac_f32 v121, s81, v180
        v_dual_fmac_f32 v122, s82, v180 :: v_dual_fmac_f32 v123, s83, v180
        v_dual_fmac_f32 v124, s84, v180 :: v_dual_fmac_f32 v125, s85, v180
        v_dual_fmac_f32 v126, s86, v180 :: v_dual_fmac_f32 v127, s87, v180
        s_cmp_ge_u32 21, s30
        s_cbranch_scc1 .Lsecond_41
        v_dual_fmac_f32 v112, s88, v181 :: v_dual_fmac_f32 v113, s89, v181
        v_dual_fmac_f32 v114, s90, v181 :: v_dual_fmac_f32 v115, s91, v181
        v_dual_fmac_f32 v116, s92, v181 :: v_dual_fmac_f32 v117, s93, v181
        v_dual_fmac_f32 v118, s94, v181 :: v_dual_fmac_f32 v119, s95, v181
        v_dual_fmac_f32 v120, s96, v181 :: v_dual_fmac_f32 v121, s97, v181
        v_dual_fmac_f32 v122, s98, v181 :: v_dual_fmac_f32 v123, s99, v181
        v_dual_fmac_f32 v124, s100, v181 :: v_dual_fmac_f32 v125, s101, v181
        v_dual_fmac_f32 v126, s102, v181 :: v_dual_fmac_f32 v127, s103, v181
.Lsecond_41:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v180 :: v_dual_fmac_f32 v129, s41, v180
        v_dual_fmac_f32 v130, s42, v180 :: v_dual_fmac_f32 v131, s43, v180
        v_dual_fmac_f32 v132, s44, v180 :: v_dual_fmac_f32 v133, s45, v180
        v_dual_fmac_f32 v134, s46, v180 :: v_dual_fmac_f32 v135, s47, v180
        v_dual_fmac_f32 v136, s48, v180 :: v_dual_fmac_f32 v137, s49, v180
        v_dual_fmac_f32 v138, s50, v180 :: v_dual_fmac_f32 v139, s51, v180
        v_dual_fmac_f32 v140, s52, v180 :: v_dual_fmac_f32 v141, s53, v180
        v_dual_fmac_f32 v142, s54, v180 :: v_dual_fmac_f32 v143, s55, v180
        s_cmp_ge_u32 21, s30
        s_cbranch_scc1 .Lsecond_42
        v_dual_fmac_f32 v128, s56, v181 :: v_dual_fmac_f32 v129, s57, v181
        v_dual_fmac_f32 v130, s58, v181 :: v_dual_fmac_f32 v131, s59, v181
        v_dual_fmac_f32 v132, s60, v181 :: v_dual_fmac_f32 v133, s61, v181
        v_dual_fmac_f32 v134, s62, v181 :: v_dual_fmac_f32 v135, s63, v181
        v_dual_fmac_f32 v136, s64, v181 :: v_dual_fmac_f32 v137, s65, v181
        v_dual_fmac_f32 v138, s66, v181 :: v_dual_fmac_f32 v139, s67, v181
        v_dual_fmac_f32 v140, s68, v181 :: v_dual_fmac_f32 v141, s69, v181
        v_dual_fmac_f32 v142, s70, v181 :: v_dual_fmac_f32 v143, s71, v181
.Lsecond_42:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 22, s30
        s_cbranch_scc1 .Lvalue_43
        s_mul_i32 s0, s28, 22
        s_mul_i32 s1, s28, 23
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_43:
        v_dual_fmac_f32 v144, s72, v180 :: v_dual_fmac_f32 v145, s73, v180
        v_dual_fmac_f32 v146, s74, v180 :: v_dual_fmac_f32 v147, s75, v180
        v_dual_fmac_f32 v148, s76, v180 :: v_dual_fmac_f32 v149, s77, v180
        v_dual_fmac_f32 v150, s78, v180 :: v_dual_fmac_f32 v151, s79, v180
        v_dual_fmac_f32 v152, s80, v180 :: v_dual_fmac_f32 v153, s81, v180
        v_dual_fmac_f32 v154, s82, v180 :: v_dual_fmac_f32 v155, s83, v180
        v_dual_fmac_f32 v156, s84, v180 :: v_dual_fmac_f32 v157, s85, v180
        v_dual_fmac_f32 v158, s86, v180 :: v_dual_fmac_f32 v159, s87, v180
        s_cmp_ge_u32 21, s30
        s_cbranch_scc1 .Lsecond_43
        v_dual_fmac_f32 v144, s88, v181 :: v_dual_fmac_f32 v145, s89, v181
        v_dual_fmac_f32 v146, s90, v181 :: v_dual_fmac_f32 v147, s91, v181
        v_dual_fmac_f32 v148, s92, v181 :: v_dual_fmac_f32 v149, s93, v181
        v_dual_fmac_f32 v150, s94, v181 :: v_dual_fmac_f32 v151, s95, v181
        v_dual_fmac_f32 v152, s96, v181 :: v_dual_fmac_f32 v153, s97, v181
        v_dual_fmac_f32 v154, s98, v181 :: v_dual_fmac_f32 v155, s99, v181
        v_dual_fmac_f32 v156, s100, v181 :: v_dual_fmac_f32 v157, s101, v181
        v_dual_fmac_f32 v158, s102, v181 :: v_dual_fmac_f32 v159, s103, v181
.Lsecond_43:
        s_cmp_ge_u32 22, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v182 :: v_dual_fmac_f32 v97, s41, v182
        v_dual_fmac_f32 v98, s42, v182 :: v_dual_fmac_f32 v99, s43, v182
        v_dual_fmac_f32 v100, s44, v182 :: v_dual_fmac_f32 v101, s45, v182
        v_dual_fmac_f32 v102, s46, v182 :: v_dual_fmac_f32 v103, s47, v182
        v_dual_fmac_f32 v104, s48, v182 :: v_dual_fmac_f32 v105, s49, v182
        v_dual_fmac_f32 v106, s50, v182 :: v_dual_fmac_f32 v107, s51, v182
        v_dual_fmac_f32 v108, s52, v182 :: v_dual_fmac_f32 v109, s53, v182
        v_dual_fmac_f32 v110, s54, v182 :: v_dual_fmac_f32 v111, s55, v182
        s_cmp_ge_u32 23, s30
        s_cbranch_scc1 .Lsecond_44
        v_dual_fmac_f32 v96, s56, v183 :: v_dual_fmac_f32 v97, s57, v183
        v_dual_fmac_f32 v98, s58, v183 :: v_dual_fmac_f32 v99, s59, v183
        v_dual_fmac_f32 v100, s60, v183 :: v_dual_fmac_f32 v101, s61, v183
        v_dual_fmac_f32 v102, s62, v183 :: v_dual_fmac_f32 v103, s63, v183
        v_dual_fmac_f32 v104, s64, v183 :: v_dual_fmac_f32 v105, s65, v183
        v_dual_fmac_f32 v106, s66, v183 :: v_dual_fmac_f32 v107, s67, v183
        v_dual_fmac_f32 v108, s68, v183 :: v_dual_fmac_f32 v109, s69, v183
        v_dual_fmac_f32 v110, s70, v183 :: v_dual_fmac_f32 v111, s71, v183
.Lsecond_44:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v182 :: v_dual_fmac_f32 v113, s73, v182
        v_dual_fmac_f32 v114, s74, v182 :: v_dual_fmac_f32 v115, s75, v182
        v_dual_fmac_f32 v116, s76, v182 :: v_dual_fmac_f32 v117, s77, v182
        v_dual_fmac_f32 v118, s78, v182 :: v_dual_fmac_f32 v119, s79, v182
        v_dual_fmac_f32 v120, s80, v182 :: v_dual_fmac_f32 v121, s81, v182
        v_dual_fmac_f32 v122, s82, v182 :: v_dual_fmac_f32 v123, s83, v182
        v_dual_fmac_f32 v124, s84, v182 :: v_dual_fmac_f32 v125, s85, v182
        v_dual_fmac_f32 v126, s86, v182 :: v_dual_fmac_f32 v127, s87, v182
        s_cmp_ge_u32 23, s30
        s_cbranch_scc1 .Lsecond_45
        v_dual_fmac_f32 v112, s88, v183 :: v_dual_fmac_f32 v113, s89, v183
        v_dual_fmac_f32 v114, s90, v183 :: v_dual_fmac_f32 v115, s91, v183
        v_dual_fmac_f32 v116, s92, v183 :: v_dual_fmac_f32 v117, s93, v183
        v_dual_fmac_f32 v118, s94, v183 :: v_dual_fmac_f32 v119, s95, v183
        v_dual_fmac_f32 v120, s96, v183 :: v_dual_fmac_f32 v121, s97, v183
        v_dual_fmac_f32 v122, s98, v183 :: v_dual_fmac_f32 v123, s99, v183
        v_dual_fmac_f32 v124, s100, v183 :: v_dual_fmac_f32 v125, s101, v183
        v_dual_fmac_f32 v126, s102, v183 :: v_dual_fmac_f32 v127, s103, v183
.Lsecond_45:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v182 :: v_dual_fmac_f32 v129, s41, v182
        v_dual_fmac_f32 v130, s42, v182 :: v_dual_fmac_f32 v131, s43, v182
        v_dual_fmac_f32 v132, s44, v182 :: v_dual_fmac_f32 v133, s45, v182
        v_dual_fmac_f32 v134, s46, v182 :: v_dual_fmac_f32 v135, s47, v182
        v_dual_fmac_f32 v136, s48, v182 :: v_dual_fmac_f32 v137, s49, v182
        v_dual_fmac_f32 v138, s50, v182 :: v_dual_fmac_f32 v139, s51, v182
        v_dual_fmac_f32 v140, s52, v182 :: v_dual_fmac_f32 v141, s53, v182
        v_dual_fmac_f32 v142, s54, v182 :: v_dual_fmac_f32 v143, s55, v182
        s_cmp_ge_u32 23, s30
        s_cbranch_scc1 .Lsecond_46
        v_dual_fmac_f32 v128, s56, v183 :: v_dual_fmac_f32 v129, s57, v183
        v_dual_fmac_f32 v130, s58, v183 :: v_dual_fmac_f32 v131, s59, v183
        v_dual_fmac_f32 v132, s60, v183 :: v_dual_fmac_f32 v133, s61, v183
        v_dual_fmac_f32 v134, s62, v183 :: v_dual_fmac_f32 v135, s63, v183
        v_dual_fmac_f32 v136, s64, v183 :: v_dual_fmac_f32 v137, s65, v183
        v_dual_fmac_f32 v138, s66, v183 :: v_dual_fmac_f32 v139, s67, v183
        v_dual_fmac_f32 v140, s68, v183 :: v_dual_fmac_f32 v141, s69, v183
        v_dual_fmac_f32 v142, s70, v183 :: v_dual_fmac_f32 v143, s71, v183
.Lsecond_46:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 24, s30
        s_cbranch_scc1 .Lvalue_47
        s_mul_i32 s0, s28, 24
        s_mul_i32 s1, s28, 25
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_47:
        v_dual_fmac_f32 v144, s72, v182 :: v_dual_fmac_f32 v145, s73, v182
        v_dual_fmac_f32 v146, s74, v182 :: v_dual_fmac_f32 v147, s75, v182
        v_dual_fmac_f32 v148, s76, v182 :: v_dual_fmac_f32 v149, s77, v182
        v_dual_fmac_f32 v150, s78, v182 :: v_dual_fmac_f32 v151, s79, v182
        v_dual_fmac_f32 v152, s80, v182 :: v_dual_fmac_f32 v153, s81, v182
        v_dual_fmac_f32 v154, s82, v182 :: v_dual_fmac_f32 v155, s83, v182
        v_dual_fmac_f32 v156, s84, v182 :: v_dual_fmac_f32 v157, s85, v182
        v_dual_fmac_f32 v158, s86, v182 :: v_dual_fmac_f32 v159, s87, v182
        s_cmp_ge_u32 23, s30
        s_cbranch_scc1 .Lsecond_47
        v_dual_fmac_f32 v144, s88, v183 :: v_dual_fmac_f32 v145, s89, v183
        v_dual_fmac_f32 v146, s90, v183 :: v_dual_fmac_f32 v147, s91, v183
        v_dual_fmac_f32 v148, s92, v183 :: v_dual_fmac_f32 v149, s93, v183
        v_dual_fmac_f32 v150, s94, v183 :: v_dual_fmac_f32 v151, s95, v183
        v_dual_fmac_f32 v152, s96, v183 :: v_dual_fmac_f32 v153, s97, v183
        v_dual_fmac_f32 v154, s98, v183 :: v_dual_fmac_f32 v155, s99, v183
        v_dual_fmac_f32 v156, s100, v183 :: v_dual_fmac_f32 v157, s101, v183
        v_dual_fmac_f32 v158, s102, v183 :: v_dual_fmac_f32 v159, s103, v183
.Lsecond_47:
        s_cmp_ge_u32 24, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v184 :: v_dual_fmac_f32 v97, s41, v184
        v_dual_fmac_f32 v98, s42, v184 :: v_dual_fmac_f32 v99, s43, v184
        v_dual_fmac_f32 v100, s44, v184 :: v_dual_fmac_f32 v101, s45, v184
        v_dual_fmac_f32 v102, s46, v184 :: v_dual_fmac_f32 v103, s47, v184
        v_dual_fmac_f32 v104, s48, v184 :: v_dual_fmac_f32 v105, s49, v184
        v_dual_fmac_f32 v106, s50, v184 :: v_dual_fmac_f32 v107, s51, v184
        v_dual_fmac_f32 v108, s52, v184 :: v_dual_fmac_f32 v109, s53, v184
        v_dual_fmac_f32 v110, s54, v184 :: v_dual_fmac_f32 v111, s55, v184
        s_cmp_ge_u32 25, s30
        s_cbranch_scc1 .Lsecond_48
        v_dual_fmac_f32 v96, s56, v185 :: v_dual_fmac_f32 v97, s57, v185
        v_dual_fmac_f32 v98, s58, v185 :: v_dual_fmac_f32 v99, s59, v185
        v_dual_fmac_f32 v100, s60, v185 :: v_dual_fmac_f32 v101, s61, v185
        v_dual_fmac_f32 v102, s62, v185 :: v_dual_fmac_f32 v103, s63, v185
        v_dual_fmac_f32 v104, s64, v185 :: v_dual_fmac_f32 v105, s65, v185
        v_dual_fmac_f32 v106, s66, v185 :: v_dual_fmac_f32 v107, s67, v185
        v_dual_fmac_f32 v108, s68, v185 :: v_dual_fmac_f32 v109, s69, v185
        v_dual_fmac_f32 v110, s70, v185 :: v_dual_fmac_f32 v111, s71, v185
.Lsecond_48:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v184 :: v_dual_fmac_f32 v113, s73, v184
        v_dual_fmac_f32 v114, s74, v184 :: v_dual_fmac_f32 v115, s75, v184
        v_dual_fmac_f32 v116, s76, v184 :: v_dual_fmac_f32 v117, s77, v184
        v_dual_fmac_f32 v118, s78, v184 :: v_dual_fmac_f32 v119, s79, v184
        v_dual_fmac_f32 v120, s80, v184 :: v_dual_fmac_f32 v121, s81, v184
        v_dual_fmac_f32 v122, s82, v184 :: v_dual_fmac_f32 v123, s83, v184
        v_dual_fmac_f32 v124, s84, v184 :: v_dual_fmac_f32 v125, s85, v184
        v_dual_fmac_f32 v126, s86, v184 :: v_dual_fmac_f32 v127, s87, v184
        s_cmp_ge_u32 25, s30
        s_cbranch_scc1 .Lsecond_49
        v_dual_fmac_f32 v112, s88, v185 :: v_dual_fmac_f32 v113, s89, v185
        v_dual_fmac_f32 v114, s90, v185 :: v_dual_fmac_f32 v115, s91, v185
        v_dual_fmac_f32 v116, s92, v185 :: v_dual_fmac_f32 v117, s93, v185
        v_dual_fmac_f32 v118, s94, v185 :: v_dual_fmac_f32 v119, s95, v185
        v_dual_fmac_f32 v120, s96, v185 :: v_dual_fmac_f32 v121, s97, v185
        v_dual_fmac_f32 v122, s98, v185 :: v_dual_fmac_f32 v123, s99, v185
        v_dual_fmac_f32 v124, s100, v185 :: v_dual_fmac_f32 v125, s101, v185
        v_dual_fmac_f32 v126, s102, v185 :: v_dual_fmac_f32 v127, s103, v185
.Lsecond_49:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v184 :: v_dual_fmac_f32 v129, s41, v184
        v_dual_fmac_f32 v130, s42, v184 :: v_dual_fmac_f32 v131, s43, v184
        v_dual_fmac_f32 v132, s44, v184 :: v_dual_fmac_f32 v133, s45, v184
        v_dual_fmac_f32 v134, s46, v184 :: v_dual_fmac_f32 v135, s47, v184
        v_dual_fmac_f32 v136, s48, v184 :: v_dual_fmac_f32 v137, s49, v184
        v_dual_fmac_f32 v138, s50, v184 :: v_dual_fmac_f32 v139, s51, v184
        v_dual_fmac_f32 v140, s52, v184 :: v_dual_fmac_f32 v141, s53, v184
        v_dual_fmac_f32 v142, s54, v184 :: v_dual_fmac_f32 v143, s55, v184
        s_cmp_ge_u32 25, s30
        s_cbranch_scc1 .Lsecond_50
        v_dual_fmac_f32 v128, s56, v185 :: v_dual_fmac_f32 v129, s57, v185
        v_dual_fmac_f32 v130, s58, v185 :: v_dual_fmac_f32 v131, s59, v185
        v_dual_fmac_f32 v132, s60, v185 :: v_dual_fmac_f32 v133, s61, v185
        v_dual_fmac_f32 v134, s62, v185 :: v_dual_fmac_f32 v135, s63, v185
        v_dual_fmac_f32 v136, s64, v185 :: v_dual_fmac_f32 v137, s65, v185
        v_dual_fmac_f32 v138, s66, v185 :: v_dual_fmac_f32 v139, s67, v185
        v_dual_fmac_f32 v140, s68, v185 :: v_dual_fmac_f32 v141, s69, v185
        v_dual_fmac_f32 v142, s70, v185 :: v_dual_fmac_f32 v143, s71, v185
.Lsecond_50:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 26, s30
        s_cbranch_scc1 .Lvalue_51
        s_mul_i32 s0, s28, 26
        s_mul_i32 s1, s28, 27
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_51:
        v_dual_fmac_f32 v144, s72, v184 :: v_dual_fmac_f32 v145, s73, v184
        v_dual_fmac_f32 v146, s74, v184 :: v_dual_fmac_f32 v147, s75, v184
        v_dual_fmac_f32 v148, s76, v184 :: v_dual_fmac_f32 v149, s77, v184
        v_dual_fmac_f32 v150, s78, v184 :: v_dual_fmac_f32 v151, s79, v184
        v_dual_fmac_f32 v152, s80, v184 :: v_dual_fmac_f32 v153, s81, v184
        v_dual_fmac_f32 v154, s82, v184 :: v_dual_fmac_f32 v155, s83, v184
        v_dual_fmac_f32 v156, s84, v184 :: v_dual_fmac_f32 v157, s85, v184
        v_dual_fmac_f32 v158, s86, v184 :: v_dual_fmac_f32 v159, s87, v184
        s_cmp_ge_u32 25, s30
        s_cbranch_scc1 .Lsecond_51
        v_dual_fmac_f32 v144, s88, v185 :: v_dual_fmac_f32 v145, s89, v185
        v_dual_fmac_f32 v146, s90, v185 :: v_dual_fmac_f32 v147, s91, v185
        v_dual_fmac_f32 v148, s92, v185 :: v_dual_fmac_f32 v149, s93, v185
        v_dual_fmac_f32 v150, s94, v185 :: v_dual_fmac_f32 v151, s95, v185
        v_dual_fmac_f32 v152, s96, v185 :: v_dual_fmac_f32 v153, s97, v185
        v_dual_fmac_f32 v154, s98, v185 :: v_dual_fmac_f32 v155, s99, v185
        v_dual_fmac_f32 v156, s100, v185 :: v_dual_fmac_f32 v157, s101, v185
        v_dual_fmac_f32 v158, s102, v185 :: v_dual_fmac_f32 v159, s103, v185
.Lsecond_51:
        s_cmp_ge_u32 26, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v186 :: v_dual_fmac_f32 v97, s41, v186
        v_dual_fmac_f32 v98, s42, v186 :: v_dual_fmac_f32 v99, s43, v186
        v_dual_fmac_f32 v100, s44, v186 :: v_dual_fmac_f32 v101, s45, v186
        v_dual_fmac_f32 v102, s46, v186 :: v_dual_fmac_f32 v103, s47, v186
        v_dual_fmac_f32 v104, s48, v186 :: v_dual_fmac_f32 v105, s49, v186
        v_dual_fmac_f32 v106, s50, v186 :: v_dual_fmac_f32 v107, s51, v186
        v_dual_fmac_f32 v108, s52, v186 :: v_dual_fmac_f32 v109, s53, v186
        v_dual_fmac_f32 v110, s54, v186 :: v_dual_fmac_f32 v111, s55, v186
        s_cmp_ge_u32 27, s30
        s_cbranch_scc1 .Lsecond_52
        v_dual_fmac_f32 v96, s56, v187 :: v_dual_fmac_f32 v97, s57, v187
        v_dual_fmac_f32 v98, s58, v187 :: v_dual_fmac_f32 v99, s59, v187
        v_dual_fmac_f32 v100, s60, v187 :: v_dual_fmac_f32 v101, s61, v187
        v_dual_fmac_f32 v102, s62, v187 :: v_dual_fmac_f32 v103, s63, v187
        v_dual_fmac_f32 v104, s64, v187 :: v_dual_fmac_f32 v105, s65, v187
        v_dual_fmac_f32 v106, s66, v187 :: v_dual_fmac_f32 v107, s67, v187
        v_dual_fmac_f32 v108, s68, v187 :: v_dual_fmac_f32 v109, s69, v187
        v_dual_fmac_f32 v110, s70, v187 :: v_dual_fmac_f32 v111, s71, v187
.Lsecond_52:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v186 :: v_dual_fmac_f32 v113, s73, v186
        v_dual_fmac_f32 v114, s74, v186 :: v_dual_fmac_f32 v115, s75, v186
        v_dual_fmac_f32 v116, s76, v186 :: v_dual_fmac_f32 v117, s77, v186
        v_dual_fmac_f32 v118, s78, v186 :: v_dual_fmac_f32 v119, s79, v186
        v_dual_fmac_f32 v120, s80, v186 :: v_dual_fmac_f32 v121, s81, v186
        v_dual_fmac_f32 v122, s82, v186 :: v_dual_fmac_f32 v123, s83, v186
        v_dual_fmac_f32 v124, s84, v186 :: v_dual_fmac_f32 v125, s85, v186
        v_dual_fmac_f32 v126, s86, v186 :: v_dual_fmac_f32 v127, s87, v186
        s_cmp_ge_u32 27, s30
        s_cbranch_scc1 .Lsecond_53
        v_dual_fmac_f32 v112, s88, v187 :: v_dual_fmac_f32 v113, s89, v187
        v_dual_fmac_f32 v114, s90, v187 :: v_dual_fmac_f32 v115, s91, v187
        v_dual_fmac_f32 v116, s92, v187 :: v_dual_fmac_f32 v117, s93, v187
        v_dual_fmac_f32 v118, s94, v187 :: v_dual_fmac_f32 v119, s95, v187
        v_dual_fmac_f32 v120, s96, v187 :: v_dual_fmac_f32 v121, s97, v187
        v_dual_fmac_f32 v122, s98, v187 :: v_dual_fmac_f32 v123, s99, v187
        v_dual_fmac_f32 v124, s100, v187 :: v_dual_fmac_f32 v125, s101, v187
        v_dual_fmac_f32 v126, s102, v187 :: v_dual_fmac_f32 v127, s103, v187
.Lsecond_53:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v186 :: v_dual_fmac_f32 v129, s41, v186
        v_dual_fmac_f32 v130, s42, v186 :: v_dual_fmac_f32 v131, s43, v186
        v_dual_fmac_f32 v132, s44, v186 :: v_dual_fmac_f32 v133, s45, v186
        v_dual_fmac_f32 v134, s46, v186 :: v_dual_fmac_f32 v135, s47, v186
        v_dual_fmac_f32 v136, s48, v186 :: v_dual_fmac_f32 v137, s49, v186
        v_dual_fmac_f32 v138, s50, v186 :: v_dual_fmac_f32 v139, s51, v186
        v_dual_fmac_f32 v140, s52, v186 :: v_dual_fmac_f32 v141, s53, v186
        v_dual_fmac_f32 v142, s54, v186 :: v_dual_fmac_f32 v143, s55, v186
        s_cmp_ge_u32 27, s30
        s_cbranch_scc1 .Lsecond_54
        v_dual_fmac_f32 v128, s56, v187 :: v_dual_fmac_f32 v129, s57, v187
        v_dual_fmac_f32 v130, s58, v187 :: v_dual_fmac_f32 v131, s59, v187
        v_dual_fmac_f32 v132, s60, v187 :: v_dual_fmac_f32 v133, s61, v187
        v_dual_fmac_f32 v134, s62, v187 :: v_dual_fmac_f32 v135, s63, v187
        v_dual_fmac_f32 v136, s64, v187 :: v_dual_fmac_f32 v137, s65, v187
        v_dual_fmac_f32 v138, s66, v187 :: v_dual_fmac_f32 v139, s67, v187
        v_dual_fmac_f32 v140, s68, v187 :: v_dual_fmac_f32 v141, s69, v187
        v_dual_fmac_f32 v142, s70, v187 :: v_dual_fmac_f32 v143, s71, v187
.Lsecond_54:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 28, s30
        s_cbranch_scc1 .Lvalue_55
        s_mul_i32 s0, s28, 28
        s_mul_i32 s1, s28, 29
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_55:
        v_dual_fmac_f32 v144, s72, v186 :: v_dual_fmac_f32 v145, s73, v186
        v_dual_fmac_f32 v146, s74, v186 :: v_dual_fmac_f32 v147, s75, v186
        v_dual_fmac_f32 v148, s76, v186 :: v_dual_fmac_f32 v149, s77, v186
        v_dual_fmac_f32 v150, s78, v186 :: v_dual_fmac_f32 v151, s79, v186
        v_dual_fmac_f32 v152, s80, v186 :: v_dual_fmac_f32 v153, s81, v186
        v_dual_fmac_f32 v154, s82, v186 :: v_dual_fmac_f32 v155, s83, v186
        v_dual_fmac_f32 v156, s84, v186 :: v_dual_fmac_f32 v157, s85, v186
        v_dual_fmac_f32 v158, s86, v186 :: v_dual_fmac_f32 v159, s87, v186
        s_cmp_ge_u32 27, s30
        s_cbranch_scc1 .Lsecond_55
        v_dual_fmac_f32 v144, s88, v187 :: v_dual_fmac_f32 v145, s89, v187
        v_dual_fmac_f32 v146, s90, v187 :: v_dual_fmac_f32 v147, s91, v187
        v_dual_fmac_f32 v148, s92, v187 :: v_dual_fmac_f32 v149, s93, v187
        v_dual_fmac_f32 v150, s94, v187 :: v_dual_fmac_f32 v151, s95, v187
        v_dual_fmac_f32 v152, s96, v187 :: v_dual_fmac_f32 v153, s97, v187
        v_dual_fmac_f32 v154, s98, v187 :: v_dual_fmac_f32 v155, s99, v187
        v_dual_fmac_f32 v156, s100, v187 :: v_dual_fmac_f32 v157, s101, v187
        v_dual_fmac_f32 v158, s102, v187 :: v_dual_fmac_f32 v159, s103, v187
.Lsecond_55:
        s_cmp_ge_u32 28, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v188 :: v_dual_fmac_f32 v97, s41, v188
        v_dual_fmac_f32 v98, s42, v188 :: v_dual_fmac_f32 v99, s43, v188
        v_dual_fmac_f32 v100, s44, v188 :: v_dual_fmac_f32 v101, s45, v188
        v_dual_fmac_f32 v102, s46, v188 :: v_dual_fmac_f32 v103, s47, v188
        v_dual_fmac_f32 v104, s48, v188 :: v_dual_fmac_f32 v105, s49, v188
        v_dual_fmac_f32 v106, s50, v188 :: v_dual_fmac_f32 v107, s51, v188
        v_dual_fmac_f32 v108, s52, v188 :: v_dual_fmac_f32 v109, s53, v188
        v_dual_fmac_f32 v110, s54, v188 :: v_dual_fmac_f32 v111, s55, v188
        s_cmp_ge_u32 29, s30
        s_cbranch_scc1 .Lsecond_56
        v_dual_fmac_f32 v96, s56, v189 :: v_dual_fmac_f32 v97, s57, v189
        v_dual_fmac_f32 v98, s58, v189 :: v_dual_fmac_f32 v99, s59, v189
        v_dual_fmac_f32 v100, s60, v189 :: v_dual_fmac_f32 v101, s61, v189
        v_dual_fmac_f32 v102, s62, v189 :: v_dual_fmac_f32 v103, s63, v189
        v_dual_fmac_f32 v104, s64, v189 :: v_dual_fmac_f32 v105, s65, v189
        v_dual_fmac_f32 v106, s66, v189 :: v_dual_fmac_f32 v107, s67, v189
        v_dual_fmac_f32 v108, s68, v189 :: v_dual_fmac_f32 v109, s69, v189
        v_dual_fmac_f32 v110, s70, v189 :: v_dual_fmac_f32 v111, s71, v189
.Lsecond_56:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v188 :: v_dual_fmac_f32 v113, s73, v188
        v_dual_fmac_f32 v114, s74, v188 :: v_dual_fmac_f32 v115, s75, v188
        v_dual_fmac_f32 v116, s76, v188 :: v_dual_fmac_f32 v117, s77, v188
        v_dual_fmac_f32 v118, s78, v188 :: v_dual_fmac_f32 v119, s79, v188
        v_dual_fmac_f32 v120, s80, v188 :: v_dual_fmac_f32 v121, s81, v188
        v_dual_fmac_f32 v122, s82, v188 :: v_dual_fmac_f32 v123, s83, v188
        v_dual_fmac_f32 v124, s84, v188 :: v_dual_fmac_f32 v125, s85, v188
        v_dual_fmac_f32 v126, s86, v188 :: v_dual_fmac_f32 v127, s87, v188
        s_cmp_ge_u32 29, s30
        s_cbranch_scc1 .Lsecond_57
        v_dual_fmac_f32 v112, s88, v189 :: v_dual_fmac_f32 v113, s89, v189
        v_dual_fmac_f32 v114, s90, v189 :: v_dual_fmac_f32 v115, s91, v189
        v_dual_fmac_f32 v116, s92, v189 :: v_dual_fmac_f32 v117, s93, v189
        v_dual_fmac_f32 v118, s94, v189 :: v_dual_fmac_f32 v119, s95, v189
        v_dual_fmac_f32 v120, s96, v189 :: v_dual_fmac_f32 v121, s97, v189
        v_dual_fmac_f32 v122, s98, v189 :: v_dual_fmac_f32 v123, s99, v189
        v_dual_fmac_f32 v124, s100, v189 :: v_dual_fmac_f32 v125, s101, v189
        v_dual_fmac_f32 v126, s102, v189 :: v_dual_fmac_f32 v127, s103, v189
.Lsecond_57:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v188 :: v_dual_fmac_f32 v129, s41, v188
        v_dual_fmac_f32 v130, s42, v188 :: v_dual_fmac_f32 v131, s43, v188
        v_dual_fmac_f32 v132, s44, v188 :: v_dual_fmac_f32 v133, s45, v188
        v_dual_fmac_f32 v134, s46, v188 :: v_dual_fmac_f32 v135, s47, v188
        v_dual_fmac_f32 v136, s48, v188 :: v_dual_fmac_f32 v137, s49, v188
        v_dual_fmac_f32 v138, s50, v188 :: v_dual_fmac_f32 v139, s51, v188
        v_dual_fmac_f32 v140, s52, v188 :: v_dual_fmac_f32 v141, s53, v188
        v_dual_fmac_f32 v142, s54, v188 :: v_dual_fmac_f32 v143, s55, v188
        s_cmp_ge_u32 29, s30
        s_cbranch_scc1 .Lsecond_58
        v_dual_fmac_f32 v128, s56, v189 :: v_dual_fmac_f32 v129, s57, v189
        v_dual_fmac_f32 v130, s58, v189 :: v_dual_fmac_f32 v131, s59, v189
        v_dual_fmac_f32 v132, s60, v189 :: v_dual_fmac_f32 v133, s61, v189
        v_dual_fmac_f32 v134, s62, v189 :: v_dual_fmac_f32 v135, s63, v189
        v_dual_fmac_f32 v136, s64, v189 :: v_dual_fmac_f32 v137, s65, v189
        v_dual_fmac_f32 v138, s66, v189 :: v_dual_fmac_f32 v139, s67, v189
        v_dual_fmac_f32 v140, s68, v189 :: v_dual_fmac_f32 v141, s69, v189
        v_dual_fmac_f32 v142, s70, v189 :: v_dual_fmac_f32 v143, s71, v189
.Lsecond_58:
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 30, s30
        s_cbranch_scc1 .Lvalue_59
        s_mul_i32 s0, s28, 30
        s_mul_i32 s1, s28, 31
        s_load_b512 s[40:55], s[34:35], s0 offset:0
        s_load_b512 s[56:71], s[34:35], s1 offset:0
.Lvalue_59:
        v_dual_fmac_f32 v144, s72, v188 :: v_dual_fmac_f32 v145, s73, v188
        v_dual_fmac_f32 v146, s74, v188 :: v_dual_fmac_f32 v147, s75, v188
        v_dual_fmac_f32 v148, s76, v188 :: v_dual_fmac_f32 v149, s77, v188
        v_dual_fmac_f32 v150, s78, v188 :: v_dual_fmac_f32 v151, s79, v188
        v_dual_fmac_f32 v152, s80, v188 :: v_dual_fmac_f32 v153, s81, v188
        v_dual_fmac_f32 v154, s82, v188 :: v_dual_fmac_f32 v155, s83, v188
        v_dual_fmac_f32 v156, s84, v188 :: v_dual_fmac_f32 v157, s85, v188
        v_dual_fmac_f32 v158, s86, v188 :: v_dual_fmac_f32 v159, s87, v188
        s_cmp_ge_u32 29, s30
        s_cbranch_scc1 .Lsecond_59
        v_dual_fmac_f32 v144, s88, v189 :: v_dual_fmac_f32 v145, s89, v189
        v_dual_fmac_f32 v146, s90, v189 :: v_dual_fmac_f32 v147, s91, v189
        v_dual_fmac_f32 v148, s92, v189 :: v_dual_fmac_f32 v149, s93, v189
        v_dual_fmac_f32 v150, s94, v189 :: v_dual_fmac_f32 v151, s95, v189
        v_dual_fmac_f32 v152, s96, v189 :: v_dual_fmac_f32 v153, s97, v189
        v_dual_fmac_f32 v154, s98, v189 :: v_dual_fmac_f32 v155, s99, v189
        v_dual_fmac_f32 v156, s100, v189 :: v_dual_fmac_f32 v157, s101, v189
        v_dual_fmac_f32 v158, s102, v189 :: v_dual_fmac_f32 v159, s103, v189
.Lsecond_59:
        s_cmp_ge_u32 30, s30
        s_cbranch_scc1 .Lvalued
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:64
        s_load_b512 s[88:103], s[34:35], s1 offset:64
        v_dual_fmac_f32 v96, s40, v190 :: v_dual_fmac_f32 v97, s41, v190
        v_dual_fmac_f32 v98, s42, v190 :: v_dual_fmac_f32 v99, s43, v190
        v_dual_fmac_f32 v100, s44, v190 :: v_dual_fmac_f32 v101, s45, v190
        v_dual_fmac_f32 v102, s46, v190 :: v_dual_fmac_f32 v103, s47, v190
        v_dual_fmac_f32 v104, s48, v190 :: v_dual_fmac_f32 v105, s49, v190
        v_dual_fmac_f32 v106, s50, v190 :: v_dual_fmac_f32 v107, s51, v190
        v_dual_fmac_f32 v108, s52, v190 :: v_dual_fmac_f32 v109, s53, v190
        v_dual_fmac_f32 v110, s54, v190 :: v_dual_fmac_f32 v111, s55, v190
        s_cmp_ge_u32 31, s30
        s_cbranch_scc1 .Lsecond_60
        v_dual_fmac_f32 v96, s56, v191 :: v_dual_fmac_f32 v97, s57, v191
        v_dual_fmac_f32 v98, s58, v191 :: v_dual_fmac_f32 v99, s59, v191
        v_dual_fmac_f32 v100, s60, v191 :: v_dual_fmac_f32 v101, s61, v191
        v_dual_fmac_f32 v102, s62, v191 :: v_dual_fmac_f32 v103, s63, v191
        v_dual_fmac_f32 v104, s64, v191 :: v_dual_fmac_f32 v105, s65, v191
        v_dual_fmac_f32 v106, s66, v191 :: v_dual_fmac_f32 v107, s67, v191
        v_dual_fmac_f32 v108, s68, v191 :: v_dual_fmac_f32 v109, s69, v191
        v_dual_fmac_f32 v110, s70, v191 :: v_dual_fmac_f32 v111, s71, v191
.Lsecond_60:
        s_wait_kmcnt 0x0
        s_load_b512 s[40:55], s[34:35], s0 offset:128
        s_load_b512 s[56:71], s[34:35], s1 offset:128
        v_dual_fmac_f32 v112, s72, v190 :: v_dual_fmac_f32 v113, s73, v190
        v_dual_fmac_f32 v114, s74, v190 :: v_dual_fmac_f32 v115, s75, v190
        v_dual_fmac_f32 v116, s76, v190 :: v_dual_fmac_f32 v117, s77, v190
        v_dual_fmac_f32 v118, s78, v190 :: v_dual_fmac_f32 v119, s79, v190
        v_dual_fmac_f32 v120, s80, v190 :: v_dual_fmac_f32 v121, s81, v190
        v_dual_fmac_f32 v122, s82, v190 :: v_dual_fmac_f32 v123, s83, v190
        v_dual_fmac_f32 v124, s84, v190 :: v_dual_fmac_f32 v125, s85, v190
        v_dual_fmac_f32 v126, s86, v190 :: v_dual_fmac_f32 v127, s87, v190
        s_cmp_ge_u32 31, s30
        s_cbranch_scc1 .Lsecond_61
        v_dual_fmac_f32 v112, s88, v191 :: v_dual_fmac_f32 v113, s89, v191
        v_dual_fmac_f32 v114, s90, v191 :: v_dual_fmac_f32 v115, s91, v191
        v_dual_fmac_f32 v116, s92, v191 :: v_dual_fmac_f32 v117, s93, v191
        v_dual_fmac_f32 v118, s94, v191 :: v_dual_fmac_f32 v119, s95, v191
        v_dual_fmac_f32 v120, s96, v191 :: v_dual_fmac_f32 v121, s97, v191
        v_dual_fmac_f32 v122, s98, v191 :: v_dual_fmac_f32 v123, s99, v191
        v_dual_fmac_f32 v124, s100, v191 :: v_dual_fmac_f32 v125, s101, v191
        v_dual_fmac_f32 v126, s102, v191 :: v_dual_fmac_f32 v127, s103, v191
.Lsecond_61:
        s_wait_kmcnt 0x0
        s_load_b512 s[72:87], s[34:35], s0 offset:192
        s_load_b512 s[88:103], s[34:35], s1 offset:192
        v_dual_fmac_f32 v128, s40, v190 :: v_dual_fmac_f32 v129, s41, v190
        v_dual_fmac_f32 v130, s42, v190 :: v_dual_fmac_f32 v131, s43, v190
        v_dual_fmac_f32 v132, s44, v190 :: v_dual_fmac_f32 v133, s45, v190
        v_dual_fmac_f32 v134, s46, v190 :: v_dual_fmac_f32 v135, s47, v190
        v_dual_fmac_f32 v136, s48, v190 :: v_dual_fmac_f32 v137, s49, v190
        v_dual_fmac_f32 v138, s50, v190 :: v_dual_fmac_f32 v139, s51, v190
        v_dual_fmac_f32 v140, s52, v190 :: v_dual_fmac_f32 v141, s53, v190
        v_dual_fmac_f32 v142, s54, v190 :: v_dual_fmac_f32 v143, s55, v190
        s_cmp_ge_u32 31, s30
        s_cbranch_scc1 .Lsecond_62
        v_dual_fmac_f32 v128, s56, v191 :: v_dual_fmac_f32 v129, s57, v191
        v_dual_fmac_f32 v130, s58, v191 :: v_dual_fmac_f32 v131, s59, v191
        v_dual_fmac_f32 v132, s60, v191 :: v_dual_fmac_f32 v133, s61, v191
        v_dual_fmac_f32 v134, s62, v191 :: v_dual_fmac_f32 v135, s63, v191
        v_dual_fmac_f32 v136, s64, v191 :: v_dual_fmac_f32 v137, s65, v191
        v_dual_fmac_f32 v138, s66, v191 :: v_dual_fmac_f32 v139, s67, v191
        v_dual_fmac_f32 v140, s68, v191 :: v_dual_fmac_f32 v141, s69, v191
        v_dual_fmac_f32 v142, s70, v191 :: v_dual_fmac_f32 v143, s71, v191
.Lsecond_62:
        s_wait_kmcnt 0x0
        v_dual_fmac_f32 v144, s72, v190 :: v_dual_fmac_f32 v145, s73, v190
        v_dual_fmac_f32 v146, s74, v190 :: v_dual_fmac_f32 v147, s75, v190
        v_dual_fmac_f32 v148, s76, v190 :: v_dual_fmac_f32 v149, s77, v190
        v_dual_fmac_f32 v150, s78, v190 :: v_dual_fmac_f32 v151, s79, v190
        v_dual_fmac_f32 v152, s80, v190 :: v_dual_fmac_f32 v153, s81, v190
        v_dual_fmac_f32 v154, s82, v190 :: v_dual_fmac_f32 v155, s83, v190
        v_dual_fmac_f32 v156, s84, v190 :: v_dual_fmac_f32 v157, s85, v190
        v_dual_fmac_f32 v158, s86, v190 :: v_dual_fmac_f32 v159, s87, v190
        s_cmp_ge_u32 31, s30
        s_cbranch_scc1 .Lsecond_63
        v_dual_fmac_f32 v144, s88, v191 :: v_dual_fmac_f32 v145, s89, v191
        v_dual_fmac_f32 v146, s90, v191 :: v_dual_fmac_f32 v147, s91, v191
        v_dual_fmac_f32 v148, s92, v191 :: v_dual_fmac_f32 v149, s93, v191
        v_dual_fmac_f32 v150, s94, v191 :: v_dual_fmac_f32 v151, s95, v191
        v_dual_fmac_f32 v152, s96, v191 :: v_dual_fmac_f32 v153, s97, v191
        v_dual_fmac_f32 v154, s98, v191 :: v_dual_fmac_f32 v155, s99, v191
        v_dual_fmac_f32 v156, s100, v191 :: v_dual_fmac_f32 v157, s101, v191
        v_dual_fmac_f32 v158, s102, v191 :: v_dual_fmac_f32 v159, s103, v191
.Lsecond_63:
.Lvalued:
        s_wait_kmcnt 0x0
        s_add_u32 s29, s29, 32
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s29, s25
        s_cbranch_scc1 .Ltile
        // o / l as o rcp(l); a lane whose query is in the sequence stores its row
        v_rcp_f32 v194, v193
        v_dual_mul_f32 v96, v194, v96 :: v_dual_mul_f32 v97, v194, v97
        v_dual_mul_f32 v98, v194, v98 :: v_dual_mul_f32 v99, v194, v99
        v_dual_mul_f32 v100, v194, v100 :: v_dual_mul_f32 v101, v194, v101
        v_dual_mul_f32 v102, v194, v102 :: v_dual_mul_f32 v103, v194, v103
        v_dual_mul_f32 v104, v194, v104 :: v_dual_mul_f32 v105, v194, v105
        v_dual_mul_f32 v106, v194, v106 :: v_dual_mul_f32 v107, v194, v107
        v_dual_mul_f32 v108, v194, v108 :: v_dual_mul_f32 v109, v194, v109
        v_dual_mul_f32 v110, v194, v110 :: v_dual_mul_f32 v111, v194, v111
        v_dual_mul_f32 v112, v194, v112 :: v_dual_mul_f32 v113, v194, v113
        v_dual_mul_f32 v114, v194, v114 :: v_dual_mul_f32 v115, v194, v115
        v_dual_mul_f32 v116, v194, v116 :: v_dual_mul_f32 v117, v194, v117
        v_dual_mul_f32 v118, v194, v118 :: v_dual_mul_f32 v119, v194, v119
        v_dual_mul_f32 v120, v194, v120 :: v_dual_mul_f32 v121, v194, v121
        v_dual_mul_f32 v122, v194, v122 :: v_dual_mul_f32 v123, v194, v123
        v_dual_mul_f32 v124, v194, v124 :: v_dual_mul_f32 v125, v194, v125
        v_dual_mul_f32 v126, v194, v126 :: v_dual_mul_f32 v127, v194, v127
        v_dual_mul_f32 v128, v194, v128 :: v_dual_mul_f32 v129, v194, v129
        v_dual_mul_f32 v130, v194, v130 :: v_dual_mul_f32 v131, v194, v131
        v_dual_mul_f32 v132, v194, v132 :: v_dual_mul_f32 v133, v194, v133
        v_dual_mul_f32 v134, v194, v134 :: v_dual_mul_f32 v135, v194, v135
        v_dual_mul_f32 v136, v194, v136 :: v_dual_mul_f32 v137, v194, v137
        v_dual_mul_f32 v138, v194, v138 :: v_dual_mul_f32 v139, v194, v139
        v_dual_mul_f32 v140, v194, v140 :: v_dual_mul_f32 v141, v194, v141
        v_dual_mul_f32 v142, v194, v142 :: v_dual_mul_f32 v143, v194, v143
        v_dual_mul_f32 v144, v194, v144 :: v_dual_mul_f32 v145, v194, v145
        v_dual_mul_f32 v146, v194, v146 :: v_dual_mul_f32 v147, v194, v147
        v_dual_mul_f32 v148, v194, v148 :: v_dual_mul_f32 v149, v194, v149
        v_dual_mul_f32 v150, v194, v150 :: v_dual_mul_f32 v151, v194, v151
        v_dual_mul_f32 v152, v194, v152 :: v_dual_mul_f32 v153, v194, v153
        v_dual_mul_f32 v154, v194, v154 :: v_dual_mul_f32 v155, v194, v155
        v_dual_mul_f32 v156, v194, v156 :: v_dual_mul_f32 v157, v194, v157
        v_dual_mul_f32 v158, v194, v158 :: v_dual_mul_f32 v159, v194, v159
        v_cmp_gt_u32 vcc_lo, s25, v2
        s_and_saveexec_b32 s39, vcc_lo
        s_cbranch_execz .Ldone
        s_lshl_b32 s22, s17, 2
        s_wait_alu 0xfffe
        v_mul_lo_u32 v3, v1, s22
        v_add_nc_u32 v3, s36, v3
        global_store_b128 v3, v[96:99], s[4:5] offset:0
        global_store_b128 v3, v[100:103], s[4:5] offset:16
        global_store_b128 v3, v[104:107], s[4:5] offset:32
        global_store_b128 v3, v[108:111], s[4:5] offset:48
        global_store_b128 v3, v[112:115], s[4:5] offset:64
        global_store_b128 v3, v[116:119], s[4:5] offset:80
        global_store_b128 v3, v[120:123], s[4:5] offset:96
        global_store_b128 v3, v[124:127], s[4:5] offset:112
        global_store_b128 v3, v[128:131], s[4:5] offset:128
        global_store_b128 v3, v[132:135], s[4:5] offset:144
        global_store_b128 v3, v[136:139], s[4:5] offset:160
        global_store_b128 v3, v[140:143], s[4:5] offset:176
        global_store_b128 v3, v[144:147], s[4:5] offset:192
        global_store_b128 v3, v[148:151], s[4:5] offset:208
        global_store_b128 v3, v[152:155], s[4:5] offset:224
        global_store_b128 v3, v[156:159], s[4:5] offset:240
.Ldone:
        s_endpgm
