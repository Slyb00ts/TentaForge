// =============================================================================
// File: phase_moe_route_partials_e256_gfx1201_v1.s
// Description: Project-owned gfx1201 body of `moe_route_partials_e256_gfx1201_v1.s` called by the persistent program (`phases_gfx1201_v1.s`): its workgroup id read from s92, its end a return through s[102:103], its denormal mode its launched form's.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj phase_moe_route_partials_e256_gfx1201_v1.s
// =============================================================================

        .text
        // the launched form's denormal mode (its compute_pgm_rsrc1)
        s_denorm_mode 0xf
        // s[76:77] partials out, s[78:79] hidden rows, s[4:5] router, s6 n, s7 rows
        s_load_dwordx4 s[76:79], s[0:1], 0x0
        s_load_dwordx4 s[4:7], s[0:1], 0x10
        s_wait_kmcnt 0x0
        // s74 = the first row, s82 = the pass, s80 = the last row
        s_mul_hi_u32 s74, s92, 0x3f03f04
        s_lshr_b32 s74, s74, 0
        s_mul_i32 s82, s74, 65
        s_sub_u32 s82, s92, s82
        s_lshl_b32 s74, s74, 3
        s_sub_u32 s80, s7, 1
        // s75 = the rows of this workgroup within the count: a row past them is neither read nor summed
        s_sub_u32 s75, s7, s74
        s_min_u32 s75, s75, 8
        // v1 = the partial l, v3 = the scored row i (the shared gate's row past the experts)
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        s_mul_i32 s3, s82, 4
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s3, v2
        v_cmp_gt_u32 vcc_lo, 257, v3
        s_and_saveexec_b32 s83, vcc_lo
        s_cbranch_execz .Ldone
        // each row's values at its own offset (clamped to the last row)
        s_add_u32 s2, s74, 0
        s_wait_alu 0xfffe
        s_min_u32 s2, s2, s80
        s_wait_alu 0xfffe
        s_mul_i32 s2, s2, s6
        s_wait_alu 0xfffe
        s_lshl_b32 s2, s2, 2
        v_lshlrev_b32 v176, 2, v1
        s_wait_alu 0xfffe
        v_add_nc_u32 v176, s2, v176
        s_add_u32 s2, s74, 1
        s_wait_alu 0xfffe
        s_min_u32 s2, s2, s80
        s_wait_alu 0xfffe
        s_mul_i32 s2, s2, s6
        s_wait_alu 0xfffe
        s_lshl_b32 s2, s2, 2
        v_lshlrev_b32 v177, 2, v1
        s_wait_alu 0xfffe
        v_add_nc_u32 v177, s2, v177
        s_add_u32 s2, s74, 2
        s_wait_alu 0xfffe
        s_min_u32 s2, s2, s80
        s_wait_alu 0xfffe
        s_mul_i32 s2, s2, s6
        s_wait_alu 0xfffe
        s_lshl_b32 s2, s2, 2
        v_lshlrev_b32 v178, 2, v1
        s_wait_alu 0xfffe
        v_add_nc_u32 v178, s2, v178
        s_add_u32 s2, s74, 3
        s_wait_alu 0xfffe
        s_min_u32 s2, s2, s80
        s_wait_alu 0xfffe
        s_mul_i32 s2, s2, s6
        s_wait_alu 0xfffe
        s_lshl_b32 s2, s2, 2
        v_lshlrev_b32 v179, 2, v1
        s_wait_alu 0xfffe
        v_add_nc_u32 v179, s2, v179
        s_add_u32 s2, s74, 4
        s_wait_alu 0xfffe
        s_min_u32 s2, s2, s80
        s_wait_alu 0xfffe
        s_mul_i32 s2, s2, s6
        s_wait_alu 0xfffe
        s_lshl_b32 s2, s2, 2
        v_lshlrev_b32 v180, 2, v1
        s_wait_alu 0xfffe
        v_add_nc_u32 v180, s2, v180
        s_add_u32 s2, s74, 5
        s_wait_alu 0xfffe
        s_min_u32 s2, s2, s80
        s_wait_alu 0xfffe
        s_mul_i32 s2, s2, s6
        s_wait_alu 0xfffe
        s_lshl_b32 s2, s2, 2
        v_lshlrev_b32 v181, 2, v1
        s_wait_alu 0xfffe
        v_add_nc_u32 v181, s2, v181
        s_add_u32 s2, s74, 6
        s_wait_alu 0xfffe
        s_min_u32 s2, s2, s80
        s_wait_alu 0xfffe
        s_mul_i32 s2, s2, s6
        s_wait_alu 0xfffe
        s_lshl_b32 s2, s2, 2
        v_lshlrev_b32 v182, 2, v1
        s_wait_alu 0xfffe
        v_add_nc_u32 v182, s2, v182
        s_add_u32 s2, s74, 7
        s_wait_alu 0xfffe
        s_min_u32 s2, s2, s80
        s_wait_alu 0xfffe
        s_mul_i32 s2, s2, s6
        s_wait_alu 0xfffe
        s_lshl_b32 s2, s2, 2
        v_lshlrev_b32 v183, 2, v1
        s_wait_alu 0xfffe
        v_add_nc_u32 v183, s2, v183
        // lane (i, l) sums t_j = Wr[i][j] * h[j] for j = l, l + 16, ..., a sum a row
        v_mul_lo_u32 v4, v3, s6
        v_add_nc_u32 v4, v4, v1
        v_lshlrev_b32 v4, 2, v4
        v_mov_b32 v168, 0
        v_mov_b32 v169, 0
        v_mov_b32 v170, 0
        v_mov_b32 v171, 0
        v_mov_b32 v172, 0
        v_mov_b32 v173, 0
        v_mov_b32 v174, 0
        v_mov_b32 v175, 0
        s_mov_b32 s81, 0
.Lterms:
        global_load_dword v24, v4, s[4:5] offset:0
        global_load_dword v25, v4, s[4:5] offset:64
        global_load_dword v26, v4, s[4:5] offset:128
        global_load_dword v27, v4, s[4:5] offset:192
        global_load_dword v28, v4, s[4:5] offset:256
        global_load_dword v29, v4, s[4:5] offset:320
        global_load_dword v30, v4, s[4:5] offset:384
        global_load_dword v31, v4, s[4:5] offset:448
        global_load_dword v32, v4, s[4:5] offset:512
        global_load_dword v33, v4, s[4:5] offset:576
        global_load_dword v34, v4, s[4:5] offset:640
        global_load_dword v35, v4, s[4:5] offset:704
        global_load_dword v36, v4, s[4:5] offset:768
        global_load_dword v37, v4, s[4:5] offset:832
        global_load_dword v38, v4, s[4:5] offset:896
        global_load_dword v39, v4, s[4:5] offset:960
        global_load_dword v40, v176, s[78:79] offset:0
        global_load_dword v41, v176, s[78:79] offset:64
        global_load_dword v42, v176, s[78:79] offset:128
        global_load_dword v43, v176, s[78:79] offset:192
        global_load_dword v44, v176, s[78:79] offset:256
        global_load_dword v45, v176, s[78:79] offset:320
        global_load_dword v46, v176, s[78:79] offset:384
        global_load_dword v47, v176, s[78:79] offset:448
        global_load_dword v48, v176, s[78:79] offset:512
        global_load_dword v49, v176, s[78:79] offset:576
        global_load_dword v50, v176, s[78:79] offset:640
        global_load_dword v51, v176, s[78:79] offset:704
        global_load_dword v52, v176, s[78:79] offset:768
        global_load_dword v53, v176, s[78:79] offset:832
        global_load_dword v54, v176, s[78:79] offset:896
        global_load_dword v55, v176, s[78:79] offset:960
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Lread
        global_load_dword v56, v177, s[78:79] offset:0
        global_load_dword v57, v177, s[78:79] offset:64
        global_load_dword v58, v177, s[78:79] offset:128
        global_load_dword v59, v177, s[78:79] offset:192
        global_load_dword v60, v177, s[78:79] offset:256
        global_load_dword v61, v177, s[78:79] offset:320
        global_load_dword v62, v177, s[78:79] offset:384
        global_load_dword v63, v177, s[78:79] offset:448
        global_load_dword v64, v177, s[78:79] offset:512
        global_load_dword v65, v177, s[78:79] offset:576
        global_load_dword v66, v177, s[78:79] offset:640
        global_load_dword v67, v177, s[78:79] offset:704
        global_load_dword v68, v177, s[78:79] offset:768
        global_load_dword v69, v177, s[78:79] offset:832
        global_load_dword v70, v177, s[78:79] offset:896
        global_load_dword v71, v177, s[78:79] offset:960
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Lread
        global_load_dword v72, v178, s[78:79] offset:0
        global_load_dword v73, v178, s[78:79] offset:64
        global_load_dword v74, v178, s[78:79] offset:128
        global_load_dword v75, v178, s[78:79] offset:192
        global_load_dword v76, v178, s[78:79] offset:256
        global_load_dword v77, v178, s[78:79] offset:320
        global_load_dword v78, v178, s[78:79] offset:384
        global_load_dword v79, v178, s[78:79] offset:448
        global_load_dword v80, v178, s[78:79] offset:512
        global_load_dword v81, v178, s[78:79] offset:576
        global_load_dword v82, v178, s[78:79] offset:640
        global_load_dword v83, v178, s[78:79] offset:704
        global_load_dword v84, v178, s[78:79] offset:768
        global_load_dword v85, v178, s[78:79] offset:832
        global_load_dword v86, v178, s[78:79] offset:896
        global_load_dword v87, v178, s[78:79] offset:960
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Lread
        global_load_dword v88, v179, s[78:79] offset:0
        global_load_dword v89, v179, s[78:79] offset:64
        global_load_dword v90, v179, s[78:79] offset:128
        global_load_dword v91, v179, s[78:79] offset:192
        global_load_dword v92, v179, s[78:79] offset:256
        global_load_dword v93, v179, s[78:79] offset:320
        global_load_dword v94, v179, s[78:79] offset:384
        global_load_dword v95, v179, s[78:79] offset:448
        global_load_dword v96, v179, s[78:79] offset:512
        global_load_dword v97, v179, s[78:79] offset:576
        global_load_dword v98, v179, s[78:79] offset:640
        global_load_dword v99, v179, s[78:79] offset:704
        global_load_dword v100, v179, s[78:79] offset:768
        global_load_dword v101, v179, s[78:79] offset:832
        global_load_dword v102, v179, s[78:79] offset:896
        global_load_dword v103, v179, s[78:79] offset:960
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Lread
        global_load_dword v104, v180, s[78:79] offset:0
        global_load_dword v105, v180, s[78:79] offset:64
        global_load_dword v106, v180, s[78:79] offset:128
        global_load_dword v107, v180, s[78:79] offset:192
        global_load_dword v108, v180, s[78:79] offset:256
        global_load_dword v109, v180, s[78:79] offset:320
        global_load_dword v110, v180, s[78:79] offset:384
        global_load_dword v111, v180, s[78:79] offset:448
        global_load_dword v112, v180, s[78:79] offset:512
        global_load_dword v113, v180, s[78:79] offset:576
        global_load_dword v114, v180, s[78:79] offset:640
        global_load_dword v115, v180, s[78:79] offset:704
        global_load_dword v116, v180, s[78:79] offset:768
        global_load_dword v117, v180, s[78:79] offset:832
        global_load_dword v118, v180, s[78:79] offset:896
        global_load_dword v119, v180, s[78:79] offset:960
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Lread
        global_load_dword v120, v181, s[78:79] offset:0
        global_load_dword v121, v181, s[78:79] offset:64
        global_load_dword v122, v181, s[78:79] offset:128
        global_load_dword v123, v181, s[78:79] offset:192
        global_load_dword v124, v181, s[78:79] offset:256
        global_load_dword v125, v181, s[78:79] offset:320
        global_load_dword v126, v181, s[78:79] offset:384
        global_load_dword v127, v181, s[78:79] offset:448
        global_load_dword v128, v181, s[78:79] offset:512
        global_load_dword v129, v181, s[78:79] offset:576
        global_load_dword v130, v181, s[78:79] offset:640
        global_load_dword v131, v181, s[78:79] offset:704
        global_load_dword v132, v181, s[78:79] offset:768
        global_load_dword v133, v181, s[78:79] offset:832
        global_load_dword v134, v181, s[78:79] offset:896
        global_load_dword v135, v181, s[78:79] offset:960
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Lread
        global_load_dword v136, v182, s[78:79] offset:0
        global_load_dword v137, v182, s[78:79] offset:64
        global_load_dword v138, v182, s[78:79] offset:128
        global_load_dword v139, v182, s[78:79] offset:192
        global_load_dword v140, v182, s[78:79] offset:256
        global_load_dword v141, v182, s[78:79] offset:320
        global_load_dword v142, v182, s[78:79] offset:384
        global_load_dword v143, v182, s[78:79] offset:448
        global_load_dword v144, v182, s[78:79] offset:512
        global_load_dword v145, v182, s[78:79] offset:576
        global_load_dword v146, v182, s[78:79] offset:640
        global_load_dword v147, v182, s[78:79] offset:704
        global_load_dword v148, v182, s[78:79] offset:768
        global_load_dword v149, v182, s[78:79] offset:832
        global_load_dword v150, v182, s[78:79] offset:896
        global_load_dword v151, v182, s[78:79] offset:960
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Lread
        global_load_dword v152, v183, s[78:79] offset:0
        global_load_dword v153, v183, s[78:79] offset:64
        global_load_dword v154, v183, s[78:79] offset:128
        global_load_dword v155, v183, s[78:79] offset:192
        global_load_dword v156, v183, s[78:79] offset:256
        global_load_dword v157, v183, s[78:79] offset:320
        global_load_dword v158, v183, s[78:79] offset:384
        global_load_dword v159, v183, s[78:79] offset:448
        global_load_dword v160, v183, s[78:79] offset:512
        global_load_dword v161, v183, s[78:79] offset:576
        global_load_dword v162, v183, s[78:79] offset:640
        global_load_dword v163, v183, s[78:79] offset:704
        global_load_dword v164, v183, s[78:79] offset:768
        global_load_dword v165, v183, s[78:79] offset:832
        global_load_dword v166, v183, s[78:79] offset:896
        global_load_dword v167, v183, s[78:79] offset:960
.Lread:
        s_wait_loadcnt 0x0
        // each term rounded on its own, then added: never fused
        v_mul_f32 v40, v24, v40
        v_add_f32 v168, v168, v40
        v_mul_f32 v41, v25, v41
        v_add_f32 v168, v168, v41
        v_mul_f32 v42, v26, v42
        v_add_f32 v168, v168, v42
        v_mul_f32 v43, v27, v43
        v_add_f32 v168, v168, v43
        v_mul_f32 v44, v28, v44
        v_add_f32 v168, v168, v44
        v_mul_f32 v45, v29, v45
        v_add_f32 v168, v168, v45
        v_mul_f32 v46, v30, v46
        v_add_f32 v168, v168, v46
        v_mul_f32 v47, v31, v47
        v_add_f32 v168, v168, v47
        v_mul_f32 v48, v32, v48
        v_add_f32 v168, v168, v48
        v_mul_f32 v49, v33, v49
        v_add_f32 v168, v168, v49
        v_mul_f32 v50, v34, v50
        v_add_f32 v168, v168, v50
        v_mul_f32 v51, v35, v51
        v_add_f32 v168, v168, v51
        v_mul_f32 v52, v36, v52
        v_add_f32 v168, v168, v52
        v_mul_f32 v53, v37, v53
        v_add_f32 v168, v168, v53
        v_mul_f32 v54, v38, v54
        v_add_f32 v168, v168, v54
        v_mul_f32 v55, v39, v55
        v_add_f32 v168, v168, v55
        s_cmp_le_u32 s75, 1
        s_cbranch_scc1 .Lsummed
        v_mul_f32 v56, v24, v56
        v_add_f32 v169, v169, v56
        v_mul_f32 v57, v25, v57
        v_add_f32 v169, v169, v57
        v_mul_f32 v58, v26, v58
        v_add_f32 v169, v169, v58
        v_mul_f32 v59, v27, v59
        v_add_f32 v169, v169, v59
        v_mul_f32 v60, v28, v60
        v_add_f32 v169, v169, v60
        v_mul_f32 v61, v29, v61
        v_add_f32 v169, v169, v61
        v_mul_f32 v62, v30, v62
        v_add_f32 v169, v169, v62
        v_mul_f32 v63, v31, v63
        v_add_f32 v169, v169, v63
        v_mul_f32 v64, v32, v64
        v_add_f32 v169, v169, v64
        v_mul_f32 v65, v33, v65
        v_add_f32 v169, v169, v65
        v_mul_f32 v66, v34, v66
        v_add_f32 v169, v169, v66
        v_mul_f32 v67, v35, v67
        v_add_f32 v169, v169, v67
        v_mul_f32 v68, v36, v68
        v_add_f32 v169, v169, v68
        v_mul_f32 v69, v37, v69
        v_add_f32 v169, v169, v69
        v_mul_f32 v70, v38, v70
        v_add_f32 v169, v169, v70
        v_mul_f32 v71, v39, v71
        v_add_f32 v169, v169, v71
        s_cmp_le_u32 s75, 2
        s_cbranch_scc1 .Lsummed
        v_mul_f32 v72, v24, v72
        v_add_f32 v170, v170, v72
        v_mul_f32 v73, v25, v73
        v_add_f32 v170, v170, v73
        v_mul_f32 v74, v26, v74
        v_add_f32 v170, v170, v74
        v_mul_f32 v75, v27, v75
        v_add_f32 v170, v170, v75
        v_mul_f32 v76, v28, v76
        v_add_f32 v170, v170, v76
        v_mul_f32 v77, v29, v77
        v_add_f32 v170, v170, v77
        v_mul_f32 v78, v30, v78
        v_add_f32 v170, v170, v78
        v_mul_f32 v79, v31, v79
        v_add_f32 v170, v170, v79
        v_mul_f32 v80, v32, v80
        v_add_f32 v170, v170, v80
        v_mul_f32 v81, v33, v81
        v_add_f32 v170, v170, v81
        v_mul_f32 v82, v34, v82
        v_add_f32 v170, v170, v82
        v_mul_f32 v83, v35, v83
        v_add_f32 v170, v170, v83
        v_mul_f32 v84, v36, v84
        v_add_f32 v170, v170, v84
        v_mul_f32 v85, v37, v85
        v_add_f32 v170, v170, v85
        v_mul_f32 v86, v38, v86
        v_add_f32 v170, v170, v86
        v_mul_f32 v87, v39, v87
        v_add_f32 v170, v170, v87
        s_cmp_le_u32 s75, 3
        s_cbranch_scc1 .Lsummed
        v_mul_f32 v88, v24, v88
        v_add_f32 v171, v171, v88
        v_mul_f32 v89, v25, v89
        v_add_f32 v171, v171, v89
        v_mul_f32 v90, v26, v90
        v_add_f32 v171, v171, v90
        v_mul_f32 v91, v27, v91
        v_add_f32 v171, v171, v91
        v_mul_f32 v92, v28, v92
        v_add_f32 v171, v171, v92
        v_mul_f32 v93, v29, v93
        v_add_f32 v171, v171, v93
        v_mul_f32 v94, v30, v94
        v_add_f32 v171, v171, v94
        v_mul_f32 v95, v31, v95
        v_add_f32 v171, v171, v95
        v_mul_f32 v96, v32, v96
        v_add_f32 v171, v171, v96
        v_mul_f32 v97, v33, v97
        v_add_f32 v171, v171, v97
        v_mul_f32 v98, v34, v98
        v_add_f32 v171, v171, v98
        v_mul_f32 v99, v35, v99
        v_add_f32 v171, v171, v99
        v_mul_f32 v100, v36, v100
        v_add_f32 v171, v171, v100
        v_mul_f32 v101, v37, v101
        v_add_f32 v171, v171, v101
        v_mul_f32 v102, v38, v102
        v_add_f32 v171, v171, v102
        v_mul_f32 v103, v39, v103
        v_add_f32 v171, v171, v103
        s_cmp_le_u32 s75, 4
        s_cbranch_scc1 .Lsummed
        v_mul_f32 v104, v24, v104
        v_add_f32 v172, v172, v104
        v_mul_f32 v105, v25, v105
        v_add_f32 v172, v172, v105
        v_mul_f32 v106, v26, v106
        v_add_f32 v172, v172, v106
        v_mul_f32 v107, v27, v107
        v_add_f32 v172, v172, v107
        v_mul_f32 v108, v28, v108
        v_add_f32 v172, v172, v108
        v_mul_f32 v109, v29, v109
        v_add_f32 v172, v172, v109
        v_mul_f32 v110, v30, v110
        v_add_f32 v172, v172, v110
        v_mul_f32 v111, v31, v111
        v_add_f32 v172, v172, v111
        v_mul_f32 v112, v32, v112
        v_add_f32 v172, v172, v112
        v_mul_f32 v113, v33, v113
        v_add_f32 v172, v172, v113
        v_mul_f32 v114, v34, v114
        v_add_f32 v172, v172, v114
        v_mul_f32 v115, v35, v115
        v_add_f32 v172, v172, v115
        v_mul_f32 v116, v36, v116
        v_add_f32 v172, v172, v116
        v_mul_f32 v117, v37, v117
        v_add_f32 v172, v172, v117
        v_mul_f32 v118, v38, v118
        v_add_f32 v172, v172, v118
        v_mul_f32 v119, v39, v119
        v_add_f32 v172, v172, v119
        s_cmp_le_u32 s75, 5
        s_cbranch_scc1 .Lsummed
        v_mul_f32 v120, v24, v120
        v_add_f32 v173, v173, v120
        v_mul_f32 v121, v25, v121
        v_add_f32 v173, v173, v121
        v_mul_f32 v122, v26, v122
        v_add_f32 v173, v173, v122
        v_mul_f32 v123, v27, v123
        v_add_f32 v173, v173, v123
        v_mul_f32 v124, v28, v124
        v_add_f32 v173, v173, v124
        v_mul_f32 v125, v29, v125
        v_add_f32 v173, v173, v125
        v_mul_f32 v126, v30, v126
        v_add_f32 v173, v173, v126
        v_mul_f32 v127, v31, v127
        v_add_f32 v173, v173, v127
        v_mul_f32 v128, v32, v128
        v_add_f32 v173, v173, v128
        v_mul_f32 v129, v33, v129
        v_add_f32 v173, v173, v129
        v_mul_f32 v130, v34, v130
        v_add_f32 v173, v173, v130
        v_mul_f32 v131, v35, v131
        v_add_f32 v173, v173, v131
        v_mul_f32 v132, v36, v132
        v_add_f32 v173, v173, v132
        v_mul_f32 v133, v37, v133
        v_add_f32 v173, v173, v133
        v_mul_f32 v134, v38, v134
        v_add_f32 v173, v173, v134
        v_mul_f32 v135, v39, v135
        v_add_f32 v173, v173, v135
        s_cmp_le_u32 s75, 6
        s_cbranch_scc1 .Lsummed
        v_mul_f32 v136, v24, v136
        v_add_f32 v174, v174, v136
        v_mul_f32 v137, v25, v137
        v_add_f32 v174, v174, v137
        v_mul_f32 v138, v26, v138
        v_add_f32 v174, v174, v138
        v_mul_f32 v139, v27, v139
        v_add_f32 v174, v174, v139
        v_mul_f32 v140, v28, v140
        v_add_f32 v174, v174, v140
        v_mul_f32 v141, v29, v141
        v_add_f32 v174, v174, v141
        v_mul_f32 v142, v30, v142
        v_add_f32 v174, v174, v142
        v_mul_f32 v143, v31, v143
        v_add_f32 v174, v174, v143
        v_mul_f32 v144, v32, v144
        v_add_f32 v174, v174, v144
        v_mul_f32 v145, v33, v145
        v_add_f32 v174, v174, v145
        v_mul_f32 v146, v34, v146
        v_add_f32 v174, v174, v146
        v_mul_f32 v147, v35, v147
        v_add_f32 v174, v174, v147
        v_mul_f32 v148, v36, v148
        v_add_f32 v174, v174, v148
        v_mul_f32 v149, v37, v149
        v_add_f32 v174, v174, v149
        v_mul_f32 v150, v38, v150
        v_add_f32 v174, v174, v150
        v_mul_f32 v151, v39, v151
        v_add_f32 v174, v174, v151
        s_cmp_le_u32 s75, 7
        s_cbranch_scc1 .Lsummed
        v_mul_f32 v152, v24, v152
        v_add_f32 v175, v175, v152
        v_mul_f32 v153, v25, v153
        v_add_f32 v175, v175, v153
        v_mul_f32 v154, v26, v154
        v_add_f32 v175, v175, v154
        v_mul_f32 v155, v27, v155
        v_add_f32 v175, v175, v155
        v_mul_f32 v156, v28, v156
        v_add_f32 v175, v175, v156
        v_mul_f32 v157, v29, v157
        v_add_f32 v175, v175, v157
        v_mul_f32 v158, v30, v158
        v_add_f32 v175, v175, v158
        v_mul_f32 v159, v31, v159
        v_add_f32 v175, v175, v159
        v_mul_f32 v160, v32, v160
        v_add_f32 v175, v175, v160
        v_mul_f32 v161, v33, v161
        v_add_f32 v175, v175, v161
        v_mul_f32 v162, v34, v162
        v_add_f32 v175, v175, v162
        v_mul_f32 v163, v35, v163
        v_add_f32 v175, v175, v163
        v_mul_f32 v164, v36, v164
        v_add_f32 v175, v175, v164
        v_mul_f32 v165, v37, v165
        v_add_f32 v175, v175, v165
        v_mul_f32 v166, v38, v166
        v_add_f32 v175, v175, v166
        v_mul_f32 v167, v39, v167
        v_add_f32 v175, v175, v167
.Lsummed:
        v_add_nc_u32 v4, 0x400, v4
        v_add_nc_u32 v176, 0x400, v176
        v_add_nc_u32 v177, 0x400, v177
        v_add_nc_u32 v178, 0x400, v178
        v_add_nc_u32 v179, 0x400, v179
        v_add_nc_u32 v180, 0x400, v180
        v_add_nc_u32 v181, 0x400, v181
        v_add_nc_u32 v182, 0x400, v182
        v_add_nc_u32 v183, 0x400, v183
        s_add_u32 s81, s81, 256
        s_cmp_lt_u32 s81, s6
        s_cbranch_scc1 .Lterms
        v_lshlrev_b32 v7, 4, v3
        v_add_nc_u32 v7, v7, v1
        v_lshlrev_b32 v7, 2, v7
        // each row's partials at its place, a row past the count storing none
        s_add_u32 s2, s74, 0
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s2, s7
        s_cbranch_scc0 .Ldone
        s_mul_i32 s2, s2, 16448
        s_wait_alu 0xfffe
        v_add_nc_u32 v8, s2, v7
        global_store_dword v8, v168, s[76:77]
        s_add_u32 s2, s74, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s2, s7
        s_cbranch_scc0 .Ldone
        s_mul_i32 s2, s2, 16448
        s_wait_alu 0xfffe
        v_add_nc_u32 v8, s2, v7
        global_store_dword v8, v169, s[76:77]
        s_add_u32 s2, s74, 2
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s2, s7
        s_cbranch_scc0 .Ldone
        s_mul_i32 s2, s2, 16448
        s_wait_alu 0xfffe
        v_add_nc_u32 v8, s2, v7
        global_store_dword v8, v170, s[76:77]
        s_add_u32 s2, s74, 3
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s2, s7
        s_cbranch_scc0 .Ldone
        s_mul_i32 s2, s2, 16448
        s_wait_alu 0xfffe
        v_add_nc_u32 v8, s2, v7
        global_store_dword v8, v171, s[76:77]
        s_add_u32 s2, s74, 4
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s2, s7
        s_cbranch_scc0 .Ldone
        s_mul_i32 s2, s2, 16448
        s_wait_alu 0xfffe
        v_add_nc_u32 v8, s2, v7
        global_store_dword v8, v172, s[76:77]
        s_add_u32 s2, s74, 5
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s2, s7
        s_cbranch_scc0 .Ldone
        s_mul_i32 s2, s2, 16448
        s_wait_alu 0xfffe
        v_add_nc_u32 v8, s2, v7
        global_store_dword v8, v173, s[76:77]
        s_add_u32 s2, s74, 6
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s2, s7
        s_cbranch_scc0 .Ldone
        s_mul_i32 s2, s2, 16448
        s_wait_alu 0xfffe
        v_add_nc_u32 v8, s2, v7
        global_store_dword v8, v174, s[76:77]
        s_add_u32 s2, s74, 7
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s2, s7
        s_cbranch_scc0 .Ldone
        s_mul_i32 s2, s2, 16448
        s_wait_alu 0xfffe
        v_add_nc_u32 v8, s2, v7
        global_store_dword v8, v175, s[76:77]
.Ldone:
        s_wait_alu 0xfffd
        s_setpc_b64 s[102:103]
