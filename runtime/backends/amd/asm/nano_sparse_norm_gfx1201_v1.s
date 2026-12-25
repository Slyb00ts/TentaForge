// =============================================================================
// File: nano_sparse_norm_gfx1201_v1.s
// Description: The norm of a residual row in front of the Nano index's query matrix.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sparse_norm_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_mul_i32 s12, ttmp9, 12288
        v_and_b32 v0, 31, v0
        v_lshlrev_b32 v2, 2, v0
        v_add_nc_u32 v1, s12, v2
        s_mov_b32 s16, 0x55555555
        s_mov_b32 s17, 0x3f355555
        s_mov_b32 s18, 0xa0b5ed8d
        s_mov_b32 s19, 0x3eb0c6f7
        v_mov_b32 v4, 0
        v_mov_b32 v5, 0
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0
        s_wait_kmcnt 0x0
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
        global_load_dword v32, v1, s[4:5] offset:0
        global_load_dword v33, v1, s[4:5] offset:128
        global_load_dword v34, v1, s[4:5] offset:256
        global_load_dword v35, v1, s[4:5] offset:384
        global_load_dword v36, v1, s[4:5] offset:512
        global_load_dword v37, v1, s[4:5] offset:640
        global_load_dword v38, v1, s[4:5] offset:768
        global_load_dword v39, v1, s[4:5] offset:896
        global_load_dword v40, v1, s[4:5] offset:1024
        global_load_dword v41, v1, s[4:5] offset:1152
        global_load_dword v42, v1, s[4:5] offset:1280
        global_load_dword v43, v1, s[4:5] offset:1408
        global_load_dword v44, v1, s[4:5] offset:1536
        global_load_dword v45, v1, s[4:5] offset:1664
        global_load_dword v46, v1, s[4:5] offset:1792
        global_load_dword v47, v1, s[4:5] offset:1920
        global_load_dword v48, v1, s[4:5] offset:2048
        global_load_dword v49, v1, s[4:5] offset:2176
        global_load_dword v50, v1, s[4:5] offset:2304
        global_load_dword v51, v1, s[4:5] offset:2432
        global_load_dword v52, v1, s[4:5] offset:2560
        global_load_dword v53, v1, s[4:5] offset:2688
        global_load_dword v54, v1, s[4:5] offset:2816
        global_load_dword v55, v1, s[4:5] offset:2944
        global_load_dword v56, v1, s[4:5] offset:3072
        global_load_dword v57, v1, s[4:5] offset:3200
        global_load_dword v58, v1, s[4:5] offset:3328
        global_load_dword v59, v1, s[4:5] offset:3456
        global_load_dword v60, v1, s[4:5] offset:3584
        global_load_dword v61, v1, s[4:5] offset:3712
        global_load_dword v62, v1, s[4:5] offset:3840
        global_load_dword v63, v1, s[4:5] offset:3968
        global_load_dword v64, v1, s[4:5] offset:4096
        global_load_dword v65, v1, s[4:5] offset:4224
        global_load_dword v66, v1, s[4:5] offset:4352
        global_load_dword v67, v1, s[4:5] offset:4480
        global_load_dword v68, v1, s[4:5] offset:4608
        global_load_dword v69, v1, s[4:5] offset:4736
        global_load_dword v70, v1, s[4:5] offset:4864
        global_load_dword v71, v1, s[4:5] offset:4992
        global_load_dword v72, v1, s[4:5] offset:5120
        global_load_dword v73, v1, s[4:5] offset:5248
        global_load_dword v74, v1, s[4:5] offset:5376
        global_load_dword v75, v1, s[4:5] offset:5504
        global_load_dword v76, v1, s[4:5] offset:5632
        global_load_dword v77, v1, s[4:5] offset:5760
        global_load_dword v78, v1, s[4:5] offset:5888
        global_load_dword v79, v1, s[4:5] offset:6016
        global_load_dword v80, v1, s[4:5] offset:6144
        global_load_dword v81, v1, s[4:5] offset:6272
        global_load_dword v82, v1, s[4:5] offset:6400
        global_load_dword v83, v1, s[4:5] offset:6528
        global_load_dword v84, v1, s[4:5] offset:6656
        global_load_dword v85, v1, s[4:5] offset:6784
        global_load_dword v86, v1, s[4:5] offset:6912
        global_load_dword v87, v1, s[4:5] offset:7040
        global_load_dword v88, v1, s[4:5] offset:7168
        global_load_dword v89, v1, s[4:5] offset:7296
        global_load_dword v90, v1, s[4:5] offset:7424
        global_load_dword v91, v1, s[4:5] offset:7552
        global_load_dword v92, v1, s[4:5] offset:7680
        global_load_dword v93, v1, s[4:5] offset:7808
        global_load_dword v94, v1, s[4:5] offset:7936
        global_load_dword v95, v1, s[4:5] offset:8064
        global_load_dword v96, v1, s[4:5] offset:8192
        global_load_dword v97, v1, s[4:5] offset:8320
        global_load_dword v98, v1, s[4:5] offset:8448
        global_load_dword v99, v1, s[4:5] offset:8576
        global_load_dword v100, v1, s[4:5] offset:8704
        global_load_dword v101, v1, s[4:5] offset:8832
        global_load_dword v102, v1, s[4:5] offset:8960
        global_load_dword v103, v1, s[4:5] offset:9088
        global_load_dword v104, v1, s[4:5] offset:9216
        global_load_dword v105, v1, s[4:5] offset:9344
        global_load_dword v106, v1, s[4:5] offset:9472
        global_load_dword v107, v1, s[4:5] offset:9600
        global_load_dword v108, v1, s[4:5] offset:9728
        global_load_dword v109, v1, s[4:5] offset:9856
        global_load_dword v110, v1, s[4:5] offset:9984
        global_load_dword v111, v1, s[4:5] offset:10112
        global_load_dword v112, v1, s[4:5] offset:10240
        global_load_dword v113, v1, s[4:5] offset:10368
        global_load_dword v114, v1, s[4:5] offset:10496
        global_load_dword v115, v1, s[4:5] offset:10624
        global_load_dword v116, v1, s[4:5] offset:10752
        global_load_dword v117, v1, s[4:5] offset:10880
        global_load_dword v118, v1, s[4:5] offset:11008
        global_load_dword v119, v1, s[4:5] offset:11136
        global_load_dword v120, v1, s[4:5] offset:11264
        global_load_dword v121, v1, s[4:5] offset:11392
        global_load_dword v122, v1, s[4:5] offset:11520
        global_load_dword v123, v1, s[4:5] offset:11648
        global_load_dword v124, v1, s[4:5] offset:11776
        global_load_dword v125, v1, s[4:5] offset:11904
        global_load_dword v126, v1, s[4:5] offset:12032
        global_load_dword v127, v1, s[4:5] offset:12160
        global_load_dword v128, v2, s[6:7] offset:0
        global_load_dword v129, v2, s[6:7] offset:128
        global_load_dword v130, v2, s[6:7] offset:256
        global_load_dword v131, v2, s[6:7] offset:384
        global_load_dword v132, v2, s[6:7] offset:512
        global_load_dword v133, v2, s[6:7] offset:640
        global_load_dword v134, v2, s[6:7] offset:768
        global_load_dword v135, v2, s[6:7] offset:896
        global_load_dword v136, v2, s[6:7] offset:1024
        global_load_dword v137, v2, s[6:7] offset:1152
        global_load_dword v138, v2, s[6:7] offset:1280
        global_load_dword v139, v2, s[6:7] offset:1408
        global_load_dword v140, v2, s[6:7] offset:1536
        global_load_dword v141, v2, s[6:7] offset:1664
        global_load_dword v142, v2, s[6:7] offset:1792
        global_load_dword v143, v2, s[6:7] offset:1920
        global_load_dword v144, v2, s[6:7] offset:2048
        global_load_dword v145, v2, s[6:7] offset:2176
        global_load_dword v146, v2, s[6:7] offset:2304
        global_load_dword v147, v2, s[6:7] offset:2432
        global_load_dword v148, v2, s[6:7] offset:2560
        global_load_dword v149, v2, s[6:7] offset:2688
        global_load_dword v150, v2, s[6:7] offset:2816
        global_load_dword v151, v2, s[6:7] offset:2944
        global_load_dword v152, v2, s[6:7] offset:3072
        global_load_dword v153, v2, s[6:7] offset:3200
        global_load_dword v154, v2, s[6:7] offset:3328
        global_load_dword v155, v2, s[6:7] offset:3456
        global_load_dword v156, v2, s[6:7] offset:3584
        global_load_dword v157, v2, s[6:7] offset:3712
        global_load_dword v158, v2, s[6:7] offset:3840
        global_load_dword v159, v2, s[6:7] offset:3968
        global_load_dword v160, v2, s[6:7] offset:4096
        global_load_dword v161, v2, s[6:7] offset:4224
        global_load_dword v162, v2, s[6:7] offset:4352
        global_load_dword v163, v2, s[6:7] offset:4480
        global_load_dword v164, v2, s[6:7] offset:4608
        global_load_dword v165, v2, s[6:7] offset:4736
        global_load_dword v166, v2, s[6:7] offset:4864
        global_load_dword v167, v2, s[6:7] offset:4992
        global_load_dword v168, v2, s[6:7] offset:5120
        global_load_dword v169, v2, s[6:7] offset:5248
        global_load_dword v170, v2, s[6:7] offset:5376
        global_load_dword v171, v2, s[6:7] offset:5504
        global_load_dword v172, v2, s[6:7] offset:5632
        global_load_dword v173, v2, s[6:7] offset:5760
        global_load_dword v174, v2, s[6:7] offset:5888
        global_load_dword v175, v2, s[6:7] offset:6016
        global_load_dword v176, v2, s[6:7] offset:6144
        global_load_dword v177, v2, s[6:7] offset:6272
        global_load_dword v178, v2, s[6:7] offset:6400
        global_load_dword v179, v2, s[6:7] offset:6528
        global_load_dword v180, v2, s[6:7] offset:6656
        global_load_dword v181, v2, s[6:7] offset:6784
        global_load_dword v182, v2, s[6:7] offset:6912
        global_load_dword v183, v2, s[6:7] offset:7040
        global_load_dword v184, v2, s[6:7] offset:7168
        global_load_dword v185, v2, s[6:7] offset:7296
        global_load_dword v186, v2, s[6:7] offset:7424
        global_load_dword v187, v2, s[6:7] offset:7552
        global_load_dword v188, v2, s[6:7] offset:7680
        global_load_dword v189, v2, s[6:7] offset:7808
        global_load_dword v190, v2, s[6:7] offset:7936
        global_load_dword v191, v2, s[6:7] offset:8064
        global_load_dword v192, v2, s[6:7] offset:8192
        global_load_dword v193, v2, s[6:7] offset:8320
        global_load_dword v194, v2, s[6:7] offset:8448
        global_load_dword v195, v2, s[6:7] offset:8576
        global_load_dword v196, v2, s[6:7] offset:8704
        global_load_dword v197, v2, s[6:7] offset:8832
        global_load_dword v198, v2, s[6:7] offset:8960
        global_load_dword v199, v2, s[6:7] offset:9088
        global_load_dword v200, v2, s[6:7] offset:9216
        global_load_dword v201, v2, s[6:7] offset:9344
        global_load_dword v202, v2, s[6:7] offset:9472
        global_load_dword v203, v2, s[6:7] offset:9600
        global_load_dword v204, v2, s[6:7] offset:9728
        global_load_dword v205, v2, s[6:7] offset:9856
        global_load_dword v206, v2, s[6:7] offset:9984
        global_load_dword v207, v2, s[6:7] offset:10112
        global_load_dword v208, v2, s[6:7] offset:10240
        global_load_dword v209, v2, s[6:7] offset:10368
        global_load_dword v210, v2, s[6:7] offset:10496
        global_load_dword v211, v2, s[6:7] offset:10624
        global_load_dword v212, v2, s[6:7] offset:10752
        global_load_dword v213, v2, s[6:7] offset:10880
        global_load_dword v214, v2, s[6:7] offset:11008
        global_load_dword v215, v2, s[6:7] offset:11136
        global_load_dword v216, v2, s[6:7] offset:11264
        global_load_dword v217, v2, s[6:7] offset:11392
        global_load_dword v218, v2, s[6:7] offset:11520
        global_load_dword v219, v2, s[6:7] offset:11648
        global_load_dword v220, v2, s[6:7] offset:11776
        global_load_dword v221, v2, s[6:7] offset:11904
        global_load_dword v222, v2, s[6:7] offset:12032
        global_load_dword v223, v2, s[6:7] offset:12160
        s_wait_loadcnt 0x0
        v_cvt_f64_f32 v[8:9], v32
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v33
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v34
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v35
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v36
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v37
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v38
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v39
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v40
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v41
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v42
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v43
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v44
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v45
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v46
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v47
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v48
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v49
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v50
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v51
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v52
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v53
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v54
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v55
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v56
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v57
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v58
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v59
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v60
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v61
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v62
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v63
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v64
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v65
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v66
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v67
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v68
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v69
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v70
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v71
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v72
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v73
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v74
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v75
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v76
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v77
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v78
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v79
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v80
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v81
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v82
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v83
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v84
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v85
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v86
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v87
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v88
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v89
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v90
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v91
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v92
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v93
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v94
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v95
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v96
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v97
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v98
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v99
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v100
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v101
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v102
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v103
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v104
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v105
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v106
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v107
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v108
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v109
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v110
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v111
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v112
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v113
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v114
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v115
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v116
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v117
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v118
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v119
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v120
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v121
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v122
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v123
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v124
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v125
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v126
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v127
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_permlanex16_b32 v10, v4, s24, s25
        v_permlanex16_b32 v11, v5, s24, s25
        v_add_f64 v[4:5], v[4:5], v[10:11]
        v_mov_b32_dpp v10, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v11, v5 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f64 v[4:5], v[4:5], v[10:11]
        v_mov_b32_dpp v10, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v11, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f64 v[4:5], v[4:5], v[10:11]
        v_mov_b32_dpp v10, v4 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v11, v5 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f64 v[4:5], v[4:5], v[10:11]
        v_mov_b32_dpp v10, v4 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v11, v5 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f64 v[4:5], v[4:5], v[10:11]
        v_mul_f64 v[4:5], v[4:5], s[16:17]
        v_cvt_f64_f32 v[8:9], v32
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v32, v[8:9]
        v_cvt_f64_f32 v[8:9], v33
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v33, v[8:9]
        v_cvt_f64_f32 v[8:9], v34
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v34, v[8:9]
        v_cvt_f64_f32 v[8:9], v35
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v35, v[8:9]
        v_cvt_f64_f32 v[8:9], v36
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v36, v[8:9]
        v_cvt_f64_f32 v[8:9], v37
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v37, v[8:9]
        v_cvt_f64_f32 v[8:9], v38
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v38, v[8:9]
        v_cvt_f64_f32 v[8:9], v39
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v39, v[8:9]
        v_cvt_f64_f32 v[8:9], v40
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v40, v[8:9]
        v_cvt_f64_f32 v[8:9], v41
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v41, v[8:9]
        v_cvt_f64_f32 v[8:9], v42
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v42, v[8:9]
        v_cvt_f64_f32 v[8:9], v43
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v43, v[8:9]
        v_cvt_f64_f32 v[8:9], v44
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v44, v[8:9]
        v_cvt_f64_f32 v[8:9], v45
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v45, v[8:9]
        v_cvt_f64_f32 v[8:9], v46
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v46, v[8:9]
        v_cvt_f64_f32 v[8:9], v47
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v47, v[8:9]
        v_cvt_f64_f32 v[8:9], v48
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v48, v[8:9]
        v_cvt_f64_f32 v[8:9], v49
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v49, v[8:9]
        v_cvt_f64_f32 v[8:9], v50
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v50, v[8:9]
        v_cvt_f64_f32 v[8:9], v51
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v51, v[8:9]
        v_cvt_f64_f32 v[8:9], v52
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v52, v[8:9]
        v_cvt_f64_f32 v[8:9], v53
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v53, v[8:9]
        v_cvt_f64_f32 v[8:9], v54
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v54, v[8:9]
        v_cvt_f64_f32 v[8:9], v55
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v55, v[8:9]
        v_cvt_f64_f32 v[8:9], v56
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v56, v[8:9]
        v_cvt_f64_f32 v[8:9], v57
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v57, v[8:9]
        v_cvt_f64_f32 v[8:9], v58
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v58, v[8:9]
        v_cvt_f64_f32 v[8:9], v59
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v59, v[8:9]
        v_cvt_f64_f32 v[8:9], v60
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v60, v[8:9]
        v_cvt_f64_f32 v[8:9], v61
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v61, v[8:9]
        v_cvt_f64_f32 v[8:9], v62
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v62, v[8:9]
        v_cvt_f64_f32 v[8:9], v63
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v63, v[8:9]
        v_cvt_f64_f32 v[8:9], v64
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v64, v[8:9]
        v_cvt_f64_f32 v[8:9], v65
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v65, v[8:9]
        v_cvt_f64_f32 v[8:9], v66
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v66, v[8:9]
        v_cvt_f64_f32 v[8:9], v67
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v67, v[8:9]
        v_cvt_f64_f32 v[8:9], v68
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v68, v[8:9]
        v_cvt_f64_f32 v[8:9], v69
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v69, v[8:9]
        v_cvt_f64_f32 v[8:9], v70
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v70, v[8:9]
        v_cvt_f64_f32 v[8:9], v71
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v71, v[8:9]
        v_cvt_f64_f32 v[8:9], v72
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v72, v[8:9]
        v_cvt_f64_f32 v[8:9], v73
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v73, v[8:9]
        v_cvt_f64_f32 v[8:9], v74
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v74, v[8:9]
        v_cvt_f64_f32 v[8:9], v75
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v75, v[8:9]
        v_cvt_f64_f32 v[8:9], v76
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v76, v[8:9]
        v_cvt_f64_f32 v[8:9], v77
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v77, v[8:9]
        v_cvt_f64_f32 v[8:9], v78
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v78, v[8:9]
        v_cvt_f64_f32 v[8:9], v79
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v79, v[8:9]
        v_cvt_f64_f32 v[8:9], v80
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v80, v[8:9]
        v_cvt_f64_f32 v[8:9], v81
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v81, v[8:9]
        v_cvt_f64_f32 v[8:9], v82
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v82, v[8:9]
        v_cvt_f64_f32 v[8:9], v83
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v83, v[8:9]
        v_cvt_f64_f32 v[8:9], v84
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v84, v[8:9]
        v_cvt_f64_f32 v[8:9], v85
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v85, v[8:9]
        v_cvt_f64_f32 v[8:9], v86
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v86, v[8:9]
        v_cvt_f64_f32 v[8:9], v87
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v87, v[8:9]
        v_cvt_f64_f32 v[8:9], v88
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v88, v[8:9]
        v_cvt_f64_f32 v[8:9], v89
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v89, v[8:9]
        v_cvt_f64_f32 v[8:9], v90
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v90, v[8:9]
        v_cvt_f64_f32 v[8:9], v91
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v91, v[8:9]
        v_cvt_f64_f32 v[8:9], v92
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v92, v[8:9]
        v_cvt_f64_f32 v[8:9], v93
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v93, v[8:9]
        v_cvt_f64_f32 v[8:9], v94
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v94, v[8:9]
        v_cvt_f64_f32 v[8:9], v95
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v95, v[8:9]
        v_cvt_f64_f32 v[8:9], v96
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v96, v[8:9]
        v_cvt_f64_f32 v[8:9], v97
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v97, v[8:9]
        v_cvt_f64_f32 v[8:9], v98
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v98, v[8:9]
        v_cvt_f64_f32 v[8:9], v99
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v99, v[8:9]
        v_cvt_f64_f32 v[8:9], v100
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v100, v[8:9]
        v_cvt_f64_f32 v[8:9], v101
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v101, v[8:9]
        v_cvt_f64_f32 v[8:9], v102
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v102, v[8:9]
        v_cvt_f64_f32 v[8:9], v103
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v103, v[8:9]
        v_cvt_f64_f32 v[8:9], v104
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v104, v[8:9]
        v_cvt_f64_f32 v[8:9], v105
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v105, v[8:9]
        v_cvt_f64_f32 v[8:9], v106
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v106, v[8:9]
        v_cvt_f64_f32 v[8:9], v107
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v107, v[8:9]
        v_cvt_f64_f32 v[8:9], v108
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v108, v[8:9]
        v_cvt_f64_f32 v[8:9], v109
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v109, v[8:9]
        v_cvt_f64_f32 v[8:9], v110
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v110, v[8:9]
        v_cvt_f64_f32 v[8:9], v111
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v111, v[8:9]
        v_cvt_f64_f32 v[8:9], v112
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v112, v[8:9]
        v_cvt_f64_f32 v[8:9], v113
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v113, v[8:9]
        v_cvt_f64_f32 v[8:9], v114
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v114, v[8:9]
        v_cvt_f64_f32 v[8:9], v115
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v115, v[8:9]
        v_cvt_f64_f32 v[8:9], v116
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v116, v[8:9]
        v_cvt_f64_f32 v[8:9], v117
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v117, v[8:9]
        v_cvt_f64_f32 v[8:9], v118
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v118, v[8:9]
        v_cvt_f64_f32 v[8:9], v119
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v119, v[8:9]
        v_cvt_f64_f32 v[8:9], v120
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v120, v[8:9]
        v_cvt_f64_f32 v[8:9], v121
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v121, v[8:9]
        v_cvt_f64_f32 v[8:9], v122
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v122, v[8:9]
        v_cvt_f64_f32 v[8:9], v123
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v123, v[8:9]
        v_cvt_f64_f32 v[8:9], v124
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v124, v[8:9]
        v_cvt_f64_f32 v[8:9], v125
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v125, v[8:9]
        v_cvt_f64_f32 v[8:9], v126
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v126, v[8:9]
        v_cvt_f64_f32 v[8:9], v127
        v_add_f64 v[8:9], v[8:9], -v[4:5]
        v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v127, v[8:9]
        v_permlanex16_b32 v10, v6, s24, s25
        v_permlanex16_b32 v11, v7, s24, s25
        v_add_f64 v[6:7], v[6:7], v[10:11]
        v_mov_b32_dpp v10, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v11, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f64 v[6:7], v[6:7], v[10:11]
        v_mov_b32_dpp v10, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v11, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f64 v[6:7], v[6:7], v[10:11]
        v_mov_b32_dpp v10, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v11, v7 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f64 v[6:7], v[6:7], v[10:11]
        v_mov_b32_dpp v10, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v11, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f64 v[6:7], v[6:7], v[10:11]
        v_mul_f64 v[6:7], v[6:7], s[16:17]
        v_add_f64 v[6:7], v[6:7], s[18:19]
        v_cvt_f32_f64 v12, v[6:7]
        v_sqrt_f32 v13, v12
        v_add_nc_u32 v14, -1, v13
        v_add_nc_u32 v15, 1, v13
        v_fma_f32 v16, -v14, v13, v12
        v_cmp_ge_f32 vcc_lo, 0, v16
        v_fma_f32 v16, -v15, v13, v12
        v_cndmask_b32 v13, v13, v14, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v16
        s_wait_alu 0xfffd
        v_cndmask_b32 v13, v13, v15, vcc_lo
        v_mov_b32 v12, 1.0
        v_div_scale_f32 v14, null, v13, v13, v12
        v_rcp_f32 v15, v14
        v_xor_b32 v14, 0x80000000, v14
        v_fma_f32 v16, v14, v15, 1.0
        v_fmac_f32 v15, v16, v15
        v_div_scale_f32 v16, vcc_lo, v12, v13, v12
        v_mul_f32 v17, v16, v15
        v_fma_f32 v18, v14, v17, v16
        v_fmac_f32 v17, v18, v15
        v_fmac_f32 v16, v14, v17
        s_wait_alu 0xfffd
        v_div_fmas_f32 v14, v16, v15, v17
        v_div_fixup_f32 v3, v14, v13, v12
        v_mul_f32 v32, v32, v3
        v_mul_f32 v33, v33, v3
        v_mul_f32 v34, v34, v3
        v_mul_f32 v35, v35, v3
        v_mul_f32 v36, v36, v3
        v_mul_f32 v37, v37, v3
        v_mul_f32 v38, v38, v3
        v_mul_f32 v39, v39, v3
        v_mul_f32 v40, v40, v3
        v_mul_f32 v41, v41, v3
        v_mul_f32 v42, v42, v3
        v_mul_f32 v43, v43, v3
        v_mul_f32 v44, v44, v3
        v_mul_f32 v45, v45, v3
        v_mul_f32 v46, v46, v3
        v_mul_f32 v47, v47, v3
        v_mul_f32 v48, v48, v3
        v_mul_f32 v49, v49, v3
        v_mul_f32 v50, v50, v3
        v_mul_f32 v51, v51, v3
        v_mul_f32 v52, v52, v3
        v_mul_f32 v53, v53, v3
        v_mul_f32 v54, v54, v3
        v_mul_f32 v55, v55, v3
        v_mul_f32 v56, v56, v3
        v_mul_f32 v57, v57, v3
        v_mul_f32 v58, v58, v3
        v_mul_f32 v59, v59, v3
        v_mul_f32 v60, v60, v3
        v_mul_f32 v61, v61, v3
        v_mul_f32 v62, v62, v3
        v_mul_f32 v63, v63, v3
        v_mul_f32 v64, v64, v3
        v_mul_f32 v65, v65, v3
        v_mul_f32 v66, v66, v3
        v_mul_f32 v67, v67, v3
        v_mul_f32 v68, v68, v3
        v_mul_f32 v69, v69, v3
        v_mul_f32 v70, v70, v3
        v_mul_f32 v71, v71, v3
        v_mul_f32 v72, v72, v3
        v_mul_f32 v73, v73, v3
        v_mul_f32 v74, v74, v3
        v_mul_f32 v75, v75, v3
        v_mul_f32 v76, v76, v3
        v_mul_f32 v77, v77, v3
        v_mul_f32 v78, v78, v3
        v_mul_f32 v79, v79, v3
        v_mul_f32 v80, v80, v3
        v_mul_f32 v81, v81, v3
        v_mul_f32 v82, v82, v3
        v_mul_f32 v83, v83, v3
        v_mul_f32 v84, v84, v3
        v_mul_f32 v85, v85, v3
        v_mul_f32 v86, v86, v3
        v_mul_f32 v87, v87, v3
        v_mul_f32 v88, v88, v3
        v_mul_f32 v89, v89, v3
        v_mul_f32 v90, v90, v3
        v_mul_f32 v91, v91, v3
        v_mul_f32 v92, v92, v3
        v_mul_f32 v93, v93, v3
        v_mul_f32 v94, v94, v3
        v_mul_f32 v95, v95, v3
        v_mul_f32 v96, v96, v3
        v_mul_f32 v97, v97, v3
        v_mul_f32 v98, v98, v3
        v_mul_f32 v99, v99, v3
        v_mul_f32 v100, v100, v3
        v_mul_f32 v101, v101, v3
        v_mul_f32 v102, v102, v3
        v_mul_f32 v103, v103, v3
        v_mul_f32 v104, v104, v3
        v_mul_f32 v105, v105, v3
        v_mul_f32 v106, v106, v3
        v_mul_f32 v107, v107, v3
        v_mul_f32 v108, v108, v3
        v_mul_f32 v109, v109, v3
        v_mul_f32 v110, v110, v3
        v_mul_f32 v111, v111, v3
        v_mul_f32 v112, v112, v3
        v_mul_f32 v113, v113, v3
        v_mul_f32 v114, v114, v3
        v_mul_f32 v115, v115, v3
        v_mul_f32 v116, v116, v3
        v_mul_f32 v117, v117, v3
        v_mul_f32 v118, v118, v3
        v_mul_f32 v119, v119, v3
        v_mul_f32 v120, v120, v3
        v_mul_f32 v121, v121, v3
        v_mul_f32 v122, v122, v3
        v_mul_f32 v123, v123, v3
        v_mul_f32 v124, v124, v3
        v_mul_f32 v125, v125, v3
        v_mul_f32 v126, v126, v3
        v_mul_f32 v127, v127, v3
        global_load_dword v8, v2, s[8:9] offset:0
        global_load_dword v9, v2, s[8:9] offset:128
        global_load_dword v10, v2, s[8:9] offset:256
        global_load_dword v11, v2, s[8:9] offset:384
        global_load_dword v12, v2, s[8:9] offset:512
        global_load_dword v13, v2, s[8:9] offset:640
        global_load_dword v14, v2, s[8:9] offset:768
        global_load_dword v15, v2, s[8:9] offset:896
        global_load_dword v16, v2, s[8:9] offset:1024
        global_load_dword v17, v2, s[8:9] offset:1152
        global_load_dword v18, v2, s[8:9] offset:1280
        global_load_dword v19, v2, s[8:9] offset:1408
        global_load_dword v20, v2, s[8:9] offset:1536
        global_load_dword v21, v2, s[8:9] offset:1664
        global_load_dword v22, v2, s[8:9] offset:1792
        global_load_dword v23, v2, s[8:9] offset:1920
        s_wait_loadcnt 0x0
        v_fma_f32 v32, v32, v128, v8
        global_store_dword v1, v32, s[10:11] offset:0
        v_fma_f32 v33, v33, v129, v9
        global_store_dword v1, v33, s[10:11] offset:128
        v_fma_f32 v34, v34, v130, v10
        global_store_dword v1, v34, s[10:11] offset:256
        v_fma_f32 v35, v35, v131, v11
        global_store_dword v1, v35, s[10:11] offset:384
        v_fma_f32 v36, v36, v132, v12
        global_store_dword v1, v36, s[10:11] offset:512
        v_fma_f32 v37, v37, v133, v13
        global_store_dword v1, v37, s[10:11] offset:640
        v_fma_f32 v38, v38, v134, v14
        global_store_dword v1, v38, s[10:11] offset:768
        v_fma_f32 v39, v39, v135, v15
        global_store_dword v1, v39, s[10:11] offset:896
        v_fma_f32 v40, v40, v136, v16
        global_store_dword v1, v40, s[10:11] offset:1024
        v_fma_f32 v41, v41, v137, v17
        global_store_dword v1, v41, s[10:11] offset:1152
        v_fma_f32 v42, v42, v138, v18
        global_store_dword v1, v42, s[10:11] offset:1280
        v_fma_f32 v43, v43, v139, v19
        global_store_dword v1, v43, s[10:11] offset:1408
        v_fma_f32 v44, v44, v140, v20
        global_store_dword v1, v44, s[10:11] offset:1536
        v_fma_f32 v45, v45, v141, v21
        global_store_dword v1, v45, s[10:11] offset:1664
        v_fma_f32 v46, v46, v142, v22
        global_store_dword v1, v46, s[10:11] offset:1792
        v_fma_f32 v47, v47, v143, v23
        global_store_dword v1, v47, s[10:11] offset:1920
        global_load_dword v8, v2, s[8:9] offset:2048
        global_load_dword v9, v2, s[8:9] offset:2176
        global_load_dword v10, v2, s[8:9] offset:2304
        global_load_dword v11, v2, s[8:9] offset:2432
        global_load_dword v12, v2, s[8:9] offset:2560
        global_load_dword v13, v2, s[8:9] offset:2688
        global_load_dword v14, v2, s[8:9] offset:2816
        global_load_dword v15, v2, s[8:9] offset:2944
        global_load_dword v16, v2, s[8:9] offset:3072
        global_load_dword v17, v2, s[8:9] offset:3200
        global_load_dword v18, v2, s[8:9] offset:3328
        global_load_dword v19, v2, s[8:9] offset:3456
        global_load_dword v20, v2, s[8:9] offset:3584
        global_load_dword v21, v2, s[8:9] offset:3712
        global_load_dword v22, v2, s[8:9] offset:3840
        global_load_dword v23, v2, s[8:9] offset:3968
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fma_f32 v48, v48, v144, v8
        global_store_dword v1, v48, s[10:11] offset:2048
        v_fma_f32 v49, v49, v145, v9
        global_store_dword v1, v49, s[10:11] offset:2176
        v_fma_f32 v50, v50, v146, v10
        global_store_dword v1, v50, s[10:11] offset:2304
        v_fma_f32 v51, v51, v147, v11
        global_store_dword v1, v51, s[10:11] offset:2432
        v_fma_f32 v52, v52, v148, v12
        global_store_dword v1, v52, s[10:11] offset:2560
        v_fma_f32 v53, v53, v149, v13
        global_store_dword v1, v53, s[10:11] offset:2688
        v_fma_f32 v54, v54, v150, v14
        global_store_dword v1, v54, s[10:11] offset:2816
        v_fma_f32 v55, v55, v151, v15
        global_store_dword v1, v55, s[10:11] offset:2944
        v_fma_f32 v56, v56, v152, v16
        global_store_dword v1, v56, s[10:11] offset:3072
        v_fma_f32 v57, v57, v153, v17
        global_store_dword v1, v57, s[10:11] offset:3200
        v_fma_f32 v58, v58, v154, v18
        global_store_dword v1, v58, s[10:11] offset:3328
        v_fma_f32 v59, v59, v155, v19
        global_store_dword v1, v59, s[10:11] offset:3456
        v_fma_f32 v60, v60, v156, v20
        global_store_dword v1, v60, s[10:11] offset:3584
        v_fma_f32 v61, v61, v157, v21
        global_store_dword v1, v61, s[10:11] offset:3712
        v_fma_f32 v62, v62, v158, v22
        global_store_dword v1, v62, s[10:11] offset:3840
        v_fma_f32 v63, v63, v159, v23
        global_store_dword v1, v63, s[10:11] offset:3968
        global_load_dword v8, v2, s[8:9] offset:4096
        global_load_dword v9, v2, s[8:9] offset:4224
        global_load_dword v10, v2, s[8:9] offset:4352
        global_load_dword v11, v2, s[8:9] offset:4480
        global_load_dword v12, v2, s[8:9] offset:4608
        global_load_dword v13, v2, s[8:9] offset:4736
        global_load_dword v14, v2, s[8:9] offset:4864
        global_load_dword v15, v2, s[8:9] offset:4992
        global_load_dword v16, v2, s[8:9] offset:5120
        global_load_dword v17, v2, s[8:9] offset:5248
        global_load_dword v18, v2, s[8:9] offset:5376
        global_load_dword v19, v2, s[8:9] offset:5504
        global_load_dword v20, v2, s[8:9] offset:5632
        global_load_dword v21, v2, s[8:9] offset:5760
        global_load_dword v22, v2, s[8:9] offset:5888
        global_load_dword v23, v2, s[8:9] offset:6016
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fma_f32 v64, v64, v160, v8
        global_store_dword v1, v64, s[10:11] offset:4096
        v_fma_f32 v65, v65, v161, v9
        global_store_dword v1, v65, s[10:11] offset:4224
        v_fma_f32 v66, v66, v162, v10
        global_store_dword v1, v66, s[10:11] offset:4352
        v_fma_f32 v67, v67, v163, v11
        global_store_dword v1, v67, s[10:11] offset:4480
        v_fma_f32 v68, v68, v164, v12
        global_store_dword v1, v68, s[10:11] offset:4608
        v_fma_f32 v69, v69, v165, v13
        global_store_dword v1, v69, s[10:11] offset:4736
        v_fma_f32 v70, v70, v166, v14
        global_store_dword v1, v70, s[10:11] offset:4864
        v_fma_f32 v71, v71, v167, v15
        global_store_dword v1, v71, s[10:11] offset:4992
        v_fma_f32 v72, v72, v168, v16
        global_store_dword v1, v72, s[10:11] offset:5120
        v_fma_f32 v73, v73, v169, v17
        global_store_dword v1, v73, s[10:11] offset:5248
        v_fma_f32 v74, v74, v170, v18
        global_store_dword v1, v74, s[10:11] offset:5376
        v_fma_f32 v75, v75, v171, v19
        global_store_dword v1, v75, s[10:11] offset:5504
        v_fma_f32 v76, v76, v172, v20
        global_store_dword v1, v76, s[10:11] offset:5632
        v_fma_f32 v77, v77, v173, v21
        global_store_dword v1, v77, s[10:11] offset:5760
        v_fma_f32 v78, v78, v174, v22
        global_store_dword v1, v78, s[10:11] offset:5888
        v_fma_f32 v79, v79, v175, v23
        global_store_dword v1, v79, s[10:11] offset:6016
        global_load_dword v8, v2, s[8:9] offset:6144
        global_load_dword v9, v2, s[8:9] offset:6272
        global_load_dword v10, v2, s[8:9] offset:6400
        global_load_dword v11, v2, s[8:9] offset:6528
        global_load_dword v12, v2, s[8:9] offset:6656
        global_load_dword v13, v2, s[8:9] offset:6784
        global_load_dword v14, v2, s[8:9] offset:6912
        global_load_dword v15, v2, s[8:9] offset:7040
        global_load_dword v16, v2, s[8:9] offset:7168
        global_load_dword v17, v2, s[8:9] offset:7296
        global_load_dword v18, v2, s[8:9] offset:7424
        global_load_dword v19, v2, s[8:9] offset:7552
        global_load_dword v20, v2, s[8:9] offset:7680
        global_load_dword v21, v2, s[8:9] offset:7808
        global_load_dword v22, v2, s[8:9] offset:7936
        global_load_dword v23, v2, s[8:9] offset:8064
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fma_f32 v80, v80, v176, v8
        global_store_dword v1, v80, s[10:11] offset:6144
        v_fma_f32 v81, v81, v177, v9
        global_store_dword v1, v81, s[10:11] offset:6272
        v_fma_f32 v82, v82, v178, v10
        global_store_dword v1, v82, s[10:11] offset:6400
        v_fma_f32 v83, v83, v179, v11
        global_store_dword v1, v83, s[10:11] offset:6528
        v_fma_f32 v84, v84, v180, v12
        global_store_dword v1, v84, s[10:11] offset:6656
        v_fma_f32 v85, v85, v181, v13
        global_store_dword v1, v85, s[10:11] offset:6784
        v_fma_f32 v86, v86, v182, v14
        global_store_dword v1, v86, s[10:11] offset:6912
        v_fma_f32 v87, v87, v183, v15
        global_store_dword v1, v87, s[10:11] offset:7040
        v_fma_f32 v88, v88, v184, v16
        global_store_dword v1, v88, s[10:11] offset:7168
        v_fma_f32 v89, v89, v185, v17
        global_store_dword v1, v89, s[10:11] offset:7296
        v_fma_f32 v90, v90, v186, v18
        global_store_dword v1, v90, s[10:11] offset:7424
        v_fma_f32 v91, v91, v187, v19
        global_store_dword v1, v91, s[10:11] offset:7552
        v_fma_f32 v92, v92, v188, v20
        global_store_dword v1, v92, s[10:11] offset:7680
        v_fma_f32 v93, v93, v189, v21
        global_store_dword v1, v93, s[10:11] offset:7808
        v_fma_f32 v94, v94, v190, v22
        global_store_dword v1, v94, s[10:11] offset:7936
        v_fma_f32 v95, v95, v191, v23
        global_store_dword v1, v95, s[10:11] offset:8064
        global_load_dword v8, v2, s[8:9] offset:8192
        global_load_dword v9, v2, s[8:9] offset:8320
        global_load_dword v10, v2, s[8:9] offset:8448
        global_load_dword v11, v2, s[8:9] offset:8576
        global_load_dword v12, v2, s[8:9] offset:8704
        global_load_dword v13, v2, s[8:9] offset:8832
        global_load_dword v14, v2, s[8:9] offset:8960
        global_load_dword v15, v2, s[8:9] offset:9088
        global_load_dword v16, v2, s[8:9] offset:9216
        global_load_dword v17, v2, s[8:9] offset:9344
        global_load_dword v18, v2, s[8:9] offset:9472
        global_load_dword v19, v2, s[8:9] offset:9600
        global_load_dword v20, v2, s[8:9] offset:9728
        global_load_dword v21, v2, s[8:9] offset:9856
        global_load_dword v22, v2, s[8:9] offset:9984
        global_load_dword v23, v2, s[8:9] offset:10112
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fma_f32 v96, v96, v192, v8
        global_store_dword v1, v96, s[10:11] offset:8192
        v_fma_f32 v97, v97, v193, v9
        global_store_dword v1, v97, s[10:11] offset:8320
        v_fma_f32 v98, v98, v194, v10
        global_store_dword v1, v98, s[10:11] offset:8448
        v_fma_f32 v99, v99, v195, v11
        global_store_dword v1, v99, s[10:11] offset:8576
        v_fma_f32 v100, v100, v196, v12
        global_store_dword v1, v100, s[10:11] offset:8704
        v_fma_f32 v101, v101, v197, v13
        global_store_dword v1, v101, s[10:11] offset:8832
        v_fma_f32 v102, v102, v198, v14
        global_store_dword v1, v102, s[10:11] offset:8960
        v_fma_f32 v103, v103, v199, v15
        global_store_dword v1, v103, s[10:11] offset:9088
        v_fma_f32 v104, v104, v200, v16
        global_store_dword v1, v104, s[10:11] offset:9216
        v_fma_f32 v105, v105, v201, v17
        global_store_dword v1, v105, s[10:11] offset:9344
        v_fma_f32 v106, v106, v202, v18
        global_store_dword v1, v106, s[10:11] offset:9472
        v_fma_f32 v107, v107, v203, v19
        global_store_dword v1, v107, s[10:11] offset:9600
        v_fma_f32 v108, v108, v204, v20
        global_store_dword v1, v108, s[10:11] offset:9728
        v_fma_f32 v109, v109, v205, v21
        global_store_dword v1, v109, s[10:11] offset:9856
        v_fma_f32 v110, v110, v206, v22
        global_store_dword v1, v110, s[10:11] offset:9984
        v_fma_f32 v111, v111, v207, v23
        global_store_dword v1, v111, s[10:11] offset:10112
        global_load_dword v8, v2, s[8:9] offset:10240
        global_load_dword v9, v2, s[8:9] offset:10368
        global_load_dword v10, v2, s[8:9] offset:10496
        global_load_dword v11, v2, s[8:9] offset:10624
        global_load_dword v12, v2, s[8:9] offset:10752
        global_load_dword v13, v2, s[8:9] offset:10880
        global_load_dword v14, v2, s[8:9] offset:11008
        global_load_dword v15, v2, s[8:9] offset:11136
        global_load_dword v16, v2, s[8:9] offset:11264
        global_load_dword v17, v2, s[8:9] offset:11392
        global_load_dword v18, v2, s[8:9] offset:11520
        global_load_dword v19, v2, s[8:9] offset:11648
        global_load_dword v20, v2, s[8:9] offset:11776
        global_load_dword v21, v2, s[8:9] offset:11904
        global_load_dword v22, v2, s[8:9] offset:12032
        global_load_dword v23, v2, s[8:9] offset:12160
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fma_f32 v112, v112, v208, v8
        global_store_dword v1, v112, s[10:11] offset:10240
        v_fma_f32 v113, v113, v209, v9
        global_store_dword v1, v113, s[10:11] offset:10368
        v_fma_f32 v114, v114, v210, v10
        global_store_dword v1, v114, s[10:11] offset:10496
        v_fma_f32 v115, v115, v211, v11
        global_store_dword v1, v115, s[10:11] offset:10624
        v_fma_f32 v116, v116, v212, v12
        global_store_dword v1, v116, s[10:11] offset:10752
        v_fma_f32 v117, v117, v213, v13
        global_store_dword v1, v117, s[10:11] offset:10880
        v_fma_f32 v118, v118, v214, v14
        global_store_dword v1, v118, s[10:11] offset:11008
        v_fma_f32 v119, v119, v215, v15
        global_store_dword v1, v119, s[10:11] offset:11136
        v_fma_f32 v120, v120, v216, v16
        global_store_dword v1, v120, s[10:11] offset:11264
        v_fma_f32 v121, v121, v217, v17
        global_store_dword v1, v121, s[10:11] offset:11392
        v_fma_f32 v122, v122, v218, v18
        global_store_dword v1, v122, s[10:11] offset:11520
        v_fma_f32 v123, v123, v219, v19
        global_store_dword v1, v123, s[10:11] offset:11648
        v_fma_f32 v124, v124, v220, v20
        global_store_dword v1, v124, s[10:11] offset:11776
        v_fma_f32 v125, v125, v221, v21
        global_store_dword v1, v125, s[10:11] offset:11904
        v_fma_f32 v126, v126, v222, v22
        global_store_dword v1, v126, s[10:11] offset:12032
        v_fma_f32 v127, v127, v223, v23
        global_store_dword v1, v127, s[10:11] offset:12160
        s_endpgm
