// =============================================================================
// File: nano_rows_visit_gfx1201_v1.s
// Description: The update of Nano's three residual streams and one or two normalized reads, eight rows a wave.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_rows_visit_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_load_dwordx4 s[20:23], s[0:1], 0x40
        v_and_b32 v0, 31, v0
        s_mov_b32 s42, ttmp9
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[14:15], 0x0
        s_load_dwordx2 s[40:41], s[14:15], 0x40
        s_lshl_b32 s43, s42, 3
        v_lshrrev_b32 v5, 2, v0
        v_or_b32 v5, s43, v5
        v_cmpx_gt_u32 s22, v5
        v_and_b32 v3, 3, v0
        v_lshlrev_b32 v3, 4, v3
        v_mul_u32_u24 v1, 36864, v5
        v_add_nc_u32 v1, v1, v3
        v_mul_u32_u24 v2, 12288, v5
        v_add_nc_u32 v2, v2, v3
        v_lshlrev_b32 v4, 2, v5
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        s_mov_b64 s[48:49], s[10:11]
        s_mov_b64 s[50:51], s[12:13]
        s_wait_kmcnt 0x0
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc0 .Lboth
        global_load_dwordx4 v[80:83], v1, s[4:5] offset:0
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:64
        global_load_dwordx4 v[112:115], v1, s[4:5] offset:128
        global_load_dwordx4 v[84:87], v1, s[4:5] offset:192
        global_load_dwordx4 v[100:103], v1, s[4:5] offset:256
        global_load_dwordx4 v[116:119], v1, s[4:5] offset:320
        global_load_dwordx4 v[88:91], v1, s[4:5] offset:384
        global_load_dwordx4 v[104:107], v1, s[4:5] offset:448
        global_load_dwordx4 v[120:123], v1, s[4:5] offset:512
        global_load_dwordx4 v[92:95], v1, s[4:5] offset:576
        global_load_dwordx4 v[108:111], v1, s[4:5] offset:640
        global_load_dwordx4 v[124:127], v1, s[4:5] offset:704
        global_load_dwordx4 v[128:131], v2, s[6:7] offset:0
        global_load_dwordx4 v[132:135], v2, s[6:7] offset:64
        global_load_dwordx4 v[136:139], v2, s[6:7] offset:128
        global_load_dwordx4 v[140:143], v2, s[6:7] offset:192
        s_mov_b32 s47, 24
.Lwalk_one:
        global_load_dwordx4 v[160:163], v1, s[4:5] offset:768
        global_load_dwordx4 v[176:179], v1, s[4:5] offset:832
        global_load_dwordx4 v[192:195], v1, s[4:5] offset:896
        global_load_dwordx4 v[164:167], v1, s[4:5] offset:960
        global_load_dwordx4 v[180:183], v1, s[4:5] offset:1024
        global_load_dwordx4 v[196:199], v1, s[4:5] offset:1088
        global_load_dwordx4 v[168:171], v1, s[4:5] offset:1152
        global_load_dwordx4 v[184:187], v1, s[4:5] offset:1216
        global_load_dwordx4 v[200:203], v1, s[4:5] offset:1280
        global_load_dwordx4 v[172:175], v1, s[4:5] offset:1344
        global_load_dwordx4 v[188:191], v1, s[4:5] offset:1408
        global_load_dwordx4 v[204:207], v1, s[4:5] offset:1472
        global_load_dwordx4 v[208:211], v2, s[6:7] offset:256
        global_load_dwordx4 v[212:215], v2, s[6:7] offset:320
        global_load_dwordx4 v[216:219], v2, s[6:7] offset:384
        global_load_dwordx4 v[220:223], v2, s[6:7] offset:448
        s_wait_loadcnt 0x10
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_one0
        v_mov_b32 v16, v128
        v_mov_b32 v17, v129
        v_mov_b32 v18, v130
        v_mov_b32 v19, v131
        v_mov_b32 v20, v132
        v_mov_b32 v21, v133
        v_mov_b32 v22, v134
        v_mov_b32 v23, v135
        v_mov_b32 v24, v136
        v_mov_b32 v25, v137
        v_mov_b32 v26, v138
        v_mov_b32 v27, v139
        v_mov_b32 v28, v140
        v_mov_b32 v29, v141
        v_mov_b32 v30, v142
        v_mov_b32 v31, v143
        v_mov_b32 v32, v128
        v_mov_b32 v33, v129
        v_mov_b32 v34, v130
        v_mov_b32 v35, v131
        v_mov_b32 v36, v132
        v_mov_b32 v37, v133
        v_mov_b32 v38, v134
        v_mov_b32 v39, v135
        v_mov_b32 v40, v136
        v_mov_b32 v41, v137
        v_mov_b32 v42, v138
        v_mov_b32 v43, v139
        v_mov_b32 v44, v140
        v_mov_b32 v45, v141
        v_mov_b32 v46, v142
        v_mov_b32 v47, v143
        v_mov_b32 v48, v128
        v_mov_b32 v49, v129
        v_mov_b32 v50, v130
        v_mov_b32 v51, v131
        v_mov_b32 v52, v132
        v_mov_b32 v53, v133
        v_mov_b32 v54, v134
        v_mov_b32 v55, v135
        v_mov_b32 v56, v136
        v_mov_b32 v57, v137
        v_mov_b32 v58, v138
        v_mov_b32 v59, v139
        v_mov_b32 v60, v140
        v_mov_b32 v61, v141
        v_mov_b32 v62, v142
        v_mov_b32 v63, v143
        s_branch .Lmixed_one0
.Lmix_one0:
        v_mul_f32 v16, s24, v80
        v_mul_f32 v17, s24, v81
        v_mul_f32 v18, s24, v82
        v_mul_f32 v19, s24, v83
        v_mul_f32 v20, s24, v84
        v_mul_f32 v21, s24, v85
        v_mul_f32 v22, s24, v86
        v_mul_f32 v23, s24, v87
        v_mul_f32 v24, s24, v88
        v_mul_f32 v25, s24, v89
        v_mul_f32 v26, s24, v90
        v_mul_f32 v27, s24, v91
        v_mul_f32 v28, s24, v92
        v_mul_f32 v29, s24, v93
        v_mul_f32 v30, s24, v94
        v_mul_f32 v31, s24, v95
        v_mul_f32 v64, s25, v96
        v_mul_f32 v65, s25, v97
        v_mul_f32 v66, s25, v98
        v_mul_f32 v67, s25, v99
        v_mul_f32 v68, s25, v100
        v_mul_f32 v69, s25, v101
        v_mul_f32 v70, s25, v102
        v_mul_f32 v71, s25, v103
        v_mul_f32 v72, s25, v104
        v_mul_f32 v73, s25, v105
        v_mul_f32 v74, s25, v106
        v_mul_f32 v75, s25, v107
        v_mul_f32 v76, s25, v108
        v_mul_f32 v77, s25, v109
        v_mul_f32 v78, s25, v110
        v_mul_f32 v79, s25, v111
        v_add_f32 v16, v16, v64
        v_add_f32 v17, v17, v65
        v_add_f32 v18, v18, v66
        v_add_f32 v19, v19, v67
        v_add_f32 v20, v20, v68
        v_add_f32 v21, v21, v69
        v_add_f32 v22, v22, v70
        v_add_f32 v23, v23, v71
        v_add_f32 v24, v24, v72
        v_add_f32 v25, v25, v73
        v_add_f32 v26, v26, v74
        v_add_f32 v27, v27, v75
        v_add_f32 v28, v28, v76
        v_add_f32 v29, v29, v77
        v_add_f32 v30, v30, v78
        v_add_f32 v31, v31, v79
        v_mul_f32 v64, s26, v112
        v_mul_f32 v65, s26, v113
        v_mul_f32 v66, s26, v114
        v_mul_f32 v67, s26, v115
        v_mul_f32 v68, s26, v116
        v_mul_f32 v69, s26, v117
        v_mul_f32 v70, s26, v118
        v_mul_f32 v71, s26, v119
        v_mul_f32 v72, s26, v120
        v_mul_f32 v73, s26, v121
        v_mul_f32 v74, s26, v122
        v_mul_f32 v75, s26, v123
        v_mul_f32 v76, s26, v124
        v_mul_f32 v77, s26, v125
        v_mul_f32 v78, s26, v126
        v_mul_f32 v79, s26, v127
        v_add_f32 v16, v16, v64
        v_add_f32 v17, v17, v65
        v_add_f32 v18, v18, v66
        v_add_f32 v19, v19, v67
        v_add_f32 v20, v20, v68
        v_add_f32 v21, v21, v69
        v_add_f32 v22, v22, v70
        v_add_f32 v23, v23, v71
        v_add_f32 v24, v24, v72
        v_add_f32 v25, v25, v73
        v_add_f32 v26, v26, v74
        v_add_f32 v27, v27, v75
        v_add_f32 v28, v28, v76
        v_add_f32 v29, v29, v77
        v_add_f32 v30, v30, v78
        v_add_f32 v31, v31, v79
        v_mul_f32 v64, s33, v128
        v_mul_f32 v65, s33, v129
        v_mul_f32 v66, s33, v130
        v_mul_f32 v67, s33, v131
        v_mul_f32 v68, s33, v132
        v_mul_f32 v69, s33, v133
        v_mul_f32 v70, s33, v134
        v_mul_f32 v71, s33, v135
        v_mul_f32 v72, s33, v136
        v_mul_f32 v73, s33, v137
        v_mul_f32 v74, s33, v138
        v_mul_f32 v75, s33, v139
        v_mul_f32 v76, s33, v140
        v_mul_f32 v77, s33, v141
        v_mul_f32 v78, s33, v142
        v_mul_f32 v79, s33, v143
        v_add_f32 v16, v16, v64
        v_add_f32 v17, v17, v65
        v_add_f32 v18, v18, v66
        v_add_f32 v19, v19, v67
        v_add_f32 v20, v20, v68
        v_add_f32 v21, v21, v69
        v_add_f32 v22, v22, v70
        v_add_f32 v23, v23, v71
        v_add_f32 v24, v24, v72
        v_add_f32 v25, v25, v73
        v_add_f32 v26, v26, v74
        v_add_f32 v27, v27, v75
        v_add_f32 v28, v28, v76
        v_add_f32 v29, v29, v77
        v_add_f32 v30, v30, v78
        v_add_f32 v31, v31, v79
        v_mul_f32 v32, s27, v80
        v_mul_f32 v33, s27, v81
        v_mul_f32 v34, s27, v82
        v_mul_f32 v35, s27, v83
        v_mul_f32 v36, s27, v84
        v_mul_f32 v37, s27, v85
        v_mul_f32 v38, s27, v86
        v_mul_f32 v39, s27, v87
        v_mul_f32 v40, s27, v88
        v_mul_f32 v41, s27, v89
        v_mul_f32 v42, s27, v90
        v_mul_f32 v43, s27, v91
        v_mul_f32 v44, s27, v92
        v_mul_f32 v45, s27, v93
        v_mul_f32 v46, s27, v94
        v_mul_f32 v47, s27, v95
        v_mul_f32 v64, s28, v96
        v_mul_f32 v65, s28, v97
        v_mul_f32 v66, s28, v98
        v_mul_f32 v67, s28, v99
        v_mul_f32 v68, s28, v100
        v_mul_f32 v69, s28, v101
        v_mul_f32 v70, s28, v102
        v_mul_f32 v71, s28, v103
        v_mul_f32 v72, s28, v104
        v_mul_f32 v73, s28, v105
        v_mul_f32 v74, s28, v106
        v_mul_f32 v75, s28, v107
        v_mul_f32 v76, s28, v108
        v_mul_f32 v77, s28, v109
        v_mul_f32 v78, s28, v110
        v_mul_f32 v79, s28, v111
        v_add_f32 v32, v32, v64
        v_add_f32 v33, v33, v65
        v_add_f32 v34, v34, v66
        v_add_f32 v35, v35, v67
        v_add_f32 v36, v36, v68
        v_add_f32 v37, v37, v69
        v_add_f32 v38, v38, v70
        v_add_f32 v39, v39, v71
        v_add_f32 v40, v40, v72
        v_add_f32 v41, v41, v73
        v_add_f32 v42, v42, v74
        v_add_f32 v43, v43, v75
        v_add_f32 v44, v44, v76
        v_add_f32 v45, v45, v77
        v_add_f32 v46, v46, v78
        v_add_f32 v47, v47, v79
        v_mul_f32 v64, s29, v112
        v_mul_f32 v65, s29, v113
        v_mul_f32 v66, s29, v114
        v_mul_f32 v67, s29, v115
        v_mul_f32 v68, s29, v116
        v_mul_f32 v69, s29, v117
        v_mul_f32 v70, s29, v118
        v_mul_f32 v71, s29, v119
        v_mul_f32 v72, s29, v120
        v_mul_f32 v73, s29, v121
        v_mul_f32 v74, s29, v122
        v_mul_f32 v75, s29, v123
        v_mul_f32 v76, s29, v124
        v_mul_f32 v77, s29, v125
        v_mul_f32 v78, s29, v126
        v_mul_f32 v79, s29, v127
        v_add_f32 v32, v32, v64
        v_add_f32 v33, v33, v65
        v_add_f32 v34, v34, v66
        v_add_f32 v35, v35, v67
        v_add_f32 v36, v36, v68
        v_add_f32 v37, v37, v69
        v_add_f32 v38, v38, v70
        v_add_f32 v39, v39, v71
        v_add_f32 v40, v40, v72
        v_add_f32 v41, v41, v73
        v_add_f32 v42, v42, v74
        v_add_f32 v43, v43, v75
        v_add_f32 v44, v44, v76
        v_add_f32 v45, v45, v77
        v_add_f32 v46, v46, v78
        v_add_f32 v47, v47, v79
        v_mul_f32 v64, s34, v128
        v_mul_f32 v65, s34, v129
        v_mul_f32 v66, s34, v130
        v_mul_f32 v67, s34, v131
        v_mul_f32 v68, s34, v132
        v_mul_f32 v69, s34, v133
        v_mul_f32 v70, s34, v134
        v_mul_f32 v71, s34, v135
        v_mul_f32 v72, s34, v136
        v_mul_f32 v73, s34, v137
        v_mul_f32 v74, s34, v138
        v_mul_f32 v75, s34, v139
        v_mul_f32 v76, s34, v140
        v_mul_f32 v77, s34, v141
        v_mul_f32 v78, s34, v142
        v_mul_f32 v79, s34, v143
        v_add_f32 v32, v32, v64
        v_add_f32 v33, v33, v65
        v_add_f32 v34, v34, v66
        v_add_f32 v35, v35, v67
        v_add_f32 v36, v36, v68
        v_add_f32 v37, v37, v69
        v_add_f32 v38, v38, v70
        v_add_f32 v39, v39, v71
        v_add_f32 v40, v40, v72
        v_add_f32 v41, v41, v73
        v_add_f32 v42, v42, v74
        v_add_f32 v43, v43, v75
        v_add_f32 v44, v44, v76
        v_add_f32 v45, v45, v77
        v_add_f32 v46, v46, v78
        v_add_f32 v47, v47, v79
        v_mul_f32 v48, s30, v80
        v_mul_f32 v49, s30, v81
        v_mul_f32 v50, s30, v82
        v_mul_f32 v51, s30, v83
        v_mul_f32 v52, s30, v84
        v_mul_f32 v53, s30, v85
        v_mul_f32 v54, s30, v86
        v_mul_f32 v55, s30, v87
        v_mul_f32 v56, s30, v88
        v_mul_f32 v57, s30, v89
        v_mul_f32 v58, s30, v90
        v_mul_f32 v59, s30, v91
        v_mul_f32 v60, s30, v92
        v_mul_f32 v61, s30, v93
        v_mul_f32 v62, s30, v94
        v_mul_f32 v63, s30, v95
        v_mul_f32 v64, s31, v96
        v_mul_f32 v65, s31, v97
        v_mul_f32 v66, s31, v98
        v_mul_f32 v67, s31, v99
        v_mul_f32 v68, s31, v100
        v_mul_f32 v69, s31, v101
        v_mul_f32 v70, s31, v102
        v_mul_f32 v71, s31, v103
        v_mul_f32 v72, s31, v104
        v_mul_f32 v73, s31, v105
        v_mul_f32 v74, s31, v106
        v_mul_f32 v75, s31, v107
        v_mul_f32 v76, s31, v108
        v_mul_f32 v77, s31, v109
        v_mul_f32 v78, s31, v110
        v_mul_f32 v79, s31, v111
        v_add_f32 v48, v48, v64
        v_add_f32 v49, v49, v65
        v_add_f32 v50, v50, v66
        v_add_f32 v51, v51, v67
        v_add_f32 v52, v52, v68
        v_add_f32 v53, v53, v69
        v_add_f32 v54, v54, v70
        v_add_f32 v55, v55, v71
        v_add_f32 v56, v56, v72
        v_add_f32 v57, v57, v73
        v_add_f32 v58, v58, v74
        v_add_f32 v59, v59, v75
        v_add_f32 v60, v60, v76
        v_add_f32 v61, v61, v77
        v_add_f32 v62, v62, v78
        v_add_f32 v63, v63, v79
        v_mul_f32 v64, s32, v112
        v_mul_f32 v65, s32, v113
        v_mul_f32 v66, s32, v114
        v_mul_f32 v67, s32, v115
        v_mul_f32 v68, s32, v116
        v_mul_f32 v69, s32, v117
        v_mul_f32 v70, s32, v118
        v_mul_f32 v71, s32, v119
        v_mul_f32 v72, s32, v120
        v_mul_f32 v73, s32, v121
        v_mul_f32 v74, s32, v122
        v_mul_f32 v75, s32, v123
        v_mul_f32 v76, s32, v124
        v_mul_f32 v77, s32, v125
        v_mul_f32 v78, s32, v126
        v_mul_f32 v79, s32, v127
        v_add_f32 v48, v48, v64
        v_add_f32 v49, v49, v65
        v_add_f32 v50, v50, v66
        v_add_f32 v51, v51, v67
        v_add_f32 v52, v52, v68
        v_add_f32 v53, v53, v69
        v_add_f32 v54, v54, v70
        v_add_f32 v55, v55, v71
        v_add_f32 v56, v56, v72
        v_add_f32 v57, v57, v73
        v_add_f32 v58, v58, v74
        v_add_f32 v59, v59, v75
        v_add_f32 v60, v60, v76
        v_add_f32 v61, v61, v77
        v_add_f32 v62, v62, v78
        v_add_f32 v63, v63, v79
        v_mul_f32 v64, s35, v128
        v_mul_f32 v65, s35, v129
        v_mul_f32 v66, s35, v130
        v_mul_f32 v67, s35, v131
        v_mul_f32 v68, s35, v132
        v_mul_f32 v69, s35, v133
        v_mul_f32 v70, s35, v134
        v_mul_f32 v71, s35, v135
        v_mul_f32 v72, s35, v136
        v_mul_f32 v73, s35, v137
        v_mul_f32 v74, s35, v138
        v_mul_f32 v75, s35, v139
        v_mul_f32 v76, s35, v140
        v_mul_f32 v77, s35, v141
        v_mul_f32 v78, s35, v142
        v_mul_f32 v79, s35, v143
        v_add_f32 v48, v48, v64
        v_add_f32 v49, v49, v65
        v_add_f32 v50, v50, v66
        v_add_f32 v51, v51, v67
        v_add_f32 v52, v52, v68
        v_add_f32 v53, v53, v69
        v_add_f32 v54, v54, v70
        v_add_f32 v55, v55, v71
        v_add_f32 v56, v56, v72
        v_add_f32 v57, v57, v73
        v_add_f32 v58, v58, v74
        v_add_f32 v59, v59, v75
        v_add_f32 v60, v60, v76
        v_add_f32 v61, v61, v77
        v_add_f32 v62, v62, v78
        v_add_f32 v63, v63, v79
.Lmixed_one0:
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:0
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:64
        global_store_dwordx4 v1, v[48:51], s[4:5] offset:128
        global_store_dwordx4 v1, v[20:23], s[4:5] offset:192
        global_store_dwordx4 v1, v[36:39], s[4:5] offset:256
        global_store_dwordx4 v1, v[52:55], s[4:5] offset:320
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:384
        global_store_dwordx4 v1, v[40:43], s[4:5] offset:448
        global_store_dwordx4 v1, v[56:59], s[4:5] offset:512
        global_store_dwordx4 v1, v[28:31], s[4:5] offset:576
        global_store_dwordx4 v1, v[44:47], s[4:5] offset:640
        global_store_dwordx4 v1, v[60:63], s[4:5] offset:704
        v_mul_f32 v64, s36, v16
        v_mul_f32 v65, s36, v17
        v_mul_f32 v66, s36, v18
        v_mul_f32 v67, s36, v19
        v_mul_f32 v68, s36, v20
        v_mul_f32 v69, s36, v21
        v_mul_f32 v70, s36, v22
        v_mul_f32 v71, s36, v23
        v_mul_f32 v72, s36, v24
        v_mul_f32 v73, s36, v25
        v_mul_f32 v74, s36, v26
        v_mul_f32 v75, s36, v27
        v_mul_f32 v76, s36, v28
        v_mul_f32 v77, s36, v29
        v_mul_f32 v78, s36, v30
        v_mul_f32 v79, s36, v31
        v_mul_f32 v80, s37, v32
        v_mul_f32 v81, s37, v33
        v_mul_f32 v82, s37, v34
        v_mul_f32 v83, s37, v35
        v_mul_f32 v84, s37, v36
        v_mul_f32 v85, s37, v37
        v_mul_f32 v86, s37, v38
        v_mul_f32 v87, s37, v39
        v_mul_f32 v88, s37, v40
        v_mul_f32 v89, s37, v41
        v_mul_f32 v90, s37, v42
        v_mul_f32 v91, s37, v43
        v_mul_f32 v92, s37, v44
        v_mul_f32 v93, s37, v45
        v_mul_f32 v94, s37, v46
        v_mul_f32 v95, s37, v47
        v_add_f32 v64, v64, v80
        v_add_f32 v65, v65, v81
        v_add_f32 v66, v66, v82
        v_add_f32 v67, v67, v83
        v_add_f32 v68, v68, v84
        v_add_f32 v69, v69, v85
        v_add_f32 v70, v70, v86
        v_add_f32 v71, v71, v87
        v_add_f32 v72, v72, v88
        v_add_f32 v73, v73, v89
        v_add_f32 v74, v74, v90
        v_add_f32 v75, v75, v91
        v_add_f32 v76, v76, v92
        v_add_f32 v77, v77, v93
        v_add_f32 v78, v78, v94
        v_add_f32 v79, v79, v95
        v_mul_f32 v80, s38, v48
        v_mul_f32 v81, s38, v49
        v_mul_f32 v82, s38, v50
        v_mul_f32 v83, s38, v51
        v_mul_f32 v84, s38, v52
        v_mul_f32 v85, s38, v53
        v_mul_f32 v86, s38, v54
        v_mul_f32 v87, s38, v55
        v_mul_f32 v88, s38, v56
        v_mul_f32 v89, s38, v57
        v_mul_f32 v90, s38, v58
        v_mul_f32 v91, s38, v59
        v_mul_f32 v92, s38, v60
        v_mul_f32 v93, s38, v61
        v_mul_f32 v94, s38, v62
        v_mul_f32 v95, s38, v63
        v_add_f32 v64, v64, v80
        v_add_f32 v65, v65, v81
        v_add_f32 v66, v66, v82
        v_add_f32 v67, v67, v83
        v_add_f32 v68, v68, v84
        v_add_f32 v69, v69, v85
        v_add_f32 v70, v70, v86
        v_add_f32 v71, v71, v87
        v_add_f32 v72, v72, v88
        v_add_f32 v73, v73, v89
        v_add_f32 v74, v74, v90
        v_add_f32 v75, v75, v91
        v_add_f32 v76, v76, v92
        v_add_f32 v77, v77, v93
        v_add_f32 v78, v78, v94
        v_add_f32 v79, v79, v95
        v_mul_f32 v80, v64, v64
        v_mul_f32 v81, v65, v65
        v_mul_f32 v82, v66, v66
        v_mul_f32 v83, v67, v67
        v_mul_f32 v84, v68, v68
        v_mul_f32 v85, v69, v69
        v_mul_f32 v86, v70, v70
        v_mul_f32 v87, v71, v71
        v_mul_f32 v88, v72, v72
        v_mul_f32 v89, v73, v73
        v_mul_f32 v90, v74, v74
        v_mul_f32 v91, v75, v75
        v_mul_f32 v92, v76, v76
        v_mul_f32 v93, v77, v77
        v_mul_f32 v94, v78, v78
        v_mul_f32 v95, v79, v79
        global_store_dwordx4 v2, v[64:67], s[10:11] offset:0
        global_store_dwordx4 v2, v[68:71], s[10:11] offset:64
        global_store_dwordx4 v2, v[72:75], s[10:11] offset:128
        global_store_dwordx4 v2, v[76:79], s[10:11] offset:192
        v_add_f32_dpp v14, v14, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v81
        v_add_f32 v14, v14, v82
        v_add_f32 v14, v14, v83
        v_add_f32_dpp v14, v14, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v81
        v_add_f32 v14, v14, v82
        v_add_f32 v14, v14, v83
        v_add_f32_dpp v14, v14, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v81
        v_add_f32 v14, v14, v82
        v_add_f32 v14, v14, v83
        v_add_f32_dpp v14, v14, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v81
        v_add_f32 v14, v14, v82
        v_add_f32 v14, v14, v83
        v_add_f32_dpp v14, v14, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v85
        v_add_f32 v14, v14, v86
        v_add_f32 v14, v14, v87
        v_add_f32_dpp v14, v14, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v85
        v_add_f32 v14, v14, v86
        v_add_f32 v14, v14, v87
        v_add_f32_dpp v14, v14, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v85
        v_add_f32 v14, v14, v86
        v_add_f32 v14, v14, v87
        v_add_f32_dpp v14, v14, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v85
        v_add_f32 v14, v14, v86
        v_add_f32 v14, v14, v87
        v_add_f32_dpp v14, v14, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v89
        v_add_f32 v14, v14, v90
        v_add_f32 v14, v14, v91
        v_add_f32_dpp v14, v14, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v89
        v_add_f32 v14, v14, v90
        v_add_f32 v14, v14, v91
        v_add_f32_dpp v14, v14, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v89
        v_add_f32 v14, v14, v90
        v_add_f32 v14, v14, v91
        v_add_f32_dpp v14, v14, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v89
        v_add_f32 v14, v14, v90
        v_add_f32 v14, v14, v91
        v_add_f32_dpp v14, v14, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v93
        v_add_f32 v14, v14, v94
        v_add_f32 v14, v14, v95
        v_add_f32_dpp v14, v14, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v93
        v_add_f32 v14, v14, v94
        v_add_f32 v14, v14, v95
        v_add_f32_dpp v14, v14, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v93
        v_add_f32 v14, v14, v94
        v_add_f32 v14, v14, v95
        v_add_f32_dpp v14, v14, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v93
        v_add_f32 v14, v14, v94
        v_add_f32 v14, v14, v95
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lnext_one0
        v_mul_f32 v64, s39, v16
        v_mul_f32 v65, s39, v17
        v_mul_f32 v66, s39, v18
        v_mul_f32 v67, s39, v19
        v_mul_f32 v68, s39, v20
        v_mul_f32 v69, s39, v21
        v_mul_f32 v70, s39, v22
        v_mul_f32 v71, s39, v23
        v_mul_f32 v72, s39, v24
        v_mul_f32 v73, s39, v25
        v_mul_f32 v74, s39, v26
        v_mul_f32 v75, s39, v27
        v_mul_f32 v76, s39, v28
        v_mul_f32 v77, s39, v29
        v_mul_f32 v78, s39, v30
        v_mul_f32 v79, s39, v31
        v_mul_f32 v80, s40, v32
        v_mul_f32 v81, s40, v33
        v_mul_f32 v82, s40, v34
        v_mul_f32 v83, s40, v35
        v_mul_f32 v84, s40, v36
        v_mul_f32 v85, s40, v37
        v_mul_f32 v86, s40, v38
        v_mul_f32 v87, s40, v39
        v_mul_f32 v88, s40, v40
        v_mul_f32 v89, s40, v41
        v_mul_f32 v90, s40, v42
        v_mul_f32 v91, s40, v43
        v_mul_f32 v92, s40, v44
        v_mul_f32 v93, s40, v45
        v_mul_f32 v94, s40, v46
        v_mul_f32 v95, s40, v47
        v_add_f32 v64, v64, v80
        v_add_f32 v65, v65, v81
        v_add_f32 v66, v66, v82
        v_add_f32 v67, v67, v83
        v_add_f32 v68, v68, v84
        v_add_f32 v69, v69, v85
        v_add_f32 v70, v70, v86
        v_add_f32 v71, v71, v87
        v_add_f32 v72, v72, v88
        v_add_f32 v73, v73, v89
        v_add_f32 v74, v74, v90
        v_add_f32 v75, v75, v91
        v_add_f32 v76, v76, v92
        v_add_f32 v77, v77, v93
        v_add_f32 v78, v78, v94
        v_add_f32 v79, v79, v95
        v_mul_f32 v80, s41, v48
        v_mul_f32 v81, s41, v49
        v_mul_f32 v82, s41, v50
        v_mul_f32 v83, s41, v51
        v_mul_f32 v84, s41, v52
        v_mul_f32 v85, s41, v53
        v_mul_f32 v86, s41, v54
        v_mul_f32 v87, s41, v55
        v_mul_f32 v88, s41, v56
        v_mul_f32 v89, s41, v57
        v_mul_f32 v90, s41, v58
        v_mul_f32 v91, s41, v59
        v_mul_f32 v92, s41, v60
        v_mul_f32 v93, s41, v61
        v_mul_f32 v94, s41, v62
        v_mul_f32 v95, s41, v63
        v_add_f32 v64, v64, v80
        v_add_f32 v65, v65, v81
        v_add_f32 v66, v66, v82
        v_add_f32 v67, v67, v83
        v_add_f32 v68, v68, v84
        v_add_f32 v69, v69, v85
        v_add_f32 v70, v70, v86
        v_add_f32 v71, v71, v87
        v_add_f32 v72, v72, v88
        v_add_f32 v73, v73, v89
        v_add_f32 v74, v74, v90
        v_add_f32 v75, v75, v91
        v_add_f32 v76, v76, v92
        v_add_f32 v77, v77, v93
        v_add_f32 v78, v78, v94
        v_add_f32 v79, v79, v95
        v_mul_f32 v80, v64, v64
        v_mul_f32 v81, v65, v65
        v_mul_f32 v82, v66, v66
        v_mul_f32 v83, v67, v67
        v_mul_f32 v84, v68, v68
        v_mul_f32 v85, v69, v69
        v_mul_f32 v86, v70, v70
        v_mul_f32 v87, v71, v71
        v_mul_f32 v88, v72, v72
        v_mul_f32 v89, v73, v73
        v_mul_f32 v90, v74, v74
        v_mul_f32 v91, v75, v75
        v_mul_f32 v92, v76, v76
        v_mul_f32 v93, v77, v77
        v_mul_f32 v94, v78, v78
        v_mul_f32 v95, v79, v79
        global_store_dwordx4 v2, v[64:67], s[12:13] offset:0
        global_store_dwordx4 v2, v[68:71], s[12:13] offset:64
        global_store_dwordx4 v2, v[72:75], s[12:13] offset:128
        global_store_dwordx4 v2, v[76:79], s[12:13] offset:192
        v_add_f32_dpp v15, v15, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v81
        v_add_f32 v15, v15, v82
        v_add_f32 v15, v15, v83
        v_add_f32_dpp v15, v15, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v81
        v_add_f32 v15, v15, v82
        v_add_f32 v15, v15, v83
        v_add_f32_dpp v15, v15, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v81
        v_add_f32 v15, v15, v82
        v_add_f32 v15, v15, v83
        v_add_f32_dpp v15, v15, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v81
        v_add_f32 v15, v15, v82
        v_add_f32 v15, v15, v83
        v_add_f32_dpp v15, v15, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v85
        v_add_f32 v15, v15, v86
        v_add_f32 v15, v15, v87
        v_add_f32_dpp v15, v15, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v85
        v_add_f32 v15, v15, v86
        v_add_f32 v15, v15, v87
        v_add_f32_dpp v15, v15, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v85
        v_add_f32 v15, v15, v86
        v_add_f32 v15, v15, v87
        v_add_f32_dpp v15, v15, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v85
        v_add_f32 v15, v15, v86
        v_add_f32 v15, v15, v87
        v_add_f32_dpp v15, v15, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v89
        v_add_f32 v15, v15, v90
        v_add_f32 v15, v15, v91
        v_add_f32_dpp v15, v15, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v89
        v_add_f32 v15, v15, v90
        v_add_f32 v15, v15, v91
        v_add_f32_dpp v15, v15, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v89
        v_add_f32 v15, v15, v90
        v_add_f32 v15, v15, v91
        v_add_f32_dpp v15, v15, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v89
        v_add_f32 v15, v15, v90
        v_add_f32 v15, v15, v91
        v_add_f32_dpp v15, v15, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v93
        v_add_f32 v15, v15, v94
        v_add_f32 v15, v15, v95
        v_add_f32_dpp v15, v15, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v93
        v_add_f32 v15, v15, v94
        v_add_f32 v15, v15, v95
        v_add_f32_dpp v15, v15, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v93
        v_add_f32 v15, v15, v94
        v_add_f32 v15, v15, v95
        v_add_f32_dpp v15, v15, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v93
        v_add_f32 v15, v15, v94
        v_add_f32 v15, v15, v95
.Lnext_one0:
        global_load_dwordx4 v[80:83], v1, s[4:5] offset:1536
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:1600
        global_load_dwordx4 v[112:115], v1, s[4:5] offset:1664
        global_load_dwordx4 v[84:87], v1, s[4:5] offset:1728
        global_load_dwordx4 v[100:103], v1, s[4:5] offset:1792
        global_load_dwordx4 v[116:119], v1, s[4:5] offset:1856
        global_load_dwordx4 v[88:91], v1, s[4:5] offset:1920
        global_load_dwordx4 v[104:107], v1, s[4:5] offset:1984
        global_load_dwordx4 v[120:123], v1, s[4:5] offset:2048
        global_load_dwordx4 v[92:95], v1, s[4:5] offset:2112
        global_load_dwordx4 v[108:111], v1, s[4:5] offset:2176
        global_load_dwordx4 v[124:127], v1, s[4:5] offset:2240
        global_load_dwordx4 v[128:131], v2, s[6:7] offset:512
        global_load_dwordx4 v[132:135], v2, s[6:7] offset:576
        global_load_dwordx4 v[136:139], v2, s[6:7] offset:640
        global_load_dwordx4 v[140:143], v2, s[6:7] offset:704
        s_wait_loadcnt 0x10
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_one1
        v_mov_b32 v16, v208
        v_mov_b32 v17, v209
        v_mov_b32 v18, v210
        v_mov_b32 v19, v211
        v_mov_b32 v20, v212
        v_mov_b32 v21, v213
        v_mov_b32 v22, v214
        v_mov_b32 v23, v215
        v_mov_b32 v24, v216
        v_mov_b32 v25, v217
        v_mov_b32 v26, v218
        v_mov_b32 v27, v219
        v_mov_b32 v28, v220
        v_mov_b32 v29, v221
        v_mov_b32 v30, v222
        v_mov_b32 v31, v223
        v_mov_b32 v32, v208
        v_mov_b32 v33, v209
        v_mov_b32 v34, v210
        v_mov_b32 v35, v211
        v_mov_b32 v36, v212
        v_mov_b32 v37, v213
        v_mov_b32 v38, v214
        v_mov_b32 v39, v215
        v_mov_b32 v40, v216
        v_mov_b32 v41, v217
        v_mov_b32 v42, v218
        v_mov_b32 v43, v219
        v_mov_b32 v44, v220
        v_mov_b32 v45, v221
        v_mov_b32 v46, v222
        v_mov_b32 v47, v223
        v_mov_b32 v48, v208
        v_mov_b32 v49, v209
        v_mov_b32 v50, v210
        v_mov_b32 v51, v211
        v_mov_b32 v52, v212
        v_mov_b32 v53, v213
        v_mov_b32 v54, v214
        v_mov_b32 v55, v215
        v_mov_b32 v56, v216
        v_mov_b32 v57, v217
        v_mov_b32 v58, v218
        v_mov_b32 v59, v219
        v_mov_b32 v60, v220
        v_mov_b32 v61, v221
        v_mov_b32 v62, v222
        v_mov_b32 v63, v223
        s_branch .Lmixed_one1
.Lmix_one1:
        v_mul_f32 v16, s24, v160
        v_mul_f32 v17, s24, v161
        v_mul_f32 v18, s24, v162
        v_mul_f32 v19, s24, v163
        v_mul_f32 v20, s24, v164
        v_mul_f32 v21, s24, v165
        v_mul_f32 v22, s24, v166
        v_mul_f32 v23, s24, v167
        v_mul_f32 v24, s24, v168
        v_mul_f32 v25, s24, v169
        v_mul_f32 v26, s24, v170
        v_mul_f32 v27, s24, v171
        v_mul_f32 v28, s24, v172
        v_mul_f32 v29, s24, v173
        v_mul_f32 v30, s24, v174
        v_mul_f32 v31, s24, v175
        v_mul_f32 v64, s25, v176
        v_mul_f32 v65, s25, v177
        v_mul_f32 v66, s25, v178
        v_mul_f32 v67, s25, v179
        v_mul_f32 v68, s25, v180
        v_mul_f32 v69, s25, v181
        v_mul_f32 v70, s25, v182
        v_mul_f32 v71, s25, v183
        v_mul_f32 v72, s25, v184
        v_mul_f32 v73, s25, v185
        v_mul_f32 v74, s25, v186
        v_mul_f32 v75, s25, v187
        v_mul_f32 v76, s25, v188
        v_mul_f32 v77, s25, v189
        v_mul_f32 v78, s25, v190
        v_mul_f32 v79, s25, v191
        v_add_f32 v16, v16, v64
        v_add_f32 v17, v17, v65
        v_add_f32 v18, v18, v66
        v_add_f32 v19, v19, v67
        v_add_f32 v20, v20, v68
        v_add_f32 v21, v21, v69
        v_add_f32 v22, v22, v70
        v_add_f32 v23, v23, v71
        v_add_f32 v24, v24, v72
        v_add_f32 v25, v25, v73
        v_add_f32 v26, v26, v74
        v_add_f32 v27, v27, v75
        v_add_f32 v28, v28, v76
        v_add_f32 v29, v29, v77
        v_add_f32 v30, v30, v78
        v_add_f32 v31, v31, v79
        v_mul_f32 v64, s26, v192
        v_mul_f32 v65, s26, v193
        v_mul_f32 v66, s26, v194
        v_mul_f32 v67, s26, v195
        v_mul_f32 v68, s26, v196
        v_mul_f32 v69, s26, v197
        v_mul_f32 v70, s26, v198
        v_mul_f32 v71, s26, v199
        v_mul_f32 v72, s26, v200
        v_mul_f32 v73, s26, v201
        v_mul_f32 v74, s26, v202
        v_mul_f32 v75, s26, v203
        v_mul_f32 v76, s26, v204
        v_mul_f32 v77, s26, v205
        v_mul_f32 v78, s26, v206
        v_mul_f32 v79, s26, v207
        v_add_f32 v16, v16, v64
        v_add_f32 v17, v17, v65
        v_add_f32 v18, v18, v66
        v_add_f32 v19, v19, v67
        v_add_f32 v20, v20, v68
        v_add_f32 v21, v21, v69
        v_add_f32 v22, v22, v70
        v_add_f32 v23, v23, v71
        v_add_f32 v24, v24, v72
        v_add_f32 v25, v25, v73
        v_add_f32 v26, v26, v74
        v_add_f32 v27, v27, v75
        v_add_f32 v28, v28, v76
        v_add_f32 v29, v29, v77
        v_add_f32 v30, v30, v78
        v_add_f32 v31, v31, v79
        v_mul_f32 v64, s33, v208
        v_mul_f32 v65, s33, v209
        v_mul_f32 v66, s33, v210
        v_mul_f32 v67, s33, v211
        v_mul_f32 v68, s33, v212
        v_mul_f32 v69, s33, v213
        v_mul_f32 v70, s33, v214
        v_mul_f32 v71, s33, v215
        v_mul_f32 v72, s33, v216
        v_mul_f32 v73, s33, v217
        v_mul_f32 v74, s33, v218
        v_mul_f32 v75, s33, v219
        v_mul_f32 v76, s33, v220
        v_mul_f32 v77, s33, v221
        v_mul_f32 v78, s33, v222
        v_mul_f32 v79, s33, v223
        v_add_f32 v16, v16, v64
        v_add_f32 v17, v17, v65
        v_add_f32 v18, v18, v66
        v_add_f32 v19, v19, v67
        v_add_f32 v20, v20, v68
        v_add_f32 v21, v21, v69
        v_add_f32 v22, v22, v70
        v_add_f32 v23, v23, v71
        v_add_f32 v24, v24, v72
        v_add_f32 v25, v25, v73
        v_add_f32 v26, v26, v74
        v_add_f32 v27, v27, v75
        v_add_f32 v28, v28, v76
        v_add_f32 v29, v29, v77
        v_add_f32 v30, v30, v78
        v_add_f32 v31, v31, v79
        v_mul_f32 v32, s27, v160
        v_mul_f32 v33, s27, v161
        v_mul_f32 v34, s27, v162
        v_mul_f32 v35, s27, v163
        v_mul_f32 v36, s27, v164
        v_mul_f32 v37, s27, v165
        v_mul_f32 v38, s27, v166
        v_mul_f32 v39, s27, v167
        v_mul_f32 v40, s27, v168
        v_mul_f32 v41, s27, v169
        v_mul_f32 v42, s27, v170
        v_mul_f32 v43, s27, v171
        v_mul_f32 v44, s27, v172
        v_mul_f32 v45, s27, v173
        v_mul_f32 v46, s27, v174
        v_mul_f32 v47, s27, v175
        v_mul_f32 v64, s28, v176
        v_mul_f32 v65, s28, v177
        v_mul_f32 v66, s28, v178
        v_mul_f32 v67, s28, v179
        v_mul_f32 v68, s28, v180
        v_mul_f32 v69, s28, v181
        v_mul_f32 v70, s28, v182
        v_mul_f32 v71, s28, v183
        v_mul_f32 v72, s28, v184
        v_mul_f32 v73, s28, v185
        v_mul_f32 v74, s28, v186
        v_mul_f32 v75, s28, v187
        v_mul_f32 v76, s28, v188
        v_mul_f32 v77, s28, v189
        v_mul_f32 v78, s28, v190
        v_mul_f32 v79, s28, v191
        v_add_f32 v32, v32, v64
        v_add_f32 v33, v33, v65
        v_add_f32 v34, v34, v66
        v_add_f32 v35, v35, v67
        v_add_f32 v36, v36, v68
        v_add_f32 v37, v37, v69
        v_add_f32 v38, v38, v70
        v_add_f32 v39, v39, v71
        v_add_f32 v40, v40, v72
        v_add_f32 v41, v41, v73
        v_add_f32 v42, v42, v74
        v_add_f32 v43, v43, v75
        v_add_f32 v44, v44, v76
        v_add_f32 v45, v45, v77
        v_add_f32 v46, v46, v78
        v_add_f32 v47, v47, v79
        v_mul_f32 v64, s29, v192
        v_mul_f32 v65, s29, v193
        v_mul_f32 v66, s29, v194
        v_mul_f32 v67, s29, v195
        v_mul_f32 v68, s29, v196
        v_mul_f32 v69, s29, v197
        v_mul_f32 v70, s29, v198
        v_mul_f32 v71, s29, v199
        v_mul_f32 v72, s29, v200
        v_mul_f32 v73, s29, v201
        v_mul_f32 v74, s29, v202
        v_mul_f32 v75, s29, v203
        v_mul_f32 v76, s29, v204
        v_mul_f32 v77, s29, v205
        v_mul_f32 v78, s29, v206
        v_mul_f32 v79, s29, v207
        v_add_f32 v32, v32, v64
        v_add_f32 v33, v33, v65
        v_add_f32 v34, v34, v66
        v_add_f32 v35, v35, v67
        v_add_f32 v36, v36, v68
        v_add_f32 v37, v37, v69
        v_add_f32 v38, v38, v70
        v_add_f32 v39, v39, v71
        v_add_f32 v40, v40, v72
        v_add_f32 v41, v41, v73
        v_add_f32 v42, v42, v74
        v_add_f32 v43, v43, v75
        v_add_f32 v44, v44, v76
        v_add_f32 v45, v45, v77
        v_add_f32 v46, v46, v78
        v_add_f32 v47, v47, v79
        v_mul_f32 v64, s34, v208
        v_mul_f32 v65, s34, v209
        v_mul_f32 v66, s34, v210
        v_mul_f32 v67, s34, v211
        v_mul_f32 v68, s34, v212
        v_mul_f32 v69, s34, v213
        v_mul_f32 v70, s34, v214
        v_mul_f32 v71, s34, v215
        v_mul_f32 v72, s34, v216
        v_mul_f32 v73, s34, v217
        v_mul_f32 v74, s34, v218
        v_mul_f32 v75, s34, v219
        v_mul_f32 v76, s34, v220
        v_mul_f32 v77, s34, v221
        v_mul_f32 v78, s34, v222
        v_mul_f32 v79, s34, v223
        v_add_f32 v32, v32, v64
        v_add_f32 v33, v33, v65
        v_add_f32 v34, v34, v66
        v_add_f32 v35, v35, v67
        v_add_f32 v36, v36, v68
        v_add_f32 v37, v37, v69
        v_add_f32 v38, v38, v70
        v_add_f32 v39, v39, v71
        v_add_f32 v40, v40, v72
        v_add_f32 v41, v41, v73
        v_add_f32 v42, v42, v74
        v_add_f32 v43, v43, v75
        v_add_f32 v44, v44, v76
        v_add_f32 v45, v45, v77
        v_add_f32 v46, v46, v78
        v_add_f32 v47, v47, v79
        v_mul_f32 v48, s30, v160
        v_mul_f32 v49, s30, v161
        v_mul_f32 v50, s30, v162
        v_mul_f32 v51, s30, v163
        v_mul_f32 v52, s30, v164
        v_mul_f32 v53, s30, v165
        v_mul_f32 v54, s30, v166
        v_mul_f32 v55, s30, v167
        v_mul_f32 v56, s30, v168
        v_mul_f32 v57, s30, v169
        v_mul_f32 v58, s30, v170
        v_mul_f32 v59, s30, v171
        v_mul_f32 v60, s30, v172
        v_mul_f32 v61, s30, v173
        v_mul_f32 v62, s30, v174
        v_mul_f32 v63, s30, v175
        v_mul_f32 v64, s31, v176
        v_mul_f32 v65, s31, v177
        v_mul_f32 v66, s31, v178
        v_mul_f32 v67, s31, v179
        v_mul_f32 v68, s31, v180
        v_mul_f32 v69, s31, v181
        v_mul_f32 v70, s31, v182
        v_mul_f32 v71, s31, v183
        v_mul_f32 v72, s31, v184
        v_mul_f32 v73, s31, v185
        v_mul_f32 v74, s31, v186
        v_mul_f32 v75, s31, v187
        v_mul_f32 v76, s31, v188
        v_mul_f32 v77, s31, v189
        v_mul_f32 v78, s31, v190
        v_mul_f32 v79, s31, v191
        v_add_f32 v48, v48, v64
        v_add_f32 v49, v49, v65
        v_add_f32 v50, v50, v66
        v_add_f32 v51, v51, v67
        v_add_f32 v52, v52, v68
        v_add_f32 v53, v53, v69
        v_add_f32 v54, v54, v70
        v_add_f32 v55, v55, v71
        v_add_f32 v56, v56, v72
        v_add_f32 v57, v57, v73
        v_add_f32 v58, v58, v74
        v_add_f32 v59, v59, v75
        v_add_f32 v60, v60, v76
        v_add_f32 v61, v61, v77
        v_add_f32 v62, v62, v78
        v_add_f32 v63, v63, v79
        v_mul_f32 v64, s32, v192
        v_mul_f32 v65, s32, v193
        v_mul_f32 v66, s32, v194
        v_mul_f32 v67, s32, v195
        v_mul_f32 v68, s32, v196
        v_mul_f32 v69, s32, v197
        v_mul_f32 v70, s32, v198
        v_mul_f32 v71, s32, v199
        v_mul_f32 v72, s32, v200
        v_mul_f32 v73, s32, v201
        v_mul_f32 v74, s32, v202
        v_mul_f32 v75, s32, v203
        v_mul_f32 v76, s32, v204
        v_mul_f32 v77, s32, v205
        v_mul_f32 v78, s32, v206
        v_mul_f32 v79, s32, v207
        v_add_f32 v48, v48, v64
        v_add_f32 v49, v49, v65
        v_add_f32 v50, v50, v66
        v_add_f32 v51, v51, v67
        v_add_f32 v52, v52, v68
        v_add_f32 v53, v53, v69
        v_add_f32 v54, v54, v70
        v_add_f32 v55, v55, v71
        v_add_f32 v56, v56, v72
        v_add_f32 v57, v57, v73
        v_add_f32 v58, v58, v74
        v_add_f32 v59, v59, v75
        v_add_f32 v60, v60, v76
        v_add_f32 v61, v61, v77
        v_add_f32 v62, v62, v78
        v_add_f32 v63, v63, v79
        v_mul_f32 v64, s35, v208
        v_mul_f32 v65, s35, v209
        v_mul_f32 v66, s35, v210
        v_mul_f32 v67, s35, v211
        v_mul_f32 v68, s35, v212
        v_mul_f32 v69, s35, v213
        v_mul_f32 v70, s35, v214
        v_mul_f32 v71, s35, v215
        v_mul_f32 v72, s35, v216
        v_mul_f32 v73, s35, v217
        v_mul_f32 v74, s35, v218
        v_mul_f32 v75, s35, v219
        v_mul_f32 v76, s35, v220
        v_mul_f32 v77, s35, v221
        v_mul_f32 v78, s35, v222
        v_mul_f32 v79, s35, v223
        v_add_f32 v48, v48, v64
        v_add_f32 v49, v49, v65
        v_add_f32 v50, v50, v66
        v_add_f32 v51, v51, v67
        v_add_f32 v52, v52, v68
        v_add_f32 v53, v53, v69
        v_add_f32 v54, v54, v70
        v_add_f32 v55, v55, v71
        v_add_f32 v56, v56, v72
        v_add_f32 v57, v57, v73
        v_add_f32 v58, v58, v74
        v_add_f32 v59, v59, v75
        v_add_f32 v60, v60, v76
        v_add_f32 v61, v61, v77
        v_add_f32 v62, v62, v78
        v_add_f32 v63, v63, v79
.Lmixed_one1:
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:768
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:832
        global_store_dwordx4 v1, v[48:51], s[4:5] offset:896
        global_store_dwordx4 v1, v[20:23], s[4:5] offset:960
        global_store_dwordx4 v1, v[36:39], s[4:5] offset:1024
        global_store_dwordx4 v1, v[52:55], s[4:5] offset:1088
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:1152
        global_store_dwordx4 v1, v[40:43], s[4:5] offset:1216
        global_store_dwordx4 v1, v[56:59], s[4:5] offset:1280
        global_store_dwordx4 v1, v[28:31], s[4:5] offset:1344
        global_store_dwordx4 v1, v[44:47], s[4:5] offset:1408
        global_store_dwordx4 v1, v[60:63], s[4:5] offset:1472
        v_mul_f32 v64, s36, v16
        v_mul_f32 v65, s36, v17
        v_mul_f32 v66, s36, v18
        v_mul_f32 v67, s36, v19
        v_mul_f32 v68, s36, v20
        v_mul_f32 v69, s36, v21
        v_mul_f32 v70, s36, v22
        v_mul_f32 v71, s36, v23
        v_mul_f32 v72, s36, v24
        v_mul_f32 v73, s36, v25
        v_mul_f32 v74, s36, v26
        v_mul_f32 v75, s36, v27
        v_mul_f32 v76, s36, v28
        v_mul_f32 v77, s36, v29
        v_mul_f32 v78, s36, v30
        v_mul_f32 v79, s36, v31
        v_mul_f32 v160, s37, v32
        v_mul_f32 v161, s37, v33
        v_mul_f32 v162, s37, v34
        v_mul_f32 v163, s37, v35
        v_mul_f32 v164, s37, v36
        v_mul_f32 v165, s37, v37
        v_mul_f32 v166, s37, v38
        v_mul_f32 v167, s37, v39
        v_mul_f32 v168, s37, v40
        v_mul_f32 v169, s37, v41
        v_mul_f32 v170, s37, v42
        v_mul_f32 v171, s37, v43
        v_mul_f32 v172, s37, v44
        v_mul_f32 v173, s37, v45
        v_mul_f32 v174, s37, v46
        v_mul_f32 v175, s37, v47
        v_add_f32 v64, v64, v160
        v_add_f32 v65, v65, v161
        v_add_f32 v66, v66, v162
        v_add_f32 v67, v67, v163
        v_add_f32 v68, v68, v164
        v_add_f32 v69, v69, v165
        v_add_f32 v70, v70, v166
        v_add_f32 v71, v71, v167
        v_add_f32 v72, v72, v168
        v_add_f32 v73, v73, v169
        v_add_f32 v74, v74, v170
        v_add_f32 v75, v75, v171
        v_add_f32 v76, v76, v172
        v_add_f32 v77, v77, v173
        v_add_f32 v78, v78, v174
        v_add_f32 v79, v79, v175
        v_mul_f32 v160, s38, v48
        v_mul_f32 v161, s38, v49
        v_mul_f32 v162, s38, v50
        v_mul_f32 v163, s38, v51
        v_mul_f32 v164, s38, v52
        v_mul_f32 v165, s38, v53
        v_mul_f32 v166, s38, v54
        v_mul_f32 v167, s38, v55
        v_mul_f32 v168, s38, v56
        v_mul_f32 v169, s38, v57
        v_mul_f32 v170, s38, v58
        v_mul_f32 v171, s38, v59
        v_mul_f32 v172, s38, v60
        v_mul_f32 v173, s38, v61
        v_mul_f32 v174, s38, v62
        v_mul_f32 v175, s38, v63
        v_add_f32 v64, v64, v160
        v_add_f32 v65, v65, v161
        v_add_f32 v66, v66, v162
        v_add_f32 v67, v67, v163
        v_add_f32 v68, v68, v164
        v_add_f32 v69, v69, v165
        v_add_f32 v70, v70, v166
        v_add_f32 v71, v71, v167
        v_add_f32 v72, v72, v168
        v_add_f32 v73, v73, v169
        v_add_f32 v74, v74, v170
        v_add_f32 v75, v75, v171
        v_add_f32 v76, v76, v172
        v_add_f32 v77, v77, v173
        v_add_f32 v78, v78, v174
        v_add_f32 v79, v79, v175
        v_mul_f32 v160, v64, v64
        v_mul_f32 v161, v65, v65
        v_mul_f32 v162, v66, v66
        v_mul_f32 v163, v67, v67
        v_mul_f32 v164, v68, v68
        v_mul_f32 v165, v69, v69
        v_mul_f32 v166, v70, v70
        v_mul_f32 v167, v71, v71
        v_mul_f32 v168, v72, v72
        v_mul_f32 v169, v73, v73
        v_mul_f32 v170, v74, v74
        v_mul_f32 v171, v75, v75
        v_mul_f32 v172, v76, v76
        v_mul_f32 v173, v77, v77
        v_mul_f32 v174, v78, v78
        v_mul_f32 v175, v79, v79
        global_store_dwordx4 v2, v[64:67], s[10:11] offset:256
        global_store_dwordx4 v2, v[68:71], s[10:11] offset:320
        global_store_dwordx4 v2, v[72:75], s[10:11] offset:384
        global_store_dwordx4 v2, v[76:79], s[10:11] offset:448
        v_add_f32_dpp v14, v14, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v161
        v_add_f32 v14, v14, v162
        v_add_f32 v14, v14, v163
        v_add_f32_dpp v14, v14, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v161
        v_add_f32 v14, v14, v162
        v_add_f32 v14, v14, v163
        v_add_f32_dpp v14, v14, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v161
        v_add_f32 v14, v14, v162
        v_add_f32 v14, v14, v163
        v_add_f32_dpp v14, v14, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v161
        v_add_f32 v14, v14, v162
        v_add_f32 v14, v14, v163
        v_add_f32_dpp v14, v14, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v165
        v_add_f32 v14, v14, v166
        v_add_f32 v14, v14, v167
        v_add_f32_dpp v14, v14, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v165
        v_add_f32 v14, v14, v166
        v_add_f32 v14, v14, v167
        v_add_f32_dpp v14, v14, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v165
        v_add_f32 v14, v14, v166
        v_add_f32 v14, v14, v167
        v_add_f32_dpp v14, v14, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v165
        v_add_f32 v14, v14, v166
        v_add_f32 v14, v14, v167
        v_add_f32_dpp v14, v14, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v169
        v_add_f32 v14, v14, v170
        v_add_f32 v14, v14, v171
        v_add_f32_dpp v14, v14, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v169
        v_add_f32 v14, v14, v170
        v_add_f32 v14, v14, v171
        v_add_f32_dpp v14, v14, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v169
        v_add_f32 v14, v14, v170
        v_add_f32 v14, v14, v171
        v_add_f32_dpp v14, v14, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v169
        v_add_f32 v14, v14, v170
        v_add_f32 v14, v14, v171
        v_add_f32_dpp v14, v14, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v173
        v_add_f32 v14, v14, v174
        v_add_f32 v14, v14, v175
        v_add_f32_dpp v14, v14, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v173
        v_add_f32 v14, v14, v174
        v_add_f32 v14, v14, v175
        v_add_f32_dpp v14, v14, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v173
        v_add_f32 v14, v14, v174
        v_add_f32 v14, v14, v175
        v_add_f32_dpp v14, v14, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v173
        v_add_f32 v14, v14, v174
        v_add_f32 v14, v14, v175
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lnext_one1
        v_mul_f32 v64, s39, v16
        v_mul_f32 v65, s39, v17
        v_mul_f32 v66, s39, v18
        v_mul_f32 v67, s39, v19
        v_mul_f32 v68, s39, v20
        v_mul_f32 v69, s39, v21
        v_mul_f32 v70, s39, v22
        v_mul_f32 v71, s39, v23
        v_mul_f32 v72, s39, v24
        v_mul_f32 v73, s39, v25
        v_mul_f32 v74, s39, v26
        v_mul_f32 v75, s39, v27
        v_mul_f32 v76, s39, v28
        v_mul_f32 v77, s39, v29
        v_mul_f32 v78, s39, v30
        v_mul_f32 v79, s39, v31
        v_mul_f32 v160, s40, v32
        v_mul_f32 v161, s40, v33
        v_mul_f32 v162, s40, v34
        v_mul_f32 v163, s40, v35
        v_mul_f32 v164, s40, v36
        v_mul_f32 v165, s40, v37
        v_mul_f32 v166, s40, v38
        v_mul_f32 v167, s40, v39
        v_mul_f32 v168, s40, v40
        v_mul_f32 v169, s40, v41
        v_mul_f32 v170, s40, v42
        v_mul_f32 v171, s40, v43
        v_mul_f32 v172, s40, v44
        v_mul_f32 v173, s40, v45
        v_mul_f32 v174, s40, v46
        v_mul_f32 v175, s40, v47
        v_add_f32 v64, v64, v160
        v_add_f32 v65, v65, v161
        v_add_f32 v66, v66, v162
        v_add_f32 v67, v67, v163
        v_add_f32 v68, v68, v164
        v_add_f32 v69, v69, v165
        v_add_f32 v70, v70, v166
        v_add_f32 v71, v71, v167
        v_add_f32 v72, v72, v168
        v_add_f32 v73, v73, v169
        v_add_f32 v74, v74, v170
        v_add_f32 v75, v75, v171
        v_add_f32 v76, v76, v172
        v_add_f32 v77, v77, v173
        v_add_f32 v78, v78, v174
        v_add_f32 v79, v79, v175
        v_mul_f32 v160, s41, v48
        v_mul_f32 v161, s41, v49
        v_mul_f32 v162, s41, v50
        v_mul_f32 v163, s41, v51
        v_mul_f32 v164, s41, v52
        v_mul_f32 v165, s41, v53
        v_mul_f32 v166, s41, v54
        v_mul_f32 v167, s41, v55
        v_mul_f32 v168, s41, v56
        v_mul_f32 v169, s41, v57
        v_mul_f32 v170, s41, v58
        v_mul_f32 v171, s41, v59
        v_mul_f32 v172, s41, v60
        v_mul_f32 v173, s41, v61
        v_mul_f32 v174, s41, v62
        v_mul_f32 v175, s41, v63
        v_add_f32 v64, v64, v160
        v_add_f32 v65, v65, v161
        v_add_f32 v66, v66, v162
        v_add_f32 v67, v67, v163
        v_add_f32 v68, v68, v164
        v_add_f32 v69, v69, v165
        v_add_f32 v70, v70, v166
        v_add_f32 v71, v71, v167
        v_add_f32 v72, v72, v168
        v_add_f32 v73, v73, v169
        v_add_f32 v74, v74, v170
        v_add_f32 v75, v75, v171
        v_add_f32 v76, v76, v172
        v_add_f32 v77, v77, v173
        v_add_f32 v78, v78, v174
        v_add_f32 v79, v79, v175
        v_mul_f32 v160, v64, v64
        v_mul_f32 v161, v65, v65
        v_mul_f32 v162, v66, v66
        v_mul_f32 v163, v67, v67
        v_mul_f32 v164, v68, v68
        v_mul_f32 v165, v69, v69
        v_mul_f32 v166, v70, v70
        v_mul_f32 v167, v71, v71
        v_mul_f32 v168, v72, v72
        v_mul_f32 v169, v73, v73
        v_mul_f32 v170, v74, v74
        v_mul_f32 v171, v75, v75
        v_mul_f32 v172, v76, v76
        v_mul_f32 v173, v77, v77
        v_mul_f32 v174, v78, v78
        v_mul_f32 v175, v79, v79
        global_store_dwordx4 v2, v[64:67], s[12:13] offset:256
        global_store_dwordx4 v2, v[68:71], s[12:13] offset:320
        global_store_dwordx4 v2, v[72:75], s[12:13] offset:384
        global_store_dwordx4 v2, v[76:79], s[12:13] offset:448
        v_add_f32_dpp v15, v15, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v161
        v_add_f32 v15, v15, v162
        v_add_f32 v15, v15, v163
        v_add_f32_dpp v15, v15, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v161
        v_add_f32 v15, v15, v162
        v_add_f32 v15, v15, v163
        v_add_f32_dpp v15, v15, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v161
        v_add_f32 v15, v15, v162
        v_add_f32 v15, v15, v163
        v_add_f32_dpp v15, v15, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v161
        v_add_f32 v15, v15, v162
        v_add_f32 v15, v15, v163
        v_add_f32_dpp v15, v15, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v165
        v_add_f32 v15, v15, v166
        v_add_f32 v15, v15, v167
        v_add_f32_dpp v15, v15, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v165
        v_add_f32 v15, v15, v166
        v_add_f32 v15, v15, v167
        v_add_f32_dpp v15, v15, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v165
        v_add_f32 v15, v15, v166
        v_add_f32 v15, v15, v167
        v_add_f32_dpp v15, v15, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v165
        v_add_f32 v15, v15, v166
        v_add_f32 v15, v15, v167
        v_add_f32_dpp v15, v15, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v169
        v_add_f32 v15, v15, v170
        v_add_f32 v15, v15, v171
        v_add_f32_dpp v15, v15, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v169
        v_add_f32 v15, v15, v170
        v_add_f32 v15, v15, v171
        v_add_f32_dpp v15, v15, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v169
        v_add_f32 v15, v15, v170
        v_add_f32 v15, v15, v171
        v_add_f32_dpp v15, v15, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v169
        v_add_f32 v15, v15, v170
        v_add_f32 v15, v15, v171
        v_add_f32_dpp v15, v15, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v173
        v_add_f32 v15, v15, v174
        v_add_f32 v15, v15, v175
        v_add_f32_dpp v15, v15, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v173
        v_add_f32 v15, v15, v174
        v_add_f32 v15, v15, v175
        v_add_f32_dpp v15, v15, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v173
        v_add_f32 v15, v15, v174
        v_add_f32 v15, v15, v175
        v_add_f32_dpp v15, v15, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v173
        v_add_f32 v15, v15, v174
        v_add_f32 v15, v15, v175
.Lnext_one1:
        s_add_u32 s4, s4, 1536
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u64 s[12:13], 0
        s_cselect_b32 s43, 0, 512
        s_add_u32 s6, s6, 512
        s_addc_u32 s7, s7, 0
        s_add_u32 s8, s8, 512
        s_addc_u32 s9, s9, 0
        s_add_u32 s10, s10, 512
        s_addc_u32 s11, s11, 0
        s_wait_alu 0xfffe
        s_add_u32 s12, s12, s43
        s_addc_u32 s13, s13, 0
        s_sub_u32 s47, s47, 1
        s_cmp_lg_u32 s47, 0
        s_cbranch_scc1 .Lwalk_one
        s_branch .Lread
.Lboth:
        global_load_dwordx4 v[80:83], v1, s[4:5] offset:0
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:64
        global_load_dwordx4 v[112:115], v1, s[4:5] offset:128
        global_load_dwordx4 v[84:87], v1, s[4:5] offset:192
        global_load_dwordx4 v[100:103], v1, s[4:5] offset:256
        global_load_dwordx4 v[116:119], v1, s[4:5] offset:320
        global_load_dwordx4 v[88:91], v1, s[4:5] offset:384
        global_load_dwordx4 v[104:107], v1, s[4:5] offset:448
        global_load_dwordx4 v[120:123], v1, s[4:5] offset:512
        global_load_dwordx4 v[92:95], v1, s[4:5] offset:576
        global_load_dwordx4 v[108:111], v1, s[4:5] offset:640
        global_load_dwordx4 v[124:127], v1, s[4:5] offset:704
        global_load_dwordx4 v[128:131], v2, s[6:7] offset:0
        global_load_dwordx4 v[132:135], v2, s[6:7] offset:64
        global_load_dwordx4 v[136:139], v2, s[6:7] offset:128
        global_load_dwordx4 v[140:143], v2, s[6:7] offset:192
        global_load_dwordx4 v[144:147], v2, s[8:9] offset:0
        global_load_dwordx4 v[148:151], v2, s[8:9] offset:64
        global_load_dwordx4 v[152:155], v2, s[8:9] offset:128
        global_load_dwordx4 v[156:159], v2, s[8:9] offset:192
        s_mov_b32 s47, 24
.Lwalk_both:
        global_load_dwordx4 v[160:163], v1, s[4:5] offset:768
        global_load_dwordx4 v[176:179], v1, s[4:5] offset:832
        global_load_dwordx4 v[192:195], v1, s[4:5] offset:896
        global_load_dwordx4 v[164:167], v1, s[4:5] offset:960
        global_load_dwordx4 v[180:183], v1, s[4:5] offset:1024
        global_load_dwordx4 v[196:199], v1, s[4:5] offset:1088
        global_load_dwordx4 v[168:171], v1, s[4:5] offset:1152
        global_load_dwordx4 v[184:187], v1, s[4:5] offset:1216
        global_load_dwordx4 v[200:203], v1, s[4:5] offset:1280
        global_load_dwordx4 v[172:175], v1, s[4:5] offset:1344
        global_load_dwordx4 v[188:191], v1, s[4:5] offset:1408
        global_load_dwordx4 v[204:207], v1, s[4:5] offset:1472
        global_load_dwordx4 v[208:211], v2, s[6:7] offset:256
        global_load_dwordx4 v[212:215], v2, s[6:7] offset:320
        global_load_dwordx4 v[216:219], v2, s[6:7] offset:384
        global_load_dwordx4 v[220:223], v2, s[6:7] offset:448
        global_load_dwordx4 v[224:227], v2, s[8:9] offset:256
        global_load_dwordx4 v[228:231], v2, s[8:9] offset:320
        global_load_dwordx4 v[232:235], v2, s[8:9] offset:384
        global_load_dwordx4 v[236:239], v2, s[8:9] offset:448
        s_wait_loadcnt 0x14
        v_add_f32 v128, v128, v144
        v_add_f32 v129, v129, v145
        v_add_f32 v130, v130, v146
        v_add_f32 v131, v131, v147
        v_add_f32 v132, v132, v148
        v_add_f32 v133, v133, v149
        v_add_f32 v134, v134, v150
        v_add_f32 v135, v135, v151
        v_add_f32 v136, v136, v152
        v_add_f32 v137, v137, v153
        v_add_f32 v138, v138, v154
        v_add_f32 v139, v139, v155
        v_add_f32 v140, v140, v156
        v_add_f32 v141, v141, v157
        v_add_f32 v142, v142, v158
        v_add_f32 v143, v143, v159
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_both0
        v_mov_b32 v16, v128
        v_mov_b32 v17, v129
        v_mov_b32 v18, v130
        v_mov_b32 v19, v131
        v_mov_b32 v20, v132
        v_mov_b32 v21, v133
        v_mov_b32 v22, v134
        v_mov_b32 v23, v135
        v_mov_b32 v24, v136
        v_mov_b32 v25, v137
        v_mov_b32 v26, v138
        v_mov_b32 v27, v139
        v_mov_b32 v28, v140
        v_mov_b32 v29, v141
        v_mov_b32 v30, v142
        v_mov_b32 v31, v143
        v_mov_b32 v32, v128
        v_mov_b32 v33, v129
        v_mov_b32 v34, v130
        v_mov_b32 v35, v131
        v_mov_b32 v36, v132
        v_mov_b32 v37, v133
        v_mov_b32 v38, v134
        v_mov_b32 v39, v135
        v_mov_b32 v40, v136
        v_mov_b32 v41, v137
        v_mov_b32 v42, v138
        v_mov_b32 v43, v139
        v_mov_b32 v44, v140
        v_mov_b32 v45, v141
        v_mov_b32 v46, v142
        v_mov_b32 v47, v143
        v_mov_b32 v48, v128
        v_mov_b32 v49, v129
        v_mov_b32 v50, v130
        v_mov_b32 v51, v131
        v_mov_b32 v52, v132
        v_mov_b32 v53, v133
        v_mov_b32 v54, v134
        v_mov_b32 v55, v135
        v_mov_b32 v56, v136
        v_mov_b32 v57, v137
        v_mov_b32 v58, v138
        v_mov_b32 v59, v139
        v_mov_b32 v60, v140
        v_mov_b32 v61, v141
        v_mov_b32 v62, v142
        v_mov_b32 v63, v143
        s_branch .Lmixed_both0
.Lmix_both0:
        v_mul_f32 v16, s24, v80
        v_mul_f32 v17, s24, v81
        v_mul_f32 v18, s24, v82
        v_mul_f32 v19, s24, v83
        v_mul_f32 v20, s24, v84
        v_mul_f32 v21, s24, v85
        v_mul_f32 v22, s24, v86
        v_mul_f32 v23, s24, v87
        v_mul_f32 v24, s24, v88
        v_mul_f32 v25, s24, v89
        v_mul_f32 v26, s24, v90
        v_mul_f32 v27, s24, v91
        v_mul_f32 v28, s24, v92
        v_mul_f32 v29, s24, v93
        v_mul_f32 v30, s24, v94
        v_mul_f32 v31, s24, v95
        v_mul_f32 v64, s25, v96
        v_mul_f32 v65, s25, v97
        v_mul_f32 v66, s25, v98
        v_mul_f32 v67, s25, v99
        v_mul_f32 v68, s25, v100
        v_mul_f32 v69, s25, v101
        v_mul_f32 v70, s25, v102
        v_mul_f32 v71, s25, v103
        v_mul_f32 v72, s25, v104
        v_mul_f32 v73, s25, v105
        v_mul_f32 v74, s25, v106
        v_mul_f32 v75, s25, v107
        v_mul_f32 v76, s25, v108
        v_mul_f32 v77, s25, v109
        v_mul_f32 v78, s25, v110
        v_mul_f32 v79, s25, v111
        v_add_f32 v16, v16, v64
        v_add_f32 v17, v17, v65
        v_add_f32 v18, v18, v66
        v_add_f32 v19, v19, v67
        v_add_f32 v20, v20, v68
        v_add_f32 v21, v21, v69
        v_add_f32 v22, v22, v70
        v_add_f32 v23, v23, v71
        v_add_f32 v24, v24, v72
        v_add_f32 v25, v25, v73
        v_add_f32 v26, v26, v74
        v_add_f32 v27, v27, v75
        v_add_f32 v28, v28, v76
        v_add_f32 v29, v29, v77
        v_add_f32 v30, v30, v78
        v_add_f32 v31, v31, v79
        v_mul_f32 v64, s26, v112
        v_mul_f32 v65, s26, v113
        v_mul_f32 v66, s26, v114
        v_mul_f32 v67, s26, v115
        v_mul_f32 v68, s26, v116
        v_mul_f32 v69, s26, v117
        v_mul_f32 v70, s26, v118
        v_mul_f32 v71, s26, v119
        v_mul_f32 v72, s26, v120
        v_mul_f32 v73, s26, v121
        v_mul_f32 v74, s26, v122
        v_mul_f32 v75, s26, v123
        v_mul_f32 v76, s26, v124
        v_mul_f32 v77, s26, v125
        v_mul_f32 v78, s26, v126
        v_mul_f32 v79, s26, v127
        v_add_f32 v16, v16, v64
        v_add_f32 v17, v17, v65
        v_add_f32 v18, v18, v66
        v_add_f32 v19, v19, v67
        v_add_f32 v20, v20, v68
        v_add_f32 v21, v21, v69
        v_add_f32 v22, v22, v70
        v_add_f32 v23, v23, v71
        v_add_f32 v24, v24, v72
        v_add_f32 v25, v25, v73
        v_add_f32 v26, v26, v74
        v_add_f32 v27, v27, v75
        v_add_f32 v28, v28, v76
        v_add_f32 v29, v29, v77
        v_add_f32 v30, v30, v78
        v_add_f32 v31, v31, v79
        v_mul_f32 v64, s33, v128
        v_mul_f32 v65, s33, v129
        v_mul_f32 v66, s33, v130
        v_mul_f32 v67, s33, v131
        v_mul_f32 v68, s33, v132
        v_mul_f32 v69, s33, v133
        v_mul_f32 v70, s33, v134
        v_mul_f32 v71, s33, v135
        v_mul_f32 v72, s33, v136
        v_mul_f32 v73, s33, v137
        v_mul_f32 v74, s33, v138
        v_mul_f32 v75, s33, v139
        v_mul_f32 v76, s33, v140
        v_mul_f32 v77, s33, v141
        v_mul_f32 v78, s33, v142
        v_mul_f32 v79, s33, v143
        v_add_f32 v16, v16, v64
        v_add_f32 v17, v17, v65
        v_add_f32 v18, v18, v66
        v_add_f32 v19, v19, v67
        v_add_f32 v20, v20, v68
        v_add_f32 v21, v21, v69
        v_add_f32 v22, v22, v70
        v_add_f32 v23, v23, v71
        v_add_f32 v24, v24, v72
        v_add_f32 v25, v25, v73
        v_add_f32 v26, v26, v74
        v_add_f32 v27, v27, v75
        v_add_f32 v28, v28, v76
        v_add_f32 v29, v29, v77
        v_add_f32 v30, v30, v78
        v_add_f32 v31, v31, v79
        v_mul_f32 v32, s27, v80
        v_mul_f32 v33, s27, v81
        v_mul_f32 v34, s27, v82
        v_mul_f32 v35, s27, v83
        v_mul_f32 v36, s27, v84
        v_mul_f32 v37, s27, v85
        v_mul_f32 v38, s27, v86
        v_mul_f32 v39, s27, v87
        v_mul_f32 v40, s27, v88
        v_mul_f32 v41, s27, v89
        v_mul_f32 v42, s27, v90
        v_mul_f32 v43, s27, v91
        v_mul_f32 v44, s27, v92
        v_mul_f32 v45, s27, v93
        v_mul_f32 v46, s27, v94
        v_mul_f32 v47, s27, v95
        v_mul_f32 v64, s28, v96
        v_mul_f32 v65, s28, v97
        v_mul_f32 v66, s28, v98
        v_mul_f32 v67, s28, v99
        v_mul_f32 v68, s28, v100
        v_mul_f32 v69, s28, v101
        v_mul_f32 v70, s28, v102
        v_mul_f32 v71, s28, v103
        v_mul_f32 v72, s28, v104
        v_mul_f32 v73, s28, v105
        v_mul_f32 v74, s28, v106
        v_mul_f32 v75, s28, v107
        v_mul_f32 v76, s28, v108
        v_mul_f32 v77, s28, v109
        v_mul_f32 v78, s28, v110
        v_mul_f32 v79, s28, v111
        v_add_f32 v32, v32, v64
        v_add_f32 v33, v33, v65
        v_add_f32 v34, v34, v66
        v_add_f32 v35, v35, v67
        v_add_f32 v36, v36, v68
        v_add_f32 v37, v37, v69
        v_add_f32 v38, v38, v70
        v_add_f32 v39, v39, v71
        v_add_f32 v40, v40, v72
        v_add_f32 v41, v41, v73
        v_add_f32 v42, v42, v74
        v_add_f32 v43, v43, v75
        v_add_f32 v44, v44, v76
        v_add_f32 v45, v45, v77
        v_add_f32 v46, v46, v78
        v_add_f32 v47, v47, v79
        v_mul_f32 v64, s29, v112
        v_mul_f32 v65, s29, v113
        v_mul_f32 v66, s29, v114
        v_mul_f32 v67, s29, v115
        v_mul_f32 v68, s29, v116
        v_mul_f32 v69, s29, v117
        v_mul_f32 v70, s29, v118
        v_mul_f32 v71, s29, v119
        v_mul_f32 v72, s29, v120
        v_mul_f32 v73, s29, v121
        v_mul_f32 v74, s29, v122
        v_mul_f32 v75, s29, v123
        v_mul_f32 v76, s29, v124
        v_mul_f32 v77, s29, v125
        v_mul_f32 v78, s29, v126
        v_mul_f32 v79, s29, v127
        v_add_f32 v32, v32, v64
        v_add_f32 v33, v33, v65
        v_add_f32 v34, v34, v66
        v_add_f32 v35, v35, v67
        v_add_f32 v36, v36, v68
        v_add_f32 v37, v37, v69
        v_add_f32 v38, v38, v70
        v_add_f32 v39, v39, v71
        v_add_f32 v40, v40, v72
        v_add_f32 v41, v41, v73
        v_add_f32 v42, v42, v74
        v_add_f32 v43, v43, v75
        v_add_f32 v44, v44, v76
        v_add_f32 v45, v45, v77
        v_add_f32 v46, v46, v78
        v_add_f32 v47, v47, v79
        v_mul_f32 v64, s34, v128
        v_mul_f32 v65, s34, v129
        v_mul_f32 v66, s34, v130
        v_mul_f32 v67, s34, v131
        v_mul_f32 v68, s34, v132
        v_mul_f32 v69, s34, v133
        v_mul_f32 v70, s34, v134
        v_mul_f32 v71, s34, v135
        v_mul_f32 v72, s34, v136
        v_mul_f32 v73, s34, v137
        v_mul_f32 v74, s34, v138
        v_mul_f32 v75, s34, v139
        v_mul_f32 v76, s34, v140
        v_mul_f32 v77, s34, v141
        v_mul_f32 v78, s34, v142
        v_mul_f32 v79, s34, v143
        v_add_f32 v32, v32, v64
        v_add_f32 v33, v33, v65
        v_add_f32 v34, v34, v66
        v_add_f32 v35, v35, v67
        v_add_f32 v36, v36, v68
        v_add_f32 v37, v37, v69
        v_add_f32 v38, v38, v70
        v_add_f32 v39, v39, v71
        v_add_f32 v40, v40, v72
        v_add_f32 v41, v41, v73
        v_add_f32 v42, v42, v74
        v_add_f32 v43, v43, v75
        v_add_f32 v44, v44, v76
        v_add_f32 v45, v45, v77
        v_add_f32 v46, v46, v78
        v_add_f32 v47, v47, v79
        v_mul_f32 v48, s30, v80
        v_mul_f32 v49, s30, v81
        v_mul_f32 v50, s30, v82
        v_mul_f32 v51, s30, v83
        v_mul_f32 v52, s30, v84
        v_mul_f32 v53, s30, v85
        v_mul_f32 v54, s30, v86
        v_mul_f32 v55, s30, v87
        v_mul_f32 v56, s30, v88
        v_mul_f32 v57, s30, v89
        v_mul_f32 v58, s30, v90
        v_mul_f32 v59, s30, v91
        v_mul_f32 v60, s30, v92
        v_mul_f32 v61, s30, v93
        v_mul_f32 v62, s30, v94
        v_mul_f32 v63, s30, v95
        v_mul_f32 v64, s31, v96
        v_mul_f32 v65, s31, v97
        v_mul_f32 v66, s31, v98
        v_mul_f32 v67, s31, v99
        v_mul_f32 v68, s31, v100
        v_mul_f32 v69, s31, v101
        v_mul_f32 v70, s31, v102
        v_mul_f32 v71, s31, v103
        v_mul_f32 v72, s31, v104
        v_mul_f32 v73, s31, v105
        v_mul_f32 v74, s31, v106
        v_mul_f32 v75, s31, v107
        v_mul_f32 v76, s31, v108
        v_mul_f32 v77, s31, v109
        v_mul_f32 v78, s31, v110
        v_mul_f32 v79, s31, v111
        v_add_f32 v48, v48, v64
        v_add_f32 v49, v49, v65
        v_add_f32 v50, v50, v66
        v_add_f32 v51, v51, v67
        v_add_f32 v52, v52, v68
        v_add_f32 v53, v53, v69
        v_add_f32 v54, v54, v70
        v_add_f32 v55, v55, v71
        v_add_f32 v56, v56, v72
        v_add_f32 v57, v57, v73
        v_add_f32 v58, v58, v74
        v_add_f32 v59, v59, v75
        v_add_f32 v60, v60, v76
        v_add_f32 v61, v61, v77
        v_add_f32 v62, v62, v78
        v_add_f32 v63, v63, v79
        v_mul_f32 v64, s32, v112
        v_mul_f32 v65, s32, v113
        v_mul_f32 v66, s32, v114
        v_mul_f32 v67, s32, v115
        v_mul_f32 v68, s32, v116
        v_mul_f32 v69, s32, v117
        v_mul_f32 v70, s32, v118
        v_mul_f32 v71, s32, v119
        v_mul_f32 v72, s32, v120
        v_mul_f32 v73, s32, v121
        v_mul_f32 v74, s32, v122
        v_mul_f32 v75, s32, v123
        v_mul_f32 v76, s32, v124
        v_mul_f32 v77, s32, v125
        v_mul_f32 v78, s32, v126
        v_mul_f32 v79, s32, v127
        v_add_f32 v48, v48, v64
        v_add_f32 v49, v49, v65
        v_add_f32 v50, v50, v66
        v_add_f32 v51, v51, v67
        v_add_f32 v52, v52, v68
        v_add_f32 v53, v53, v69
        v_add_f32 v54, v54, v70
        v_add_f32 v55, v55, v71
        v_add_f32 v56, v56, v72
        v_add_f32 v57, v57, v73
        v_add_f32 v58, v58, v74
        v_add_f32 v59, v59, v75
        v_add_f32 v60, v60, v76
        v_add_f32 v61, v61, v77
        v_add_f32 v62, v62, v78
        v_add_f32 v63, v63, v79
        v_mul_f32 v64, s35, v128
        v_mul_f32 v65, s35, v129
        v_mul_f32 v66, s35, v130
        v_mul_f32 v67, s35, v131
        v_mul_f32 v68, s35, v132
        v_mul_f32 v69, s35, v133
        v_mul_f32 v70, s35, v134
        v_mul_f32 v71, s35, v135
        v_mul_f32 v72, s35, v136
        v_mul_f32 v73, s35, v137
        v_mul_f32 v74, s35, v138
        v_mul_f32 v75, s35, v139
        v_mul_f32 v76, s35, v140
        v_mul_f32 v77, s35, v141
        v_mul_f32 v78, s35, v142
        v_mul_f32 v79, s35, v143
        v_add_f32 v48, v48, v64
        v_add_f32 v49, v49, v65
        v_add_f32 v50, v50, v66
        v_add_f32 v51, v51, v67
        v_add_f32 v52, v52, v68
        v_add_f32 v53, v53, v69
        v_add_f32 v54, v54, v70
        v_add_f32 v55, v55, v71
        v_add_f32 v56, v56, v72
        v_add_f32 v57, v57, v73
        v_add_f32 v58, v58, v74
        v_add_f32 v59, v59, v75
        v_add_f32 v60, v60, v76
        v_add_f32 v61, v61, v77
        v_add_f32 v62, v62, v78
        v_add_f32 v63, v63, v79
.Lmixed_both0:
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:0
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:64
        global_store_dwordx4 v1, v[48:51], s[4:5] offset:128
        global_store_dwordx4 v1, v[20:23], s[4:5] offset:192
        global_store_dwordx4 v1, v[36:39], s[4:5] offset:256
        global_store_dwordx4 v1, v[52:55], s[4:5] offset:320
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:384
        global_store_dwordx4 v1, v[40:43], s[4:5] offset:448
        global_store_dwordx4 v1, v[56:59], s[4:5] offset:512
        global_store_dwordx4 v1, v[28:31], s[4:5] offset:576
        global_store_dwordx4 v1, v[44:47], s[4:5] offset:640
        global_store_dwordx4 v1, v[60:63], s[4:5] offset:704
        v_mul_f32 v64, s36, v16
        v_mul_f32 v65, s36, v17
        v_mul_f32 v66, s36, v18
        v_mul_f32 v67, s36, v19
        v_mul_f32 v68, s36, v20
        v_mul_f32 v69, s36, v21
        v_mul_f32 v70, s36, v22
        v_mul_f32 v71, s36, v23
        v_mul_f32 v72, s36, v24
        v_mul_f32 v73, s36, v25
        v_mul_f32 v74, s36, v26
        v_mul_f32 v75, s36, v27
        v_mul_f32 v76, s36, v28
        v_mul_f32 v77, s36, v29
        v_mul_f32 v78, s36, v30
        v_mul_f32 v79, s36, v31
        v_mul_f32 v80, s37, v32
        v_mul_f32 v81, s37, v33
        v_mul_f32 v82, s37, v34
        v_mul_f32 v83, s37, v35
        v_mul_f32 v84, s37, v36
        v_mul_f32 v85, s37, v37
        v_mul_f32 v86, s37, v38
        v_mul_f32 v87, s37, v39
        v_mul_f32 v88, s37, v40
        v_mul_f32 v89, s37, v41
        v_mul_f32 v90, s37, v42
        v_mul_f32 v91, s37, v43
        v_mul_f32 v92, s37, v44
        v_mul_f32 v93, s37, v45
        v_mul_f32 v94, s37, v46
        v_mul_f32 v95, s37, v47
        v_add_f32 v64, v64, v80
        v_add_f32 v65, v65, v81
        v_add_f32 v66, v66, v82
        v_add_f32 v67, v67, v83
        v_add_f32 v68, v68, v84
        v_add_f32 v69, v69, v85
        v_add_f32 v70, v70, v86
        v_add_f32 v71, v71, v87
        v_add_f32 v72, v72, v88
        v_add_f32 v73, v73, v89
        v_add_f32 v74, v74, v90
        v_add_f32 v75, v75, v91
        v_add_f32 v76, v76, v92
        v_add_f32 v77, v77, v93
        v_add_f32 v78, v78, v94
        v_add_f32 v79, v79, v95
        v_mul_f32 v80, s38, v48
        v_mul_f32 v81, s38, v49
        v_mul_f32 v82, s38, v50
        v_mul_f32 v83, s38, v51
        v_mul_f32 v84, s38, v52
        v_mul_f32 v85, s38, v53
        v_mul_f32 v86, s38, v54
        v_mul_f32 v87, s38, v55
        v_mul_f32 v88, s38, v56
        v_mul_f32 v89, s38, v57
        v_mul_f32 v90, s38, v58
        v_mul_f32 v91, s38, v59
        v_mul_f32 v92, s38, v60
        v_mul_f32 v93, s38, v61
        v_mul_f32 v94, s38, v62
        v_mul_f32 v95, s38, v63
        v_add_f32 v64, v64, v80
        v_add_f32 v65, v65, v81
        v_add_f32 v66, v66, v82
        v_add_f32 v67, v67, v83
        v_add_f32 v68, v68, v84
        v_add_f32 v69, v69, v85
        v_add_f32 v70, v70, v86
        v_add_f32 v71, v71, v87
        v_add_f32 v72, v72, v88
        v_add_f32 v73, v73, v89
        v_add_f32 v74, v74, v90
        v_add_f32 v75, v75, v91
        v_add_f32 v76, v76, v92
        v_add_f32 v77, v77, v93
        v_add_f32 v78, v78, v94
        v_add_f32 v79, v79, v95
        v_mul_f32 v80, v64, v64
        v_mul_f32 v81, v65, v65
        v_mul_f32 v82, v66, v66
        v_mul_f32 v83, v67, v67
        v_mul_f32 v84, v68, v68
        v_mul_f32 v85, v69, v69
        v_mul_f32 v86, v70, v70
        v_mul_f32 v87, v71, v71
        v_mul_f32 v88, v72, v72
        v_mul_f32 v89, v73, v73
        v_mul_f32 v90, v74, v74
        v_mul_f32 v91, v75, v75
        v_mul_f32 v92, v76, v76
        v_mul_f32 v93, v77, v77
        v_mul_f32 v94, v78, v78
        v_mul_f32 v95, v79, v79
        global_store_dwordx4 v2, v[64:67], s[10:11] offset:0
        global_store_dwordx4 v2, v[68:71], s[10:11] offset:64
        global_store_dwordx4 v2, v[72:75], s[10:11] offset:128
        global_store_dwordx4 v2, v[76:79], s[10:11] offset:192
        v_add_f32_dpp v14, v14, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v81
        v_add_f32 v14, v14, v82
        v_add_f32 v14, v14, v83
        v_add_f32_dpp v14, v14, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v81
        v_add_f32 v14, v14, v82
        v_add_f32 v14, v14, v83
        v_add_f32_dpp v14, v14, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v81
        v_add_f32 v14, v14, v82
        v_add_f32 v14, v14, v83
        v_add_f32_dpp v14, v14, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v81
        v_add_f32 v14, v14, v82
        v_add_f32 v14, v14, v83
        v_add_f32_dpp v14, v14, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v85
        v_add_f32 v14, v14, v86
        v_add_f32 v14, v14, v87
        v_add_f32_dpp v14, v14, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v85
        v_add_f32 v14, v14, v86
        v_add_f32 v14, v14, v87
        v_add_f32_dpp v14, v14, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v85
        v_add_f32 v14, v14, v86
        v_add_f32 v14, v14, v87
        v_add_f32_dpp v14, v14, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v85
        v_add_f32 v14, v14, v86
        v_add_f32 v14, v14, v87
        v_add_f32_dpp v14, v14, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v89
        v_add_f32 v14, v14, v90
        v_add_f32 v14, v14, v91
        v_add_f32_dpp v14, v14, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v89
        v_add_f32 v14, v14, v90
        v_add_f32 v14, v14, v91
        v_add_f32_dpp v14, v14, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v89
        v_add_f32 v14, v14, v90
        v_add_f32 v14, v14, v91
        v_add_f32_dpp v14, v14, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v89
        v_add_f32 v14, v14, v90
        v_add_f32 v14, v14, v91
        v_add_f32_dpp v14, v14, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v93
        v_add_f32 v14, v14, v94
        v_add_f32 v14, v14, v95
        v_add_f32_dpp v14, v14, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v93
        v_add_f32 v14, v14, v94
        v_add_f32 v14, v14, v95
        v_add_f32_dpp v14, v14, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v93
        v_add_f32 v14, v14, v94
        v_add_f32 v14, v14, v95
        v_add_f32_dpp v14, v14, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v93
        v_add_f32 v14, v14, v94
        v_add_f32 v14, v14, v95
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lnext_both0
        v_mul_f32 v64, s39, v16
        v_mul_f32 v65, s39, v17
        v_mul_f32 v66, s39, v18
        v_mul_f32 v67, s39, v19
        v_mul_f32 v68, s39, v20
        v_mul_f32 v69, s39, v21
        v_mul_f32 v70, s39, v22
        v_mul_f32 v71, s39, v23
        v_mul_f32 v72, s39, v24
        v_mul_f32 v73, s39, v25
        v_mul_f32 v74, s39, v26
        v_mul_f32 v75, s39, v27
        v_mul_f32 v76, s39, v28
        v_mul_f32 v77, s39, v29
        v_mul_f32 v78, s39, v30
        v_mul_f32 v79, s39, v31
        v_mul_f32 v80, s40, v32
        v_mul_f32 v81, s40, v33
        v_mul_f32 v82, s40, v34
        v_mul_f32 v83, s40, v35
        v_mul_f32 v84, s40, v36
        v_mul_f32 v85, s40, v37
        v_mul_f32 v86, s40, v38
        v_mul_f32 v87, s40, v39
        v_mul_f32 v88, s40, v40
        v_mul_f32 v89, s40, v41
        v_mul_f32 v90, s40, v42
        v_mul_f32 v91, s40, v43
        v_mul_f32 v92, s40, v44
        v_mul_f32 v93, s40, v45
        v_mul_f32 v94, s40, v46
        v_mul_f32 v95, s40, v47
        v_add_f32 v64, v64, v80
        v_add_f32 v65, v65, v81
        v_add_f32 v66, v66, v82
        v_add_f32 v67, v67, v83
        v_add_f32 v68, v68, v84
        v_add_f32 v69, v69, v85
        v_add_f32 v70, v70, v86
        v_add_f32 v71, v71, v87
        v_add_f32 v72, v72, v88
        v_add_f32 v73, v73, v89
        v_add_f32 v74, v74, v90
        v_add_f32 v75, v75, v91
        v_add_f32 v76, v76, v92
        v_add_f32 v77, v77, v93
        v_add_f32 v78, v78, v94
        v_add_f32 v79, v79, v95
        v_mul_f32 v80, s41, v48
        v_mul_f32 v81, s41, v49
        v_mul_f32 v82, s41, v50
        v_mul_f32 v83, s41, v51
        v_mul_f32 v84, s41, v52
        v_mul_f32 v85, s41, v53
        v_mul_f32 v86, s41, v54
        v_mul_f32 v87, s41, v55
        v_mul_f32 v88, s41, v56
        v_mul_f32 v89, s41, v57
        v_mul_f32 v90, s41, v58
        v_mul_f32 v91, s41, v59
        v_mul_f32 v92, s41, v60
        v_mul_f32 v93, s41, v61
        v_mul_f32 v94, s41, v62
        v_mul_f32 v95, s41, v63
        v_add_f32 v64, v64, v80
        v_add_f32 v65, v65, v81
        v_add_f32 v66, v66, v82
        v_add_f32 v67, v67, v83
        v_add_f32 v68, v68, v84
        v_add_f32 v69, v69, v85
        v_add_f32 v70, v70, v86
        v_add_f32 v71, v71, v87
        v_add_f32 v72, v72, v88
        v_add_f32 v73, v73, v89
        v_add_f32 v74, v74, v90
        v_add_f32 v75, v75, v91
        v_add_f32 v76, v76, v92
        v_add_f32 v77, v77, v93
        v_add_f32 v78, v78, v94
        v_add_f32 v79, v79, v95
        v_mul_f32 v80, v64, v64
        v_mul_f32 v81, v65, v65
        v_mul_f32 v82, v66, v66
        v_mul_f32 v83, v67, v67
        v_mul_f32 v84, v68, v68
        v_mul_f32 v85, v69, v69
        v_mul_f32 v86, v70, v70
        v_mul_f32 v87, v71, v71
        v_mul_f32 v88, v72, v72
        v_mul_f32 v89, v73, v73
        v_mul_f32 v90, v74, v74
        v_mul_f32 v91, v75, v75
        v_mul_f32 v92, v76, v76
        v_mul_f32 v93, v77, v77
        v_mul_f32 v94, v78, v78
        v_mul_f32 v95, v79, v79
        global_store_dwordx4 v2, v[64:67], s[12:13] offset:0
        global_store_dwordx4 v2, v[68:71], s[12:13] offset:64
        global_store_dwordx4 v2, v[72:75], s[12:13] offset:128
        global_store_dwordx4 v2, v[76:79], s[12:13] offset:192
        v_add_f32_dpp v15, v15, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v81
        v_add_f32 v15, v15, v82
        v_add_f32 v15, v15, v83
        v_add_f32_dpp v15, v15, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v81
        v_add_f32 v15, v15, v82
        v_add_f32 v15, v15, v83
        v_add_f32_dpp v15, v15, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v81
        v_add_f32 v15, v15, v82
        v_add_f32 v15, v15, v83
        v_add_f32_dpp v15, v15, v80 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v81
        v_add_f32 v15, v15, v82
        v_add_f32 v15, v15, v83
        v_add_f32_dpp v15, v15, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v85
        v_add_f32 v15, v15, v86
        v_add_f32 v15, v15, v87
        v_add_f32_dpp v15, v15, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v85
        v_add_f32 v15, v15, v86
        v_add_f32 v15, v15, v87
        v_add_f32_dpp v15, v15, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v85
        v_add_f32 v15, v15, v86
        v_add_f32 v15, v15, v87
        v_add_f32_dpp v15, v15, v84 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v85
        v_add_f32 v15, v15, v86
        v_add_f32 v15, v15, v87
        v_add_f32_dpp v15, v15, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v89
        v_add_f32 v15, v15, v90
        v_add_f32 v15, v15, v91
        v_add_f32_dpp v15, v15, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v89
        v_add_f32 v15, v15, v90
        v_add_f32 v15, v15, v91
        v_add_f32_dpp v15, v15, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v89
        v_add_f32 v15, v15, v90
        v_add_f32 v15, v15, v91
        v_add_f32_dpp v15, v15, v88 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v89
        v_add_f32 v15, v15, v90
        v_add_f32 v15, v15, v91
        v_add_f32_dpp v15, v15, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v93
        v_add_f32 v15, v15, v94
        v_add_f32 v15, v15, v95
        v_add_f32_dpp v15, v15, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v93
        v_add_f32 v15, v15, v94
        v_add_f32 v15, v15, v95
        v_add_f32_dpp v15, v15, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v93
        v_add_f32 v15, v15, v94
        v_add_f32 v15, v15, v95
        v_add_f32_dpp v15, v15, v92 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v93
        v_add_f32 v15, v15, v94
        v_add_f32 v15, v15, v95
.Lnext_both0:
        global_load_dwordx4 v[80:83], v1, s[4:5] offset:1536
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:1600
        global_load_dwordx4 v[112:115], v1, s[4:5] offset:1664
        global_load_dwordx4 v[84:87], v1, s[4:5] offset:1728
        global_load_dwordx4 v[100:103], v1, s[4:5] offset:1792
        global_load_dwordx4 v[116:119], v1, s[4:5] offset:1856
        global_load_dwordx4 v[88:91], v1, s[4:5] offset:1920
        global_load_dwordx4 v[104:107], v1, s[4:5] offset:1984
        global_load_dwordx4 v[120:123], v1, s[4:5] offset:2048
        global_load_dwordx4 v[92:95], v1, s[4:5] offset:2112
        global_load_dwordx4 v[108:111], v1, s[4:5] offset:2176
        global_load_dwordx4 v[124:127], v1, s[4:5] offset:2240
        global_load_dwordx4 v[128:131], v2, s[6:7] offset:512
        global_load_dwordx4 v[132:135], v2, s[6:7] offset:576
        global_load_dwordx4 v[136:139], v2, s[6:7] offset:640
        global_load_dwordx4 v[140:143], v2, s[6:7] offset:704
        global_load_dwordx4 v[144:147], v2, s[8:9] offset:512
        global_load_dwordx4 v[148:151], v2, s[8:9] offset:576
        global_load_dwordx4 v[152:155], v2, s[8:9] offset:640
        global_load_dwordx4 v[156:159], v2, s[8:9] offset:704
        s_wait_loadcnt 0x14
        v_add_f32 v208, v208, v224
        v_add_f32 v209, v209, v225
        v_add_f32 v210, v210, v226
        v_add_f32 v211, v211, v227
        v_add_f32 v212, v212, v228
        v_add_f32 v213, v213, v229
        v_add_f32 v214, v214, v230
        v_add_f32 v215, v215, v231
        v_add_f32 v216, v216, v232
        v_add_f32 v217, v217, v233
        v_add_f32 v218, v218, v234
        v_add_f32 v219, v219, v235
        v_add_f32 v220, v220, v236
        v_add_f32 v221, v221, v237
        v_add_f32 v222, v222, v238
        v_add_f32 v223, v223, v239
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_both1
        v_mov_b32 v16, v208
        v_mov_b32 v17, v209
        v_mov_b32 v18, v210
        v_mov_b32 v19, v211
        v_mov_b32 v20, v212
        v_mov_b32 v21, v213
        v_mov_b32 v22, v214
        v_mov_b32 v23, v215
        v_mov_b32 v24, v216
        v_mov_b32 v25, v217
        v_mov_b32 v26, v218
        v_mov_b32 v27, v219
        v_mov_b32 v28, v220
        v_mov_b32 v29, v221
        v_mov_b32 v30, v222
        v_mov_b32 v31, v223
        v_mov_b32 v32, v208
        v_mov_b32 v33, v209
        v_mov_b32 v34, v210
        v_mov_b32 v35, v211
        v_mov_b32 v36, v212
        v_mov_b32 v37, v213
        v_mov_b32 v38, v214
        v_mov_b32 v39, v215
        v_mov_b32 v40, v216
        v_mov_b32 v41, v217
        v_mov_b32 v42, v218
        v_mov_b32 v43, v219
        v_mov_b32 v44, v220
        v_mov_b32 v45, v221
        v_mov_b32 v46, v222
        v_mov_b32 v47, v223
        v_mov_b32 v48, v208
        v_mov_b32 v49, v209
        v_mov_b32 v50, v210
        v_mov_b32 v51, v211
        v_mov_b32 v52, v212
        v_mov_b32 v53, v213
        v_mov_b32 v54, v214
        v_mov_b32 v55, v215
        v_mov_b32 v56, v216
        v_mov_b32 v57, v217
        v_mov_b32 v58, v218
        v_mov_b32 v59, v219
        v_mov_b32 v60, v220
        v_mov_b32 v61, v221
        v_mov_b32 v62, v222
        v_mov_b32 v63, v223
        s_branch .Lmixed_both1
.Lmix_both1:
        v_mul_f32 v16, s24, v160
        v_mul_f32 v17, s24, v161
        v_mul_f32 v18, s24, v162
        v_mul_f32 v19, s24, v163
        v_mul_f32 v20, s24, v164
        v_mul_f32 v21, s24, v165
        v_mul_f32 v22, s24, v166
        v_mul_f32 v23, s24, v167
        v_mul_f32 v24, s24, v168
        v_mul_f32 v25, s24, v169
        v_mul_f32 v26, s24, v170
        v_mul_f32 v27, s24, v171
        v_mul_f32 v28, s24, v172
        v_mul_f32 v29, s24, v173
        v_mul_f32 v30, s24, v174
        v_mul_f32 v31, s24, v175
        v_mul_f32 v64, s25, v176
        v_mul_f32 v65, s25, v177
        v_mul_f32 v66, s25, v178
        v_mul_f32 v67, s25, v179
        v_mul_f32 v68, s25, v180
        v_mul_f32 v69, s25, v181
        v_mul_f32 v70, s25, v182
        v_mul_f32 v71, s25, v183
        v_mul_f32 v72, s25, v184
        v_mul_f32 v73, s25, v185
        v_mul_f32 v74, s25, v186
        v_mul_f32 v75, s25, v187
        v_mul_f32 v76, s25, v188
        v_mul_f32 v77, s25, v189
        v_mul_f32 v78, s25, v190
        v_mul_f32 v79, s25, v191
        v_add_f32 v16, v16, v64
        v_add_f32 v17, v17, v65
        v_add_f32 v18, v18, v66
        v_add_f32 v19, v19, v67
        v_add_f32 v20, v20, v68
        v_add_f32 v21, v21, v69
        v_add_f32 v22, v22, v70
        v_add_f32 v23, v23, v71
        v_add_f32 v24, v24, v72
        v_add_f32 v25, v25, v73
        v_add_f32 v26, v26, v74
        v_add_f32 v27, v27, v75
        v_add_f32 v28, v28, v76
        v_add_f32 v29, v29, v77
        v_add_f32 v30, v30, v78
        v_add_f32 v31, v31, v79
        v_mul_f32 v64, s26, v192
        v_mul_f32 v65, s26, v193
        v_mul_f32 v66, s26, v194
        v_mul_f32 v67, s26, v195
        v_mul_f32 v68, s26, v196
        v_mul_f32 v69, s26, v197
        v_mul_f32 v70, s26, v198
        v_mul_f32 v71, s26, v199
        v_mul_f32 v72, s26, v200
        v_mul_f32 v73, s26, v201
        v_mul_f32 v74, s26, v202
        v_mul_f32 v75, s26, v203
        v_mul_f32 v76, s26, v204
        v_mul_f32 v77, s26, v205
        v_mul_f32 v78, s26, v206
        v_mul_f32 v79, s26, v207
        v_add_f32 v16, v16, v64
        v_add_f32 v17, v17, v65
        v_add_f32 v18, v18, v66
        v_add_f32 v19, v19, v67
        v_add_f32 v20, v20, v68
        v_add_f32 v21, v21, v69
        v_add_f32 v22, v22, v70
        v_add_f32 v23, v23, v71
        v_add_f32 v24, v24, v72
        v_add_f32 v25, v25, v73
        v_add_f32 v26, v26, v74
        v_add_f32 v27, v27, v75
        v_add_f32 v28, v28, v76
        v_add_f32 v29, v29, v77
        v_add_f32 v30, v30, v78
        v_add_f32 v31, v31, v79
        v_mul_f32 v64, s33, v208
        v_mul_f32 v65, s33, v209
        v_mul_f32 v66, s33, v210
        v_mul_f32 v67, s33, v211
        v_mul_f32 v68, s33, v212
        v_mul_f32 v69, s33, v213
        v_mul_f32 v70, s33, v214
        v_mul_f32 v71, s33, v215
        v_mul_f32 v72, s33, v216
        v_mul_f32 v73, s33, v217
        v_mul_f32 v74, s33, v218
        v_mul_f32 v75, s33, v219
        v_mul_f32 v76, s33, v220
        v_mul_f32 v77, s33, v221
        v_mul_f32 v78, s33, v222
        v_mul_f32 v79, s33, v223
        v_add_f32 v16, v16, v64
        v_add_f32 v17, v17, v65
        v_add_f32 v18, v18, v66
        v_add_f32 v19, v19, v67
        v_add_f32 v20, v20, v68
        v_add_f32 v21, v21, v69
        v_add_f32 v22, v22, v70
        v_add_f32 v23, v23, v71
        v_add_f32 v24, v24, v72
        v_add_f32 v25, v25, v73
        v_add_f32 v26, v26, v74
        v_add_f32 v27, v27, v75
        v_add_f32 v28, v28, v76
        v_add_f32 v29, v29, v77
        v_add_f32 v30, v30, v78
        v_add_f32 v31, v31, v79
        v_mul_f32 v32, s27, v160
        v_mul_f32 v33, s27, v161
        v_mul_f32 v34, s27, v162
        v_mul_f32 v35, s27, v163
        v_mul_f32 v36, s27, v164
        v_mul_f32 v37, s27, v165
        v_mul_f32 v38, s27, v166
        v_mul_f32 v39, s27, v167
        v_mul_f32 v40, s27, v168
        v_mul_f32 v41, s27, v169
        v_mul_f32 v42, s27, v170
        v_mul_f32 v43, s27, v171
        v_mul_f32 v44, s27, v172
        v_mul_f32 v45, s27, v173
        v_mul_f32 v46, s27, v174
        v_mul_f32 v47, s27, v175
        v_mul_f32 v64, s28, v176
        v_mul_f32 v65, s28, v177
        v_mul_f32 v66, s28, v178
        v_mul_f32 v67, s28, v179
        v_mul_f32 v68, s28, v180
        v_mul_f32 v69, s28, v181
        v_mul_f32 v70, s28, v182
        v_mul_f32 v71, s28, v183
        v_mul_f32 v72, s28, v184
        v_mul_f32 v73, s28, v185
        v_mul_f32 v74, s28, v186
        v_mul_f32 v75, s28, v187
        v_mul_f32 v76, s28, v188
        v_mul_f32 v77, s28, v189
        v_mul_f32 v78, s28, v190
        v_mul_f32 v79, s28, v191
        v_add_f32 v32, v32, v64
        v_add_f32 v33, v33, v65
        v_add_f32 v34, v34, v66
        v_add_f32 v35, v35, v67
        v_add_f32 v36, v36, v68
        v_add_f32 v37, v37, v69
        v_add_f32 v38, v38, v70
        v_add_f32 v39, v39, v71
        v_add_f32 v40, v40, v72
        v_add_f32 v41, v41, v73
        v_add_f32 v42, v42, v74
        v_add_f32 v43, v43, v75
        v_add_f32 v44, v44, v76
        v_add_f32 v45, v45, v77
        v_add_f32 v46, v46, v78
        v_add_f32 v47, v47, v79
        v_mul_f32 v64, s29, v192
        v_mul_f32 v65, s29, v193
        v_mul_f32 v66, s29, v194
        v_mul_f32 v67, s29, v195
        v_mul_f32 v68, s29, v196
        v_mul_f32 v69, s29, v197
        v_mul_f32 v70, s29, v198
        v_mul_f32 v71, s29, v199
        v_mul_f32 v72, s29, v200
        v_mul_f32 v73, s29, v201
        v_mul_f32 v74, s29, v202
        v_mul_f32 v75, s29, v203
        v_mul_f32 v76, s29, v204
        v_mul_f32 v77, s29, v205
        v_mul_f32 v78, s29, v206
        v_mul_f32 v79, s29, v207
        v_add_f32 v32, v32, v64
        v_add_f32 v33, v33, v65
        v_add_f32 v34, v34, v66
        v_add_f32 v35, v35, v67
        v_add_f32 v36, v36, v68
        v_add_f32 v37, v37, v69
        v_add_f32 v38, v38, v70
        v_add_f32 v39, v39, v71
        v_add_f32 v40, v40, v72
        v_add_f32 v41, v41, v73
        v_add_f32 v42, v42, v74
        v_add_f32 v43, v43, v75
        v_add_f32 v44, v44, v76
        v_add_f32 v45, v45, v77
        v_add_f32 v46, v46, v78
        v_add_f32 v47, v47, v79
        v_mul_f32 v64, s34, v208
        v_mul_f32 v65, s34, v209
        v_mul_f32 v66, s34, v210
        v_mul_f32 v67, s34, v211
        v_mul_f32 v68, s34, v212
        v_mul_f32 v69, s34, v213
        v_mul_f32 v70, s34, v214
        v_mul_f32 v71, s34, v215
        v_mul_f32 v72, s34, v216
        v_mul_f32 v73, s34, v217
        v_mul_f32 v74, s34, v218
        v_mul_f32 v75, s34, v219
        v_mul_f32 v76, s34, v220
        v_mul_f32 v77, s34, v221
        v_mul_f32 v78, s34, v222
        v_mul_f32 v79, s34, v223
        v_add_f32 v32, v32, v64
        v_add_f32 v33, v33, v65
        v_add_f32 v34, v34, v66
        v_add_f32 v35, v35, v67
        v_add_f32 v36, v36, v68
        v_add_f32 v37, v37, v69
        v_add_f32 v38, v38, v70
        v_add_f32 v39, v39, v71
        v_add_f32 v40, v40, v72
        v_add_f32 v41, v41, v73
        v_add_f32 v42, v42, v74
        v_add_f32 v43, v43, v75
        v_add_f32 v44, v44, v76
        v_add_f32 v45, v45, v77
        v_add_f32 v46, v46, v78
        v_add_f32 v47, v47, v79
        v_mul_f32 v48, s30, v160
        v_mul_f32 v49, s30, v161
        v_mul_f32 v50, s30, v162
        v_mul_f32 v51, s30, v163
        v_mul_f32 v52, s30, v164
        v_mul_f32 v53, s30, v165
        v_mul_f32 v54, s30, v166
        v_mul_f32 v55, s30, v167
        v_mul_f32 v56, s30, v168
        v_mul_f32 v57, s30, v169
        v_mul_f32 v58, s30, v170
        v_mul_f32 v59, s30, v171
        v_mul_f32 v60, s30, v172
        v_mul_f32 v61, s30, v173
        v_mul_f32 v62, s30, v174
        v_mul_f32 v63, s30, v175
        v_mul_f32 v64, s31, v176
        v_mul_f32 v65, s31, v177
        v_mul_f32 v66, s31, v178
        v_mul_f32 v67, s31, v179
        v_mul_f32 v68, s31, v180
        v_mul_f32 v69, s31, v181
        v_mul_f32 v70, s31, v182
        v_mul_f32 v71, s31, v183
        v_mul_f32 v72, s31, v184
        v_mul_f32 v73, s31, v185
        v_mul_f32 v74, s31, v186
        v_mul_f32 v75, s31, v187
        v_mul_f32 v76, s31, v188
        v_mul_f32 v77, s31, v189
        v_mul_f32 v78, s31, v190
        v_mul_f32 v79, s31, v191
        v_add_f32 v48, v48, v64
        v_add_f32 v49, v49, v65
        v_add_f32 v50, v50, v66
        v_add_f32 v51, v51, v67
        v_add_f32 v52, v52, v68
        v_add_f32 v53, v53, v69
        v_add_f32 v54, v54, v70
        v_add_f32 v55, v55, v71
        v_add_f32 v56, v56, v72
        v_add_f32 v57, v57, v73
        v_add_f32 v58, v58, v74
        v_add_f32 v59, v59, v75
        v_add_f32 v60, v60, v76
        v_add_f32 v61, v61, v77
        v_add_f32 v62, v62, v78
        v_add_f32 v63, v63, v79
        v_mul_f32 v64, s32, v192
        v_mul_f32 v65, s32, v193
        v_mul_f32 v66, s32, v194
        v_mul_f32 v67, s32, v195
        v_mul_f32 v68, s32, v196
        v_mul_f32 v69, s32, v197
        v_mul_f32 v70, s32, v198
        v_mul_f32 v71, s32, v199
        v_mul_f32 v72, s32, v200
        v_mul_f32 v73, s32, v201
        v_mul_f32 v74, s32, v202
        v_mul_f32 v75, s32, v203
        v_mul_f32 v76, s32, v204
        v_mul_f32 v77, s32, v205
        v_mul_f32 v78, s32, v206
        v_mul_f32 v79, s32, v207
        v_add_f32 v48, v48, v64
        v_add_f32 v49, v49, v65
        v_add_f32 v50, v50, v66
        v_add_f32 v51, v51, v67
        v_add_f32 v52, v52, v68
        v_add_f32 v53, v53, v69
        v_add_f32 v54, v54, v70
        v_add_f32 v55, v55, v71
        v_add_f32 v56, v56, v72
        v_add_f32 v57, v57, v73
        v_add_f32 v58, v58, v74
        v_add_f32 v59, v59, v75
        v_add_f32 v60, v60, v76
        v_add_f32 v61, v61, v77
        v_add_f32 v62, v62, v78
        v_add_f32 v63, v63, v79
        v_mul_f32 v64, s35, v208
        v_mul_f32 v65, s35, v209
        v_mul_f32 v66, s35, v210
        v_mul_f32 v67, s35, v211
        v_mul_f32 v68, s35, v212
        v_mul_f32 v69, s35, v213
        v_mul_f32 v70, s35, v214
        v_mul_f32 v71, s35, v215
        v_mul_f32 v72, s35, v216
        v_mul_f32 v73, s35, v217
        v_mul_f32 v74, s35, v218
        v_mul_f32 v75, s35, v219
        v_mul_f32 v76, s35, v220
        v_mul_f32 v77, s35, v221
        v_mul_f32 v78, s35, v222
        v_mul_f32 v79, s35, v223
        v_add_f32 v48, v48, v64
        v_add_f32 v49, v49, v65
        v_add_f32 v50, v50, v66
        v_add_f32 v51, v51, v67
        v_add_f32 v52, v52, v68
        v_add_f32 v53, v53, v69
        v_add_f32 v54, v54, v70
        v_add_f32 v55, v55, v71
        v_add_f32 v56, v56, v72
        v_add_f32 v57, v57, v73
        v_add_f32 v58, v58, v74
        v_add_f32 v59, v59, v75
        v_add_f32 v60, v60, v76
        v_add_f32 v61, v61, v77
        v_add_f32 v62, v62, v78
        v_add_f32 v63, v63, v79
.Lmixed_both1:
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:768
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:832
        global_store_dwordx4 v1, v[48:51], s[4:5] offset:896
        global_store_dwordx4 v1, v[20:23], s[4:5] offset:960
        global_store_dwordx4 v1, v[36:39], s[4:5] offset:1024
        global_store_dwordx4 v1, v[52:55], s[4:5] offset:1088
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:1152
        global_store_dwordx4 v1, v[40:43], s[4:5] offset:1216
        global_store_dwordx4 v1, v[56:59], s[4:5] offset:1280
        global_store_dwordx4 v1, v[28:31], s[4:5] offset:1344
        global_store_dwordx4 v1, v[44:47], s[4:5] offset:1408
        global_store_dwordx4 v1, v[60:63], s[4:5] offset:1472
        v_mul_f32 v64, s36, v16
        v_mul_f32 v65, s36, v17
        v_mul_f32 v66, s36, v18
        v_mul_f32 v67, s36, v19
        v_mul_f32 v68, s36, v20
        v_mul_f32 v69, s36, v21
        v_mul_f32 v70, s36, v22
        v_mul_f32 v71, s36, v23
        v_mul_f32 v72, s36, v24
        v_mul_f32 v73, s36, v25
        v_mul_f32 v74, s36, v26
        v_mul_f32 v75, s36, v27
        v_mul_f32 v76, s36, v28
        v_mul_f32 v77, s36, v29
        v_mul_f32 v78, s36, v30
        v_mul_f32 v79, s36, v31
        v_mul_f32 v160, s37, v32
        v_mul_f32 v161, s37, v33
        v_mul_f32 v162, s37, v34
        v_mul_f32 v163, s37, v35
        v_mul_f32 v164, s37, v36
        v_mul_f32 v165, s37, v37
        v_mul_f32 v166, s37, v38
        v_mul_f32 v167, s37, v39
        v_mul_f32 v168, s37, v40
        v_mul_f32 v169, s37, v41
        v_mul_f32 v170, s37, v42
        v_mul_f32 v171, s37, v43
        v_mul_f32 v172, s37, v44
        v_mul_f32 v173, s37, v45
        v_mul_f32 v174, s37, v46
        v_mul_f32 v175, s37, v47
        v_add_f32 v64, v64, v160
        v_add_f32 v65, v65, v161
        v_add_f32 v66, v66, v162
        v_add_f32 v67, v67, v163
        v_add_f32 v68, v68, v164
        v_add_f32 v69, v69, v165
        v_add_f32 v70, v70, v166
        v_add_f32 v71, v71, v167
        v_add_f32 v72, v72, v168
        v_add_f32 v73, v73, v169
        v_add_f32 v74, v74, v170
        v_add_f32 v75, v75, v171
        v_add_f32 v76, v76, v172
        v_add_f32 v77, v77, v173
        v_add_f32 v78, v78, v174
        v_add_f32 v79, v79, v175
        v_mul_f32 v160, s38, v48
        v_mul_f32 v161, s38, v49
        v_mul_f32 v162, s38, v50
        v_mul_f32 v163, s38, v51
        v_mul_f32 v164, s38, v52
        v_mul_f32 v165, s38, v53
        v_mul_f32 v166, s38, v54
        v_mul_f32 v167, s38, v55
        v_mul_f32 v168, s38, v56
        v_mul_f32 v169, s38, v57
        v_mul_f32 v170, s38, v58
        v_mul_f32 v171, s38, v59
        v_mul_f32 v172, s38, v60
        v_mul_f32 v173, s38, v61
        v_mul_f32 v174, s38, v62
        v_mul_f32 v175, s38, v63
        v_add_f32 v64, v64, v160
        v_add_f32 v65, v65, v161
        v_add_f32 v66, v66, v162
        v_add_f32 v67, v67, v163
        v_add_f32 v68, v68, v164
        v_add_f32 v69, v69, v165
        v_add_f32 v70, v70, v166
        v_add_f32 v71, v71, v167
        v_add_f32 v72, v72, v168
        v_add_f32 v73, v73, v169
        v_add_f32 v74, v74, v170
        v_add_f32 v75, v75, v171
        v_add_f32 v76, v76, v172
        v_add_f32 v77, v77, v173
        v_add_f32 v78, v78, v174
        v_add_f32 v79, v79, v175
        v_mul_f32 v160, v64, v64
        v_mul_f32 v161, v65, v65
        v_mul_f32 v162, v66, v66
        v_mul_f32 v163, v67, v67
        v_mul_f32 v164, v68, v68
        v_mul_f32 v165, v69, v69
        v_mul_f32 v166, v70, v70
        v_mul_f32 v167, v71, v71
        v_mul_f32 v168, v72, v72
        v_mul_f32 v169, v73, v73
        v_mul_f32 v170, v74, v74
        v_mul_f32 v171, v75, v75
        v_mul_f32 v172, v76, v76
        v_mul_f32 v173, v77, v77
        v_mul_f32 v174, v78, v78
        v_mul_f32 v175, v79, v79
        global_store_dwordx4 v2, v[64:67], s[10:11] offset:256
        global_store_dwordx4 v2, v[68:71], s[10:11] offset:320
        global_store_dwordx4 v2, v[72:75], s[10:11] offset:384
        global_store_dwordx4 v2, v[76:79], s[10:11] offset:448
        v_add_f32_dpp v14, v14, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v161
        v_add_f32 v14, v14, v162
        v_add_f32 v14, v14, v163
        v_add_f32_dpp v14, v14, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v161
        v_add_f32 v14, v14, v162
        v_add_f32 v14, v14, v163
        v_add_f32_dpp v14, v14, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v161
        v_add_f32 v14, v14, v162
        v_add_f32 v14, v14, v163
        v_add_f32_dpp v14, v14, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v161
        v_add_f32 v14, v14, v162
        v_add_f32 v14, v14, v163
        v_add_f32_dpp v14, v14, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v165
        v_add_f32 v14, v14, v166
        v_add_f32 v14, v14, v167
        v_add_f32_dpp v14, v14, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v165
        v_add_f32 v14, v14, v166
        v_add_f32 v14, v14, v167
        v_add_f32_dpp v14, v14, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v165
        v_add_f32 v14, v14, v166
        v_add_f32 v14, v14, v167
        v_add_f32_dpp v14, v14, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v165
        v_add_f32 v14, v14, v166
        v_add_f32 v14, v14, v167
        v_add_f32_dpp v14, v14, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v169
        v_add_f32 v14, v14, v170
        v_add_f32 v14, v14, v171
        v_add_f32_dpp v14, v14, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v169
        v_add_f32 v14, v14, v170
        v_add_f32 v14, v14, v171
        v_add_f32_dpp v14, v14, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v169
        v_add_f32 v14, v14, v170
        v_add_f32 v14, v14, v171
        v_add_f32_dpp v14, v14, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v169
        v_add_f32 v14, v14, v170
        v_add_f32 v14, v14, v171
        v_add_f32_dpp v14, v14, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v173
        v_add_f32 v14, v14, v174
        v_add_f32 v14, v14, v175
        v_add_f32_dpp v14, v14, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v173
        v_add_f32 v14, v14, v174
        v_add_f32 v14, v14, v175
        v_add_f32_dpp v14, v14, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v173
        v_add_f32 v14, v14, v174
        v_add_f32 v14, v14, v175
        v_add_f32_dpp v14, v14, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v173
        v_add_f32 v14, v14, v174
        v_add_f32 v14, v14, v175
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lnext_both1
        v_mul_f32 v64, s39, v16
        v_mul_f32 v65, s39, v17
        v_mul_f32 v66, s39, v18
        v_mul_f32 v67, s39, v19
        v_mul_f32 v68, s39, v20
        v_mul_f32 v69, s39, v21
        v_mul_f32 v70, s39, v22
        v_mul_f32 v71, s39, v23
        v_mul_f32 v72, s39, v24
        v_mul_f32 v73, s39, v25
        v_mul_f32 v74, s39, v26
        v_mul_f32 v75, s39, v27
        v_mul_f32 v76, s39, v28
        v_mul_f32 v77, s39, v29
        v_mul_f32 v78, s39, v30
        v_mul_f32 v79, s39, v31
        v_mul_f32 v160, s40, v32
        v_mul_f32 v161, s40, v33
        v_mul_f32 v162, s40, v34
        v_mul_f32 v163, s40, v35
        v_mul_f32 v164, s40, v36
        v_mul_f32 v165, s40, v37
        v_mul_f32 v166, s40, v38
        v_mul_f32 v167, s40, v39
        v_mul_f32 v168, s40, v40
        v_mul_f32 v169, s40, v41
        v_mul_f32 v170, s40, v42
        v_mul_f32 v171, s40, v43
        v_mul_f32 v172, s40, v44
        v_mul_f32 v173, s40, v45
        v_mul_f32 v174, s40, v46
        v_mul_f32 v175, s40, v47
        v_add_f32 v64, v64, v160
        v_add_f32 v65, v65, v161
        v_add_f32 v66, v66, v162
        v_add_f32 v67, v67, v163
        v_add_f32 v68, v68, v164
        v_add_f32 v69, v69, v165
        v_add_f32 v70, v70, v166
        v_add_f32 v71, v71, v167
        v_add_f32 v72, v72, v168
        v_add_f32 v73, v73, v169
        v_add_f32 v74, v74, v170
        v_add_f32 v75, v75, v171
        v_add_f32 v76, v76, v172
        v_add_f32 v77, v77, v173
        v_add_f32 v78, v78, v174
        v_add_f32 v79, v79, v175
        v_mul_f32 v160, s41, v48
        v_mul_f32 v161, s41, v49
        v_mul_f32 v162, s41, v50
        v_mul_f32 v163, s41, v51
        v_mul_f32 v164, s41, v52
        v_mul_f32 v165, s41, v53
        v_mul_f32 v166, s41, v54
        v_mul_f32 v167, s41, v55
        v_mul_f32 v168, s41, v56
        v_mul_f32 v169, s41, v57
        v_mul_f32 v170, s41, v58
        v_mul_f32 v171, s41, v59
        v_mul_f32 v172, s41, v60
        v_mul_f32 v173, s41, v61
        v_mul_f32 v174, s41, v62
        v_mul_f32 v175, s41, v63
        v_add_f32 v64, v64, v160
        v_add_f32 v65, v65, v161
        v_add_f32 v66, v66, v162
        v_add_f32 v67, v67, v163
        v_add_f32 v68, v68, v164
        v_add_f32 v69, v69, v165
        v_add_f32 v70, v70, v166
        v_add_f32 v71, v71, v167
        v_add_f32 v72, v72, v168
        v_add_f32 v73, v73, v169
        v_add_f32 v74, v74, v170
        v_add_f32 v75, v75, v171
        v_add_f32 v76, v76, v172
        v_add_f32 v77, v77, v173
        v_add_f32 v78, v78, v174
        v_add_f32 v79, v79, v175
        v_mul_f32 v160, v64, v64
        v_mul_f32 v161, v65, v65
        v_mul_f32 v162, v66, v66
        v_mul_f32 v163, v67, v67
        v_mul_f32 v164, v68, v68
        v_mul_f32 v165, v69, v69
        v_mul_f32 v166, v70, v70
        v_mul_f32 v167, v71, v71
        v_mul_f32 v168, v72, v72
        v_mul_f32 v169, v73, v73
        v_mul_f32 v170, v74, v74
        v_mul_f32 v171, v75, v75
        v_mul_f32 v172, v76, v76
        v_mul_f32 v173, v77, v77
        v_mul_f32 v174, v78, v78
        v_mul_f32 v175, v79, v79
        global_store_dwordx4 v2, v[64:67], s[12:13] offset:256
        global_store_dwordx4 v2, v[68:71], s[12:13] offset:320
        global_store_dwordx4 v2, v[72:75], s[12:13] offset:384
        global_store_dwordx4 v2, v[76:79], s[12:13] offset:448
        v_add_f32_dpp v15, v15, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v161
        v_add_f32 v15, v15, v162
        v_add_f32 v15, v15, v163
        v_add_f32_dpp v15, v15, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v161
        v_add_f32 v15, v15, v162
        v_add_f32 v15, v15, v163
        v_add_f32_dpp v15, v15, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v161
        v_add_f32 v15, v15, v162
        v_add_f32 v15, v15, v163
        v_add_f32_dpp v15, v15, v160 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v161
        v_add_f32 v15, v15, v162
        v_add_f32 v15, v15, v163
        v_add_f32_dpp v15, v15, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v165
        v_add_f32 v15, v15, v166
        v_add_f32 v15, v15, v167
        v_add_f32_dpp v15, v15, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v165
        v_add_f32 v15, v15, v166
        v_add_f32 v15, v15, v167
        v_add_f32_dpp v15, v15, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v165
        v_add_f32 v15, v15, v166
        v_add_f32 v15, v15, v167
        v_add_f32_dpp v15, v15, v164 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v165
        v_add_f32 v15, v15, v166
        v_add_f32 v15, v15, v167
        v_add_f32_dpp v15, v15, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v169
        v_add_f32 v15, v15, v170
        v_add_f32 v15, v15, v171
        v_add_f32_dpp v15, v15, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v169
        v_add_f32 v15, v15, v170
        v_add_f32 v15, v15, v171
        v_add_f32_dpp v15, v15, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v169
        v_add_f32 v15, v15, v170
        v_add_f32 v15, v15, v171
        v_add_f32_dpp v15, v15, v168 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v169
        v_add_f32 v15, v15, v170
        v_add_f32 v15, v15, v171
        v_add_f32_dpp v15, v15, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v173
        v_add_f32 v15, v15, v174
        v_add_f32 v15, v15, v175
        v_add_f32_dpp v15, v15, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v173
        v_add_f32 v15, v15, v174
        v_add_f32 v15, v15, v175
        v_add_f32_dpp v15, v15, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v173
        v_add_f32 v15, v15, v174
        v_add_f32 v15, v15, v175
        v_add_f32_dpp v15, v15, v172 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v173
        v_add_f32 v15, v15, v174
        v_add_f32 v15, v15, v175
.Lnext_both1:
        s_add_u32 s4, s4, 1536
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u64 s[12:13], 0
        s_cselect_b32 s43, 0, 512
        s_add_u32 s6, s6, 512
        s_addc_u32 s7, s7, 0
        s_add_u32 s8, s8, 512
        s_addc_u32 s9, s9, 0
        s_add_u32 s10, s10, 512
        s_addc_u32 s11, s11, 0
        s_wait_alu 0xfffe
        s_add_u32 s12, s12, s43
        s_addc_u32 s13, s13, 0
        s_sub_u32 s47, s47, 1
        s_cmp_lg_u32 s47, 0
        s_cbranch_scc1 .Lwalk_both
.Lread:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32_dpp v14, v14 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v15, v15 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
        s_mov_b32 s46, exec_lo
        v_cmpx_class_f32 v14, 0x207
        v_mov_b32 v7, 1
        global_store_dword v4, v7, s[20:21]
        s_mov_b32 exec_lo, s46
        s_mov_b32 s46, exec_lo
        v_cmpx_class_f32 v15, 0x207
        v_mov_b32 v7, 1
        global_store_dword v4, v7, s[20:21]
        s_mov_b32 exec_lo, s46
        v_mov_b32 v6, 0x45400000
        v_div_scale_f32 v8, null, v6, v6, v14
        v_rcp_f32 v9, v8
        v_xor_b32 v8, 0x80000000, v8
        v_fma_f32 v10, v8, v9, 1.0
        v_fmac_f32 v9, v10, v9
        v_div_scale_f32 v10, vcc_lo, v14, v6, v14
        v_mul_f32 v11, v10, v9
        v_fma_f32 v12, v8, v11, v10
        v_fmac_f32 v11, v12, v9
        v_fmac_f32 v10, v8, v11
        v_div_fmas_f32 v8, v10, v9, v11
        v_div_fixup_f32 v7, v8, v6, v14
        v_add_f32 v7, 0x3727c5ac, v7
        v_sqrt_f32 v8, v7
        v_add_nc_u32 v9, -1, v8
        v_add_nc_u32 v10, 1, v8
        v_fma_f32 v11, -v9, v8, v7
        v_cmp_ge_f32 vcc_lo, 0, v11
        v_fma_f32 v11, -v10, v8, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v10, vcc_lo
        v_mov_b32 v7, 1.0
        v_div_scale_f32 v9, null, v8, v8, v7
        v_rcp_f32 v10, v9
        v_xor_b32 v9, 0x80000000, v9
        v_fma_f32 v11, v9, v10, 1.0
        v_fmac_f32 v10, v11, v10
        v_div_scale_f32 v11, vcc_lo, v7, v8, v7
        v_mul_f32 v12, v11, v10
        v_fma_f32 v13, v9, v12, v11
        v_fmac_f32 v12, v13, v10
        v_fmac_f32 v11, v9, v12
        s_wait_alu 0xfffd
        v_div_fmas_f32 v9, v11, v10, v12
        v_div_fixup_f32 v5, v9, v8, v7
        global_load_dwordx4 v[80:83], v2, s[48:49] offset:0
        global_load_dwordx4 v[96:99], v3, s[16:17] offset:0
        global_load_dwordx4 v[84:87], v2, s[48:49] offset:64
        global_load_dwordx4 v[100:103], v3, s[16:17] offset:64
        global_load_dwordx4 v[88:91], v2, s[48:49] offset:128
        global_load_dwordx4 v[104:107], v3, s[16:17] offset:128
        global_load_dwordx4 v[92:95], v2, s[48:49] offset:192
        global_load_dwordx4 v[108:111], v3, s[16:17] offset:192
        global_load_dwordx4 v[112:115], v2, s[48:49] offset:256
        global_load_dwordx4 v[128:131], v3, s[16:17] offset:256
        global_load_dwordx4 v[116:119], v2, s[48:49] offset:320
        global_load_dwordx4 v[132:135], v3, s[16:17] offset:320
        global_load_dwordx4 v[120:123], v2, s[48:49] offset:384
        global_load_dwordx4 v[136:139], v3, s[16:17] offset:384
        global_load_dwordx4 v[124:127], v2, s[48:49] offset:448
        global_load_dwordx4 v[140:143], v3, s[16:17] offset:448
        global_load_dwordx4 v[144:147], v2, s[48:49] offset:512
        global_load_dwordx4 v[160:163], v3, s[16:17] offset:512
        global_load_dwordx4 v[148:151], v2, s[48:49] offset:576
        global_load_dwordx4 v[164:167], v3, s[16:17] offset:576
        global_load_dwordx4 v[152:155], v2, s[48:49] offset:640
        global_load_dwordx4 v[168:171], v3, s[16:17] offset:640
        global_load_dwordx4 v[156:159], v2, s[48:49] offset:704
        global_load_dwordx4 v[172:175], v3, s[16:17] offset:704
        global_load_dwordx4 v[176:179], v2, s[48:49] offset:768
        global_load_dwordx4 v[192:195], v3, s[16:17] offset:768
        global_load_dwordx4 v[180:183], v2, s[48:49] offset:832
        global_load_dwordx4 v[196:199], v3, s[16:17] offset:832
        global_load_dwordx4 v[184:187], v2, s[48:49] offset:896
        global_load_dwordx4 v[200:203], v3, s[16:17] offset:896
        global_load_dwordx4 v[188:191], v2, s[48:49] offset:960
        global_load_dwordx4 v[204:207], v3, s[16:17] offset:960
        s_mov_b32 s47, 12
.Lnorm:
        s_wait_loadcnt 0x18
        v_mul_f32 v80, v80, v5
        v_mul_f32 v81, v81, v5
        v_mul_f32 v82, v82, v5
        v_mul_f32 v83, v83, v5
        v_mul_f32 v84, v84, v5
        v_mul_f32 v85, v85, v5
        v_mul_f32 v86, v86, v5
        v_mul_f32 v87, v87, v5
        v_mul_f32 v88, v88, v5
        v_mul_f32 v89, v89, v5
        v_mul_f32 v90, v90, v5
        v_mul_f32 v91, v91, v5
        v_mul_f32 v92, v92, v5
        v_mul_f32 v93, v93, v5
        v_mul_f32 v94, v94, v5
        v_mul_f32 v95, v95, v5
        v_mul_f32 v80, v80, v96
        v_mul_f32 v81, v81, v97
        v_mul_f32 v82, v82, v98
        v_mul_f32 v83, v83, v99
        v_mul_f32 v84, v84, v100
        v_mul_f32 v85, v85, v101
        v_mul_f32 v86, v86, v102
        v_mul_f32 v87, v87, v103
        v_mul_f32 v88, v88, v104
        v_mul_f32 v89, v89, v105
        v_mul_f32 v90, v90, v106
        v_mul_f32 v91, v91, v107
        v_mul_f32 v92, v92, v108
        v_mul_f32 v93, v93, v109
        v_mul_f32 v94, v94, v110
        v_mul_f32 v95, v95, v111
        global_store_dwordx4 v2, v[80:83], s[48:49] offset:0
        global_store_dwordx4 v2, v[84:87], s[48:49] offset:64
        global_store_dwordx4 v2, v[88:91], s[48:49] offset:128
        global_store_dwordx4 v2, v[92:95], s[48:49] offset:192
        global_load_dwordx4 v[80:83], v2, s[48:49] offset:1024
        global_load_dwordx4 v[96:99], v3, s[16:17] offset:1024
        global_load_dwordx4 v[84:87], v2, s[48:49] offset:1088
        global_load_dwordx4 v[100:103], v3, s[16:17] offset:1088
        global_load_dwordx4 v[88:91], v2, s[48:49] offset:1152
        global_load_dwordx4 v[104:107], v3, s[16:17] offset:1152
        global_load_dwordx4 v[92:95], v2, s[48:49] offset:1216
        global_load_dwordx4 v[108:111], v3, s[16:17] offset:1216
        s_wait_loadcnt 0x18
        v_mul_f32 v112, v112, v5
        v_mul_f32 v113, v113, v5
        v_mul_f32 v114, v114, v5
        v_mul_f32 v115, v115, v5
        v_mul_f32 v116, v116, v5
        v_mul_f32 v117, v117, v5
        v_mul_f32 v118, v118, v5
        v_mul_f32 v119, v119, v5
        v_mul_f32 v120, v120, v5
        v_mul_f32 v121, v121, v5
        v_mul_f32 v122, v122, v5
        v_mul_f32 v123, v123, v5
        v_mul_f32 v124, v124, v5
        v_mul_f32 v125, v125, v5
        v_mul_f32 v126, v126, v5
        v_mul_f32 v127, v127, v5
        v_mul_f32 v112, v112, v128
        v_mul_f32 v113, v113, v129
        v_mul_f32 v114, v114, v130
        v_mul_f32 v115, v115, v131
        v_mul_f32 v116, v116, v132
        v_mul_f32 v117, v117, v133
        v_mul_f32 v118, v118, v134
        v_mul_f32 v119, v119, v135
        v_mul_f32 v120, v120, v136
        v_mul_f32 v121, v121, v137
        v_mul_f32 v122, v122, v138
        v_mul_f32 v123, v123, v139
        v_mul_f32 v124, v124, v140
        v_mul_f32 v125, v125, v141
        v_mul_f32 v126, v126, v142
        v_mul_f32 v127, v127, v143
        global_store_dwordx4 v2, v[112:115], s[48:49] offset:256
        global_store_dwordx4 v2, v[116:119], s[48:49] offset:320
        global_store_dwordx4 v2, v[120:123], s[48:49] offset:384
        global_store_dwordx4 v2, v[124:127], s[48:49] offset:448
        global_load_dwordx4 v[112:115], v2, s[48:49] offset:1280
        global_load_dwordx4 v[128:131], v3, s[16:17] offset:1280
        global_load_dwordx4 v[116:119], v2, s[48:49] offset:1344
        global_load_dwordx4 v[132:135], v3, s[16:17] offset:1344
        global_load_dwordx4 v[120:123], v2, s[48:49] offset:1408
        global_load_dwordx4 v[136:139], v3, s[16:17] offset:1408
        global_load_dwordx4 v[124:127], v2, s[48:49] offset:1472
        global_load_dwordx4 v[140:143], v3, s[16:17] offset:1472
        s_wait_loadcnt 0x18
        v_mul_f32 v144, v144, v5
        v_mul_f32 v145, v145, v5
        v_mul_f32 v146, v146, v5
        v_mul_f32 v147, v147, v5
        v_mul_f32 v148, v148, v5
        v_mul_f32 v149, v149, v5
        v_mul_f32 v150, v150, v5
        v_mul_f32 v151, v151, v5
        v_mul_f32 v152, v152, v5
        v_mul_f32 v153, v153, v5
        v_mul_f32 v154, v154, v5
        v_mul_f32 v155, v155, v5
        v_mul_f32 v156, v156, v5
        v_mul_f32 v157, v157, v5
        v_mul_f32 v158, v158, v5
        v_mul_f32 v159, v159, v5
        v_mul_f32 v144, v144, v160
        v_mul_f32 v145, v145, v161
        v_mul_f32 v146, v146, v162
        v_mul_f32 v147, v147, v163
        v_mul_f32 v148, v148, v164
        v_mul_f32 v149, v149, v165
        v_mul_f32 v150, v150, v166
        v_mul_f32 v151, v151, v167
        v_mul_f32 v152, v152, v168
        v_mul_f32 v153, v153, v169
        v_mul_f32 v154, v154, v170
        v_mul_f32 v155, v155, v171
        v_mul_f32 v156, v156, v172
        v_mul_f32 v157, v157, v173
        v_mul_f32 v158, v158, v174
        v_mul_f32 v159, v159, v175
        global_store_dwordx4 v2, v[144:147], s[48:49] offset:512
        global_store_dwordx4 v2, v[148:151], s[48:49] offset:576
        global_store_dwordx4 v2, v[152:155], s[48:49] offset:640
        global_store_dwordx4 v2, v[156:159], s[48:49] offset:704
        global_load_dwordx4 v[144:147], v2, s[48:49] offset:1536
        global_load_dwordx4 v[160:163], v3, s[16:17] offset:1536
        global_load_dwordx4 v[148:151], v2, s[48:49] offset:1600
        global_load_dwordx4 v[164:167], v3, s[16:17] offset:1600
        global_load_dwordx4 v[152:155], v2, s[48:49] offset:1664
        global_load_dwordx4 v[168:171], v3, s[16:17] offset:1664
        global_load_dwordx4 v[156:159], v2, s[48:49] offset:1728
        global_load_dwordx4 v[172:175], v3, s[16:17] offset:1728
        s_wait_loadcnt 0x18
        v_mul_f32 v176, v176, v5
        v_mul_f32 v177, v177, v5
        v_mul_f32 v178, v178, v5
        v_mul_f32 v179, v179, v5
        v_mul_f32 v180, v180, v5
        v_mul_f32 v181, v181, v5
        v_mul_f32 v182, v182, v5
        v_mul_f32 v183, v183, v5
        v_mul_f32 v184, v184, v5
        v_mul_f32 v185, v185, v5
        v_mul_f32 v186, v186, v5
        v_mul_f32 v187, v187, v5
        v_mul_f32 v188, v188, v5
        v_mul_f32 v189, v189, v5
        v_mul_f32 v190, v190, v5
        v_mul_f32 v191, v191, v5
        v_mul_f32 v176, v176, v192
        v_mul_f32 v177, v177, v193
        v_mul_f32 v178, v178, v194
        v_mul_f32 v179, v179, v195
        v_mul_f32 v180, v180, v196
        v_mul_f32 v181, v181, v197
        v_mul_f32 v182, v182, v198
        v_mul_f32 v183, v183, v199
        v_mul_f32 v184, v184, v200
        v_mul_f32 v185, v185, v201
        v_mul_f32 v186, v186, v202
        v_mul_f32 v187, v187, v203
        v_mul_f32 v188, v188, v204
        v_mul_f32 v189, v189, v205
        v_mul_f32 v190, v190, v206
        v_mul_f32 v191, v191, v207
        global_store_dwordx4 v2, v[176:179], s[48:49] offset:768
        global_store_dwordx4 v2, v[180:183], s[48:49] offset:832
        global_store_dwordx4 v2, v[184:187], s[48:49] offset:896
        global_store_dwordx4 v2, v[188:191], s[48:49] offset:960
        global_load_dwordx4 v[176:179], v2, s[48:49] offset:1792
        global_load_dwordx4 v[192:195], v3, s[16:17] offset:1792
        global_load_dwordx4 v[180:183], v2, s[48:49] offset:1856
        global_load_dwordx4 v[196:199], v3, s[16:17] offset:1856
        global_load_dwordx4 v[184:187], v2, s[48:49] offset:1920
        global_load_dwordx4 v[200:203], v3, s[16:17] offset:1920
        global_load_dwordx4 v[188:191], v2, s[48:49] offset:1984
        global_load_dwordx4 v[204:207], v3, s[16:17] offset:1984
        s_add_u32 s48, s48, 1024
        s_addc_u32 s49, s49, 0
        s_add_u32 s16, s16, 1024
        s_addc_u32 s17, s17, 0
        s_sub_u32 s47, s47, 1
        s_cmp_lg_u32 s47, 0
        s_cbranch_scc1 .Lnorm
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_eq_u64 s[50:51], 0
        s_cbranch_scc1 .Ldone
        v_mov_b32 v6, 0x45400000
        v_div_scale_f32 v8, null, v6, v6, v15
        v_rcp_f32 v9, v8
        v_xor_b32 v8, 0x80000000, v8
        v_fma_f32 v10, v8, v9, 1.0
        v_fmac_f32 v9, v10, v9
        v_div_scale_f32 v10, vcc_lo, v15, v6, v15
        v_mul_f32 v11, v10, v9
        v_fma_f32 v12, v8, v11, v10
        v_fmac_f32 v11, v12, v9
        v_fmac_f32 v10, v8, v11
        s_wait_alu 0xfffd
        v_div_fmas_f32 v8, v10, v9, v11
        v_div_fixup_f32 v7, v8, v6, v15
        v_add_f32 v7, 0x3727c5ac, v7
        v_sqrt_f32 v8, v7
        v_add_nc_u32 v9, -1, v8
        v_add_nc_u32 v10, 1, v8
        v_fma_f32 v11, -v9, v8, v7
        v_cmp_ge_f32 vcc_lo, 0, v11
        v_fma_f32 v11, -v10, v8, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v10, vcc_lo
        v_mov_b32 v7, 1.0
        v_div_scale_f32 v9, null, v8, v8, v7
        v_rcp_f32 v10, v9
        v_xor_b32 v9, 0x80000000, v9
        v_fma_f32 v11, v9, v10, 1.0
        v_fmac_f32 v10, v11, v10
        v_div_scale_f32 v11, vcc_lo, v7, v8, v7
        v_mul_f32 v12, v11, v10
        v_fma_f32 v13, v9, v12, v11
        v_fmac_f32 v12, v13, v10
        v_fmac_f32 v11, v9, v12
        s_wait_alu 0xfffd
        v_div_fmas_f32 v9, v11, v10, v12
        v_div_fixup_f32 v5, v9, v8, v7
        global_load_dwordx4 v[80:83], v2, s[50:51] offset:0
        global_load_dwordx4 v[96:99], v3, s[18:19] offset:0
        global_load_dwordx4 v[84:87], v2, s[50:51] offset:64
        global_load_dwordx4 v[100:103], v3, s[18:19] offset:64
        global_load_dwordx4 v[88:91], v2, s[50:51] offset:128
        global_load_dwordx4 v[104:107], v3, s[18:19] offset:128
        global_load_dwordx4 v[92:95], v2, s[50:51] offset:192
        global_load_dwordx4 v[108:111], v3, s[18:19] offset:192
        global_load_dwordx4 v[112:115], v2, s[50:51] offset:256
        global_load_dwordx4 v[128:131], v3, s[18:19] offset:256
        global_load_dwordx4 v[116:119], v2, s[50:51] offset:320
        global_load_dwordx4 v[132:135], v3, s[18:19] offset:320
        global_load_dwordx4 v[120:123], v2, s[50:51] offset:384
        global_load_dwordx4 v[136:139], v3, s[18:19] offset:384
        global_load_dwordx4 v[124:127], v2, s[50:51] offset:448
        global_load_dwordx4 v[140:143], v3, s[18:19] offset:448
        global_load_dwordx4 v[144:147], v2, s[50:51] offset:512
        global_load_dwordx4 v[160:163], v3, s[18:19] offset:512
        global_load_dwordx4 v[148:151], v2, s[50:51] offset:576
        global_load_dwordx4 v[164:167], v3, s[18:19] offset:576
        global_load_dwordx4 v[152:155], v2, s[50:51] offset:640
        global_load_dwordx4 v[168:171], v3, s[18:19] offset:640
        global_load_dwordx4 v[156:159], v2, s[50:51] offset:704
        global_load_dwordx4 v[172:175], v3, s[18:19] offset:704
        global_load_dwordx4 v[176:179], v2, s[50:51] offset:768
        global_load_dwordx4 v[192:195], v3, s[18:19] offset:768
        global_load_dwordx4 v[180:183], v2, s[50:51] offset:832
        global_load_dwordx4 v[196:199], v3, s[18:19] offset:832
        global_load_dwordx4 v[184:187], v2, s[50:51] offset:896
        global_load_dwordx4 v[200:203], v3, s[18:19] offset:896
        global_load_dwordx4 v[188:191], v2, s[50:51] offset:960
        global_load_dwordx4 v[204:207], v3, s[18:19] offset:960
        s_mov_b32 s47, 12
.Lsecond:
        s_wait_loadcnt 0x18
        v_mul_f32 v80, v80, v5
        v_mul_f32 v81, v81, v5
        v_mul_f32 v82, v82, v5
        v_mul_f32 v83, v83, v5
        v_mul_f32 v84, v84, v5
        v_mul_f32 v85, v85, v5
        v_mul_f32 v86, v86, v5
        v_mul_f32 v87, v87, v5
        v_mul_f32 v88, v88, v5
        v_mul_f32 v89, v89, v5
        v_mul_f32 v90, v90, v5
        v_mul_f32 v91, v91, v5
        v_mul_f32 v92, v92, v5
        v_mul_f32 v93, v93, v5
        v_mul_f32 v94, v94, v5
        v_mul_f32 v95, v95, v5
        v_mul_f32 v80, v80, v96
        v_mul_f32 v81, v81, v97
        v_mul_f32 v82, v82, v98
        v_mul_f32 v83, v83, v99
        v_mul_f32 v84, v84, v100
        v_mul_f32 v85, v85, v101
        v_mul_f32 v86, v86, v102
        v_mul_f32 v87, v87, v103
        v_mul_f32 v88, v88, v104
        v_mul_f32 v89, v89, v105
        v_mul_f32 v90, v90, v106
        v_mul_f32 v91, v91, v107
        v_mul_f32 v92, v92, v108
        v_mul_f32 v93, v93, v109
        v_mul_f32 v94, v94, v110
        v_mul_f32 v95, v95, v111
        global_store_dwordx4 v2, v[80:83], s[50:51] offset:0
        global_store_dwordx4 v2, v[84:87], s[50:51] offset:64
        global_store_dwordx4 v2, v[88:91], s[50:51] offset:128
        global_store_dwordx4 v2, v[92:95], s[50:51] offset:192
        global_load_dwordx4 v[80:83], v2, s[50:51] offset:1024
        global_load_dwordx4 v[96:99], v3, s[18:19] offset:1024
        global_load_dwordx4 v[84:87], v2, s[50:51] offset:1088
        global_load_dwordx4 v[100:103], v3, s[18:19] offset:1088
        global_load_dwordx4 v[88:91], v2, s[50:51] offset:1152
        global_load_dwordx4 v[104:107], v3, s[18:19] offset:1152
        global_load_dwordx4 v[92:95], v2, s[50:51] offset:1216
        global_load_dwordx4 v[108:111], v3, s[18:19] offset:1216
        s_wait_loadcnt 0x18
        v_mul_f32 v112, v112, v5
        v_mul_f32 v113, v113, v5
        v_mul_f32 v114, v114, v5
        v_mul_f32 v115, v115, v5
        v_mul_f32 v116, v116, v5
        v_mul_f32 v117, v117, v5
        v_mul_f32 v118, v118, v5
        v_mul_f32 v119, v119, v5
        v_mul_f32 v120, v120, v5
        v_mul_f32 v121, v121, v5
        v_mul_f32 v122, v122, v5
        v_mul_f32 v123, v123, v5
        v_mul_f32 v124, v124, v5
        v_mul_f32 v125, v125, v5
        v_mul_f32 v126, v126, v5
        v_mul_f32 v127, v127, v5
        v_mul_f32 v112, v112, v128
        v_mul_f32 v113, v113, v129
        v_mul_f32 v114, v114, v130
        v_mul_f32 v115, v115, v131
        v_mul_f32 v116, v116, v132
        v_mul_f32 v117, v117, v133
        v_mul_f32 v118, v118, v134
        v_mul_f32 v119, v119, v135
        v_mul_f32 v120, v120, v136
        v_mul_f32 v121, v121, v137
        v_mul_f32 v122, v122, v138
        v_mul_f32 v123, v123, v139
        v_mul_f32 v124, v124, v140
        v_mul_f32 v125, v125, v141
        v_mul_f32 v126, v126, v142
        v_mul_f32 v127, v127, v143
        global_store_dwordx4 v2, v[112:115], s[50:51] offset:256
        global_store_dwordx4 v2, v[116:119], s[50:51] offset:320
        global_store_dwordx4 v2, v[120:123], s[50:51] offset:384
        global_store_dwordx4 v2, v[124:127], s[50:51] offset:448
        global_load_dwordx4 v[112:115], v2, s[50:51] offset:1280
        global_load_dwordx4 v[128:131], v3, s[18:19] offset:1280
        global_load_dwordx4 v[116:119], v2, s[50:51] offset:1344
        global_load_dwordx4 v[132:135], v3, s[18:19] offset:1344
        global_load_dwordx4 v[120:123], v2, s[50:51] offset:1408
        global_load_dwordx4 v[136:139], v3, s[18:19] offset:1408
        global_load_dwordx4 v[124:127], v2, s[50:51] offset:1472
        global_load_dwordx4 v[140:143], v3, s[18:19] offset:1472
        s_wait_loadcnt 0x18
        v_mul_f32 v144, v144, v5
        v_mul_f32 v145, v145, v5
        v_mul_f32 v146, v146, v5
        v_mul_f32 v147, v147, v5
        v_mul_f32 v148, v148, v5
        v_mul_f32 v149, v149, v5
        v_mul_f32 v150, v150, v5
        v_mul_f32 v151, v151, v5
        v_mul_f32 v152, v152, v5
        v_mul_f32 v153, v153, v5
        v_mul_f32 v154, v154, v5
        v_mul_f32 v155, v155, v5
        v_mul_f32 v156, v156, v5
        v_mul_f32 v157, v157, v5
        v_mul_f32 v158, v158, v5
        v_mul_f32 v159, v159, v5
        v_mul_f32 v144, v144, v160
        v_mul_f32 v145, v145, v161
        v_mul_f32 v146, v146, v162
        v_mul_f32 v147, v147, v163
        v_mul_f32 v148, v148, v164
        v_mul_f32 v149, v149, v165
        v_mul_f32 v150, v150, v166
        v_mul_f32 v151, v151, v167
        v_mul_f32 v152, v152, v168
        v_mul_f32 v153, v153, v169
        v_mul_f32 v154, v154, v170
        v_mul_f32 v155, v155, v171
        v_mul_f32 v156, v156, v172
        v_mul_f32 v157, v157, v173
        v_mul_f32 v158, v158, v174
        v_mul_f32 v159, v159, v175
        global_store_dwordx4 v2, v[144:147], s[50:51] offset:512
        global_store_dwordx4 v2, v[148:151], s[50:51] offset:576
        global_store_dwordx4 v2, v[152:155], s[50:51] offset:640
        global_store_dwordx4 v2, v[156:159], s[50:51] offset:704
        global_load_dwordx4 v[144:147], v2, s[50:51] offset:1536
        global_load_dwordx4 v[160:163], v3, s[18:19] offset:1536
        global_load_dwordx4 v[148:151], v2, s[50:51] offset:1600
        global_load_dwordx4 v[164:167], v3, s[18:19] offset:1600
        global_load_dwordx4 v[152:155], v2, s[50:51] offset:1664
        global_load_dwordx4 v[168:171], v3, s[18:19] offset:1664
        global_load_dwordx4 v[156:159], v2, s[50:51] offset:1728
        global_load_dwordx4 v[172:175], v3, s[18:19] offset:1728
        s_wait_loadcnt 0x18
        v_mul_f32 v176, v176, v5
        v_mul_f32 v177, v177, v5
        v_mul_f32 v178, v178, v5
        v_mul_f32 v179, v179, v5
        v_mul_f32 v180, v180, v5
        v_mul_f32 v181, v181, v5
        v_mul_f32 v182, v182, v5
        v_mul_f32 v183, v183, v5
        v_mul_f32 v184, v184, v5
        v_mul_f32 v185, v185, v5
        v_mul_f32 v186, v186, v5
        v_mul_f32 v187, v187, v5
        v_mul_f32 v188, v188, v5
        v_mul_f32 v189, v189, v5
        v_mul_f32 v190, v190, v5
        v_mul_f32 v191, v191, v5
        v_mul_f32 v176, v176, v192
        v_mul_f32 v177, v177, v193
        v_mul_f32 v178, v178, v194
        v_mul_f32 v179, v179, v195
        v_mul_f32 v180, v180, v196
        v_mul_f32 v181, v181, v197
        v_mul_f32 v182, v182, v198
        v_mul_f32 v183, v183, v199
        v_mul_f32 v184, v184, v200
        v_mul_f32 v185, v185, v201
        v_mul_f32 v186, v186, v202
        v_mul_f32 v187, v187, v203
        v_mul_f32 v188, v188, v204
        v_mul_f32 v189, v189, v205
        v_mul_f32 v190, v190, v206
        v_mul_f32 v191, v191, v207
        global_store_dwordx4 v2, v[176:179], s[50:51] offset:768
        global_store_dwordx4 v2, v[180:183], s[50:51] offset:832
        global_store_dwordx4 v2, v[184:187], s[50:51] offset:896
        global_store_dwordx4 v2, v[188:191], s[50:51] offset:960
        global_load_dwordx4 v[176:179], v2, s[50:51] offset:1792
        global_load_dwordx4 v[192:195], v3, s[18:19] offset:1792
        global_load_dwordx4 v[180:183], v2, s[50:51] offset:1856
        global_load_dwordx4 v[196:199], v3, s[18:19] offset:1856
        global_load_dwordx4 v[184:187], v2, s[50:51] offset:1920
        global_load_dwordx4 v[200:203], v3, s[18:19] offset:1920
        global_load_dwordx4 v[188:191], v2, s[50:51] offset:1984
        global_load_dwordx4 v[204:207], v3, s[18:19] offset:1984
        s_add_u32 s50, s50, 1024
        s_addc_u32 s51, s51, 0
        s_add_u32 s18, s18, 1024
        s_addc_u32 s19, s19, 0
        s_sub_u32 s47, s47, 1
        s_cmp_lg_u32 s47, 0
        s_cbranch_scc1 .Lsecond
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
