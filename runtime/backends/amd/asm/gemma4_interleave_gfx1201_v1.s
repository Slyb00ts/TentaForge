// =============================================================================
// File: gemma4_interleave_gfx1201_v1.s
// Description: Project-owned gfx1201 copy of a Q4_0 or Q6_K plane into the interleaved layout (rows in groups of 32 whose 256-value steps lie together) or as it lies: one workgroup a row, one lane a step moved by loads and stores alone, a 144-byte step as nine 16-byte quads and any other as runs of halfwords.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_interleave_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] destination, s[6:7] source, s8 steps a row, s9 the mode (0 as it lies), s16 a step's bytes
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        s_load_dword s16, s[0:1], 0x18
        // s18 the narrowing's scale
        s_load_dword s18, s[0:1], 0x1c
        s_wait_kmcnt 0x0
        // s10 the row; s11 its first step in the source; s12 its first step in the destination, s14 the steps
        // between two of its steps there
        s_mov_b32 s10, ttmp9
        s_mul_i32 s11, s10, s8
        s_mov_b32 s12, s11
        s_mov_b32 s14, 1
        s_cmp_eq_u32 s9, 1
        s_cbranch_scc0 .Li_placed
        s_lshr_b32 s12, s10, 5
        s_mul_i32 s12, s12, s8
        s_lshl_b32 s12, s12, 5
        s_and_b32 s13, s10, 31
        s_add_u32 s12, s12, s13
        s_mov_b32 s14, 32
.Li_placed:
        // v1 the lane's step; v132 the measuring mode's packed maximum
        v_mov_b32 v1, v0
        v_mov_b32 v132, 0
.Li_step:
        v_cmp_gt_u32 vcc_lo, s8, v1
        s_and_saveexec_b32 s15, vcc_lo
        s_cbranch_execz .Li_end
        // v2 the step's source bytes, v3 its destination bytes
        v_add_nc_u32 v2, s11, v1
        v_mul_u32_u24 v2, s16, v2
        v_mul_u32_u24 v3, s14, v1
        v_add_nc_u32 v3, s12, v3
        v_mul_u32_u24 v3, s16, v3
        s_cmp_eq_u32 s9, 2
        s_cbranch_scc1 .Li_measure
        s_cmp_eq_u32 s9, 3
        s_cbranch_scc1 .Li_narrow
        s_cmp_eq_u32 s16, 144
        s_cbranch_scc0 .Li_halfwords
        global_load_dwordx4 v[4:7], v2, s[6:7] offset:0
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v2, s[6:7] offset:32
        global_load_dwordx4 v[16:19], v2, s[6:7] offset:48
        global_load_dwordx4 v[20:23], v2, s[6:7] offset:64
        global_load_dwordx4 v[24:27], v2, s[6:7] offset:80
        global_load_dwordx4 v[28:31], v2, s[6:7] offset:96
        global_load_dwordx4 v[32:35], v2, s[6:7] offset:112
        global_load_dwordx4 v[36:39], v2, s[6:7] offset:128
        s_wait_loadcnt 0x0
        global_store_dwordx4 v3, v[4:7], s[4:5] offset:0
        global_store_dwordx4 v3, v[8:11], s[4:5] offset:16
        global_store_dwordx4 v3, v[12:15], s[4:5] offset:32
        global_store_dwordx4 v3, v[16:19], s[4:5] offset:48
        global_store_dwordx4 v3, v[20:23], s[4:5] offset:64
        global_store_dwordx4 v3, v[24:27], s[4:5] offset:80
        global_store_dwordx4 v3, v[28:31], s[4:5] offset:96
        global_store_dwordx4 v3, v[32:35], s[4:5] offset:112
        global_store_dwordx4 v3, v[36:39], s[4:5] offset:128
        s_branch .Li_next
        // another step's width: runs of halfwords, s17 the bytes moved so far
.Li_halfwords:
        s_mov_b32 s17, 0
.Li_run:
        global_load_u16 v4, v2, s[6:7] offset:0
        global_load_u16 v5, v2, s[6:7] offset:2
        global_load_u16 v6, v2, s[6:7] offset:4
        global_load_u16 v7, v2, s[6:7] offset:6
        global_load_u16 v8, v2, s[6:7] offset:8
        global_load_u16 v9, v2, s[6:7] offset:10
        global_load_u16 v10, v2, s[6:7] offset:12
        global_load_u16 v11, v2, s[6:7] offset:14
        global_load_u16 v12, v2, s[6:7] offset:16
        global_load_u16 v13, v2, s[6:7] offset:18
        global_load_u16 v14, v2, s[6:7] offset:20
        global_load_u16 v15, v2, s[6:7] offset:22
        global_load_u16 v16, v2, s[6:7] offset:24
        global_load_u16 v17, v2, s[6:7] offset:26
        global_load_u16 v18, v2, s[6:7] offset:28
        s_wait_loadcnt 0x0
        global_store_short v3, v4, s[4:5] offset:0
        global_store_short v3, v5, s[4:5] offset:2
        global_store_short v3, v6, s[4:5] offset:4
        global_store_short v3, v7, s[4:5] offset:6
        global_store_short v3, v8, s[4:5] offset:8
        global_store_short v3, v9, s[4:5] offset:10
        global_store_short v3, v10, s[4:5] offset:12
        global_store_short v3, v11, s[4:5] offset:14
        global_store_short v3, v12, s[4:5] offset:16
        global_store_short v3, v13, s[4:5] offset:18
        global_store_short v3, v14, s[4:5] offset:20
        global_store_short v3, v15, s[4:5] offset:22
        global_store_short v3, v16, s[4:5] offset:24
        global_store_short v3, v17, s[4:5] offset:26
        global_store_short v3, v18, s[4:5] offset:28
        v_add_nc_u32 v2, 30, v2
        v_add_nc_u32 v3, 30, v3
        s_wait_alu 0xfffe
        s_add_u32 s17, s17, 30
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s17, s16
        s_cbranch_scc1 .Li_run
        s_branch .Li_next
        // a BF16 step's magnitudes: thirty-two quads, every halfword's sign cleared, one packed maximum
.Li_measure:
        global_load_dwordx4 v[4:7], v2, s[6:7] offset:0
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v2, s[6:7] offset:32
        global_load_dwordx4 v[16:19], v2, s[6:7] offset:48
        global_load_dwordx4 v[20:23], v2, s[6:7] offset:64
        global_load_dwordx4 v[24:27], v2, s[6:7] offset:80
        global_load_dwordx4 v[28:31], v2, s[6:7] offset:96
        global_load_dwordx4 v[32:35], v2, s[6:7] offset:112
        global_load_dwordx4 v[36:39], v2, s[6:7] offset:128
        global_load_dwordx4 v[40:43], v2, s[6:7] offset:144
        global_load_dwordx4 v[44:47], v2, s[6:7] offset:160
        global_load_dwordx4 v[48:51], v2, s[6:7] offset:176
        global_load_dwordx4 v[52:55], v2, s[6:7] offset:192
        global_load_dwordx4 v[56:59], v2, s[6:7] offset:208
        global_load_dwordx4 v[60:63], v2, s[6:7] offset:224
        global_load_dwordx4 v[64:67], v2, s[6:7] offset:240
        global_load_dwordx4 v[68:71], v2, s[6:7] offset:256
        global_load_dwordx4 v[72:75], v2, s[6:7] offset:272
        global_load_dwordx4 v[76:79], v2, s[6:7] offset:288
        global_load_dwordx4 v[80:83], v2, s[6:7] offset:304
        global_load_dwordx4 v[84:87], v2, s[6:7] offset:320
        global_load_dwordx4 v[88:91], v2, s[6:7] offset:336
        global_load_dwordx4 v[92:95], v2, s[6:7] offset:352
        global_load_dwordx4 v[96:99], v2, s[6:7] offset:368
        global_load_dwordx4 v[100:103], v2, s[6:7] offset:384
        global_load_dwordx4 v[104:107], v2, s[6:7] offset:400
        global_load_dwordx4 v[108:111], v2, s[6:7] offset:416
        global_load_dwordx4 v[112:115], v2, s[6:7] offset:432
        global_load_dwordx4 v[116:119], v2, s[6:7] offset:448
        global_load_dwordx4 v[120:123], v2, s[6:7] offset:464
        global_load_dwordx4 v[124:127], v2, s[6:7] offset:480
        global_load_dwordx4 v[128:131], v2, s[6:7] offset:496
        s_wait_loadcnt 0x0
        v_and_b32 v4, 0x7fff7fff, v4
        v_pk_max_u16 v132, v132, v4
        v_and_b32 v5, 0x7fff7fff, v5
        v_pk_max_u16 v132, v132, v5
        v_and_b32 v6, 0x7fff7fff, v6
        v_pk_max_u16 v132, v132, v6
        v_and_b32 v7, 0x7fff7fff, v7
        v_pk_max_u16 v132, v132, v7
        v_and_b32 v8, 0x7fff7fff, v8
        v_pk_max_u16 v132, v132, v8
        v_and_b32 v9, 0x7fff7fff, v9
        v_pk_max_u16 v132, v132, v9
        v_and_b32 v10, 0x7fff7fff, v10
        v_pk_max_u16 v132, v132, v10
        v_and_b32 v11, 0x7fff7fff, v11
        v_pk_max_u16 v132, v132, v11
        v_and_b32 v12, 0x7fff7fff, v12
        v_pk_max_u16 v132, v132, v12
        v_and_b32 v13, 0x7fff7fff, v13
        v_pk_max_u16 v132, v132, v13
        v_and_b32 v14, 0x7fff7fff, v14
        v_pk_max_u16 v132, v132, v14
        v_and_b32 v15, 0x7fff7fff, v15
        v_pk_max_u16 v132, v132, v15
        v_and_b32 v16, 0x7fff7fff, v16
        v_pk_max_u16 v132, v132, v16
        v_and_b32 v17, 0x7fff7fff, v17
        v_pk_max_u16 v132, v132, v17
        v_and_b32 v18, 0x7fff7fff, v18
        v_pk_max_u16 v132, v132, v18
        v_and_b32 v19, 0x7fff7fff, v19
        v_pk_max_u16 v132, v132, v19
        v_and_b32 v20, 0x7fff7fff, v20
        v_pk_max_u16 v132, v132, v20
        v_and_b32 v21, 0x7fff7fff, v21
        v_pk_max_u16 v132, v132, v21
        v_and_b32 v22, 0x7fff7fff, v22
        v_pk_max_u16 v132, v132, v22
        v_and_b32 v23, 0x7fff7fff, v23
        v_pk_max_u16 v132, v132, v23
        v_and_b32 v24, 0x7fff7fff, v24
        v_pk_max_u16 v132, v132, v24
        v_and_b32 v25, 0x7fff7fff, v25
        v_pk_max_u16 v132, v132, v25
        v_and_b32 v26, 0x7fff7fff, v26
        v_pk_max_u16 v132, v132, v26
        v_and_b32 v27, 0x7fff7fff, v27
        v_pk_max_u16 v132, v132, v27
        v_and_b32 v28, 0x7fff7fff, v28
        v_pk_max_u16 v132, v132, v28
        v_and_b32 v29, 0x7fff7fff, v29
        v_pk_max_u16 v132, v132, v29
        v_and_b32 v30, 0x7fff7fff, v30
        v_pk_max_u16 v132, v132, v30
        v_and_b32 v31, 0x7fff7fff, v31
        v_pk_max_u16 v132, v132, v31
        v_and_b32 v32, 0x7fff7fff, v32
        v_pk_max_u16 v132, v132, v32
        v_and_b32 v33, 0x7fff7fff, v33
        v_pk_max_u16 v132, v132, v33
        v_and_b32 v34, 0x7fff7fff, v34
        v_pk_max_u16 v132, v132, v34
        v_and_b32 v35, 0x7fff7fff, v35
        v_pk_max_u16 v132, v132, v35
        v_and_b32 v36, 0x7fff7fff, v36
        v_pk_max_u16 v132, v132, v36
        v_and_b32 v37, 0x7fff7fff, v37
        v_pk_max_u16 v132, v132, v37
        v_and_b32 v38, 0x7fff7fff, v38
        v_pk_max_u16 v132, v132, v38
        v_and_b32 v39, 0x7fff7fff, v39
        v_pk_max_u16 v132, v132, v39
        v_and_b32 v40, 0x7fff7fff, v40
        v_pk_max_u16 v132, v132, v40
        v_and_b32 v41, 0x7fff7fff, v41
        v_pk_max_u16 v132, v132, v41
        v_and_b32 v42, 0x7fff7fff, v42
        v_pk_max_u16 v132, v132, v42
        v_and_b32 v43, 0x7fff7fff, v43
        v_pk_max_u16 v132, v132, v43
        v_and_b32 v44, 0x7fff7fff, v44
        v_pk_max_u16 v132, v132, v44
        v_and_b32 v45, 0x7fff7fff, v45
        v_pk_max_u16 v132, v132, v45
        v_and_b32 v46, 0x7fff7fff, v46
        v_pk_max_u16 v132, v132, v46
        v_and_b32 v47, 0x7fff7fff, v47
        v_pk_max_u16 v132, v132, v47
        v_and_b32 v48, 0x7fff7fff, v48
        v_pk_max_u16 v132, v132, v48
        v_and_b32 v49, 0x7fff7fff, v49
        v_pk_max_u16 v132, v132, v49
        v_and_b32 v50, 0x7fff7fff, v50
        v_pk_max_u16 v132, v132, v50
        v_and_b32 v51, 0x7fff7fff, v51
        v_pk_max_u16 v132, v132, v51
        v_and_b32 v52, 0x7fff7fff, v52
        v_pk_max_u16 v132, v132, v52
        v_and_b32 v53, 0x7fff7fff, v53
        v_pk_max_u16 v132, v132, v53
        v_and_b32 v54, 0x7fff7fff, v54
        v_pk_max_u16 v132, v132, v54
        v_and_b32 v55, 0x7fff7fff, v55
        v_pk_max_u16 v132, v132, v55
        v_and_b32 v56, 0x7fff7fff, v56
        v_pk_max_u16 v132, v132, v56
        v_and_b32 v57, 0x7fff7fff, v57
        v_pk_max_u16 v132, v132, v57
        v_and_b32 v58, 0x7fff7fff, v58
        v_pk_max_u16 v132, v132, v58
        v_and_b32 v59, 0x7fff7fff, v59
        v_pk_max_u16 v132, v132, v59
        v_and_b32 v60, 0x7fff7fff, v60
        v_pk_max_u16 v132, v132, v60
        v_and_b32 v61, 0x7fff7fff, v61
        v_pk_max_u16 v132, v132, v61
        v_and_b32 v62, 0x7fff7fff, v62
        v_pk_max_u16 v132, v132, v62
        v_and_b32 v63, 0x7fff7fff, v63
        v_pk_max_u16 v132, v132, v63
        v_and_b32 v64, 0x7fff7fff, v64
        v_pk_max_u16 v132, v132, v64
        v_and_b32 v65, 0x7fff7fff, v65
        v_pk_max_u16 v132, v132, v65
        v_and_b32 v66, 0x7fff7fff, v66
        v_pk_max_u16 v132, v132, v66
        v_and_b32 v67, 0x7fff7fff, v67
        v_pk_max_u16 v132, v132, v67
        v_and_b32 v68, 0x7fff7fff, v68
        v_pk_max_u16 v132, v132, v68
        v_and_b32 v69, 0x7fff7fff, v69
        v_pk_max_u16 v132, v132, v69
        v_and_b32 v70, 0x7fff7fff, v70
        v_pk_max_u16 v132, v132, v70
        v_and_b32 v71, 0x7fff7fff, v71
        v_pk_max_u16 v132, v132, v71
        v_and_b32 v72, 0x7fff7fff, v72
        v_pk_max_u16 v132, v132, v72
        v_and_b32 v73, 0x7fff7fff, v73
        v_pk_max_u16 v132, v132, v73
        v_and_b32 v74, 0x7fff7fff, v74
        v_pk_max_u16 v132, v132, v74
        v_and_b32 v75, 0x7fff7fff, v75
        v_pk_max_u16 v132, v132, v75
        v_and_b32 v76, 0x7fff7fff, v76
        v_pk_max_u16 v132, v132, v76
        v_and_b32 v77, 0x7fff7fff, v77
        v_pk_max_u16 v132, v132, v77
        v_and_b32 v78, 0x7fff7fff, v78
        v_pk_max_u16 v132, v132, v78
        v_and_b32 v79, 0x7fff7fff, v79
        v_pk_max_u16 v132, v132, v79
        v_and_b32 v80, 0x7fff7fff, v80
        v_pk_max_u16 v132, v132, v80
        v_and_b32 v81, 0x7fff7fff, v81
        v_pk_max_u16 v132, v132, v81
        v_and_b32 v82, 0x7fff7fff, v82
        v_pk_max_u16 v132, v132, v82
        v_and_b32 v83, 0x7fff7fff, v83
        v_pk_max_u16 v132, v132, v83
        v_and_b32 v84, 0x7fff7fff, v84
        v_pk_max_u16 v132, v132, v84
        v_and_b32 v85, 0x7fff7fff, v85
        v_pk_max_u16 v132, v132, v85
        v_and_b32 v86, 0x7fff7fff, v86
        v_pk_max_u16 v132, v132, v86
        v_and_b32 v87, 0x7fff7fff, v87
        v_pk_max_u16 v132, v132, v87
        v_and_b32 v88, 0x7fff7fff, v88
        v_pk_max_u16 v132, v132, v88
        v_and_b32 v89, 0x7fff7fff, v89
        v_pk_max_u16 v132, v132, v89
        v_and_b32 v90, 0x7fff7fff, v90
        v_pk_max_u16 v132, v132, v90
        v_and_b32 v91, 0x7fff7fff, v91
        v_pk_max_u16 v132, v132, v91
        v_and_b32 v92, 0x7fff7fff, v92
        v_pk_max_u16 v132, v132, v92
        v_and_b32 v93, 0x7fff7fff, v93
        v_pk_max_u16 v132, v132, v93
        v_and_b32 v94, 0x7fff7fff, v94
        v_pk_max_u16 v132, v132, v94
        v_and_b32 v95, 0x7fff7fff, v95
        v_pk_max_u16 v132, v132, v95
        v_and_b32 v96, 0x7fff7fff, v96
        v_pk_max_u16 v132, v132, v96
        v_and_b32 v97, 0x7fff7fff, v97
        v_pk_max_u16 v132, v132, v97
        v_and_b32 v98, 0x7fff7fff, v98
        v_pk_max_u16 v132, v132, v98
        v_and_b32 v99, 0x7fff7fff, v99
        v_pk_max_u16 v132, v132, v99
        v_and_b32 v100, 0x7fff7fff, v100
        v_pk_max_u16 v132, v132, v100
        v_and_b32 v101, 0x7fff7fff, v101
        v_pk_max_u16 v132, v132, v101
        v_and_b32 v102, 0x7fff7fff, v102
        v_pk_max_u16 v132, v132, v102
        v_and_b32 v103, 0x7fff7fff, v103
        v_pk_max_u16 v132, v132, v103
        v_and_b32 v104, 0x7fff7fff, v104
        v_pk_max_u16 v132, v132, v104
        v_and_b32 v105, 0x7fff7fff, v105
        v_pk_max_u16 v132, v132, v105
        v_and_b32 v106, 0x7fff7fff, v106
        v_pk_max_u16 v132, v132, v106
        v_and_b32 v107, 0x7fff7fff, v107
        v_pk_max_u16 v132, v132, v107
        v_and_b32 v108, 0x7fff7fff, v108
        v_pk_max_u16 v132, v132, v108
        v_and_b32 v109, 0x7fff7fff, v109
        v_pk_max_u16 v132, v132, v109
        v_and_b32 v110, 0x7fff7fff, v110
        v_pk_max_u16 v132, v132, v110
        v_and_b32 v111, 0x7fff7fff, v111
        v_pk_max_u16 v132, v132, v111
        v_and_b32 v112, 0x7fff7fff, v112
        v_pk_max_u16 v132, v132, v112
        v_and_b32 v113, 0x7fff7fff, v113
        v_pk_max_u16 v132, v132, v113
        v_and_b32 v114, 0x7fff7fff, v114
        v_pk_max_u16 v132, v132, v114
        v_and_b32 v115, 0x7fff7fff, v115
        v_pk_max_u16 v132, v132, v115
        v_and_b32 v116, 0x7fff7fff, v116
        v_pk_max_u16 v132, v132, v116
        v_and_b32 v117, 0x7fff7fff, v117
        v_pk_max_u16 v132, v132, v117
        v_and_b32 v118, 0x7fff7fff, v118
        v_pk_max_u16 v132, v132, v118
        v_and_b32 v119, 0x7fff7fff, v119
        v_pk_max_u16 v132, v132, v119
        v_and_b32 v120, 0x7fff7fff, v120
        v_pk_max_u16 v132, v132, v120
        v_and_b32 v121, 0x7fff7fff, v121
        v_pk_max_u16 v132, v132, v121
        v_and_b32 v122, 0x7fff7fff, v122
        v_pk_max_u16 v132, v132, v122
        v_and_b32 v123, 0x7fff7fff, v123
        v_pk_max_u16 v132, v132, v123
        v_and_b32 v124, 0x7fff7fff, v124
        v_pk_max_u16 v132, v132, v124
        v_and_b32 v125, 0x7fff7fff, v125
        v_pk_max_u16 v132, v132, v125
        v_and_b32 v126, 0x7fff7fff, v126
        v_pk_max_u16 v132, v132, v126
        v_and_b32 v127, 0x7fff7fff, v127
        v_pk_max_u16 v132, v132, v127
        v_and_b32 v128, 0x7fff7fff, v128
        v_pk_max_u16 v132, v132, v128
        v_and_b32 v129, 0x7fff7fff, v129
        v_pk_max_u16 v132, v132, v129
        v_and_b32 v130, 0x7fff7fff, v130
        v_pk_max_u16 v132, v132, v130
        v_and_b32 v131, 0x7fff7fff, v131
        v_pk_max_u16 v132, v132, v131
        s_branch .Li_next
        // a BF16 step narrowed in place: single-precision denormals flushed, as the BF16 product's float mode
.Li_narrow:
        s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0
        global_load_dwordx4 v[4:7], v2, s[6:7] offset:0
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v2, s[6:7] offset:32
        global_load_dwordx4 v[16:19], v2, s[6:7] offset:48
        global_load_dwordx4 v[20:23], v2, s[6:7] offset:64
        global_load_dwordx4 v[24:27], v2, s[6:7] offset:80
        global_load_dwordx4 v[28:31], v2, s[6:7] offset:96
        global_load_dwordx4 v[32:35], v2, s[6:7] offset:112
        global_load_dwordx4 v[36:39], v2, s[6:7] offset:128
        global_load_dwordx4 v[40:43], v2, s[6:7] offset:144
        global_load_dwordx4 v[44:47], v2, s[6:7] offset:160
        global_load_dwordx4 v[48:51], v2, s[6:7] offset:176
        global_load_dwordx4 v[52:55], v2, s[6:7] offset:192
        global_load_dwordx4 v[56:59], v2, s[6:7] offset:208
        global_load_dwordx4 v[60:63], v2, s[6:7] offset:224
        global_load_dwordx4 v[64:67], v2, s[6:7] offset:240
        global_load_dwordx4 v[68:71], v2, s[6:7] offset:256
        global_load_dwordx4 v[72:75], v2, s[6:7] offset:272
        global_load_dwordx4 v[76:79], v2, s[6:7] offset:288
        global_load_dwordx4 v[80:83], v2, s[6:7] offset:304
        global_load_dwordx4 v[84:87], v2, s[6:7] offset:320
        global_load_dwordx4 v[88:91], v2, s[6:7] offset:336
        global_load_dwordx4 v[92:95], v2, s[6:7] offset:352
        global_load_dwordx4 v[96:99], v2, s[6:7] offset:368
        global_load_dwordx4 v[100:103], v2, s[6:7] offset:384
        global_load_dwordx4 v[104:107], v2, s[6:7] offset:400
        global_load_dwordx4 v[108:111], v2, s[6:7] offset:416
        global_load_dwordx4 v[112:115], v2, s[6:7] offset:432
        global_load_dwordx4 v[116:119], v2, s[6:7] offset:448
        global_load_dwordx4 v[120:123], v2, s[6:7] offset:464
        global_load_dwordx4 v[124:127], v2, s[6:7] offset:480
        global_load_dwordx4 v[128:131], v2, s[6:7] offset:496
        s_wait_loadcnt 0x0
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v4
        v_lshlrev_b32 v135, 16, v5
        v_and_b32 v136, 0xffff0000, v4
        v_and_b32 v137, 0xffff0000, v5
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v4, v134, v135
        v_cvt_pk_rtz_f16_f32 v5, v136, v137
        v_lshlrev_b32 v134, 16, v6
        v_lshlrev_b32 v135, 16, v7
        v_and_b32 v136, 0xffff0000, v6
        v_and_b32 v137, 0xffff0000, v7
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v6, v134, v135
        v_cvt_pk_rtz_f16_f32 v7, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v8
        v_lshlrev_b32 v135, 16, v9
        v_and_b32 v136, 0xffff0000, v8
        v_and_b32 v137, 0xffff0000, v9
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v8, v134, v135
        v_cvt_pk_rtz_f16_f32 v9, v136, v137
        v_lshlrev_b32 v134, 16, v10
        v_lshlrev_b32 v135, 16, v11
        v_and_b32 v136, 0xffff0000, v10
        v_and_b32 v137, 0xffff0000, v11
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v10, v134, v135
        v_cvt_pk_rtz_f16_f32 v11, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v12
        v_lshlrev_b32 v135, 16, v13
        v_and_b32 v136, 0xffff0000, v12
        v_and_b32 v137, 0xffff0000, v13
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v12, v134, v135
        v_cvt_pk_rtz_f16_f32 v13, v136, v137
        v_lshlrev_b32 v134, 16, v14
        v_lshlrev_b32 v135, 16, v15
        v_and_b32 v136, 0xffff0000, v14
        v_and_b32 v137, 0xffff0000, v15
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v14, v134, v135
        v_cvt_pk_rtz_f16_f32 v15, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v16
        v_lshlrev_b32 v135, 16, v17
        v_and_b32 v136, 0xffff0000, v16
        v_and_b32 v137, 0xffff0000, v17
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v16, v134, v135
        v_cvt_pk_rtz_f16_f32 v17, v136, v137
        v_lshlrev_b32 v134, 16, v18
        v_lshlrev_b32 v135, 16, v19
        v_and_b32 v136, 0xffff0000, v18
        v_and_b32 v137, 0xffff0000, v19
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v18, v134, v135
        v_cvt_pk_rtz_f16_f32 v19, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v20
        v_lshlrev_b32 v135, 16, v21
        v_and_b32 v136, 0xffff0000, v20
        v_and_b32 v137, 0xffff0000, v21
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v20, v134, v135
        v_cvt_pk_rtz_f16_f32 v21, v136, v137
        v_lshlrev_b32 v134, 16, v22
        v_lshlrev_b32 v135, 16, v23
        v_and_b32 v136, 0xffff0000, v22
        v_and_b32 v137, 0xffff0000, v23
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v22, v134, v135
        v_cvt_pk_rtz_f16_f32 v23, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v24
        v_lshlrev_b32 v135, 16, v25
        v_and_b32 v136, 0xffff0000, v24
        v_and_b32 v137, 0xffff0000, v25
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v24, v134, v135
        v_cvt_pk_rtz_f16_f32 v25, v136, v137
        v_lshlrev_b32 v134, 16, v26
        v_lshlrev_b32 v135, 16, v27
        v_and_b32 v136, 0xffff0000, v26
        v_and_b32 v137, 0xffff0000, v27
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v26, v134, v135
        v_cvt_pk_rtz_f16_f32 v27, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v28
        v_lshlrev_b32 v135, 16, v29
        v_and_b32 v136, 0xffff0000, v28
        v_and_b32 v137, 0xffff0000, v29
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v28, v134, v135
        v_cvt_pk_rtz_f16_f32 v29, v136, v137
        v_lshlrev_b32 v134, 16, v30
        v_lshlrev_b32 v135, 16, v31
        v_and_b32 v136, 0xffff0000, v30
        v_and_b32 v137, 0xffff0000, v31
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v30, v134, v135
        v_cvt_pk_rtz_f16_f32 v31, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v32
        v_lshlrev_b32 v135, 16, v33
        v_and_b32 v136, 0xffff0000, v32
        v_and_b32 v137, 0xffff0000, v33
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v32, v134, v135
        v_cvt_pk_rtz_f16_f32 v33, v136, v137
        v_lshlrev_b32 v134, 16, v34
        v_lshlrev_b32 v135, 16, v35
        v_and_b32 v136, 0xffff0000, v34
        v_and_b32 v137, 0xffff0000, v35
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v34, v134, v135
        v_cvt_pk_rtz_f16_f32 v35, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v36
        v_lshlrev_b32 v135, 16, v37
        v_and_b32 v136, 0xffff0000, v36
        v_and_b32 v137, 0xffff0000, v37
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v36, v134, v135
        v_cvt_pk_rtz_f16_f32 v37, v136, v137
        v_lshlrev_b32 v134, 16, v38
        v_lshlrev_b32 v135, 16, v39
        v_and_b32 v136, 0xffff0000, v38
        v_and_b32 v137, 0xffff0000, v39
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v38, v134, v135
        v_cvt_pk_rtz_f16_f32 v39, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v40
        v_lshlrev_b32 v135, 16, v41
        v_and_b32 v136, 0xffff0000, v40
        v_and_b32 v137, 0xffff0000, v41
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v40, v134, v135
        v_cvt_pk_rtz_f16_f32 v41, v136, v137
        v_lshlrev_b32 v134, 16, v42
        v_lshlrev_b32 v135, 16, v43
        v_and_b32 v136, 0xffff0000, v42
        v_and_b32 v137, 0xffff0000, v43
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v42, v134, v135
        v_cvt_pk_rtz_f16_f32 v43, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v44
        v_lshlrev_b32 v135, 16, v45
        v_and_b32 v136, 0xffff0000, v44
        v_and_b32 v137, 0xffff0000, v45
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v44, v134, v135
        v_cvt_pk_rtz_f16_f32 v45, v136, v137
        v_lshlrev_b32 v134, 16, v46
        v_lshlrev_b32 v135, 16, v47
        v_and_b32 v136, 0xffff0000, v46
        v_and_b32 v137, 0xffff0000, v47
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v46, v134, v135
        v_cvt_pk_rtz_f16_f32 v47, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v48
        v_lshlrev_b32 v135, 16, v49
        v_and_b32 v136, 0xffff0000, v48
        v_and_b32 v137, 0xffff0000, v49
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v48, v134, v135
        v_cvt_pk_rtz_f16_f32 v49, v136, v137
        v_lshlrev_b32 v134, 16, v50
        v_lshlrev_b32 v135, 16, v51
        v_and_b32 v136, 0xffff0000, v50
        v_and_b32 v137, 0xffff0000, v51
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v50, v134, v135
        v_cvt_pk_rtz_f16_f32 v51, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v52
        v_lshlrev_b32 v135, 16, v53
        v_and_b32 v136, 0xffff0000, v52
        v_and_b32 v137, 0xffff0000, v53
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v52, v134, v135
        v_cvt_pk_rtz_f16_f32 v53, v136, v137
        v_lshlrev_b32 v134, 16, v54
        v_lshlrev_b32 v135, 16, v55
        v_and_b32 v136, 0xffff0000, v54
        v_and_b32 v137, 0xffff0000, v55
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v54, v134, v135
        v_cvt_pk_rtz_f16_f32 v55, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v56
        v_lshlrev_b32 v135, 16, v57
        v_and_b32 v136, 0xffff0000, v56
        v_and_b32 v137, 0xffff0000, v57
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v56, v134, v135
        v_cvt_pk_rtz_f16_f32 v57, v136, v137
        v_lshlrev_b32 v134, 16, v58
        v_lshlrev_b32 v135, 16, v59
        v_and_b32 v136, 0xffff0000, v58
        v_and_b32 v137, 0xffff0000, v59
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v58, v134, v135
        v_cvt_pk_rtz_f16_f32 v59, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v60
        v_lshlrev_b32 v135, 16, v61
        v_and_b32 v136, 0xffff0000, v60
        v_and_b32 v137, 0xffff0000, v61
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v60, v134, v135
        v_cvt_pk_rtz_f16_f32 v61, v136, v137
        v_lshlrev_b32 v134, 16, v62
        v_lshlrev_b32 v135, 16, v63
        v_and_b32 v136, 0xffff0000, v62
        v_and_b32 v137, 0xffff0000, v63
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v62, v134, v135
        v_cvt_pk_rtz_f16_f32 v63, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v64
        v_lshlrev_b32 v135, 16, v65
        v_and_b32 v136, 0xffff0000, v64
        v_and_b32 v137, 0xffff0000, v65
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v64, v134, v135
        v_cvt_pk_rtz_f16_f32 v65, v136, v137
        v_lshlrev_b32 v134, 16, v66
        v_lshlrev_b32 v135, 16, v67
        v_and_b32 v136, 0xffff0000, v66
        v_and_b32 v137, 0xffff0000, v67
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v66, v134, v135
        v_cvt_pk_rtz_f16_f32 v67, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v68
        v_lshlrev_b32 v135, 16, v69
        v_and_b32 v136, 0xffff0000, v68
        v_and_b32 v137, 0xffff0000, v69
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v68, v134, v135
        v_cvt_pk_rtz_f16_f32 v69, v136, v137
        v_lshlrev_b32 v134, 16, v70
        v_lshlrev_b32 v135, 16, v71
        v_and_b32 v136, 0xffff0000, v70
        v_and_b32 v137, 0xffff0000, v71
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v70, v134, v135
        v_cvt_pk_rtz_f16_f32 v71, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v72
        v_lshlrev_b32 v135, 16, v73
        v_and_b32 v136, 0xffff0000, v72
        v_and_b32 v137, 0xffff0000, v73
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v72, v134, v135
        v_cvt_pk_rtz_f16_f32 v73, v136, v137
        v_lshlrev_b32 v134, 16, v74
        v_lshlrev_b32 v135, 16, v75
        v_and_b32 v136, 0xffff0000, v74
        v_and_b32 v137, 0xffff0000, v75
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v74, v134, v135
        v_cvt_pk_rtz_f16_f32 v75, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v76
        v_lshlrev_b32 v135, 16, v77
        v_and_b32 v136, 0xffff0000, v76
        v_and_b32 v137, 0xffff0000, v77
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v76, v134, v135
        v_cvt_pk_rtz_f16_f32 v77, v136, v137
        v_lshlrev_b32 v134, 16, v78
        v_lshlrev_b32 v135, 16, v79
        v_and_b32 v136, 0xffff0000, v78
        v_and_b32 v137, 0xffff0000, v79
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v78, v134, v135
        v_cvt_pk_rtz_f16_f32 v79, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v80
        v_lshlrev_b32 v135, 16, v81
        v_and_b32 v136, 0xffff0000, v80
        v_and_b32 v137, 0xffff0000, v81
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v80, v134, v135
        v_cvt_pk_rtz_f16_f32 v81, v136, v137
        v_lshlrev_b32 v134, 16, v82
        v_lshlrev_b32 v135, 16, v83
        v_and_b32 v136, 0xffff0000, v82
        v_and_b32 v137, 0xffff0000, v83
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v82, v134, v135
        v_cvt_pk_rtz_f16_f32 v83, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v84
        v_lshlrev_b32 v135, 16, v85
        v_and_b32 v136, 0xffff0000, v84
        v_and_b32 v137, 0xffff0000, v85
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v84, v134, v135
        v_cvt_pk_rtz_f16_f32 v85, v136, v137
        v_lshlrev_b32 v134, 16, v86
        v_lshlrev_b32 v135, 16, v87
        v_and_b32 v136, 0xffff0000, v86
        v_and_b32 v137, 0xffff0000, v87
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v86, v134, v135
        v_cvt_pk_rtz_f16_f32 v87, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v88
        v_lshlrev_b32 v135, 16, v89
        v_and_b32 v136, 0xffff0000, v88
        v_and_b32 v137, 0xffff0000, v89
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v88, v134, v135
        v_cvt_pk_rtz_f16_f32 v89, v136, v137
        v_lshlrev_b32 v134, 16, v90
        v_lshlrev_b32 v135, 16, v91
        v_and_b32 v136, 0xffff0000, v90
        v_and_b32 v137, 0xffff0000, v91
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v90, v134, v135
        v_cvt_pk_rtz_f16_f32 v91, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v92
        v_lshlrev_b32 v135, 16, v93
        v_and_b32 v136, 0xffff0000, v92
        v_and_b32 v137, 0xffff0000, v93
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v92, v134, v135
        v_cvt_pk_rtz_f16_f32 v93, v136, v137
        v_lshlrev_b32 v134, 16, v94
        v_lshlrev_b32 v135, 16, v95
        v_and_b32 v136, 0xffff0000, v94
        v_and_b32 v137, 0xffff0000, v95
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v94, v134, v135
        v_cvt_pk_rtz_f16_f32 v95, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v96
        v_lshlrev_b32 v135, 16, v97
        v_and_b32 v136, 0xffff0000, v96
        v_and_b32 v137, 0xffff0000, v97
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v96, v134, v135
        v_cvt_pk_rtz_f16_f32 v97, v136, v137
        v_lshlrev_b32 v134, 16, v98
        v_lshlrev_b32 v135, 16, v99
        v_and_b32 v136, 0xffff0000, v98
        v_and_b32 v137, 0xffff0000, v99
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v98, v134, v135
        v_cvt_pk_rtz_f16_f32 v99, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v100
        v_lshlrev_b32 v135, 16, v101
        v_and_b32 v136, 0xffff0000, v100
        v_and_b32 v137, 0xffff0000, v101
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v100, v134, v135
        v_cvt_pk_rtz_f16_f32 v101, v136, v137
        v_lshlrev_b32 v134, 16, v102
        v_lshlrev_b32 v135, 16, v103
        v_and_b32 v136, 0xffff0000, v102
        v_and_b32 v137, 0xffff0000, v103
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v102, v134, v135
        v_cvt_pk_rtz_f16_f32 v103, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v104
        v_lshlrev_b32 v135, 16, v105
        v_and_b32 v136, 0xffff0000, v104
        v_and_b32 v137, 0xffff0000, v105
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v104, v134, v135
        v_cvt_pk_rtz_f16_f32 v105, v136, v137
        v_lshlrev_b32 v134, 16, v106
        v_lshlrev_b32 v135, 16, v107
        v_and_b32 v136, 0xffff0000, v106
        v_and_b32 v137, 0xffff0000, v107
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v106, v134, v135
        v_cvt_pk_rtz_f16_f32 v107, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v108
        v_lshlrev_b32 v135, 16, v109
        v_and_b32 v136, 0xffff0000, v108
        v_and_b32 v137, 0xffff0000, v109
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v108, v134, v135
        v_cvt_pk_rtz_f16_f32 v109, v136, v137
        v_lshlrev_b32 v134, 16, v110
        v_lshlrev_b32 v135, 16, v111
        v_and_b32 v136, 0xffff0000, v110
        v_and_b32 v137, 0xffff0000, v111
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v110, v134, v135
        v_cvt_pk_rtz_f16_f32 v111, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v112
        v_lshlrev_b32 v135, 16, v113
        v_and_b32 v136, 0xffff0000, v112
        v_and_b32 v137, 0xffff0000, v113
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v112, v134, v135
        v_cvt_pk_rtz_f16_f32 v113, v136, v137
        v_lshlrev_b32 v134, 16, v114
        v_lshlrev_b32 v135, 16, v115
        v_and_b32 v136, 0xffff0000, v114
        v_and_b32 v137, 0xffff0000, v115
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v114, v134, v135
        v_cvt_pk_rtz_f16_f32 v115, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v116
        v_lshlrev_b32 v135, 16, v117
        v_and_b32 v136, 0xffff0000, v116
        v_and_b32 v137, 0xffff0000, v117
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v116, v134, v135
        v_cvt_pk_rtz_f16_f32 v117, v136, v137
        v_lshlrev_b32 v134, 16, v118
        v_lshlrev_b32 v135, 16, v119
        v_and_b32 v136, 0xffff0000, v118
        v_and_b32 v137, 0xffff0000, v119
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v118, v134, v135
        v_cvt_pk_rtz_f16_f32 v119, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v120
        v_lshlrev_b32 v135, 16, v121
        v_and_b32 v136, 0xffff0000, v120
        v_and_b32 v137, 0xffff0000, v121
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v120, v134, v135
        v_cvt_pk_rtz_f16_f32 v121, v136, v137
        v_lshlrev_b32 v134, 16, v122
        v_lshlrev_b32 v135, 16, v123
        v_and_b32 v136, 0xffff0000, v122
        v_and_b32 v137, 0xffff0000, v123
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v122, v134, v135
        v_cvt_pk_rtz_f16_f32 v123, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v124
        v_lshlrev_b32 v135, 16, v125
        v_and_b32 v136, 0xffff0000, v124
        v_and_b32 v137, 0xffff0000, v125
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v124, v134, v135
        v_cvt_pk_rtz_f16_f32 v125, v136, v137
        v_lshlrev_b32 v134, 16, v126
        v_lshlrev_b32 v135, 16, v127
        v_and_b32 v136, 0xffff0000, v126
        v_and_b32 v137, 0xffff0000, v127
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v126, v134, v135
        v_cvt_pk_rtz_f16_f32 v127, v136, v137
        // words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)
        v_lshlrev_b32 v134, 16, v128
        v_lshlrev_b32 v135, 16, v129
        v_and_b32 v136, 0xffff0000, v128
        v_and_b32 v137, 0xffff0000, v129
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v128, v134, v135
        v_cvt_pk_rtz_f16_f32 v129, v136, v137
        v_lshlrev_b32 v134, 16, v130
        v_lshlrev_b32 v135, 16, v131
        v_and_b32 v136, 0xffff0000, v130
        v_and_b32 v137, 0xffff0000, v131
        v_mul_f32 v134, s18, v134
        v_mul_f32 v135, s18, v135
        v_mul_f32 v136, s18, v136
        v_mul_f32 v137, s18, v137
        v_cvt_pk_rtz_f16_f32 v130, v134, v135
        v_cvt_pk_rtz_f16_f32 v131, v136, v137
        global_store_dwordx4 v3, v[4:7], s[4:5] offset:0
        global_store_dwordx4 v3, v[8:11], s[4:5] offset:32
        global_store_dwordx4 v3, v[12:15], s[4:5] offset:64
        global_store_dwordx4 v3, v[16:19], s[4:5] offset:96
        global_store_dwordx4 v3, v[20:23], s[4:5] offset:128
        global_store_dwordx4 v3, v[24:27], s[4:5] offset:160
        global_store_dwordx4 v3, v[28:31], s[4:5] offset:192
        global_store_dwordx4 v3, v[32:35], s[4:5] offset:224
        global_store_dwordx4 v3, v[36:39], s[4:5] offset:256
        global_store_dwordx4 v3, v[40:43], s[4:5] offset:288
        global_store_dwordx4 v3, v[44:47], s[4:5] offset:320
        global_store_dwordx4 v3, v[48:51], s[4:5] offset:352
        global_store_dwordx4 v3, v[52:55], s[4:5] offset:384
        global_store_dwordx4 v3, v[56:59], s[4:5] offset:416
        global_store_dwordx4 v3, v[60:63], s[4:5] offset:448
        global_store_dwordx4 v3, v[64:67], s[4:5] offset:480
        global_store_dwordx4 v3, v[68:71], s[4:5] offset:16
        global_store_dwordx4 v3, v[72:75], s[4:5] offset:48
        global_store_dwordx4 v3, v[76:79], s[4:5] offset:80
        global_store_dwordx4 v3, v[80:83], s[4:5] offset:112
        global_store_dwordx4 v3, v[84:87], s[4:5] offset:144
        global_store_dwordx4 v3, v[88:91], s[4:5] offset:176
        global_store_dwordx4 v3, v[92:95], s[4:5] offset:208
        global_store_dwordx4 v3, v[96:99], s[4:5] offset:240
        global_store_dwordx4 v3, v[100:103], s[4:5] offset:272
        global_store_dwordx4 v3, v[104:107], s[4:5] offset:304
        global_store_dwordx4 v3, v[108:111], s[4:5] offset:336
        global_store_dwordx4 v3, v[112:115], s[4:5] offset:368
        global_store_dwordx4 v3, v[116:119], s[4:5] offset:400
        global_store_dwordx4 v3, v[120:123], s[4:5] offset:432
        global_store_dwordx4 v3, v[124:127], s[4:5] offset:464
        global_store_dwordx4 v3, v[128:131], s[4:5] offset:496
.Li_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s15
        v_add_nc_u32 v1, 64, v1
        s_branch .Li_step
.Li_end:
        s_cmp_eq_u32 s9, 2
        s_cbranch_scc0 .Li_done
        // every lane's maximum, at 4 (64 r + lane): the whole wave again
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s15
        s_lshl_b32 s13, s10, 6
        s_wait_alu 0xfffe
        v_add_nc_u32 v133, s13, v0
        v_lshlrev_b32 v133, 2, v133
        global_store_dword v133, v132, s[4:5]
.Li_done:
        s_endpgm
