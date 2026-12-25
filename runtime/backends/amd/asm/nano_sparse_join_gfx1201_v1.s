// =============================================================================
// File: nano_sparse_join_gfx1201_v1.s
// Description: The runs of each Nano row's attention, added up in their order.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sparse_join_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        v_and_b32 v0, 31, v0
        s_and_b32 s10, ttmp9, 15
        s_lshr_b32 s11, ttmp9, 4
        s_mul_i32 s10, s10, 1024
        v_lshlrev_b32 v1, 5, v0
        v_add_nc_u32 v1, s10, v1
        s_mul_i32 s11, s11, 16384
        s_wait_kmcnt 0x0
        s_wait_alu 0xfffe
        s_add_u32 s8, s8, s11
        s_addc_u32 s9, s9, 0
        s_mul_i32 s11, s11, s6
        s_wait_alu 0xfffe
        s_add_u32 s4, s4, s11
        s_addc_u32 s5, s5, 0
        v_mov_b32 v4, 0
        v_mov_b32 v5, 0
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        s_wait_kmcnt 0x0
        global_load_dwordx4 v[16:19], v1, s[4:5] offset:0
        global_load_dwordx4 v[20:23], v1, s[4:5] offset:16
        s_cmp_le_u32 s6, 1
        s_cbranch_scc1 .Lloaded
        global_load_dwordx4 v[24:27], v1, s[4:5] offset:16384
        global_load_dwordx4 v[28:31], v1, s[4:5] offset:16400
        s_cmp_le_u32 s6, 2
        s_cbranch_scc1 .Lloaded
        global_load_dwordx4 v[32:35], v1, s[4:5] offset:32768
        global_load_dwordx4 v[36:39], v1, s[4:5] offset:32784
        global_load_dwordx4 v[40:43], v1, s[4:5] offset:49152
        global_load_dwordx4 v[44:47], v1, s[4:5] offset:49168
        s_cmp_le_u32 s6, 4
        s_cbranch_scc1 .Lloaded
        global_load_dwordx4 v[48:51], v1, s[4:5] offset:65536
        global_load_dwordx4 v[52:55], v1, s[4:5] offset:65552
        global_load_dwordx4 v[56:59], v1, s[4:5] offset:81920
        global_load_dwordx4 v[60:63], v1, s[4:5] offset:81936
        global_load_dwordx4 v[64:67], v1, s[4:5] offset:98304
        global_load_dwordx4 v[68:71], v1, s[4:5] offset:98320
        global_load_dwordx4 v[72:75], v1, s[4:5] offset:114688
        global_load_dwordx4 v[76:79], v1, s[4:5] offset:114704
        s_cmp_le_u32 s6, 8
        s_cbranch_scc1 .Lloaded
        global_load_dwordx4 v[80:83], v1, s[4:5] offset:131072
        global_load_dwordx4 v[84:87], v1, s[4:5] offset:131088
        global_load_dwordx4 v[88:91], v1, s[4:5] offset:147456
        global_load_dwordx4 v[92:95], v1, s[4:5] offset:147472
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:163840
        global_load_dwordx4 v[100:103], v1, s[4:5] offset:163856
        global_load_dwordx4 v[104:107], v1, s[4:5] offset:180224
        global_load_dwordx4 v[108:111], v1, s[4:5] offset:180240
        global_load_dwordx4 v[112:115], v1, s[4:5] offset:196608
        global_load_dwordx4 v[116:119], v1, s[4:5] offset:196624
        global_load_dwordx4 v[120:123], v1, s[4:5] offset:212992
        global_load_dwordx4 v[124:127], v1, s[4:5] offset:213008
        global_load_dwordx4 v[128:131], v1, s[4:5] offset:229376
        global_load_dwordx4 v[132:135], v1, s[4:5] offset:229392
        global_load_dwordx4 v[136:139], v1, s[4:5] offset:245760
        global_load_dwordx4 v[140:143], v1, s[4:5] offset:245776
.Lloaded:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v4, v4, v16
        v_add_f32 v5, v5, v17
        v_add_f32 v6, v6, v18
        v_add_f32 v7, v7, v19
        v_add_f32 v8, v8, v20
        v_add_f32 v9, v9, v21
        v_add_f32 v10, v10, v22
        v_add_f32 v11, v11, v23
        s_cmp_le_u32 s6, 1
        s_cbranch_scc1 .Ladded
        v_add_f32 v4, v4, v24
        v_add_f32 v5, v5, v25
        v_add_f32 v6, v6, v26
        v_add_f32 v7, v7, v27
        v_add_f32 v8, v8, v28
        v_add_f32 v9, v9, v29
        v_add_f32 v10, v10, v30
        v_add_f32 v11, v11, v31
        s_cmp_le_u32 s6, 2
        s_cbranch_scc1 .Ladded
        v_add_f32 v4, v4, v32
        v_add_f32 v5, v5, v33
        v_add_f32 v6, v6, v34
        v_add_f32 v7, v7, v35
        v_add_f32 v8, v8, v36
        v_add_f32 v9, v9, v37
        v_add_f32 v10, v10, v38
        v_add_f32 v11, v11, v39
        v_add_f32 v4, v4, v40
        v_add_f32 v5, v5, v41
        v_add_f32 v6, v6, v42
        v_add_f32 v7, v7, v43
        v_add_f32 v8, v8, v44
        v_add_f32 v9, v9, v45
        v_add_f32 v10, v10, v46
        v_add_f32 v11, v11, v47
        s_cmp_le_u32 s6, 4
        s_cbranch_scc1 .Ladded
        v_add_f32 v4, v4, v48
        v_add_f32 v5, v5, v49
        v_add_f32 v6, v6, v50
        v_add_f32 v7, v7, v51
        v_add_f32 v8, v8, v52
        v_add_f32 v9, v9, v53
        v_add_f32 v10, v10, v54
        v_add_f32 v11, v11, v55
        v_add_f32 v4, v4, v56
        v_add_f32 v5, v5, v57
        v_add_f32 v6, v6, v58
        v_add_f32 v7, v7, v59
        v_add_f32 v8, v8, v60
        v_add_f32 v9, v9, v61
        v_add_f32 v10, v10, v62
        v_add_f32 v11, v11, v63
        v_add_f32 v4, v4, v64
        v_add_f32 v5, v5, v65
        v_add_f32 v6, v6, v66
        v_add_f32 v7, v7, v67
        v_add_f32 v8, v8, v68
        v_add_f32 v9, v9, v69
        v_add_f32 v10, v10, v70
        v_add_f32 v11, v11, v71
        v_add_f32 v4, v4, v72
        v_add_f32 v5, v5, v73
        v_add_f32 v6, v6, v74
        v_add_f32 v7, v7, v75
        v_add_f32 v8, v8, v76
        v_add_f32 v9, v9, v77
        v_add_f32 v10, v10, v78
        v_add_f32 v11, v11, v79
        s_cmp_le_u32 s6, 8
        s_cbranch_scc1 .Ladded
        v_add_f32 v4, v4, v80
        v_add_f32 v5, v5, v81
        v_add_f32 v6, v6, v82
        v_add_f32 v7, v7, v83
        v_add_f32 v8, v8, v84
        v_add_f32 v9, v9, v85
        v_add_f32 v10, v10, v86
        v_add_f32 v11, v11, v87
        v_add_f32 v4, v4, v88
        v_add_f32 v5, v5, v89
        v_add_f32 v6, v6, v90
        v_add_f32 v7, v7, v91
        v_add_f32 v8, v8, v92
        v_add_f32 v9, v9, v93
        v_add_f32 v10, v10, v94
        v_add_f32 v11, v11, v95
        v_add_f32 v4, v4, v96
        v_add_f32 v5, v5, v97
        v_add_f32 v6, v6, v98
        v_add_f32 v7, v7, v99
        v_add_f32 v8, v8, v100
        v_add_f32 v9, v9, v101
        v_add_f32 v10, v10, v102
        v_add_f32 v11, v11, v103
        v_add_f32 v4, v4, v104
        v_add_f32 v5, v5, v105
        v_add_f32 v6, v6, v106
        v_add_f32 v7, v7, v107
        v_add_f32 v8, v8, v108
        v_add_f32 v9, v9, v109
        v_add_f32 v10, v10, v110
        v_add_f32 v11, v11, v111
        v_add_f32 v4, v4, v112
        v_add_f32 v5, v5, v113
        v_add_f32 v6, v6, v114
        v_add_f32 v7, v7, v115
        v_add_f32 v8, v8, v116
        v_add_f32 v9, v9, v117
        v_add_f32 v10, v10, v118
        v_add_f32 v11, v11, v119
        v_add_f32 v4, v4, v120
        v_add_f32 v5, v5, v121
        v_add_f32 v6, v6, v122
        v_add_f32 v7, v7, v123
        v_add_f32 v8, v8, v124
        v_add_f32 v9, v9, v125
        v_add_f32 v10, v10, v126
        v_add_f32 v11, v11, v127
        v_add_f32 v4, v4, v128
        v_add_f32 v5, v5, v129
        v_add_f32 v6, v6, v130
        v_add_f32 v7, v7, v131
        v_add_f32 v8, v8, v132
        v_add_f32 v9, v9, v133
        v_add_f32 v10, v10, v134
        v_add_f32 v11, v11, v135
        v_add_f32 v4, v4, v136
        v_add_f32 v5, v5, v137
        v_add_f32 v6, v6, v138
        v_add_f32 v7, v7, v139
        v_add_f32 v8, v8, v140
        v_add_f32 v9, v9, v141
        v_add_f32 v10, v10, v142
        v_add_f32 v11, v11, v143
.Ladded:
        global_store_dwordx4 v1, v[4:7], s[8:9] offset:0
        global_store_dwordx4 v1, v[8:11], s[8:9] offset:16
        s_endpgm
