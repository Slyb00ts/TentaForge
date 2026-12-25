// =============================================================================
// File: nano_head_join_gfx1201_v1.s
// Description: The normed embedding of a token and the normed row before it, for the Nano head.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_head_join_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        v_and_b32 v0, 31, v0
        v_lshlrev_b32 v1, 4, v0
        v_mov_b32 v2, 0
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        s_lshr_b32 s12, ttmp9, 1
        s_and_b32 s13, ttmp9, 1
        s_lshl_b32 s14, s12, 5
        s_wait_kmcnt 0x0
        s_load_dwordx2 s[16:17], s[6:7], s14
        s_mul_i32 s46, s12, 12288
        s_add_u32 s4, s4, s46
        s_addc_u32 s5, s5, 0
        s_mul_i32 s46, s13, 12288
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, 0
        s_mul_i32 s46, ttmp9, 12288
        s_add_u32 s10, s10, s46
        s_addc_u32 s11, s11, 0
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s13, 0
        s_cselect_b64 s[4:5], s[4:5], s[16:17]
        global_load_dwordx4 v[8:11], v1, s[4:5] offset:0
        global_load_dwordx4 v[12:15], v1, s[4:5] offset:512
        global_load_dwordx4 v[16:19], v1, s[4:5] offset:1024
        global_load_dwordx4 v[20:23], v1, s[4:5] offset:1536
        global_load_dwordx4 v[24:27], v1, s[4:5] offset:2048
        global_load_dwordx4 v[28:31], v1, s[4:5] offset:2560
        global_load_dwordx4 v[32:35], v1, s[4:5] offset:3072
        global_load_dwordx4 v[36:39], v1, s[4:5] offset:3584
        global_load_dwordx4 v[40:43], v1, s[4:5] offset:4096
        global_load_dwordx4 v[44:47], v1, s[4:5] offset:4608
        global_load_dwordx4 v[48:51], v1, s[4:5] offset:5120
        global_load_dwordx4 v[52:55], v1, s[4:5] offset:5632
        global_load_dwordx4 v[56:59], v1, s[4:5] offset:6144
        global_load_dwordx4 v[60:63], v1, s[4:5] offset:6656
        global_load_dwordx4 v[64:67], v1, s[4:5] offset:7168
        global_load_dwordx4 v[68:71], v1, s[4:5] offset:7680
        global_load_dwordx4 v[72:75], v1, s[4:5] offset:8192
        global_load_dwordx4 v[76:79], v1, s[4:5] offset:8704
        global_load_dwordx4 v[80:83], v1, s[4:5] offset:9216
        global_load_dwordx4 v[84:87], v1, s[4:5] offset:9728
        global_load_dwordx4 v[88:91], v1, s[4:5] offset:10240
        global_load_dwordx4 v[92:95], v1, s[4:5] offset:10752
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:11264
        global_load_dwordx4 v[100:103], v1, s[4:5] offset:11776
        global_load_dwordx4 v[104:107], v1, s[8:9] offset:0
        global_load_dwordx4 v[108:111], v1, s[8:9] offset:512
        global_load_dwordx4 v[112:115], v1, s[8:9] offset:1024
        global_load_dwordx4 v[116:119], v1, s[8:9] offset:1536
        global_load_dwordx4 v[120:123], v1, s[8:9] offset:2048
        global_load_dwordx4 v[124:127], v1, s[8:9] offset:2560
        global_load_dwordx4 v[128:131], v1, s[8:9] offset:3072
        global_load_dwordx4 v[132:135], v1, s[8:9] offset:3584
        global_load_dwordx4 v[136:139], v1, s[8:9] offset:4096
        global_load_dwordx4 v[140:143], v1, s[8:9] offset:4608
        global_load_dwordx4 v[144:147], v1, s[8:9] offset:5120
        global_load_dwordx4 v[148:151], v1, s[8:9] offset:5632
        global_load_dwordx4 v[152:155], v1, s[8:9] offset:6144
        global_load_dwordx4 v[156:159], v1, s[8:9] offset:6656
        global_load_dwordx4 v[160:163], v1, s[8:9] offset:7168
        global_load_dwordx4 v[164:167], v1, s[8:9] offset:7680
        global_load_dwordx4 v[168:171], v1, s[8:9] offset:8192
        global_load_dwordx4 v[172:175], v1, s[8:9] offset:8704
        global_load_dwordx4 v[176:179], v1, s[8:9] offset:9216
        global_load_dwordx4 v[180:183], v1, s[8:9] offset:9728
        global_load_dwordx4 v[184:187], v1, s[8:9] offset:10240
        global_load_dwordx4 v[188:191], v1, s[8:9] offset:10752
        global_load_dwordx4 v[192:195], v1, s[8:9] offset:11264
        global_load_dwordx4 v[196:199], v1, s[8:9] offset:11776
        s_wait_loadcnt 0x0
        v_fma_f32 v2, v8, v8, v2
        v_fma_f32 v2, v9, v9, v2
        v_fma_f32 v2, v10, v10, v2
        v_fma_f32 v2, v11, v11, v2
        v_fma_f32 v2, v12, v12, v2
        v_fma_f32 v2, v13, v13, v2
        v_fma_f32 v2, v14, v14, v2
        v_fma_f32 v2, v15, v15, v2
        v_fma_f32 v2, v16, v16, v2
        v_fma_f32 v2, v17, v17, v2
        v_fma_f32 v2, v18, v18, v2
        v_fma_f32 v2, v19, v19, v2
        v_fma_f32 v2, v20, v20, v2
        v_fma_f32 v2, v21, v21, v2
        v_fma_f32 v2, v22, v22, v2
        v_fma_f32 v2, v23, v23, v2
        v_fma_f32 v2, v24, v24, v2
        v_fma_f32 v2, v25, v25, v2
        v_fma_f32 v2, v26, v26, v2
        v_fma_f32 v2, v27, v27, v2
        v_fma_f32 v2, v28, v28, v2
        v_fma_f32 v2, v29, v29, v2
        v_fma_f32 v2, v30, v30, v2
        v_fma_f32 v2, v31, v31, v2
        v_fma_f32 v2, v32, v32, v2
        v_fma_f32 v2, v33, v33, v2
        v_fma_f32 v2, v34, v34, v2
        v_fma_f32 v2, v35, v35, v2
        v_fma_f32 v2, v36, v36, v2
        v_fma_f32 v2, v37, v37, v2
        v_fma_f32 v2, v38, v38, v2
        v_fma_f32 v2, v39, v39, v2
        v_fma_f32 v2, v40, v40, v2
        v_fma_f32 v2, v41, v41, v2
        v_fma_f32 v2, v42, v42, v2
        v_fma_f32 v2, v43, v43, v2
        v_fma_f32 v2, v44, v44, v2
        v_fma_f32 v2, v45, v45, v2
        v_fma_f32 v2, v46, v46, v2
        v_fma_f32 v2, v47, v47, v2
        v_fma_f32 v2, v48, v48, v2
        v_fma_f32 v2, v49, v49, v2
        v_fma_f32 v2, v50, v50, v2
        v_fma_f32 v2, v51, v51, v2
        v_fma_f32 v2, v52, v52, v2
        v_fma_f32 v2, v53, v53, v2
        v_fma_f32 v2, v54, v54, v2
        v_fma_f32 v2, v55, v55, v2
        v_fma_f32 v2, v56, v56, v2
        v_fma_f32 v2, v57, v57, v2
        v_fma_f32 v2, v58, v58, v2
        v_fma_f32 v2, v59, v59, v2
        v_fma_f32 v2, v60, v60, v2
        v_fma_f32 v2, v61, v61, v2
        v_fma_f32 v2, v62, v62, v2
        v_fma_f32 v2, v63, v63, v2
        v_fma_f32 v2, v64, v64, v2
        v_fma_f32 v2, v65, v65, v2
        v_fma_f32 v2, v66, v66, v2
        v_fma_f32 v2, v67, v67, v2
        v_fma_f32 v2, v68, v68, v2
        v_fma_f32 v2, v69, v69, v2
        v_fma_f32 v2, v70, v70, v2
        v_fma_f32 v2, v71, v71, v2
        v_fma_f32 v2, v72, v72, v2
        v_fma_f32 v2, v73, v73, v2
        v_fma_f32 v2, v74, v74, v2
        v_fma_f32 v2, v75, v75, v2
        v_fma_f32 v2, v76, v76, v2
        v_fma_f32 v2, v77, v77, v2
        v_fma_f32 v2, v78, v78, v2
        v_fma_f32 v2, v79, v79, v2
        v_fma_f32 v2, v80, v80, v2
        v_fma_f32 v2, v81, v81, v2
        v_fma_f32 v2, v82, v82, v2
        v_fma_f32 v2, v83, v83, v2
        v_fma_f32 v2, v84, v84, v2
        v_fma_f32 v2, v85, v85, v2
        v_fma_f32 v2, v86, v86, v2
        v_fma_f32 v2, v87, v87, v2
        v_fma_f32 v2, v88, v88, v2
        v_fma_f32 v2, v89, v89, v2
        v_fma_f32 v2, v90, v90, v2
        v_fma_f32 v2, v91, v91, v2
        v_fma_f32 v2, v92, v92, v2
        v_fma_f32 v2, v93, v93, v2
        v_fma_f32 v2, v94, v94, v2
        v_fma_f32 v2, v95, v95, v2
        v_fma_f32 v2, v96, v96, v2
        v_fma_f32 v2, v97, v97, v2
        v_fma_f32 v2, v98, v98, v2
        v_fma_f32 v2, v99, v99, v2
        v_fma_f32 v2, v100, v100, v2
        v_fma_f32 v2, v101, v101, v2
        v_fma_f32 v2, v102, v102, v2
        v_fma_f32 v2, v103, v103, v2
        v_add_f32_dpp v2, v2, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v2, v2, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v3, v2, s40, s41
        v_add_f32 v2, v3, v2
        v_mul_f32 v2, 0x39aaaaab, v2
        v_add_f32 v2, 0x3727c5ac, v2
        v_sqrt_f32 v2, v2
        v_rcp_f32 v2, v2
        v_mul_f32 v8, v8, v2
        v_mul_f32 v9, v9, v2
        v_mul_f32 v10, v10, v2
        v_mul_f32 v11, v11, v2
        v_mul_f32 v8, v8, v104
        v_mul_f32 v9, v9, v105
        v_mul_f32 v10, v10, v106
        v_mul_f32 v11, v11, v107
        global_store_dwordx4 v1, v[8:11], s[10:11] offset:0
        v_mul_f32 v12, v12, v2
        v_mul_f32 v13, v13, v2
        v_mul_f32 v14, v14, v2
        v_mul_f32 v15, v15, v2
        v_mul_f32 v12, v12, v108
        v_mul_f32 v13, v13, v109
        v_mul_f32 v14, v14, v110
        v_mul_f32 v15, v15, v111
        global_store_dwordx4 v1, v[12:15], s[10:11] offset:512
        v_mul_f32 v16, v16, v2
        v_mul_f32 v17, v17, v2
        v_mul_f32 v18, v18, v2
        v_mul_f32 v19, v19, v2
        v_mul_f32 v16, v16, v112
        v_mul_f32 v17, v17, v113
        v_mul_f32 v18, v18, v114
        v_mul_f32 v19, v19, v115
        global_store_dwordx4 v1, v[16:19], s[10:11] offset:1024
        v_mul_f32 v20, v20, v2
        v_mul_f32 v21, v21, v2
        v_mul_f32 v22, v22, v2
        v_mul_f32 v23, v23, v2
        v_mul_f32 v20, v20, v116
        v_mul_f32 v21, v21, v117
        v_mul_f32 v22, v22, v118
        v_mul_f32 v23, v23, v119
        global_store_dwordx4 v1, v[20:23], s[10:11] offset:1536
        v_mul_f32 v24, v24, v2
        v_mul_f32 v25, v25, v2
        v_mul_f32 v26, v26, v2
        v_mul_f32 v27, v27, v2
        v_mul_f32 v24, v24, v120
        v_mul_f32 v25, v25, v121
        v_mul_f32 v26, v26, v122
        v_mul_f32 v27, v27, v123
        global_store_dwordx4 v1, v[24:27], s[10:11] offset:2048
        v_mul_f32 v28, v28, v2
        v_mul_f32 v29, v29, v2
        v_mul_f32 v30, v30, v2
        v_mul_f32 v31, v31, v2
        v_mul_f32 v28, v28, v124
        v_mul_f32 v29, v29, v125
        v_mul_f32 v30, v30, v126
        v_mul_f32 v31, v31, v127
        global_store_dwordx4 v1, v[28:31], s[10:11] offset:2560
        v_mul_f32 v32, v32, v2
        v_mul_f32 v33, v33, v2
        v_mul_f32 v34, v34, v2
        v_mul_f32 v35, v35, v2
        v_mul_f32 v32, v32, v128
        v_mul_f32 v33, v33, v129
        v_mul_f32 v34, v34, v130
        v_mul_f32 v35, v35, v131
        global_store_dwordx4 v1, v[32:35], s[10:11] offset:3072
        v_mul_f32 v36, v36, v2
        v_mul_f32 v37, v37, v2
        v_mul_f32 v38, v38, v2
        v_mul_f32 v39, v39, v2
        v_mul_f32 v36, v36, v132
        v_mul_f32 v37, v37, v133
        v_mul_f32 v38, v38, v134
        v_mul_f32 v39, v39, v135
        global_store_dwordx4 v1, v[36:39], s[10:11] offset:3584
        v_mul_f32 v40, v40, v2
        v_mul_f32 v41, v41, v2
        v_mul_f32 v42, v42, v2
        v_mul_f32 v43, v43, v2
        v_mul_f32 v40, v40, v136
        v_mul_f32 v41, v41, v137
        v_mul_f32 v42, v42, v138
        v_mul_f32 v43, v43, v139
        global_store_dwordx4 v1, v[40:43], s[10:11] offset:4096
        v_mul_f32 v44, v44, v2
        v_mul_f32 v45, v45, v2
        v_mul_f32 v46, v46, v2
        v_mul_f32 v47, v47, v2
        v_mul_f32 v44, v44, v140
        v_mul_f32 v45, v45, v141
        v_mul_f32 v46, v46, v142
        v_mul_f32 v47, v47, v143
        global_store_dwordx4 v1, v[44:47], s[10:11] offset:4608
        v_mul_f32 v48, v48, v2
        v_mul_f32 v49, v49, v2
        v_mul_f32 v50, v50, v2
        v_mul_f32 v51, v51, v2
        v_mul_f32 v48, v48, v144
        v_mul_f32 v49, v49, v145
        v_mul_f32 v50, v50, v146
        v_mul_f32 v51, v51, v147
        global_store_dwordx4 v1, v[48:51], s[10:11] offset:5120
        v_mul_f32 v52, v52, v2
        v_mul_f32 v53, v53, v2
        v_mul_f32 v54, v54, v2
        v_mul_f32 v55, v55, v2
        v_mul_f32 v52, v52, v148
        v_mul_f32 v53, v53, v149
        v_mul_f32 v54, v54, v150
        v_mul_f32 v55, v55, v151
        global_store_dwordx4 v1, v[52:55], s[10:11] offset:5632
        v_mul_f32 v56, v56, v2
        v_mul_f32 v57, v57, v2
        v_mul_f32 v58, v58, v2
        v_mul_f32 v59, v59, v2
        v_mul_f32 v56, v56, v152
        v_mul_f32 v57, v57, v153
        v_mul_f32 v58, v58, v154
        v_mul_f32 v59, v59, v155
        global_store_dwordx4 v1, v[56:59], s[10:11] offset:6144
        v_mul_f32 v60, v60, v2
        v_mul_f32 v61, v61, v2
        v_mul_f32 v62, v62, v2
        v_mul_f32 v63, v63, v2
        v_mul_f32 v60, v60, v156
        v_mul_f32 v61, v61, v157
        v_mul_f32 v62, v62, v158
        v_mul_f32 v63, v63, v159
        global_store_dwordx4 v1, v[60:63], s[10:11] offset:6656
        v_mul_f32 v64, v64, v2
        v_mul_f32 v65, v65, v2
        v_mul_f32 v66, v66, v2
        v_mul_f32 v67, v67, v2
        v_mul_f32 v64, v64, v160
        v_mul_f32 v65, v65, v161
        v_mul_f32 v66, v66, v162
        v_mul_f32 v67, v67, v163
        global_store_dwordx4 v1, v[64:67], s[10:11] offset:7168
        v_mul_f32 v68, v68, v2
        v_mul_f32 v69, v69, v2
        v_mul_f32 v70, v70, v2
        v_mul_f32 v71, v71, v2
        v_mul_f32 v68, v68, v164
        v_mul_f32 v69, v69, v165
        v_mul_f32 v70, v70, v166
        v_mul_f32 v71, v71, v167
        global_store_dwordx4 v1, v[68:71], s[10:11] offset:7680
        v_mul_f32 v72, v72, v2
        v_mul_f32 v73, v73, v2
        v_mul_f32 v74, v74, v2
        v_mul_f32 v75, v75, v2
        v_mul_f32 v72, v72, v168
        v_mul_f32 v73, v73, v169
        v_mul_f32 v74, v74, v170
        v_mul_f32 v75, v75, v171
        global_store_dwordx4 v1, v[72:75], s[10:11] offset:8192
        v_mul_f32 v76, v76, v2
        v_mul_f32 v77, v77, v2
        v_mul_f32 v78, v78, v2
        v_mul_f32 v79, v79, v2
        v_mul_f32 v76, v76, v172
        v_mul_f32 v77, v77, v173
        v_mul_f32 v78, v78, v174
        v_mul_f32 v79, v79, v175
        global_store_dwordx4 v1, v[76:79], s[10:11] offset:8704
        v_mul_f32 v80, v80, v2
        v_mul_f32 v81, v81, v2
        v_mul_f32 v82, v82, v2
        v_mul_f32 v83, v83, v2
        v_mul_f32 v80, v80, v176
        v_mul_f32 v81, v81, v177
        v_mul_f32 v82, v82, v178
        v_mul_f32 v83, v83, v179
        global_store_dwordx4 v1, v[80:83], s[10:11] offset:9216
        v_mul_f32 v84, v84, v2
        v_mul_f32 v85, v85, v2
        v_mul_f32 v86, v86, v2
        v_mul_f32 v87, v87, v2
        v_mul_f32 v84, v84, v180
        v_mul_f32 v85, v85, v181
        v_mul_f32 v86, v86, v182
        v_mul_f32 v87, v87, v183
        global_store_dwordx4 v1, v[84:87], s[10:11] offset:9728
        v_mul_f32 v88, v88, v2
        v_mul_f32 v89, v89, v2
        v_mul_f32 v90, v90, v2
        v_mul_f32 v91, v91, v2
        v_mul_f32 v88, v88, v184
        v_mul_f32 v89, v89, v185
        v_mul_f32 v90, v90, v186
        v_mul_f32 v91, v91, v187
        global_store_dwordx4 v1, v[88:91], s[10:11] offset:10240
        v_mul_f32 v92, v92, v2
        v_mul_f32 v93, v93, v2
        v_mul_f32 v94, v94, v2
        v_mul_f32 v95, v95, v2
        v_mul_f32 v92, v92, v188
        v_mul_f32 v93, v93, v189
        v_mul_f32 v94, v94, v190
        v_mul_f32 v95, v95, v191
        global_store_dwordx4 v1, v[92:95], s[10:11] offset:10752
        v_mul_f32 v96, v96, v2
        v_mul_f32 v97, v97, v2
        v_mul_f32 v98, v98, v2
        v_mul_f32 v99, v99, v2
        v_mul_f32 v96, v96, v192
        v_mul_f32 v97, v97, v193
        v_mul_f32 v98, v98, v194
        v_mul_f32 v99, v99, v195
        global_store_dwordx4 v1, v[96:99], s[10:11] offset:11264
        v_mul_f32 v100, v100, v2
        v_mul_f32 v101, v101, v2
        v_mul_f32 v102, v102, v2
        v_mul_f32 v103, v103, v2
        v_mul_f32 v100, v100, v196
        v_mul_f32 v101, v101, v197
        v_mul_f32 v102, v102, v198
        v_mul_f32 v103, v103, v199
        global_store_dwordx4 v1, v[100:103], s[10:11] offset:11776
        s_endpgm
