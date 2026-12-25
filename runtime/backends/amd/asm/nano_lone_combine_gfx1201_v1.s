// =============================================================================
// File: nano_lone_combine_gfx1201_v1.s
// Description: The weighted and normalized sum of the ten expert rows of one token, in one workgroup.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_lone_combine_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx2 s[48:49], s[0:1], 0x38
        v_and_b32 v0, 0x3ff, v0
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s44, v1
        v_lshlrev_b32 v2, 4, v0
        v_mov_b32 v1, 0
        s_wait_kmcnt 0x0
        s_mul_i32 s46, ttmp9, 40
        s_add_u32 s6, s6, s46
        s_addc_u32 s7, s7, 0
        s_mul_i32 s46, ttmp9, 40
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, 0
        s_mul_i32 s46, ttmp9, 3072
        s_add_u32 s10, s10, s46
        s_addc_u32 s11, s11, 0
        s_mul_i32 s46, ttmp9, 4
        s_add_u32 s14, s14, s46
        s_addc_u32 s15, s15, 0
        global_load_dwordx4 v[16:19], v1, s[6:7]
        global_load_dwordx4 v[20:23], v1, s[6:7] offset:16
        global_load_dwordx2 v[24:25], v1, s[6:7] offset:32
        global_load_dwordx4 v[28:31], v1, s[8:9]
        global_load_dwordx4 v[32:35], v1, s[8:9] offset:16
        global_load_dwordx2 v[36:37], v1, s[8:9] offset:32
        global_load_dwordx4 v[40:43], v2, s[12:13]
        s_wait_loadcnt 0x0
        v_mul_u32_u24 v16, 3072, v16
        v_add_nc_u32 v16, v16, v2
        global_load_dwordx4 v[104:107], v16, s[4:5]
        v_mul_u32_u24 v17, 3072, v17
        v_add_nc_u32 v17, v17, v2
        global_load_dwordx4 v[108:111], v17, s[4:5]
        v_mul_u32_u24 v18, 3072, v18
        v_add_nc_u32 v18, v18, v2
        global_load_dwordx4 v[112:115], v18, s[4:5]
        v_mul_u32_u24 v19, 3072, v19
        v_add_nc_u32 v19, v19, v2
        global_load_dwordx4 v[116:119], v19, s[4:5]
        v_mul_u32_u24 v20, 3072, v20
        v_add_nc_u32 v20, v20, v2
        global_load_dwordx4 v[120:123], v20, s[4:5]
        v_mul_u32_u24 v21, 3072, v21
        v_add_nc_u32 v21, v21, v2
        global_load_dwordx4 v[124:127], v21, s[4:5]
        v_mul_u32_u24 v22, 3072, v22
        v_add_nc_u32 v22, v22, v2
        global_load_dwordx4 v[128:131], v22, s[4:5]
        v_mul_u32_u24 v23, 3072, v23
        v_add_nc_u32 v23, v23, v2
        global_load_dwordx4 v[132:135], v23, s[4:5]
        v_mul_u32_u24 v24, 3072, v24
        v_add_nc_u32 v24, v24, v2
        global_load_dwordx4 v[136:139], v24, s[4:5]
        v_mul_u32_u24 v25, 3072, v25
        v_add_nc_u32 v25, v25, v2
        global_load_dwordx4 v[140:143], v25, s[4:5]
        s_wait_loadcnt 0x0
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mul_f32 v104, v104, v28
        v_mul_f32 v105, v105, v28
        v_mul_f32 v106, v106, v28
        v_mul_f32 v107, v107, v28
        v_add_f32 v48, v48, v104
        v_add_f32 v49, v49, v105
        v_add_f32 v50, v50, v106
        v_add_f32 v51, v51, v107
        v_mul_f32 v108, v108, v29
        v_mul_f32 v109, v109, v29
        v_mul_f32 v110, v110, v29
        v_mul_f32 v111, v111, v29
        v_add_f32 v48, v48, v108
        v_add_f32 v49, v49, v109
        v_add_f32 v50, v50, v110
        v_add_f32 v51, v51, v111
        v_mul_f32 v112, v112, v30
        v_mul_f32 v113, v113, v30
        v_mul_f32 v114, v114, v30
        v_mul_f32 v115, v115, v30
        v_add_f32 v48, v48, v112
        v_add_f32 v49, v49, v113
        v_add_f32 v50, v50, v114
        v_add_f32 v51, v51, v115
        v_mul_f32 v116, v116, v31
        v_mul_f32 v117, v117, v31
        v_mul_f32 v118, v118, v31
        v_mul_f32 v119, v119, v31
        v_add_f32 v48, v48, v116
        v_add_f32 v49, v49, v117
        v_add_f32 v50, v50, v118
        v_add_f32 v51, v51, v119
        v_mul_f32 v120, v120, v32
        v_mul_f32 v121, v121, v32
        v_mul_f32 v122, v122, v32
        v_mul_f32 v123, v123, v32
        v_add_f32 v48, v48, v120
        v_add_f32 v49, v49, v121
        v_add_f32 v50, v50, v122
        v_add_f32 v51, v51, v123
        v_mul_f32 v124, v124, v33
        v_mul_f32 v125, v125, v33
        v_mul_f32 v126, v126, v33
        v_mul_f32 v127, v127, v33
        v_add_f32 v48, v48, v124
        v_add_f32 v49, v49, v125
        v_add_f32 v50, v50, v126
        v_add_f32 v51, v51, v127
        v_mul_f32 v128, v128, v34
        v_mul_f32 v129, v129, v34
        v_mul_f32 v130, v130, v34
        v_mul_f32 v131, v131, v34
        v_add_f32 v48, v48, v128
        v_add_f32 v49, v49, v129
        v_add_f32 v50, v50, v130
        v_add_f32 v51, v51, v131
        v_mul_f32 v132, v132, v35
        v_mul_f32 v133, v133, v35
        v_mul_f32 v134, v134, v35
        v_mul_f32 v135, v135, v35
        v_add_f32 v48, v48, v132
        v_add_f32 v49, v49, v133
        v_add_f32 v50, v50, v134
        v_add_f32 v51, v51, v135
        v_mul_f32 v136, v136, v36
        v_mul_f32 v137, v137, v36
        v_mul_f32 v138, v138, v36
        v_mul_f32 v139, v139, v36
        v_add_f32 v48, v48, v136
        v_add_f32 v49, v49, v137
        v_add_f32 v50, v50, v138
        v_add_f32 v51, v51, v139
        v_mul_f32 v140, v140, v37
        v_mul_f32 v141, v141, v37
        v_mul_f32 v142, v142, v37
        v_mul_f32 v143, v143, v37
        v_add_f32 v48, v48, v140
        v_add_f32 v49, v49, v141
        v_add_f32 v50, v50, v142
        v_add_f32 v51, v51, v143
        ds_store_b128 v2, v[48:51]
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc0 .Lsummed
        s_mov_b32 s45, 0
        v_and_b32 v3, 31, v0
        v_mul_u32_u24 v3, 96, v3
        v_add_nc_u32 v3, s45, v3
        ds_load_b128 v[80:83], v3 offset:0
        ds_load_b128 v[84:87], v3 offset:16
        ds_load_b128 v[88:91], v3 offset:32
        ds_load_b128 v[92:95], v3 offset:48
        ds_load_b128 v[96:99], v3 offset:64
        ds_load_b128 v[100:103], v3 offset:80
        s_wait_dscnt 0x0
        v_mul_f32 v80, v80, v80
        v_mul_f32 v81, v81, v81
        v_mul_f32 v82, v82, v82
        v_mul_f32 v83, v83, v83
        v_mul_f32 v84, v84, v84
        v_mul_f32 v85, v85, v85
        v_mul_f32 v86, v86, v86
        v_mul_f32 v87, v87, v87
        v_mul_f32 v88, v88, v88
        v_mul_f32 v89, v89, v89
        v_mul_f32 v90, v90, v90
        v_mul_f32 v91, v91, v91
        v_mul_f32 v92, v92, v92
        v_mul_f32 v93, v93, v93
        v_mul_f32 v94, v94, v94
        v_mul_f32 v95, v95, v95
        v_mul_f32 v96, v96, v96
        v_mul_f32 v97, v97, v97
        v_mul_f32 v98, v98, v98
        v_mul_f32 v99, v99, v99
        v_mul_f32 v100, v100, v100
        v_mul_f32 v101, v101, v101
        v_mul_f32 v102, v102, v102
        v_mul_f32 v103, v103, v103
        v_mov_b32 v4, v80
        v_add_f32 v4, v4, v81
        v_add_f32 v4, v4, v82
        v_add_f32 v4, v4, v83
        v_add_f32 v4, v4, v84
        v_add_f32 v4, v4, v85
        v_add_f32 v4, v4, v86
        v_add_f32 v4, v4, v87
        v_add_f32 v4, v4, v88
        v_add_f32 v4, v4, v89
        v_add_f32 v4, v4, v90
        v_add_f32 v4, v4, v91
        v_add_f32 v4, v4, v92
        v_add_f32 v4, v4, v93
        v_add_f32 v4, v4, v94
        v_add_f32 v4, v4, v95
        v_add_f32 v4, v4, v96
        v_add_f32 v4, v4, v97
        v_add_f32 v4, v4, v98
        v_add_f32 v4, v4, v99
        v_add_f32 v4, v4, v100
        v_add_f32 v4, v4, v101
        v_add_f32 v4, v4, v102
        v_add_f32 v4, v4, v103
        v_add_f32 v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_f32 v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_f32 v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_f32 v4, v4, v4 row_shr:8 bound_ctrl:0
        v_permlanex16_b32 v7, v4, -1, -1
        s_mov_b32 exec_lo, 0xffff0000
        v_add_f32 v4, v4, v7
        s_mov_b32 exec_lo, -1
        v_permlanex16_b32 v5, v4, -1, -1
        v_mov_b32 v5, v4 row_shr:1
        s_mov_b32 exec_lo, 1
        v_mov_b32 v5, 0
        s_mov_b32 exec_lo, -1
        s_mov_b32 s43, 0
.Lround:
        v_add_f32 v4, v5, v80
        v_add_f32 v4, v4, v81
        v_add_f32 v4, v4, v82
        v_add_f32 v4, v4, v83
        v_add_f32 v4, v4, v84
        v_add_f32 v4, v4, v85
        v_add_f32 v4, v4, v86
        v_add_f32 v4, v4, v87
        v_add_f32 v4, v4, v88
        v_add_f32 v4, v4, v89
        v_add_f32 v4, v4, v90
        v_add_f32 v4, v4, v91
        v_add_f32 v4, v4, v92
        v_add_f32 v4, v4, v93
        v_add_f32 v4, v4, v94
        v_add_f32 v4, v4, v95
        v_add_f32 v4, v4, v96
        v_add_f32 v4, v4, v97
        v_add_f32 v4, v4, v98
        v_add_f32 v4, v4, v99
        v_add_f32 v4, v4, v100
        v_add_f32 v4, v4, v101
        v_add_f32 v4, v4, v102
        v_add_f32 v4, v4, v103
        v_permlanex16_b32 v6, v4, -1, -1
        v_mov_b32 v6, v4 row_shr:1
        s_mov_b32 exec_lo, 1
        v_mov_b32 v6, 0
        s_mov_b32 exec_lo, -1
        v_cmp_ne_u32 vcc_lo, v6, v5
        s_cmp_eq_u32 vcc_lo, 0
        s_cbranch_scc1 .Lsettled
        s_add_u32 s43, s43, 1
        s_cmp_gt_u32 s43, 8
        s_cbranch_scc1 .Lstep
        v_sub_f32 v6, v6, v5
        v_add_f32 v6, v6, v6 row_shr:1 bound_ctrl:0
        v_add_f32 v6, v6, v6 row_shr:2 bound_ctrl:0
        v_add_f32 v6, v6, v6 row_shr:4 bound_ctrl:0
        v_add_f32 v6, v6, v6 row_shr:8 bound_ctrl:0
        v_permlanex16_b32 v7, v6, -1, -1
        s_mov_b32 exec_lo, 0xffff0000
        v_add_f32 v6, v6, v7
        s_mov_b32 exec_lo, -1
        v_add_f32 v5, v5, v6
        s_branch .Lround
.Lstep:
        v_mov_b32 v5, v6
        s_branch .Lround
.Lsettled:
        v_readlane_b32 s47, v4, 31
        v_mov_b32 v4, s47
        s_mov_b32 s46, exec_lo
        v_cmpx_class_f32 v4, 0x207
        v_mov_b32 v6, 0
        v_mov_b32 v7, 1
        global_store_dword v6, v7, s[14:15]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s46
        v_mov_b32 v5, 0x44400000
        v_div_scale_f32 v7, null, v5, v5, v4
        v_rcp_f32 v8, v7
        v_xor_b32 v7, 0x80000000, v7
        v_fma_f32 v9, v7, v8, 1.0
        v_fmac_f32 v8, v9, v8
        v_div_scale_f32 v9, vcc_lo, v4, v5, v4
        v_mul_f32 v10, v9, v8
        v_fma_f32 v11, v7, v10, v9
        v_fmac_f32 v10, v11, v8
        v_fmac_f32 v9, v7, v10
        v_div_fmas_f32 v7, v9, v8, v10
        v_div_fixup_f32 v6, v7, v5, v4
        v_add_f32 v6, 0x3727c5ac, v6
        v_sqrt_f32 v7, v6
        v_add_nc_u32 v8, -1, v7
        v_add_nc_u32 v9, 1, v7
        v_fma_f32 v10, -v8, v7, v6
        v_cmp_ge_f32 vcc_lo, 0, v10
        v_fma_f32 v10, -v9, v7, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v7, v8, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v7, v9, vcc_lo
        v_mov_b32 v6, 1.0
        v_div_scale_f32 v8, null, v7, v7, v6
        v_rcp_f32 v9, v8
        v_xor_b32 v8, 0x80000000, v8
        v_fma_f32 v10, v8, v9, 1.0
        v_fmac_f32 v9, v10, v9
        v_div_scale_f32 v10, vcc_lo, v6, v7, v6
        v_mul_f32 v11, v10, v9
        v_fma_f32 v12, v8, v11, v10
        v_fmac_f32 v11, v12, v9
        v_fmac_f32 v10, v8, v11
        s_wait_alu 0xfffd
        v_div_fmas_f32 v8, v10, v9, v11
        v_div_fixup_f32 v5, v8, v7, v6
        s_mov_b32 exec_lo, 1
        v_mov_b32 v3, s44
        v_lshlrev_b32 v3, 2, v3
        ds_store_b32 v3, v5 offset:3072
        s_mov_b32 exec_lo, -1
.Lsummed:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v3, 0
        ds_load_b32 v14, v3 offset:3072
        s_wait_dscnt 0x0
        v_mul_f32 v48, v48, v14
        v_mul_f32 v49, v49, v14
        v_mul_f32 v50, v50, v14
        v_mul_f32 v51, v51, v14
        v_mul_f32 v48, v48, v40
        v_mul_f32 v49, v49, v41
        v_mul_f32 v50, v50, v42
        v_mul_f32 v51, v51, v43
        global_store_dwordx4 v2, v[48:51], s[10:11] offset:0
        s_cmp_eq_u64 s[48:49], 0
        s_cbranch_scc1 .Ldone
        v_lshlrev_b32 v3, 2, v0
        s_and_b32 s46, ttmp9, 15
        v_lshrrev_b32 v80, 5, v3
        v_mul_u32_u24 v93, 1088, v80
        v_and_b32 v80, 7, v3
        v_add_nc_u32 v92, v93, v80
        v_bfe_u32 v80, v3, 4, 1
        v_lshl_add_u32 v92, v80, 3, v92
        v_bfe_u32 v80, v3, 3, 1
        v_lshl_add_u32 v92, v80, 8, v92
        s_wait_alu 0xfffe
        s_lshl_b32 s47, s46, 4
        s_wait_alu 0xfffe
        v_add_nc_u32 v92, s47, v92
        s_lshl_b32 s47, s46, 2
        s_wait_alu 0xfffe
        v_add_nc_u32 v93, s47, v93
        s_lshr_b32 s45, ttmp9, 4
        s_wait_alu 0xfffe
        s_mul_i32 s46, s45, 26112
        s_cmp_eq_u64 s[48:49], 0
        s_wait_alu 0xfffe
        s_cselect_b32 s46, 0, s46
        s_wait_alu 0xfffe
        s_add_u32 s48, s48, s46
        s_addc_u32 s49, s49, 0
        v_maximum_f32 v82, |v48|, |v49|
        v_maximum3_f32 v82, v82, |v50|, |v51|
        v_maximum_f32_e64_dpp v82, v82, v82 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v82, v82, v82 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v82, v82, v82 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v83, 0x46fefe00
        v_div_scale_f32 v84, null, v83, v83, v82
        v_rcp_f32 v85, v84
        v_xor_b32 v84, 0x80000000, v84
        v_fma_f32 v86, v84, v85, 1.0
        v_fmac_f32 v85, v86, v85
        v_div_scale_f32 v86, vcc_lo, v82, v83, v82
        v_mul_f32 v87, v86, v85
        v_fma_f32 v88, v84, v87, v86
        v_fmac_f32 v87, v88, v85
        v_fmac_f32 v86, v84, v87
        s_wait_alu 0xfffd
        v_div_fmas_f32 v84, v86, v85, v87
        v_div_fixup_f32 v80, v84, v83, v82
        v_div_scale_f32 v84, null, v82, v82, v83
        v_rcp_f32 v85, v84
        v_xor_b32 v84, 0x80000000, v84
        v_fma_f32 v86, v84, v85, 1.0
        v_fmac_f32 v85, v86, v85
        v_div_scale_f32 v86, vcc_lo, v83, v82, v83
        v_mul_f32 v87, v86, v85
        v_fma_f32 v88, v84, v87, v86
        v_fmac_f32 v87, v88, v85
        v_fmac_f32 v86, v84, v87
        s_wait_alu 0xfffd
        v_div_fmas_f32 v84, v86, v85, v87
        v_div_fixup_f32 v81, v84, v82, v83
        v_cmp_class_f32 s46, v82, 0x203
        v_cmp_gt_f32 s47, 0x0d800000, v82
        s_or_b32 vcc_lo, s46, s47
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v80, v80, 0, s47
        v_cndmask_b32_e64 v80, v80, 0x7fc00000, s46
        v_mul_f32 v48, v48, v81
        v_mul_f32 v49, v49, v81
        v_mul_f32 v50, v50, v81
        v_mul_f32 v51, v51, v81
        v_add_f32 v48, 0x4b400080, v48
        v_add_f32 v49, 0x4b400080, v49
        v_add_f32 v50, 0x4b400080, v50
        v_add_f32 v51, 0x4b400080, v51
        v_perm_b32 v88, v49, v48, 0x0c0c0501
        v_perm_b32 v84, v51, v50, 0x05010c0c
        v_or_b32 v88, v88, v84
        v_perm_b32 v90, v49, v48, 0x0c0c0400
        v_perm_b32 v84, v51, v50, 0x04000c0c
        v_or_b32 v90, v90, v84
        v_xor_b32 v90, 0x80808080, v90
        v_mov_b32 v83, 0
        s_wait_alu 0xfffe
        v_cndmask_b32 v88, v88, v83, vcc_lo
        v_cndmask_b32 v90, v90, v83, vcc_lo
        global_store_dword v92, v88, s[48:49] offset:64
        global_store_dword v92, v90, s[48:49] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v93, v80, s[48:49]
        s_mov_b32 exec_lo, -1
.Ldone:
        s_endpgm
