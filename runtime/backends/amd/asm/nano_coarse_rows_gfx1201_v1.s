// =============================================================================
// File: nano_coarse_rows_gfx1201_v1.s
// Description: The scores of the Nano head's candidates against their stored rows of the output matrix.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_coarse_rows_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[28:31], s[0:1], 0x30
        v_and_b32 v0, 31, v0
        v_lshlrev_b32 v1, 2, v0
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        v_lshlrev_b32 v1, 7, v0
        s_lshr_b32 s17, ttmp9, 10
        s_mul_i32 s17, s17, 12288
        s_lshl_b32 s18, ttmp9, 5
        s_wait_kmcnt 0x0
        s_add_u32 s6, s6, s17
        s_addc_u32 s7, s7, 0
        s_add_u32 s4, s4, s18
        s_addc_u32 s5, s5, 0
        s_add_u32 s14, s14, s18
        s_addc_u32 s15, s15, 0
        global_load_dwordx4 v[24:27], v1, s[6:7] offset:0
        global_load_dwordx4 v[28:31], v1, s[6:7] offset:16
        global_load_dwordx4 v[32:35], v1, s[6:7] offset:32
        global_load_dwordx4 v[36:39], v1, s[6:7] offset:48
        global_load_dwordx4 v[40:43], v1, s[6:7] offset:64
        global_load_dwordx4 v[44:47], v1, s[6:7] offset:80
        global_load_dwordx4 v[48:51], v1, s[6:7] offset:96
        global_load_dwordx4 v[52:55], v1, s[6:7] offset:112
        global_load_dwordx4 v[56:59], v1, s[6:7] offset:4096
        global_load_dwordx4 v[60:63], v1, s[6:7] offset:4112
        global_load_dwordx4 v[64:67], v1, s[6:7] offset:4128
        global_load_dwordx4 v[68:71], v1, s[6:7] offset:4144
        global_load_dwordx4 v[72:75], v1, s[6:7] offset:4160
        global_load_dwordx4 v[76:79], v1, s[6:7] offset:4176
        global_load_dwordx4 v[80:83], v1, s[6:7] offset:4192
        global_load_dwordx4 v[84:87], v1, s[6:7] offset:4208
        global_load_dwordx4 v[88:91], v1, s[6:7] offset:8192
        global_load_dwordx4 v[92:95], v1, s[6:7] offset:8208
        global_load_dwordx4 v[96:99], v1, s[6:7] offset:8224
        global_load_dwordx4 v[100:103], v1, s[6:7] offset:8240
        global_load_dwordx4 v[104:107], v1, s[6:7] offset:8256
        global_load_dwordx4 v[108:111], v1, s[6:7] offset:8272
        global_load_dwordx4 v[112:115], v1, s[6:7] offset:8288
        global_load_dwordx4 v[116:119], v1, s[6:7] offset:8304
        s_wait_loadcnt 0x0
        v_mov_b32 v120, 0
        v_add_f32 v120, v24, v120
        v_add_f32 v120, v25, v120
        v_add_f32 v120, v26, v120
        v_add_f32 v120, v27, v120
        v_add_f32 v120, v28, v120
        v_add_f32 v120, v29, v120
        v_add_f32 v120, v30, v120
        v_add_f32 v120, v31, v120
        v_add_f32 v120, v32, v120
        v_add_f32 v120, v33, v120
        v_add_f32 v120, v34, v120
        v_add_f32 v120, v35, v120
        v_add_f32 v120, v36, v120
        v_add_f32 v120, v37, v120
        v_add_f32 v120, v38, v120
        v_add_f32 v120, v39, v120
        v_add_f32 v120, v40, v120
        v_add_f32 v120, v41, v120
        v_add_f32 v120, v42, v120
        v_add_f32 v120, v43, v120
        v_add_f32 v120, v44, v120
        v_add_f32 v120, v45, v120
        v_add_f32 v120, v46, v120
        v_add_f32 v120, v47, v120
        v_add_f32 v120, v48, v120
        v_add_f32 v120, v49, v120
        v_add_f32 v120, v50, v120
        v_add_f32 v120, v51, v120
        v_add_f32 v120, v52, v120
        v_add_f32 v120, v53, v120
        v_add_f32 v120, v54, v120
        v_add_f32 v120, v55, v120
        v_mov_b32 v121, 0
        v_add_f32 v121, v56, v121
        v_add_f32 v121, v57, v121
        v_add_f32 v121, v58, v121
        v_add_f32 v121, v59, v121
        v_add_f32 v121, v60, v121
        v_add_f32 v121, v61, v121
        v_add_f32 v121, v62, v121
        v_add_f32 v121, v63, v121
        v_add_f32 v121, v64, v121
        v_add_f32 v121, v65, v121
        v_add_f32 v121, v66, v121
        v_add_f32 v121, v67, v121
        v_add_f32 v121, v68, v121
        v_add_f32 v121, v69, v121
        v_add_f32 v121, v70, v121
        v_add_f32 v121, v71, v121
        v_add_f32 v121, v72, v121
        v_add_f32 v121, v73, v121
        v_add_f32 v121, v74, v121
        v_add_f32 v121, v75, v121
        v_add_f32 v121, v76, v121
        v_add_f32 v121, v77, v121
        v_add_f32 v121, v78, v121
        v_add_f32 v121, v79, v121
        v_add_f32 v121, v80, v121
        v_add_f32 v121, v81, v121
        v_add_f32 v121, v82, v121
        v_add_f32 v121, v83, v121
        v_add_f32 v121, v84, v121
        v_add_f32 v121, v85, v121
        v_add_f32 v121, v86, v121
        v_add_f32 v121, v87, v121
        v_mov_b32 v122, 0
        v_add_f32 v122, v88, v122
        v_add_f32 v122, v89, v122
        v_add_f32 v122, v90, v122
        v_add_f32 v122, v91, v122
        v_add_f32 v122, v92, v122
        v_add_f32 v122, v93, v122
        v_add_f32 v122, v94, v122
        v_add_f32 v122, v95, v122
        v_add_f32 v122, v96, v122
        v_add_f32 v122, v97, v122
        v_add_f32 v122, v98, v122
        v_add_f32 v122, v99, v122
        v_add_f32 v122, v100, v122
        v_add_f32 v122, v101, v122
        v_add_f32 v122, v102, v122
        v_add_f32 v122, v103, v122
        v_add_f32 v122, v104, v122
        v_add_f32 v122, v105, v122
        v_add_f32 v122, v106, v122
        v_add_f32 v122, v107, v122
        v_add_f32 v122, v108, v122
        v_add_f32 v122, v109, v122
        v_add_f32 v122, v110, v122
        v_add_f32 v122, v111, v122
        v_add_f32 v122, v112, v122
        v_add_f32 v122, v113, v122
        v_add_f32 v122, v114, v122
        v_add_f32 v122, v115, v122
        v_add_f32 v122, v116, v122
        v_add_f32 v122, v117, v122
        v_add_f32 v122, v118, v122
        v_add_f32 v122, v119, v122
        s_mov_b32 s19, 4
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 stored_1
        s_cmp_eq_u32 s28, 2
        s_cbranch_scc1 stored_2
stored_0:
        v_mul_u32_u24 v2, 34, v0
batch_0:
        s_load_dwordx2 s[20:21], s[4:5], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_cmp_lt_u32 s20, s12
        s_cselect_b64 s[24:25], s[8:9], s[30:31]
        s_cmp_lt_u32 s20, s29
        s_cselect_b64 s[24:25], s[24:25], s[10:11]
        s_mul_hi_u32 s23, s20, s13
        s_mul_i32 s22, s20, s13
        s_add_u32 s24, s24, s22
        s_addc_u32 s25, s25, s23
        global_load_ushort v123, v2, s[24:25] offset:0
        global_load_dwordx4 v[124:127], v2, s[24:25] offset:2
        global_load_dwordx4 v[128:131], v2, s[24:25] offset:18
        global_load_ushort v143, v2, s[24:25] offset:1088
        global_load_dwordx4 v[144:147], v2, s[24:25] offset:1090
        global_load_dwordx4 v[148:151], v2, s[24:25] offset:1106
        global_load_ushort v163, v2, s[24:25] offset:2176
        global_load_dwordx4 v[164:167], v2, s[24:25] offset:2178
        global_load_dwordx4 v[168:171], v2, s[24:25] offset:2194
        s_cmp_lt_u32 s21, s12
        s_cselect_b64 s[26:27], s[8:9], s[30:31]
        s_cmp_lt_u32 s21, s29
        s_cselect_b64 s[26:27], s[26:27], s[10:11]
        s_mul_hi_u32 s23, s21, s13
        s_mul_i32 s22, s21, s13
        s_add_u32 s26, s26, s22
        s_addc_u32 s27, s27, s23
        global_load_ushort v183, v2, s[26:27] offset:0
        global_load_dwordx4 v[184:187], v2, s[26:27] offset:2
        global_load_dwordx4 v[188:191], v2, s[26:27] offset:18
        global_load_ushort v203, v2, s[26:27] offset:1088
        global_load_dwordx4 v[204:207], v2, s[26:27] offset:1090
        global_load_dwordx4 v[208:211], v2, s[26:27] offset:1106
        global_load_ushort v223, v2, s[26:27] offset:2176
        global_load_dwordx4 v[224:227], v2, s[26:27] offset:2178
        global_load_dwordx4 v[228:231], v2, s[26:27] offset:2194
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v8, 0
        v_mov_b32 v12, 0
        v_bfe_i32 v14, v124, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v24
        v_bfe_i32 v14, v124, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v25
        v_bfe_i32 v14, v124, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v26
        v_bfe_i32 v14, v124, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v27
        v_bfe_i32 v14, v125, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v28
        v_bfe_i32 v14, v125, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v29
        v_bfe_i32 v14, v125, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v30
        v_bfe_i32 v14, v125, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v31
        v_bfe_i32 v14, v126, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v32
        v_bfe_i32 v14, v126, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v33
        v_bfe_i32 v14, v126, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v34
        v_bfe_i32 v14, v126, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v35
        v_bfe_i32 v14, v127, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v36
        v_bfe_i32 v14, v127, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v37
        v_bfe_i32 v14, v127, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v38
        v_bfe_i32 v14, v127, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v39
        v_bfe_i32 v14, v128, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v40
        v_bfe_i32 v14, v128, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v41
        v_bfe_i32 v14, v128, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v42
        v_bfe_i32 v14, v128, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v43
        v_bfe_i32 v14, v129, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v44
        v_bfe_i32 v14, v129, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v45
        v_bfe_i32 v14, v129, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v46
        v_bfe_i32 v14, v129, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v47
        v_bfe_i32 v14, v130, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v48
        v_bfe_i32 v14, v130, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v49
        v_bfe_i32 v14, v130, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v50
        v_bfe_i32 v14, v130, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v51
        v_bfe_i32 v14, v131, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v52
        v_bfe_i32 v14, v131, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v53
        v_bfe_i32 v14, v131, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v54
        v_bfe_i32 v14, v131, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v55
        v_cvt_f32_f16 v14, v123.l
        v_fmac_f32 v8, v14, v12
        v_mov_b32 v12, 0
        v_bfe_i32 v14, v144, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v56
        v_bfe_i32 v14, v144, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v57
        v_bfe_i32 v14, v144, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v58
        v_bfe_i32 v14, v144, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v59
        v_bfe_i32 v14, v145, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v60
        v_bfe_i32 v14, v145, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v61
        v_bfe_i32 v14, v145, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v62
        v_bfe_i32 v14, v145, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v63
        v_bfe_i32 v14, v146, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v64
        v_bfe_i32 v14, v146, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v65
        v_bfe_i32 v14, v146, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v66
        v_bfe_i32 v14, v146, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v67
        v_bfe_i32 v14, v147, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v68
        v_bfe_i32 v14, v147, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v69
        v_bfe_i32 v14, v147, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v70
        v_bfe_i32 v14, v147, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v71
        v_bfe_i32 v14, v148, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v72
        v_bfe_i32 v14, v148, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v73
        v_bfe_i32 v14, v148, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v74
        v_bfe_i32 v14, v148, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v75
        v_bfe_i32 v14, v149, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v76
        v_bfe_i32 v14, v149, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v77
        v_bfe_i32 v14, v149, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v78
        v_bfe_i32 v14, v149, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v79
        v_bfe_i32 v14, v150, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v80
        v_bfe_i32 v14, v150, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v81
        v_bfe_i32 v14, v150, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v82
        v_bfe_i32 v14, v150, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v83
        v_bfe_i32 v14, v151, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v84
        v_bfe_i32 v14, v151, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v85
        v_bfe_i32 v14, v151, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v86
        v_bfe_i32 v14, v151, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v87
        v_cvt_f32_f16 v14, v143.l
        v_fmac_f32 v8, v14, v12
        v_mov_b32 v12, 0
        v_bfe_i32 v14, v164, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v88
        v_bfe_i32 v14, v164, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v89
        v_bfe_i32 v14, v164, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v90
        v_bfe_i32 v14, v164, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v91
        v_bfe_i32 v14, v165, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v92
        v_bfe_i32 v14, v165, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v93
        v_bfe_i32 v14, v165, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v94
        v_bfe_i32 v14, v165, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v95
        v_bfe_i32 v14, v166, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v96
        v_bfe_i32 v14, v166, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v97
        v_bfe_i32 v14, v166, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v98
        v_bfe_i32 v14, v166, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v99
        v_bfe_i32 v14, v167, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v100
        v_bfe_i32 v14, v167, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v101
        v_bfe_i32 v14, v167, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v102
        v_bfe_i32 v14, v167, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v103
        v_bfe_i32 v14, v168, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v104
        v_bfe_i32 v14, v168, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v105
        v_bfe_i32 v14, v168, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v106
        v_bfe_i32 v14, v168, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v107
        v_bfe_i32 v14, v169, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v108
        v_bfe_i32 v14, v169, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v109
        v_bfe_i32 v14, v169, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v110
        v_bfe_i32 v14, v169, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v111
        v_bfe_i32 v14, v170, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v112
        v_bfe_i32 v14, v170, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v113
        v_bfe_i32 v14, v170, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v114
        v_bfe_i32 v14, v170, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v115
        v_bfe_i32 v14, v171, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v116
        v_bfe_i32 v14, v171, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v117
        v_bfe_i32 v14, v171, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v118
        v_bfe_i32 v14, v171, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v119
        v_cvt_f32_f16 v14, v163.l
        v_fmac_f32 v8, v14, v12
        v_add_f32_dpp v8, v8, v8 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v12, v8, s40, s41
        v_add_f32 v8, v12, v8
        v_mov_b32 v9, 0
        v_mov_b32 v12, 0
        v_bfe_i32 v14, v184, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v24
        v_bfe_i32 v14, v184, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v25
        v_bfe_i32 v14, v184, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v26
        v_bfe_i32 v14, v184, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v27
        v_bfe_i32 v14, v185, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v28
        v_bfe_i32 v14, v185, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v29
        v_bfe_i32 v14, v185, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v30
        v_bfe_i32 v14, v185, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v31
        v_bfe_i32 v14, v186, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v32
        v_bfe_i32 v14, v186, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v33
        v_bfe_i32 v14, v186, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v34
        v_bfe_i32 v14, v186, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v35
        v_bfe_i32 v14, v187, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v36
        v_bfe_i32 v14, v187, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v37
        v_bfe_i32 v14, v187, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v38
        v_bfe_i32 v14, v187, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v39
        v_bfe_i32 v14, v188, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v40
        v_bfe_i32 v14, v188, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v41
        v_bfe_i32 v14, v188, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v42
        v_bfe_i32 v14, v188, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v43
        v_bfe_i32 v14, v189, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v44
        v_bfe_i32 v14, v189, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v45
        v_bfe_i32 v14, v189, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v46
        v_bfe_i32 v14, v189, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v47
        v_bfe_i32 v14, v190, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v48
        v_bfe_i32 v14, v190, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v49
        v_bfe_i32 v14, v190, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v50
        v_bfe_i32 v14, v190, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v51
        v_bfe_i32 v14, v191, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v52
        v_bfe_i32 v14, v191, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v53
        v_bfe_i32 v14, v191, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v54
        v_bfe_i32 v14, v191, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v55
        v_cvt_f32_f16 v14, v183.l
        v_fmac_f32 v9, v14, v12
        v_mov_b32 v12, 0
        v_bfe_i32 v14, v204, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v56
        v_bfe_i32 v14, v204, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v57
        v_bfe_i32 v14, v204, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v58
        v_bfe_i32 v14, v204, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v59
        v_bfe_i32 v14, v205, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v60
        v_bfe_i32 v14, v205, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v61
        v_bfe_i32 v14, v205, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v62
        v_bfe_i32 v14, v205, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v63
        v_bfe_i32 v14, v206, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v64
        v_bfe_i32 v14, v206, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v65
        v_bfe_i32 v14, v206, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v66
        v_bfe_i32 v14, v206, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v67
        v_bfe_i32 v14, v207, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v68
        v_bfe_i32 v14, v207, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v69
        v_bfe_i32 v14, v207, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v70
        v_bfe_i32 v14, v207, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v71
        v_bfe_i32 v14, v208, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v72
        v_bfe_i32 v14, v208, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v73
        v_bfe_i32 v14, v208, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v74
        v_bfe_i32 v14, v208, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v75
        v_bfe_i32 v14, v209, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v76
        v_bfe_i32 v14, v209, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v77
        v_bfe_i32 v14, v209, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v78
        v_bfe_i32 v14, v209, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v79
        v_bfe_i32 v14, v210, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v80
        v_bfe_i32 v14, v210, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v81
        v_bfe_i32 v14, v210, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v82
        v_bfe_i32 v14, v210, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v83
        v_bfe_i32 v14, v211, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v84
        v_bfe_i32 v14, v211, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v85
        v_bfe_i32 v14, v211, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v86
        v_bfe_i32 v14, v211, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v87
        v_cvt_f32_f16 v14, v203.l
        v_fmac_f32 v9, v14, v12
        v_mov_b32 v12, 0
        v_bfe_i32 v14, v224, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v88
        v_bfe_i32 v14, v224, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v89
        v_bfe_i32 v14, v224, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v90
        v_bfe_i32 v14, v224, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v91
        v_bfe_i32 v14, v225, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v92
        v_bfe_i32 v14, v225, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v93
        v_bfe_i32 v14, v225, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v94
        v_bfe_i32 v14, v225, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v95
        v_bfe_i32 v14, v226, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v96
        v_bfe_i32 v14, v226, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v97
        v_bfe_i32 v14, v226, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v98
        v_bfe_i32 v14, v226, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v99
        v_bfe_i32 v14, v227, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v100
        v_bfe_i32 v14, v227, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v101
        v_bfe_i32 v14, v227, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v102
        v_bfe_i32 v14, v227, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v103
        v_bfe_i32 v14, v228, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v104
        v_bfe_i32 v14, v228, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v105
        v_bfe_i32 v14, v228, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v106
        v_bfe_i32 v14, v228, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v107
        v_bfe_i32 v14, v229, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v108
        v_bfe_i32 v14, v229, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v109
        v_bfe_i32 v14, v229, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v110
        v_bfe_i32 v14, v229, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v111
        v_bfe_i32 v14, v230, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v112
        v_bfe_i32 v14, v230, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v113
        v_bfe_i32 v14, v230, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v114
        v_bfe_i32 v14, v230, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v115
        v_bfe_i32 v14, v231, 0, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v116
        v_bfe_i32 v14, v231, 8, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v117
        v_bfe_i32 v14, v231, 16, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v118
        v_bfe_i32 v14, v231, 24, 8
        v_cvt_f32_i32 v14, v14
        v_fmac_f32 v12, v14, v119
        v_cvt_f32_f16 v14, v223.l
        v_fmac_f32 v9, v14, v12
        v_add_f32_dpp v9, v9, v9 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v9, v9, v9 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v9, v9, v9 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v9, v9, v9 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v12, v9, s40, s41
        v_add_f32 v9, v12, v9
        v_mov_b32 v12, 0
        s_mov_b32 exec_lo, 1
        global_store_dwordx2 v12, v[8:9], s[14:15]
        s_mov_b32 exec_lo, -1
        s_add_u32 s4, s4, 8
        s_addc_u32 s5, s5, 0
        s_add_u32 s14, s14, 8
        s_addc_u32 s15, s15, 0
        s_sub_u32 s19, s19, 1
        s_cmp_lg_u32 s19, 0
        s_cbranch_scc1 batch_0
        s_endpgm
stored_1:
        v_lshrrev_b32 v2, 3, v0
        v_mul_u32_u24 v2, 176, v2
        v_and_b32 v5, 7, v0
        v_lshrrev_b32 v3, 1, v5
        v_lshl_add_u32 v3, v3, 5, v2
        v_and_b32 v6, 1, v0
        v_lshlrev_b32 v6, 2, v6
        v_and_b32 v7, 3, v0
        v_lshlrev_b32 v7, 3, v7
batch_1:
        s_load_dwordx2 s[20:21], s[4:5], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_cmp_lt_u32 s20, s12
        s_cselect_b64 s[24:25], s[8:9], s[30:31]
        s_cmp_lt_u32 s20, s29
        s_cselect_b64 s[24:25], s[24:25], s[10:11]
        s_mul_hi_u32 s23, s20, s13
        s_mul_i32 s22, s20, s13
        s_add_u32 s24, s24, s22
        s_addc_u32 s25, s25, s23
        global_load_dwordx4 v[123:126], v2, s[24:25] offset:0
        global_load_dwordx4 v[127:130], v2, s[24:25] offset:16
        global_load_dwordx4 v[131:134], v2, s[24:25] offset:32
        global_load_dwordx4 v[135:138], v3, s[24:25] offset:48
        global_load_dwordx4 v[139:142], v3, s[24:25] offset:64
        global_load_dwordx4 v[143:146], v2, s[24:25] offset:704
        global_load_dwordx4 v[147:150], v2, s[24:25] offset:720
        global_load_dwordx4 v[151:154], v2, s[24:25] offset:736
        global_load_dwordx4 v[155:158], v3, s[24:25] offset:752
        global_load_dwordx4 v[159:162], v3, s[24:25] offset:768
        global_load_dwordx4 v[163:166], v2, s[24:25] offset:1408
        global_load_dwordx4 v[167:170], v2, s[24:25] offset:1424
        global_load_dwordx4 v[171:174], v2, s[24:25] offset:1440
        global_load_dwordx4 v[175:178], v3, s[24:25] offset:1456
        global_load_dwordx4 v[179:182], v3, s[24:25] offset:1472
        s_cmp_lt_u32 s21, s12
        s_cselect_b64 s[26:27], s[8:9], s[30:31]
        s_cmp_lt_u32 s21, s29
        s_cselect_b64 s[26:27], s[26:27], s[10:11]
        s_mul_hi_u32 s23, s21, s13
        s_mul_i32 s22, s21, s13
        s_add_u32 s26, s26, s22
        s_addc_u32 s27, s27, s23
        global_load_dwordx4 v[183:186], v2, s[26:27] offset:0
        global_load_dwordx4 v[187:190], v2, s[26:27] offset:16
        global_load_dwordx4 v[191:194], v2, s[26:27] offset:32
        global_load_dwordx4 v[195:198], v3, s[26:27] offset:48
        global_load_dwordx4 v[199:202], v3, s[26:27] offset:64
        global_load_dwordx4 v[203:206], v2, s[26:27] offset:704
        global_load_dwordx4 v[207:210], v2, s[26:27] offset:720
        global_load_dwordx4 v[211:214], v2, s[26:27] offset:736
        global_load_dwordx4 v[215:218], v3, s[26:27] offset:752
        global_load_dwordx4 v[219:222], v3, s[26:27] offset:768
        global_load_dwordx4 v[223:226], v2, s[26:27] offset:1408
        global_load_dwordx4 v[227:230], v2, s[26:27] offset:1424
        global_load_dwordx4 v[231:234], v2, s[26:27] offset:1440
        global_load_dwordx4 v[235:238], v3, s[26:27] offset:1456
        global_load_dwordx4 v[239:242], v3, s[26:27] offset:1472
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v8, 0
        v_lshrrev_b32 v135, v6, v135
        v_and_b32 v135, 0x0f0f0f0f, v135
        v_lshrrev_b32 v127, v5, v127
        v_and_b32 v127, 0x01010101, v127
        v_lshl_or_b32 v135, v127, 4, v135
        v_lshrrev_b32 v136, v6, v136
        v_and_b32 v136, 0x0f0f0f0f, v136
        v_lshrrev_b32 v128, v5, v128
        v_and_b32 v128, 0x01010101, v128
        v_lshl_or_b32 v136, v128, 4, v136
        v_lshrrev_b32 v137, v6, v137
        v_and_b32 v137, 0x0f0f0f0f, v137
        v_lshrrev_b32 v129, v5, v129
        v_and_b32 v129, 0x01010101, v129
        v_lshl_or_b32 v137, v129, 4, v137
        v_lshrrev_b32 v138, v6, v138
        v_and_b32 v138, 0x0f0f0f0f, v138
        v_lshrrev_b32 v130, v5, v130
        v_and_b32 v130, 0x01010101, v130
        v_lshl_or_b32 v138, v130, 4, v138
        v_lshrrev_b32 v139, v6, v139
        v_and_b32 v139, 0x0f0f0f0f, v139
        v_lshrrev_b32 v131, v5, v131
        v_and_b32 v131, 0x01010101, v131
        v_lshl_or_b32 v139, v131, 4, v139
        v_lshrrev_b32 v140, v6, v140
        v_and_b32 v140, 0x0f0f0f0f, v140
        v_lshrrev_b32 v132, v5, v132
        v_and_b32 v132, 0x01010101, v132
        v_lshl_or_b32 v140, v132, 4, v140
        v_lshrrev_b32 v141, v6, v141
        v_and_b32 v141, 0x0f0f0f0f, v141
        v_lshrrev_b32 v133, v5, v133
        v_and_b32 v133, 0x01010101, v133
        v_lshl_or_b32 v141, v133, 4, v141
        v_lshrrev_b32 v142, v6, v142
        v_and_b32 v142, 0x0f0f0f0f, v142
        v_lshrrev_b32 v134, v5, v134
        v_and_b32 v134, 0x01010101, v134
        v_lshl_or_b32 v142, v134, 4, v142
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v135
        v_fmac_f32 v12, v14, v24
        v_cvt_f32_ubyte1 v14, v135
        v_fmac_f32 v12, v14, v25
        v_cvt_f32_ubyte2 v14, v135
        v_fmac_f32 v12, v14, v26
        v_cvt_f32_ubyte3 v14, v135
        v_fmac_f32 v12, v14, v27
        v_cvt_f32_ubyte0 v14, v136
        v_fmac_f32 v12, v14, v28
        v_cvt_f32_ubyte1 v14, v136
        v_fmac_f32 v12, v14, v29
        v_cvt_f32_ubyte2 v14, v136
        v_fmac_f32 v12, v14, v30
        v_cvt_f32_ubyte3 v14, v136
        v_fmac_f32 v12, v14, v31
        v_cvt_f32_ubyte0 v14, v137
        v_fmac_f32 v12, v14, v32
        v_cvt_f32_ubyte1 v14, v137
        v_fmac_f32 v12, v14, v33
        v_cvt_f32_ubyte2 v14, v137
        v_fmac_f32 v12, v14, v34
        v_cvt_f32_ubyte3 v14, v137
        v_fmac_f32 v12, v14, v35
        v_cvt_f32_ubyte0 v14, v138
        v_fmac_f32 v12, v14, v36
        v_cvt_f32_ubyte1 v14, v138
        v_fmac_f32 v12, v14, v37
        v_cvt_f32_ubyte2 v14, v138
        v_fmac_f32 v12, v14, v38
        v_cvt_f32_ubyte3 v14, v138
        v_fmac_f32 v12, v14, v39
        v_cvt_f32_ubyte0 v14, v139
        v_fmac_f32 v12, v14, v40
        v_cvt_f32_ubyte1 v14, v139
        v_fmac_f32 v12, v14, v41
        v_cvt_f32_ubyte2 v14, v139
        v_fmac_f32 v12, v14, v42
        v_cvt_f32_ubyte3 v14, v139
        v_fmac_f32 v12, v14, v43
        v_cvt_f32_ubyte0 v14, v140
        v_fmac_f32 v12, v14, v44
        v_cvt_f32_ubyte1 v14, v140
        v_fmac_f32 v12, v14, v45
        v_cvt_f32_ubyte2 v14, v140
        v_fmac_f32 v12, v14, v46
        v_cvt_f32_ubyte3 v14, v140
        v_fmac_f32 v12, v14, v47
        v_cvt_f32_ubyte0 v14, v141
        v_fmac_f32 v12, v14, v48
        v_cvt_f32_ubyte1 v14, v141
        v_fmac_f32 v12, v14, v49
        v_cvt_f32_ubyte2 v14, v141
        v_fmac_f32 v12, v14, v50
        v_cvt_f32_ubyte3 v14, v141
        v_fmac_f32 v12, v14, v51
        v_cvt_f32_ubyte0 v14, v142
        v_fmac_f32 v12, v14, v52
        v_cvt_f32_ubyte1 v14, v142
        v_fmac_f32 v12, v14, v53
        v_cvt_f32_ubyte2 v14, v142
        v_fmac_f32 v12, v14, v54
        v_cvt_f32_ubyte3 v14, v142
        v_fmac_f32 v12, v14, v55
        v_cmp_gt_u32 vcc_lo, 4, v5
        v_and_b32 v14, 0x0f0f0f0f, v126
        v_lshrrev_b32 v13, 6, v124
        v_and_b32 v13, 0x03030303, v13
        v_lshl_or_b32 v14, v13, 4, v14
        v_and_b32 v124, 0x3f3f3f3f, v124
        s_wait_alu 0xfffd
        v_cndmask_b32 v124, v14, v124, vcc_lo
        v_lshrrev_b32 v14, 4, v126
        v_and_b32 v14, 0x0f0f0f0f, v14
        v_lshrrev_b32 v13, 6, v125
        v_and_b32 v13, 0x03030303, v13
        v_lshl_or_b32 v14, v13, 4, v14
        v_and_b32 v125, 0x3f3f3f3f, v125
        v_cndmask_b32 v125, v14, v125, vcc_lo
        v_lshrrev_b32 v124, v7, v124
        v_lshrrev_b32 v125, v7, v125
        v_cvt_f32_ubyte0 v124, v124
        v_cvt_f32_ubyte0 v125, v125
        v_cvt_f32_f16 v14, v123.l
        v_cvt_f32_f16 v13, v123.h
        v_mul_f32 v124, v14, v124
        v_mul_f32 v125, v13, v125
        v_mul_f32 v12, v124, v12
        v_fma_f32 v12, -v125, v120, v12
        v_add_f32 v8, v8, v12
        v_lshrrev_b32 v155, v6, v155
        v_and_b32 v155, 0x0f0f0f0f, v155
        v_lshrrev_b32 v147, v5, v147
        v_and_b32 v147, 0x01010101, v147
        v_lshl_or_b32 v155, v147, 4, v155
        v_lshrrev_b32 v156, v6, v156
        v_and_b32 v156, 0x0f0f0f0f, v156
        v_lshrrev_b32 v148, v5, v148
        v_and_b32 v148, 0x01010101, v148
        v_lshl_or_b32 v156, v148, 4, v156
        v_lshrrev_b32 v157, v6, v157
        v_and_b32 v157, 0x0f0f0f0f, v157
        v_lshrrev_b32 v149, v5, v149
        v_and_b32 v149, 0x01010101, v149
        v_lshl_or_b32 v157, v149, 4, v157
        v_lshrrev_b32 v158, v6, v158
        v_and_b32 v158, 0x0f0f0f0f, v158
        v_lshrrev_b32 v150, v5, v150
        v_and_b32 v150, 0x01010101, v150
        v_lshl_or_b32 v158, v150, 4, v158
        v_lshrrev_b32 v159, v6, v159
        v_and_b32 v159, 0x0f0f0f0f, v159
        v_lshrrev_b32 v151, v5, v151
        v_and_b32 v151, 0x01010101, v151
        v_lshl_or_b32 v159, v151, 4, v159
        v_lshrrev_b32 v160, v6, v160
        v_and_b32 v160, 0x0f0f0f0f, v160
        v_lshrrev_b32 v152, v5, v152
        v_and_b32 v152, 0x01010101, v152
        v_lshl_or_b32 v160, v152, 4, v160
        v_lshrrev_b32 v161, v6, v161
        v_and_b32 v161, 0x0f0f0f0f, v161
        v_lshrrev_b32 v153, v5, v153
        v_and_b32 v153, 0x01010101, v153
        v_lshl_or_b32 v161, v153, 4, v161
        v_lshrrev_b32 v162, v6, v162
        v_and_b32 v162, 0x0f0f0f0f, v162
        v_lshrrev_b32 v154, v5, v154
        v_and_b32 v154, 0x01010101, v154
        v_lshl_or_b32 v162, v154, 4, v162
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v155
        v_fmac_f32 v12, v14, v56
        v_cvt_f32_ubyte1 v14, v155
        v_fmac_f32 v12, v14, v57
        v_cvt_f32_ubyte2 v14, v155
        v_fmac_f32 v12, v14, v58
        v_cvt_f32_ubyte3 v14, v155
        v_fmac_f32 v12, v14, v59
        v_cvt_f32_ubyte0 v14, v156
        v_fmac_f32 v12, v14, v60
        v_cvt_f32_ubyte1 v14, v156
        v_fmac_f32 v12, v14, v61
        v_cvt_f32_ubyte2 v14, v156
        v_fmac_f32 v12, v14, v62
        v_cvt_f32_ubyte3 v14, v156
        v_fmac_f32 v12, v14, v63
        v_cvt_f32_ubyte0 v14, v157
        v_fmac_f32 v12, v14, v64
        v_cvt_f32_ubyte1 v14, v157
        v_fmac_f32 v12, v14, v65
        v_cvt_f32_ubyte2 v14, v157
        v_fmac_f32 v12, v14, v66
        v_cvt_f32_ubyte3 v14, v157
        v_fmac_f32 v12, v14, v67
        v_cvt_f32_ubyte0 v14, v158
        v_fmac_f32 v12, v14, v68
        v_cvt_f32_ubyte1 v14, v158
        v_fmac_f32 v12, v14, v69
        v_cvt_f32_ubyte2 v14, v158
        v_fmac_f32 v12, v14, v70
        v_cvt_f32_ubyte3 v14, v158
        v_fmac_f32 v12, v14, v71
        v_cvt_f32_ubyte0 v14, v159
        v_fmac_f32 v12, v14, v72
        v_cvt_f32_ubyte1 v14, v159
        v_fmac_f32 v12, v14, v73
        v_cvt_f32_ubyte2 v14, v159
        v_fmac_f32 v12, v14, v74
        v_cvt_f32_ubyte3 v14, v159
        v_fmac_f32 v12, v14, v75
        v_cvt_f32_ubyte0 v14, v160
        v_fmac_f32 v12, v14, v76
        v_cvt_f32_ubyte1 v14, v160
        v_fmac_f32 v12, v14, v77
        v_cvt_f32_ubyte2 v14, v160
        v_fmac_f32 v12, v14, v78
        v_cvt_f32_ubyte3 v14, v160
        v_fmac_f32 v12, v14, v79
        v_cvt_f32_ubyte0 v14, v161
        v_fmac_f32 v12, v14, v80
        v_cvt_f32_ubyte1 v14, v161
        v_fmac_f32 v12, v14, v81
        v_cvt_f32_ubyte2 v14, v161
        v_fmac_f32 v12, v14, v82
        v_cvt_f32_ubyte3 v14, v161
        v_fmac_f32 v12, v14, v83
        v_cvt_f32_ubyte0 v14, v162
        v_fmac_f32 v12, v14, v84
        v_cvt_f32_ubyte1 v14, v162
        v_fmac_f32 v12, v14, v85
        v_cvt_f32_ubyte2 v14, v162
        v_fmac_f32 v12, v14, v86
        v_cvt_f32_ubyte3 v14, v162
        v_fmac_f32 v12, v14, v87
        v_cmp_gt_u32 vcc_lo, 4, v5
        v_and_b32 v14, 0x0f0f0f0f, v146
        v_lshrrev_b32 v13, 6, v144
        v_and_b32 v13, 0x03030303, v13
        v_lshl_or_b32 v14, v13, 4, v14
        v_and_b32 v144, 0x3f3f3f3f, v144
        s_wait_alu 0xfffd
        v_cndmask_b32 v144, v14, v144, vcc_lo
        v_lshrrev_b32 v14, 4, v146
        v_and_b32 v14, 0x0f0f0f0f, v14
        v_lshrrev_b32 v13, 6, v145
        v_and_b32 v13, 0x03030303, v13
        v_lshl_or_b32 v14, v13, 4, v14
        v_and_b32 v145, 0x3f3f3f3f, v145
        v_cndmask_b32 v145, v14, v145, vcc_lo
        v_lshrrev_b32 v144, v7, v144
        v_lshrrev_b32 v145, v7, v145
        v_cvt_f32_ubyte0 v144, v144
        v_cvt_f32_ubyte0 v145, v145
        v_cvt_f32_f16 v14, v143.l
        v_cvt_f32_f16 v13, v143.h
        v_mul_f32 v144, v14, v144
        v_mul_f32 v145, v13, v145
        v_mul_f32 v12, v144, v12
        v_fma_f32 v12, -v145, v121, v12
        v_add_f32 v8, v8, v12
        v_lshrrev_b32 v175, v6, v175
        v_and_b32 v175, 0x0f0f0f0f, v175
        v_lshrrev_b32 v167, v5, v167
        v_and_b32 v167, 0x01010101, v167
        v_lshl_or_b32 v175, v167, 4, v175
        v_lshrrev_b32 v176, v6, v176
        v_and_b32 v176, 0x0f0f0f0f, v176
        v_lshrrev_b32 v168, v5, v168
        v_and_b32 v168, 0x01010101, v168
        v_lshl_or_b32 v176, v168, 4, v176
        v_lshrrev_b32 v177, v6, v177
        v_and_b32 v177, 0x0f0f0f0f, v177
        v_lshrrev_b32 v169, v5, v169
        v_and_b32 v169, 0x01010101, v169
        v_lshl_or_b32 v177, v169, 4, v177
        v_lshrrev_b32 v178, v6, v178
        v_and_b32 v178, 0x0f0f0f0f, v178
        v_lshrrev_b32 v170, v5, v170
        v_and_b32 v170, 0x01010101, v170
        v_lshl_or_b32 v178, v170, 4, v178
        v_lshrrev_b32 v179, v6, v179
        v_and_b32 v179, 0x0f0f0f0f, v179
        v_lshrrev_b32 v171, v5, v171
        v_and_b32 v171, 0x01010101, v171
        v_lshl_or_b32 v179, v171, 4, v179
        v_lshrrev_b32 v180, v6, v180
        v_and_b32 v180, 0x0f0f0f0f, v180
        v_lshrrev_b32 v172, v5, v172
        v_and_b32 v172, 0x01010101, v172
        v_lshl_or_b32 v180, v172, 4, v180
        v_lshrrev_b32 v181, v6, v181
        v_and_b32 v181, 0x0f0f0f0f, v181
        v_lshrrev_b32 v173, v5, v173
        v_and_b32 v173, 0x01010101, v173
        v_lshl_or_b32 v181, v173, 4, v181
        v_lshrrev_b32 v182, v6, v182
        v_and_b32 v182, 0x0f0f0f0f, v182
        v_lshrrev_b32 v174, v5, v174
        v_and_b32 v174, 0x01010101, v174
        v_lshl_or_b32 v182, v174, 4, v182
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v175
        v_fmac_f32 v12, v14, v88
        v_cvt_f32_ubyte1 v14, v175
        v_fmac_f32 v12, v14, v89
        v_cvt_f32_ubyte2 v14, v175
        v_fmac_f32 v12, v14, v90
        v_cvt_f32_ubyte3 v14, v175
        v_fmac_f32 v12, v14, v91
        v_cvt_f32_ubyte0 v14, v176
        v_fmac_f32 v12, v14, v92
        v_cvt_f32_ubyte1 v14, v176
        v_fmac_f32 v12, v14, v93
        v_cvt_f32_ubyte2 v14, v176
        v_fmac_f32 v12, v14, v94
        v_cvt_f32_ubyte3 v14, v176
        v_fmac_f32 v12, v14, v95
        v_cvt_f32_ubyte0 v14, v177
        v_fmac_f32 v12, v14, v96
        v_cvt_f32_ubyte1 v14, v177
        v_fmac_f32 v12, v14, v97
        v_cvt_f32_ubyte2 v14, v177
        v_fmac_f32 v12, v14, v98
        v_cvt_f32_ubyte3 v14, v177
        v_fmac_f32 v12, v14, v99
        v_cvt_f32_ubyte0 v14, v178
        v_fmac_f32 v12, v14, v100
        v_cvt_f32_ubyte1 v14, v178
        v_fmac_f32 v12, v14, v101
        v_cvt_f32_ubyte2 v14, v178
        v_fmac_f32 v12, v14, v102
        v_cvt_f32_ubyte3 v14, v178
        v_fmac_f32 v12, v14, v103
        v_cvt_f32_ubyte0 v14, v179
        v_fmac_f32 v12, v14, v104
        v_cvt_f32_ubyte1 v14, v179
        v_fmac_f32 v12, v14, v105
        v_cvt_f32_ubyte2 v14, v179
        v_fmac_f32 v12, v14, v106
        v_cvt_f32_ubyte3 v14, v179
        v_fmac_f32 v12, v14, v107
        v_cvt_f32_ubyte0 v14, v180
        v_fmac_f32 v12, v14, v108
        v_cvt_f32_ubyte1 v14, v180
        v_fmac_f32 v12, v14, v109
        v_cvt_f32_ubyte2 v14, v180
        v_fmac_f32 v12, v14, v110
        v_cvt_f32_ubyte3 v14, v180
        v_fmac_f32 v12, v14, v111
        v_cvt_f32_ubyte0 v14, v181
        v_fmac_f32 v12, v14, v112
        v_cvt_f32_ubyte1 v14, v181
        v_fmac_f32 v12, v14, v113
        v_cvt_f32_ubyte2 v14, v181
        v_fmac_f32 v12, v14, v114
        v_cvt_f32_ubyte3 v14, v181
        v_fmac_f32 v12, v14, v115
        v_cvt_f32_ubyte0 v14, v182
        v_fmac_f32 v12, v14, v116
        v_cvt_f32_ubyte1 v14, v182
        v_fmac_f32 v12, v14, v117
        v_cvt_f32_ubyte2 v14, v182
        v_fmac_f32 v12, v14, v118
        v_cvt_f32_ubyte3 v14, v182
        v_fmac_f32 v12, v14, v119
        v_cmp_gt_u32 vcc_lo, 4, v5
        v_and_b32 v14, 0x0f0f0f0f, v166
        v_lshrrev_b32 v13, 6, v164
        v_and_b32 v13, 0x03030303, v13
        v_lshl_or_b32 v14, v13, 4, v14
        v_and_b32 v164, 0x3f3f3f3f, v164
        s_wait_alu 0xfffd
        v_cndmask_b32 v164, v14, v164, vcc_lo
        v_lshrrev_b32 v14, 4, v166
        v_and_b32 v14, 0x0f0f0f0f, v14
        v_lshrrev_b32 v13, 6, v165
        v_and_b32 v13, 0x03030303, v13
        v_lshl_or_b32 v14, v13, 4, v14
        v_and_b32 v165, 0x3f3f3f3f, v165
        v_cndmask_b32 v165, v14, v165, vcc_lo
        v_lshrrev_b32 v164, v7, v164
        v_lshrrev_b32 v165, v7, v165
        v_cvt_f32_ubyte0 v164, v164
        v_cvt_f32_ubyte0 v165, v165
        v_cvt_f32_f16 v14, v163.l
        v_cvt_f32_f16 v13, v163.h
        v_mul_f32 v164, v14, v164
        v_mul_f32 v165, v13, v165
        v_mul_f32 v12, v164, v12
        v_fma_f32 v12, -v165, v122, v12
        v_add_f32 v8, v8, v12
        v_add_f32_dpp v8, v8, v8 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v12, v8, s40, s41
        v_add_f32 v8, v12, v8
        v_mov_b32 v9, 0
        v_lshrrev_b32 v195, v6, v195
        v_and_b32 v195, 0x0f0f0f0f, v195
        v_lshrrev_b32 v187, v5, v187
        v_and_b32 v187, 0x01010101, v187
        v_lshl_or_b32 v195, v187, 4, v195
        v_lshrrev_b32 v196, v6, v196
        v_and_b32 v196, 0x0f0f0f0f, v196
        v_lshrrev_b32 v188, v5, v188
        v_and_b32 v188, 0x01010101, v188
        v_lshl_or_b32 v196, v188, 4, v196
        v_lshrrev_b32 v197, v6, v197
        v_and_b32 v197, 0x0f0f0f0f, v197
        v_lshrrev_b32 v189, v5, v189
        v_and_b32 v189, 0x01010101, v189
        v_lshl_or_b32 v197, v189, 4, v197
        v_lshrrev_b32 v198, v6, v198
        v_and_b32 v198, 0x0f0f0f0f, v198
        v_lshrrev_b32 v190, v5, v190
        v_and_b32 v190, 0x01010101, v190
        v_lshl_or_b32 v198, v190, 4, v198
        v_lshrrev_b32 v199, v6, v199
        v_and_b32 v199, 0x0f0f0f0f, v199
        v_lshrrev_b32 v191, v5, v191
        v_and_b32 v191, 0x01010101, v191
        v_lshl_or_b32 v199, v191, 4, v199
        v_lshrrev_b32 v200, v6, v200
        v_and_b32 v200, 0x0f0f0f0f, v200
        v_lshrrev_b32 v192, v5, v192
        v_and_b32 v192, 0x01010101, v192
        v_lshl_or_b32 v200, v192, 4, v200
        v_lshrrev_b32 v201, v6, v201
        v_and_b32 v201, 0x0f0f0f0f, v201
        v_lshrrev_b32 v193, v5, v193
        v_and_b32 v193, 0x01010101, v193
        v_lshl_or_b32 v201, v193, 4, v201
        v_lshrrev_b32 v202, v6, v202
        v_and_b32 v202, 0x0f0f0f0f, v202
        v_lshrrev_b32 v194, v5, v194
        v_and_b32 v194, 0x01010101, v194
        v_lshl_or_b32 v202, v194, 4, v202
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v195
        v_fmac_f32 v12, v14, v24
        v_cvt_f32_ubyte1 v14, v195
        v_fmac_f32 v12, v14, v25
        v_cvt_f32_ubyte2 v14, v195
        v_fmac_f32 v12, v14, v26
        v_cvt_f32_ubyte3 v14, v195
        v_fmac_f32 v12, v14, v27
        v_cvt_f32_ubyte0 v14, v196
        v_fmac_f32 v12, v14, v28
        v_cvt_f32_ubyte1 v14, v196
        v_fmac_f32 v12, v14, v29
        v_cvt_f32_ubyte2 v14, v196
        v_fmac_f32 v12, v14, v30
        v_cvt_f32_ubyte3 v14, v196
        v_fmac_f32 v12, v14, v31
        v_cvt_f32_ubyte0 v14, v197
        v_fmac_f32 v12, v14, v32
        v_cvt_f32_ubyte1 v14, v197
        v_fmac_f32 v12, v14, v33
        v_cvt_f32_ubyte2 v14, v197
        v_fmac_f32 v12, v14, v34
        v_cvt_f32_ubyte3 v14, v197
        v_fmac_f32 v12, v14, v35
        v_cvt_f32_ubyte0 v14, v198
        v_fmac_f32 v12, v14, v36
        v_cvt_f32_ubyte1 v14, v198
        v_fmac_f32 v12, v14, v37
        v_cvt_f32_ubyte2 v14, v198
        v_fmac_f32 v12, v14, v38
        v_cvt_f32_ubyte3 v14, v198
        v_fmac_f32 v12, v14, v39
        v_cvt_f32_ubyte0 v14, v199
        v_fmac_f32 v12, v14, v40
        v_cvt_f32_ubyte1 v14, v199
        v_fmac_f32 v12, v14, v41
        v_cvt_f32_ubyte2 v14, v199
        v_fmac_f32 v12, v14, v42
        v_cvt_f32_ubyte3 v14, v199
        v_fmac_f32 v12, v14, v43
        v_cvt_f32_ubyte0 v14, v200
        v_fmac_f32 v12, v14, v44
        v_cvt_f32_ubyte1 v14, v200
        v_fmac_f32 v12, v14, v45
        v_cvt_f32_ubyte2 v14, v200
        v_fmac_f32 v12, v14, v46
        v_cvt_f32_ubyte3 v14, v200
        v_fmac_f32 v12, v14, v47
        v_cvt_f32_ubyte0 v14, v201
        v_fmac_f32 v12, v14, v48
        v_cvt_f32_ubyte1 v14, v201
        v_fmac_f32 v12, v14, v49
        v_cvt_f32_ubyte2 v14, v201
        v_fmac_f32 v12, v14, v50
        v_cvt_f32_ubyte3 v14, v201
        v_fmac_f32 v12, v14, v51
        v_cvt_f32_ubyte0 v14, v202
        v_fmac_f32 v12, v14, v52
        v_cvt_f32_ubyte1 v14, v202
        v_fmac_f32 v12, v14, v53
        v_cvt_f32_ubyte2 v14, v202
        v_fmac_f32 v12, v14, v54
        v_cvt_f32_ubyte3 v14, v202
        v_fmac_f32 v12, v14, v55
        v_cmp_gt_u32 vcc_lo, 4, v5
        v_and_b32 v14, 0x0f0f0f0f, v186
        v_lshrrev_b32 v13, 6, v184
        v_and_b32 v13, 0x03030303, v13
        v_lshl_or_b32 v14, v13, 4, v14
        v_and_b32 v184, 0x3f3f3f3f, v184
        s_wait_alu 0xfffd
        v_cndmask_b32 v184, v14, v184, vcc_lo
        v_lshrrev_b32 v14, 4, v186
        v_and_b32 v14, 0x0f0f0f0f, v14
        v_lshrrev_b32 v13, 6, v185
        v_and_b32 v13, 0x03030303, v13
        v_lshl_or_b32 v14, v13, 4, v14
        v_and_b32 v185, 0x3f3f3f3f, v185
        v_cndmask_b32 v185, v14, v185, vcc_lo
        v_lshrrev_b32 v184, v7, v184
        v_lshrrev_b32 v185, v7, v185
        v_cvt_f32_ubyte0 v184, v184
        v_cvt_f32_ubyte0 v185, v185
        v_cvt_f32_f16 v14, v183.l
        v_cvt_f32_f16 v13, v183.h
        v_mul_f32 v184, v14, v184
        v_mul_f32 v185, v13, v185
        v_mul_f32 v12, v184, v12
        v_fma_f32 v12, -v185, v120, v12
        v_add_f32 v9, v9, v12
        v_lshrrev_b32 v215, v6, v215
        v_and_b32 v215, 0x0f0f0f0f, v215
        v_lshrrev_b32 v207, v5, v207
        v_and_b32 v207, 0x01010101, v207
        v_lshl_or_b32 v215, v207, 4, v215
        v_lshrrev_b32 v216, v6, v216
        v_and_b32 v216, 0x0f0f0f0f, v216
        v_lshrrev_b32 v208, v5, v208
        v_and_b32 v208, 0x01010101, v208
        v_lshl_or_b32 v216, v208, 4, v216
        v_lshrrev_b32 v217, v6, v217
        v_and_b32 v217, 0x0f0f0f0f, v217
        v_lshrrev_b32 v209, v5, v209
        v_and_b32 v209, 0x01010101, v209
        v_lshl_or_b32 v217, v209, 4, v217
        v_lshrrev_b32 v218, v6, v218
        v_and_b32 v218, 0x0f0f0f0f, v218
        v_lshrrev_b32 v210, v5, v210
        v_and_b32 v210, 0x01010101, v210
        v_lshl_or_b32 v218, v210, 4, v218
        v_lshrrev_b32 v219, v6, v219
        v_and_b32 v219, 0x0f0f0f0f, v219
        v_lshrrev_b32 v211, v5, v211
        v_and_b32 v211, 0x01010101, v211
        v_lshl_or_b32 v219, v211, 4, v219
        v_lshrrev_b32 v220, v6, v220
        v_and_b32 v220, 0x0f0f0f0f, v220
        v_lshrrev_b32 v212, v5, v212
        v_and_b32 v212, 0x01010101, v212
        v_lshl_or_b32 v220, v212, 4, v220
        v_lshrrev_b32 v221, v6, v221
        v_and_b32 v221, 0x0f0f0f0f, v221
        v_lshrrev_b32 v213, v5, v213
        v_and_b32 v213, 0x01010101, v213
        v_lshl_or_b32 v221, v213, 4, v221
        v_lshrrev_b32 v222, v6, v222
        v_and_b32 v222, 0x0f0f0f0f, v222
        v_lshrrev_b32 v214, v5, v214
        v_and_b32 v214, 0x01010101, v214
        v_lshl_or_b32 v222, v214, 4, v222
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v215
        v_fmac_f32 v12, v14, v56
        v_cvt_f32_ubyte1 v14, v215
        v_fmac_f32 v12, v14, v57
        v_cvt_f32_ubyte2 v14, v215
        v_fmac_f32 v12, v14, v58
        v_cvt_f32_ubyte3 v14, v215
        v_fmac_f32 v12, v14, v59
        v_cvt_f32_ubyte0 v14, v216
        v_fmac_f32 v12, v14, v60
        v_cvt_f32_ubyte1 v14, v216
        v_fmac_f32 v12, v14, v61
        v_cvt_f32_ubyte2 v14, v216
        v_fmac_f32 v12, v14, v62
        v_cvt_f32_ubyte3 v14, v216
        v_fmac_f32 v12, v14, v63
        v_cvt_f32_ubyte0 v14, v217
        v_fmac_f32 v12, v14, v64
        v_cvt_f32_ubyte1 v14, v217
        v_fmac_f32 v12, v14, v65
        v_cvt_f32_ubyte2 v14, v217
        v_fmac_f32 v12, v14, v66
        v_cvt_f32_ubyte3 v14, v217
        v_fmac_f32 v12, v14, v67
        v_cvt_f32_ubyte0 v14, v218
        v_fmac_f32 v12, v14, v68
        v_cvt_f32_ubyte1 v14, v218
        v_fmac_f32 v12, v14, v69
        v_cvt_f32_ubyte2 v14, v218
        v_fmac_f32 v12, v14, v70
        v_cvt_f32_ubyte3 v14, v218
        v_fmac_f32 v12, v14, v71
        v_cvt_f32_ubyte0 v14, v219
        v_fmac_f32 v12, v14, v72
        v_cvt_f32_ubyte1 v14, v219
        v_fmac_f32 v12, v14, v73
        v_cvt_f32_ubyte2 v14, v219
        v_fmac_f32 v12, v14, v74
        v_cvt_f32_ubyte3 v14, v219
        v_fmac_f32 v12, v14, v75
        v_cvt_f32_ubyte0 v14, v220
        v_fmac_f32 v12, v14, v76
        v_cvt_f32_ubyte1 v14, v220
        v_fmac_f32 v12, v14, v77
        v_cvt_f32_ubyte2 v14, v220
        v_fmac_f32 v12, v14, v78
        v_cvt_f32_ubyte3 v14, v220
        v_fmac_f32 v12, v14, v79
        v_cvt_f32_ubyte0 v14, v221
        v_fmac_f32 v12, v14, v80
        v_cvt_f32_ubyte1 v14, v221
        v_fmac_f32 v12, v14, v81
        v_cvt_f32_ubyte2 v14, v221
        v_fmac_f32 v12, v14, v82
        v_cvt_f32_ubyte3 v14, v221
        v_fmac_f32 v12, v14, v83
        v_cvt_f32_ubyte0 v14, v222
        v_fmac_f32 v12, v14, v84
        v_cvt_f32_ubyte1 v14, v222
        v_fmac_f32 v12, v14, v85
        v_cvt_f32_ubyte2 v14, v222
        v_fmac_f32 v12, v14, v86
        v_cvt_f32_ubyte3 v14, v222
        v_fmac_f32 v12, v14, v87
        v_cmp_gt_u32 vcc_lo, 4, v5
        v_and_b32 v14, 0x0f0f0f0f, v206
        v_lshrrev_b32 v13, 6, v204
        v_and_b32 v13, 0x03030303, v13
        v_lshl_or_b32 v14, v13, 4, v14
        v_and_b32 v204, 0x3f3f3f3f, v204
        s_wait_alu 0xfffd
        v_cndmask_b32 v204, v14, v204, vcc_lo
        v_lshrrev_b32 v14, 4, v206
        v_and_b32 v14, 0x0f0f0f0f, v14
        v_lshrrev_b32 v13, 6, v205
        v_and_b32 v13, 0x03030303, v13
        v_lshl_or_b32 v14, v13, 4, v14
        v_and_b32 v205, 0x3f3f3f3f, v205
        v_cndmask_b32 v205, v14, v205, vcc_lo
        v_lshrrev_b32 v204, v7, v204
        v_lshrrev_b32 v205, v7, v205
        v_cvt_f32_ubyte0 v204, v204
        v_cvt_f32_ubyte0 v205, v205
        v_cvt_f32_f16 v14, v203.l
        v_cvt_f32_f16 v13, v203.h
        v_mul_f32 v204, v14, v204
        v_mul_f32 v205, v13, v205
        v_mul_f32 v12, v204, v12
        v_fma_f32 v12, -v205, v121, v12
        v_add_f32 v9, v9, v12
        v_lshrrev_b32 v235, v6, v235
        v_and_b32 v235, 0x0f0f0f0f, v235
        v_lshrrev_b32 v227, v5, v227
        v_and_b32 v227, 0x01010101, v227
        v_lshl_or_b32 v235, v227, 4, v235
        v_lshrrev_b32 v236, v6, v236
        v_and_b32 v236, 0x0f0f0f0f, v236
        v_lshrrev_b32 v228, v5, v228
        v_and_b32 v228, 0x01010101, v228
        v_lshl_or_b32 v236, v228, 4, v236
        v_lshrrev_b32 v237, v6, v237
        v_and_b32 v237, 0x0f0f0f0f, v237
        v_lshrrev_b32 v229, v5, v229
        v_and_b32 v229, 0x01010101, v229
        v_lshl_or_b32 v237, v229, 4, v237
        v_lshrrev_b32 v238, v6, v238
        v_and_b32 v238, 0x0f0f0f0f, v238
        v_lshrrev_b32 v230, v5, v230
        v_and_b32 v230, 0x01010101, v230
        v_lshl_or_b32 v238, v230, 4, v238
        v_lshrrev_b32 v239, v6, v239
        v_and_b32 v239, 0x0f0f0f0f, v239
        v_lshrrev_b32 v231, v5, v231
        v_and_b32 v231, 0x01010101, v231
        v_lshl_or_b32 v239, v231, 4, v239
        v_lshrrev_b32 v240, v6, v240
        v_and_b32 v240, 0x0f0f0f0f, v240
        v_lshrrev_b32 v232, v5, v232
        v_and_b32 v232, 0x01010101, v232
        v_lshl_or_b32 v240, v232, 4, v240
        v_lshrrev_b32 v241, v6, v241
        v_and_b32 v241, 0x0f0f0f0f, v241
        v_lshrrev_b32 v233, v5, v233
        v_and_b32 v233, 0x01010101, v233
        v_lshl_or_b32 v241, v233, 4, v241
        v_lshrrev_b32 v242, v6, v242
        v_and_b32 v242, 0x0f0f0f0f, v242
        v_lshrrev_b32 v234, v5, v234
        v_and_b32 v234, 0x01010101, v234
        v_lshl_or_b32 v242, v234, 4, v242
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v235
        v_fmac_f32 v12, v14, v88
        v_cvt_f32_ubyte1 v14, v235
        v_fmac_f32 v12, v14, v89
        v_cvt_f32_ubyte2 v14, v235
        v_fmac_f32 v12, v14, v90
        v_cvt_f32_ubyte3 v14, v235
        v_fmac_f32 v12, v14, v91
        v_cvt_f32_ubyte0 v14, v236
        v_fmac_f32 v12, v14, v92
        v_cvt_f32_ubyte1 v14, v236
        v_fmac_f32 v12, v14, v93
        v_cvt_f32_ubyte2 v14, v236
        v_fmac_f32 v12, v14, v94
        v_cvt_f32_ubyte3 v14, v236
        v_fmac_f32 v12, v14, v95
        v_cvt_f32_ubyte0 v14, v237
        v_fmac_f32 v12, v14, v96
        v_cvt_f32_ubyte1 v14, v237
        v_fmac_f32 v12, v14, v97
        v_cvt_f32_ubyte2 v14, v237
        v_fmac_f32 v12, v14, v98
        v_cvt_f32_ubyte3 v14, v237
        v_fmac_f32 v12, v14, v99
        v_cvt_f32_ubyte0 v14, v238
        v_fmac_f32 v12, v14, v100
        v_cvt_f32_ubyte1 v14, v238
        v_fmac_f32 v12, v14, v101
        v_cvt_f32_ubyte2 v14, v238
        v_fmac_f32 v12, v14, v102
        v_cvt_f32_ubyte3 v14, v238
        v_fmac_f32 v12, v14, v103
        v_cvt_f32_ubyte0 v14, v239
        v_fmac_f32 v12, v14, v104
        v_cvt_f32_ubyte1 v14, v239
        v_fmac_f32 v12, v14, v105
        v_cvt_f32_ubyte2 v14, v239
        v_fmac_f32 v12, v14, v106
        v_cvt_f32_ubyte3 v14, v239
        v_fmac_f32 v12, v14, v107
        v_cvt_f32_ubyte0 v14, v240
        v_fmac_f32 v12, v14, v108
        v_cvt_f32_ubyte1 v14, v240
        v_fmac_f32 v12, v14, v109
        v_cvt_f32_ubyte2 v14, v240
        v_fmac_f32 v12, v14, v110
        v_cvt_f32_ubyte3 v14, v240
        v_fmac_f32 v12, v14, v111
        v_cvt_f32_ubyte0 v14, v241
        v_fmac_f32 v12, v14, v112
        v_cvt_f32_ubyte1 v14, v241
        v_fmac_f32 v12, v14, v113
        v_cvt_f32_ubyte2 v14, v241
        v_fmac_f32 v12, v14, v114
        v_cvt_f32_ubyte3 v14, v241
        v_fmac_f32 v12, v14, v115
        v_cvt_f32_ubyte0 v14, v242
        v_fmac_f32 v12, v14, v116
        v_cvt_f32_ubyte1 v14, v242
        v_fmac_f32 v12, v14, v117
        v_cvt_f32_ubyte2 v14, v242
        v_fmac_f32 v12, v14, v118
        v_cvt_f32_ubyte3 v14, v242
        v_fmac_f32 v12, v14, v119
        v_cmp_gt_u32 vcc_lo, 4, v5
        v_and_b32 v14, 0x0f0f0f0f, v226
        v_lshrrev_b32 v13, 6, v224
        v_and_b32 v13, 0x03030303, v13
        v_lshl_or_b32 v14, v13, 4, v14
        v_and_b32 v224, 0x3f3f3f3f, v224
        s_wait_alu 0xfffd
        v_cndmask_b32 v224, v14, v224, vcc_lo
        v_lshrrev_b32 v14, 4, v226
        v_and_b32 v14, 0x0f0f0f0f, v14
        v_lshrrev_b32 v13, 6, v225
        v_and_b32 v13, 0x03030303, v13
        v_lshl_or_b32 v14, v13, 4, v14
        v_and_b32 v225, 0x3f3f3f3f, v225
        v_cndmask_b32 v225, v14, v225, vcc_lo
        v_lshrrev_b32 v224, v7, v224
        v_lshrrev_b32 v225, v7, v225
        v_cvt_f32_ubyte0 v224, v224
        v_cvt_f32_ubyte0 v225, v225
        v_cvt_f32_f16 v14, v223.l
        v_cvt_f32_f16 v13, v223.h
        v_mul_f32 v224, v14, v224
        v_mul_f32 v225, v13, v225
        v_mul_f32 v12, v224, v12
        v_fma_f32 v12, -v225, v122, v12
        v_add_f32 v9, v9, v12
        v_add_f32_dpp v9, v9, v9 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v9, v9, v9 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v9, v9, v9 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v9, v9, v9 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v12, v9, s40, s41
        v_add_f32 v9, v12, v9
        v_mov_b32 v12, 0
        s_mov_b32 exec_lo, 1
        global_store_dwordx2 v12, v[8:9], s[14:15]
        s_mov_b32 exec_lo, -1
        s_add_u32 s4, s4, 8
        s_addc_u32 s5, s5, 0
        s_add_u32 s14, s14, 8
        s_addc_u32 s15, s15, 0
        s_sub_u32 s19, s19, 1
        s_cmp_lg_u32 s19, 0
        s_cbranch_scc1 batch_1
        s_endpgm
stored_2:
        v_lshrrev_b32 v2, 3, v0
        v_mul_u32_u24 v2, 210, v2
        v_and_b32 v5, 7, v0
        v_lshrrev_b32 v7, 2, v5
        v_lshl_add_u32 v4, v7, 5, v2
        v_lshl_add_u32 v3, v7, 6, v2
        v_and_b32 v6, 1, v0
        v_lshl_add_u32 v3, v6, 5, v3
        v_and_b32 v6, 2, v0
        v_lshlrev_b32 v6, 1, v6
        v_and_b32 v7, 3, v0
        v_lshlrev_b32 v7, 1, v7
        v_lshl_add_u32 v5, v5, 1, v2
batch_2:
        s_load_dwordx2 s[20:21], s[4:5], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_cmp_lt_u32 s20, s12
        s_cselect_b64 s[24:25], s[8:9], s[30:31]
        s_cmp_lt_u32 s20, s29
        s_cselect_b64 s[24:25], s[24:25], s[10:11]
        s_mul_hi_u32 s23, s20, s13
        s_mul_i32 s22, s20, s13
        s_add_u32 s24, s24, s22
        s_addc_u32 s25, s25, s23
        global_load_ushort v123, v2, s[24:25] offset:208
        global_load_ushort v124, v5, s[24:25] offset:192
        global_load_dwordx4 v[127:130], v4, s[24:25] offset:128
        global_load_dwordx4 v[131:134], v4, s[24:25] offset:144
        global_load_dwordx4 v[135:138], v3, s[24:25] offset:0
        global_load_dwordx4 v[139:142], v3, s[24:25] offset:16
        global_load_ushort v143, v2, s[24:25] offset:1048
        global_load_ushort v144, v5, s[24:25] offset:1032
        global_load_dwordx4 v[147:150], v4, s[24:25] offset:968
        global_load_dwordx4 v[151:154], v4, s[24:25] offset:984
        global_load_dwordx4 v[155:158], v3, s[24:25] offset:840
        global_load_dwordx4 v[159:162], v3, s[24:25] offset:856
        global_load_ushort v163, v2, s[24:25] offset:1888
        global_load_ushort v164, v5, s[24:25] offset:1872
        global_load_dwordx4 v[167:170], v4, s[24:25] offset:1808
        global_load_dwordx4 v[171:174], v4, s[24:25] offset:1824
        global_load_dwordx4 v[175:178], v3, s[24:25] offset:1680
        global_load_dwordx4 v[179:182], v3, s[24:25] offset:1696
        s_cmp_lt_u32 s21, s12
        s_cselect_b64 s[26:27], s[8:9], s[30:31]
        s_cmp_lt_u32 s21, s29
        s_cselect_b64 s[26:27], s[26:27], s[10:11]
        s_mul_hi_u32 s23, s21, s13
        s_mul_i32 s22, s21, s13
        s_add_u32 s26, s26, s22
        s_addc_u32 s27, s27, s23
        global_load_ushort v183, v2, s[26:27] offset:208
        global_load_ushort v184, v5, s[26:27] offset:192
        global_load_dwordx4 v[187:190], v4, s[26:27] offset:128
        global_load_dwordx4 v[191:194], v4, s[26:27] offset:144
        global_load_dwordx4 v[195:198], v3, s[26:27] offset:0
        global_load_dwordx4 v[199:202], v3, s[26:27] offset:16
        global_load_ushort v203, v2, s[26:27] offset:1048
        global_load_ushort v204, v5, s[26:27] offset:1032
        global_load_dwordx4 v[207:210], v4, s[26:27] offset:968
        global_load_dwordx4 v[211:214], v4, s[26:27] offset:984
        global_load_dwordx4 v[215:218], v3, s[26:27] offset:840
        global_load_dwordx4 v[219:222], v3, s[26:27] offset:856
        global_load_ushort v223, v2, s[26:27] offset:1888
        global_load_ushort v224, v5, s[26:27] offset:1872
        global_load_dwordx4 v[227:230], v4, s[26:27] offset:1808
        global_load_dwordx4 v[231:234], v4, s[26:27] offset:1824
        global_load_dwordx4 v[235:238], v3, s[26:27] offset:1680
        global_load_dwordx4 v[239:242], v3, s[26:27] offset:1696
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v8, 0
        v_lshrrev_b32 v135, v6, v135
        v_and_b32 v135, 0x0f0f0f0f, v135
        v_lshrrev_b32 v127, v7, v127
        v_and_b32 v127, 0x03030303, v127
        v_lshl_or_b32 v135, v127, 4, v135
        v_lshrrev_b32 v136, v6, v136
        v_and_b32 v136, 0x0f0f0f0f, v136
        v_lshrrev_b32 v128, v7, v128
        v_and_b32 v128, 0x03030303, v128
        v_lshl_or_b32 v136, v128, 4, v136
        v_lshrrev_b32 v137, v6, v137
        v_and_b32 v137, 0x0f0f0f0f, v137
        v_lshrrev_b32 v129, v7, v129
        v_and_b32 v129, 0x03030303, v129
        v_lshl_or_b32 v137, v129, 4, v137
        v_lshrrev_b32 v138, v6, v138
        v_and_b32 v138, 0x0f0f0f0f, v138
        v_lshrrev_b32 v130, v7, v130
        v_and_b32 v130, 0x03030303, v130
        v_lshl_or_b32 v138, v130, 4, v138
        v_lshrrev_b32 v139, v6, v139
        v_and_b32 v139, 0x0f0f0f0f, v139
        v_lshrrev_b32 v131, v7, v131
        v_and_b32 v131, 0x03030303, v131
        v_lshl_or_b32 v139, v131, 4, v139
        v_lshrrev_b32 v140, v6, v140
        v_and_b32 v140, 0x0f0f0f0f, v140
        v_lshrrev_b32 v132, v7, v132
        v_and_b32 v132, 0x03030303, v132
        v_lshl_or_b32 v140, v132, 4, v140
        v_lshrrev_b32 v141, v6, v141
        v_and_b32 v141, 0x0f0f0f0f, v141
        v_lshrrev_b32 v133, v7, v133
        v_and_b32 v133, 0x03030303, v133
        v_lshl_or_b32 v141, v133, 4, v141
        v_lshrrev_b32 v142, v6, v142
        v_and_b32 v142, 0x0f0f0f0f, v142
        v_lshrrev_b32 v134, v7, v134
        v_and_b32 v134, 0x03030303, v134
        v_lshl_or_b32 v142, v134, 4, v142
        v_cvt_f32_f16 v123, v123.l
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v135
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v24
        v_cvt_f32_ubyte1 v14, v135
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v25
        v_cvt_f32_ubyte2 v14, v135
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v26
        v_cvt_f32_ubyte3 v14, v135
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v27
        v_cvt_f32_ubyte0 v14, v136
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v28
        v_cvt_f32_ubyte1 v14, v136
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v29
        v_cvt_f32_ubyte2 v14, v136
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v30
        v_cvt_f32_ubyte3 v14, v136
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v31
        v_cvt_f32_ubyte0 v14, v137
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v32
        v_cvt_f32_ubyte1 v14, v137
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v33
        v_cvt_f32_ubyte2 v14, v137
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v34
        v_cvt_f32_ubyte3 v14, v137
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v35
        v_cvt_f32_ubyte0 v14, v138
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v36
        v_cvt_f32_ubyte1 v14, v138
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v37
        v_cvt_f32_ubyte2 v14, v138
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v38
        v_cvt_f32_ubyte3 v14, v138
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v39
        v_bfe_i32 v14, v124, 0, 8
        v_cvt_f32_i32 v14, v14
        v_mul_f32 v14, v123, v14
        v_fmac_f32 v8, v14, v12
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v139
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v40
        v_cvt_f32_ubyte1 v14, v139
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v41
        v_cvt_f32_ubyte2 v14, v139
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v42
        v_cvt_f32_ubyte3 v14, v139
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v43
        v_cvt_f32_ubyte0 v14, v140
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v44
        v_cvt_f32_ubyte1 v14, v140
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v45
        v_cvt_f32_ubyte2 v14, v140
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v46
        v_cvt_f32_ubyte3 v14, v140
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v47
        v_cvt_f32_ubyte0 v14, v141
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v48
        v_cvt_f32_ubyte1 v14, v141
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v49
        v_cvt_f32_ubyte2 v14, v141
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v50
        v_cvt_f32_ubyte3 v14, v141
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v51
        v_cvt_f32_ubyte0 v14, v142
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v52
        v_cvt_f32_ubyte1 v14, v142
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v53
        v_cvt_f32_ubyte2 v14, v142
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v54
        v_cvt_f32_ubyte3 v14, v142
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v55
        v_bfe_i32 v14, v124, 8, 8
        v_cvt_f32_i32 v14, v14
        v_mul_f32 v14, v123, v14
        v_fmac_f32 v8, v14, v12
        v_lshrrev_b32 v155, v6, v155
        v_and_b32 v155, 0x0f0f0f0f, v155
        v_lshrrev_b32 v147, v7, v147
        v_and_b32 v147, 0x03030303, v147
        v_lshl_or_b32 v155, v147, 4, v155
        v_lshrrev_b32 v156, v6, v156
        v_and_b32 v156, 0x0f0f0f0f, v156
        v_lshrrev_b32 v148, v7, v148
        v_and_b32 v148, 0x03030303, v148
        v_lshl_or_b32 v156, v148, 4, v156
        v_lshrrev_b32 v157, v6, v157
        v_and_b32 v157, 0x0f0f0f0f, v157
        v_lshrrev_b32 v149, v7, v149
        v_and_b32 v149, 0x03030303, v149
        v_lshl_or_b32 v157, v149, 4, v157
        v_lshrrev_b32 v158, v6, v158
        v_and_b32 v158, 0x0f0f0f0f, v158
        v_lshrrev_b32 v150, v7, v150
        v_and_b32 v150, 0x03030303, v150
        v_lshl_or_b32 v158, v150, 4, v158
        v_lshrrev_b32 v159, v6, v159
        v_and_b32 v159, 0x0f0f0f0f, v159
        v_lshrrev_b32 v151, v7, v151
        v_and_b32 v151, 0x03030303, v151
        v_lshl_or_b32 v159, v151, 4, v159
        v_lshrrev_b32 v160, v6, v160
        v_and_b32 v160, 0x0f0f0f0f, v160
        v_lshrrev_b32 v152, v7, v152
        v_and_b32 v152, 0x03030303, v152
        v_lshl_or_b32 v160, v152, 4, v160
        v_lshrrev_b32 v161, v6, v161
        v_and_b32 v161, 0x0f0f0f0f, v161
        v_lshrrev_b32 v153, v7, v153
        v_and_b32 v153, 0x03030303, v153
        v_lshl_or_b32 v161, v153, 4, v161
        v_lshrrev_b32 v162, v6, v162
        v_and_b32 v162, 0x0f0f0f0f, v162
        v_lshrrev_b32 v154, v7, v154
        v_and_b32 v154, 0x03030303, v154
        v_lshl_or_b32 v162, v154, 4, v162
        v_cvt_f32_f16 v143, v143.l
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v155
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v56
        v_cvt_f32_ubyte1 v14, v155
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v57
        v_cvt_f32_ubyte2 v14, v155
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v58
        v_cvt_f32_ubyte3 v14, v155
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v59
        v_cvt_f32_ubyte0 v14, v156
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v60
        v_cvt_f32_ubyte1 v14, v156
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v61
        v_cvt_f32_ubyte2 v14, v156
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v62
        v_cvt_f32_ubyte3 v14, v156
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v63
        v_cvt_f32_ubyte0 v14, v157
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v64
        v_cvt_f32_ubyte1 v14, v157
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v65
        v_cvt_f32_ubyte2 v14, v157
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v66
        v_cvt_f32_ubyte3 v14, v157
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v67
        v_cvt_f32_ubyte0 v14, v158
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v68
        v_cvt_f32_ubyte1 v14, v158
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v69
        v_cvt_f32_ubyte2 v14, v158
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v70
        v_cvt_f32_ubyte3 v14, v158
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v71
        v_bfe_i32 v14, v144, 0, 8
        v_cvt_f32_i32 v14, v14
        v_mul_f32 v14, v143, v14
        v_fmac_f32 v8, v14, v12
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v159
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v72
        v_cvt_f32_ubyte1 v14, v159
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v73
        v_cvt_f32_ubyte2 v14, v159
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v74
        v_cvt_f32_ubyte3 v14, v159
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v75
        v_cvt_f32_ubyte0 v14, v160
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v76
        v_cvt_f32_ubyte1 v14, v160
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v77
        v_cvt_f32_ubyte2 v14, v160
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v78
        v_cvt_f32_ubyte3 v14, v160
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v79
        v_cvt_f32_ubyte0 v14, v161
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v80
        v_cvt_f32_ubyte1 v14, v161
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v81
        v_cvt_f32_ubyte2 v14, v161
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v82
        v_cvt_f32_ubyte3 v14, v161
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v83
        v_cvt_f32_ubyte0 v14, v162
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v84
        v_cvt_f32_ubyte1 v14, v162
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v85
        v_cvt_f32_ubyte2 v14, v162
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v86
        v_cvt_f32_ubyte3 v14, v162
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v87
        v_bfe_i32 v14, v144, 8, 8
        v_cvt_f32_i32 v14, v14
        v_mul_f32 v14, v143, v14
        v_fmac_f32 v8, v14, v12
        v_lshrrev_b32 v175, v6, v175
        v_and_b32 v175, 0x0f0f0f0f, v175
        v_lshrrev_b32 v167, v7, v167
        v_and_b32 v167, 0x03030303, v167
        v_lshl_or_b32 v175, v167, 4, v175
        v_lshrrev_b32 v176, v6, v176
        v_and_b32 v176, 0x0f0f0f0f, v176
        v_lshrrev_b32 v168, v7, v168
        v_and_b32 v168, 0x03030303, v168
        v_lshl_or_b32 v176, v168, 4, v176
        v_lshrrev_b32 v177, v6, v177
        v_and_b32 v177, 0x0f0f0f0f, v177
        v_lshrrev_b32 v169, v7, v169
        v_and_b32 v169, 0x03030303, v169
        v_lshl_or_b32 v177, v169, 4, v177
        v_lshrrev_b32 v178, v6, v178
        v_and_b32 v178, 0x0f0f0f0f, v178
        v_lshrrev_b32 v170, v7, v170
        v_and_b32 v170, 0x03030303, v170
        v_lshl_or_b32 v178, v170, 4, v178
        v_lshrrev_b32 v179, v6, v179
        v_and_b32 v179, 0x0f0f0f0f, v179
        v_lshrrev_b32 v171, v7, v171
        v_and_b32 v171, 0x03030303, v171
        v_lshl_or_b32 v179, v171, 4, v179
        v_lshrrev_b32 v180, v6, v180
        v_and_b32 v180, 0x0f0f0f0f, v180
        v_lshrrev_b32 v172, v7, v172
        v_and_b32 v172, 0x03030303, v172
        v_lshl_or_b32 v180, v172, 4, v180
        v_lshrrev_b32 v181, v6, v181
        v_and_b32 v181, 0x0f0f0f0f, v181
        v_lshrrev_b32 v173, v7, v173
        v_and_b32 v173, 0x03030303, v173
        v_lshl_or_b32 v181, v173, 4, v181
        v_lshrrev_b32 v182, v6, v182
        v_and_b32 v182, 0x0f0f0f0f, v182
        v_lshrrev_b32 v174, v7, v174
        v_and_b32 v174, 0x03030303, v174
        v_lshl_or_b32 v182, v174, 4, v182
        v_cvt_f32_f16 v163, v163.l
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v175
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v88
        v_cvt_f32_ubyte1 v14, v175
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v89
        v_cvt_f32_ubyte2 v14, v175
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v90
        v_cvt_f32_ubyte3 v14, v175
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v91
        v_cvt_f32_ubyte0 v14, v176
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v92
        v_cvt_f32_ubyte1 v14, v176
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v93
        v_cvt_f32_ubyte2 v14, v176
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v94
        v_cvt_f32_ubyte3 v14, v176
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v95
        v_cvt_f32_ubyte0 v14, v177
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v96
        v_cvt_f32_ubyte1 v14, v177
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v97
        v_cvt_f32_ubyte2 v14, v177
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v98
        v_cvt_f32_ubyte3 v14, v177
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v99
        v_cvt_f32_ubyte0 v14, v178
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v100
        v_cvt_f32_ubyte1 v14, v178
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v101
        v_cvt_f32_ubyte2 v14, v178
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v102
        v_cvt_f32_ubyte3 v14, v178
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v103
        v_bfe_i32 v14, v164, 0, 8
        v_cvt_f32_i32 v14, v14
        v_mul_f32 v14, v163, v14
        v_fmac_f32 v8, v14, v12
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v179
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v104
        v_cvt_f32_ubyte1 v14, v179
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v105
        v_cvt_f32_ubyte2 v14, v179
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v106
        v_cvt_f32_ubyte3 v14, v179
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v107
        v_cvt_f32_ubyte0 v14, v180
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v108
        v_cvt_f32_ubyte1 v14, v180
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v109
        v_cvt_f32_ubyte2 v14, v180
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v110
        v_cvt_f32_ubyte3 v14, v180
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v111
        v_cvt_f32_ubyte0 v14, v181
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v112
        v_cvt_f32_ubyte1 v14, v181
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v113
        v_cvt_f32_ubyte2 v14, v181
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v114
        v_cvt_f32_ubyte3 v14, v181
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v115
        v_cvt_f32_ubyte0 v14, v182
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v116
        v_cvt_f32_ubyte1 v14, v182
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v117
        v_cvt_f32_ubyte2 v14, v182
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v118
        v_cvt_f32_ubyte3 v14, v182
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v119
        v_bfe_i32 v14, v164, 8, 8
        v_cvt_f32_i32 v14, v14
        v_mul_f32 v14, v163, v14
        v_fmac_f32 v8, v14, v12
        v_add_f32_dpp v8, v8, v8 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v12, v8, s40, s41
        v_add_f32 v8, v12, v8
        v_mov_b32 v9, 0
        v_lshrrev_b32 v195, v6, v195
        v_and_b32 v195, 0x0f0f0f0f, v195
        v_lshrrev_b32 v187, v7, v187
        v_and_b32 v187, 0x03030303, v187
        v_lshl_or_b32 v195, v187, 4, v195
        v_lshrrev_b32 v196, v6, v196
        v_and_b32 v196, 0x0f0f0f0f, v196
        v_lshrrev_b32 v188, v7, v188
        v_and_b32 v188, 0x03030303, v188
        v_lshl_or_b32 v196, v188, 4, v196
        v_lshrrev_b32 v197, v6, v197
        v_and_b32 v197, 0x0f0f0f0f, v197
        v_lshrrev_b32 v189, v7, v189
        v_and_b32 v189, 0x03030303, v189
        v_lshl_or_b32 v197, v189, 4, v197
        v_lshrrev_b32 v198, v6, v198
        v_and_b32 v198, 0x0f0f0f0f, v198
        v_lshrrev_b32 v190, v7, v190
        v_and_b32 v190, 0x03030303, v190
        v_lshl_or_b32 v198, v190, 4, v198
        v_lshrrev_b32 v199, v6, v199
        v_and_b32 v199, 0x0f0f0f0f, v199
        v_lshrrev_b32 v191, v7, v191
        v_and_b32 v191, 0x03030303, v191
        v_lshl_or_b32 v199, v191, 4, v199
        v_lshrrev_b32 v200, v6, v200
        v_and_b32 v200, 0x0f0f0f0f, v200
        v_lshrrev_b32 v192, v7, v192
        v_and_b32 v192, 0x03030303, v192
        v_lshl_or_b32 v200, v192, 4, v200
        v_lshrrev_b32 v201, v6, v201
        v_and_b32 v201, 0x0f0f0f0f, v201
        v_lshrrev_b32 v193, v7, v193
        v_and_b32 v193, 0x03030303, v193
        v_lshl_or_b32 v201, v193, 4, v201
        v_lshrrev_b32 v202, v6, v202
        v_and_b32 v202, 0x0f0f0f0f, v202
        v_lshrrev_b32 v194, v7, v194
        v_and_b32 v194, 0x03030303, v194
        v_lshl_or_b32 v202, v194, 4, v202
        v_cvt_f32_f16 v183, v183.l
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v195
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v24
        v_cvt_f32_ubyte1 v14, v195
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v25
        v_cvt_f32_ubyte2 v14, v195
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v26
        v_cvt_f32_ubyte3 v14, v195
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v27
        v_cvt_f32_ubyte0 v14, v196
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v28
        v_cvt_f32_ubyte1 v14, v196
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v29
        v_cvt_f32_ubyte2 v14, v196
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v30
        v_cvt_f32_ubyte3 v14, v196
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v31
        v_cvt_f32_ubyte0 v14, v197
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v32
        v_cvt_f32_ubyte1 v14, v197
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v33
        v_cvt_f32_ubyte2 v14, v197
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v34
        v_cvt_f32_ubyte3 v14, v197
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v35
        v_cvt_f32_ubyte0 v14, v198
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v36
        v_cvt_f32_ubyte1 v14, v198
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v37
        v_cvt_f32_ubyte2 v14, v198
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v38
        v_cvt_f32_ubyte3 v14, v198
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v39
        v_bfe_i32 v14, v184, 0, 8
        v_cvt_f32_i32 v14, v14
        v_mul_f32 v14, v183, v14
        v_fmac_f32 v9, v14, v12
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v199
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v40
        v_cvt_f32_ubyte1 v14, v199
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v41
        v_cvt_f32_ubyte2 v14, v199
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v42
        v_cvt_f32_ubyte3 v14, v199
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v43
        v_cvt_f32_ubyte0 v14, v200
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v44
        v_cvt_f32_ubyte1 v14, v200
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v45
        v_cvt_f32_ubyte2 v14, v200
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v46
        v_cvt_f32_ubyte3 v14, v200
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v47
        v_cvt_f32_ubyte0 v14, v201
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v48
        v_cvt_f32_ubyte1 v14, v201
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v49
        v_cvt_f32_ubyte2 v14, v201
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v50
        v_cvt_f32_ubyte3 v14, v201
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v51
        v_cvt_f32_ubyte0 v14, v202
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v52
        v_cvt_f32_ubyte1 v14, v202
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v53
        v_cvt_f32_ubyte2 v14, v202
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v54
        v_cvt_f32_ubyte3 v14, v202
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v55
        v_bfe_i32 v14, v184, 8, 8
        v_cvt_f32_i32 v14, v14
        v_mul_f32 v14, v183, v14
        v_fmac_f32 v9, v14, v12
        v_lshrrev_b32 v215, v6, v215
        v_and_b32 v215, 0x0f0f0f0f, v215
        v_lshrrev_b32 v207, v7, v207
        v_and_b32 v207, 0x03030303, v207
        v_lshl_or_b32 v215, v207, 4, v215
        v_lshrrev_b32 v216, v6, v216
        v_and_b32 v216, 0x0f0f0f0f, v216
        v_lshrrev_b32 v208, v7, v208
        v_and_b32 v208, 0x03030303, v208
        v_lshl_or_b32 v216, v208, 4, v216
        v_lshrrev_b32 v217, v6, v217
        v_and_b32 v217, 0x0f0f0f0f, v217
        v_lshrrev_b32 v209, v7, v209
        v_and_b32 v209, 0x03030303, v209
        v_lshl_or_b32 v217, v209, 4, v217
        v_lshrrev_b32 v218, v6, v218
        v_and_b32 v218, 0x0f0f0f0f, v218
        v_lshrrev_b32 v210, v7, v210
        v_and_b32 v210, 0x03030303, v210
        v_lshl_or_b32 v218, v210, 4, v218
        v_lshrrev_b32 v219, v6, v219
        v_and_b32 v219, 0x0f0f0f0f, v219
        v_lshrrev_b32 v211, v7, v211
        v_and_b32 v211, 0x03030303, v211
        v_lshl_or_b32 v219, v211, 4, v219
        v_lshrrev_b32 v220, v6, v220
        v_and_b32 v220, 0x0f0f0f0f, v220
        v_lshrrev_b32 v212, v7, v212
        v_and_b32 v212, 0x03030303, v212
        v_lshl_or_b32 v220, v212, 4, v220
        v_lshrrev_b32 v221, v6, v221
        v_and_b32 v221, 0x0f0f0f0f, v221
        v_lshrrev_b32 v213, v7, v213
        v_and_b32 v213, 0x03030303, v213
        v_lshl_or_b32 v221, v213, 4, v221
        v_lshrrev_b32 v222, v6, v222
        v_and_b32 v222, 0x0f0f0f0f, v222
        v_lshrrev_b32 v214, v7, v214
        v_and_b32 v214, 0x03030303, v214
        v_lshl_or_b32 v222, v214, 4, v222
        v_cvt_f32_f16 v203, v203.l
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v215
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v56
        v_cvt_f32_ubyte1 v14, v215
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v57
        v_cvt_f32_ubyte2 v14, v215
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v58
        v_cvt_f32_ubyte3 v14, v215
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v59
        v_cvt_f32_ubyte0 v14, v216
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v60
        v_cvt_f32_ubyte1 v14, v216
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v61
        v_cvt_f32_ubyte2 v14, v216
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v62
        v_cvt_f32_ubyte3 v14, v216
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v63
        v_cvt_f32_ubyte0 v14, v217
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v64
        v_cvt_f32_ubyte1 v14, v217
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v65
        v_cvt_f32_ubyte2 v14, v217
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v66
        v_cvt_f32_ubyte3 v14, v217
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v67
        v_cvt_f32_ubyte0 v14, v218
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v68
        v_cvt_f32_ubyte1 v14, v218
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v69
        v_cvt_f32_ubyte2 v14, v218
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v70
        v_cvt_f32_ubyte3 v14, v218
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v71
        v_bfe_i32 v14, v204, 0, 8
        v_cvt_f32_i32 v14, v14
        v_mul_f32 v14, v203, v14
        v_fmac_f32 v9, v14, v12
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v219
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v72
        v_cvt_f32_ubyte1 v14, v219
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v73
        v_cvt_f32_ubyte2 v14, v219
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v74
        v_cvt_f32_ubyte3 v14, v219
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v75
        v_cvt_f32_ubyte0 v14, v220
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v76
        v_cvt_f32_ubyte1 v14, v220
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v77
        v_cvt_f32_ubyte2 v14, v220
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v78
        v_cvt_f32_ubyte3 v14, v220
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v79
        v_cvt_f32_ubyte0 v14, v221
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v80
        v_cvt_f32_ubyte1 v14, v221
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v81
        v_cvt_f32_ubyte2 v14, v221
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v82
        v_cvt_f32_ubyte3 v14, v221
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v83
        v_cvt_f32_ubyte0 v14, v222
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v84
        v_cvt_f32_ubyte1 v14, v222
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v85
        v_cvt_f32_ubyte2 v14, v222
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v86
        v_cvt_f32_ubyte3 v14, v222
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v87
        v_bfe_i32 v14, v204, 8, 8
        v_cvt_f32_i32 v14, v14
        v_mul_f32 v14, v203, v14
        v_fmac_f32 v9, v14, v12
        v_lshrrev_b32 v235, v6, v235
        v_and_b32 v235, 0x0f0f0f0f, v235
        v_lshrrev_b32 v227, v7, v227
        v_and_b32 v227, 0x03030303, v227
        v_lshl_or_b32 v235, v227, 4, v235
        v_lshrrev_b32 v236, v6, v236
        v_and_b32 v236, 0x0f0f0f0f, v236
        v_lshrrev_b32 v228, v7, v228
        v_and_b32 v228, 0x03030303, v228
        v_lshl_or_b32 v236, v228, 4, v236
        v_lshrrev_b32 v237, v6, v237
        v_and_b32 v237, 0x0f0f0f0f, v237
        v_lshrrev_b32 v229, v7, v229
        v_and_b32 v229, 0x03030303, v229
        v_lshl_or_b32 v237, v229, 4, v237
        v_lshrrev_b32 v238, v6, v238
        v_and_b32 v238, 0x0f0f0f0f, v238
        v_lshrrev_b32 v230, v7, v230
        v_and_b32 v230, 0x03030303, v230
        v_lshl_or_b32 v238, v230, 4, v238
        v_lshrrev_b32 v239, v6, v239
        v_and_b32 v239, 0x0f0f0f0f, v239
        v_lshrrev_b32 v231, v7, v231
        v_and_b32 v231, 0x03030303, v231
        v_lshl_or_b32 v239, v231, 4, v239
        v_lshrrev_b32 v240, v6, v240
        v_and_b32 v240, 0x0f0f0f0f, v240
        v_lshrrev_b32 v232, v7, v232
        v_and_b32 v232, 0x03030303, v232
        v_lshl_or_b32 v240, v232, 4, v240
        v_lshrrev_b32 v241, v6, v241
        v_and_b32 v241, 0x0f0f0f0f, v241
        v_lshrrev_b32 v233, v7, v233
        v_and_b32 v233, 0x03030303, v233
        v_lshl_or_b32 v241, v233, 4, v241
        v_lshrrev_b32 v242, v6, v242
        v_and_b32 v242, 0x0f0f0f0f, v242
        v_lshrrev_b32 v234, v7, v234
        v_and_b32 v234, 0x03030303, v234
        v_lshl_or_b32 v242, v234, 4, v242
        v_cvt_f32_f16 v223, v223.l
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v235
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v88
        v_cvt_f32_ubyte1 v14, v235
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v89
        v_cvt_f32_ubyte2 v14, v235
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v90
        v_cvt_f32_ubyte3 v14, v235
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v91
        v_cvt_f32_ubyte0 v14, v236
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v92
        v_cvt_f32_ubyte1 v14, v236
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v93
        v_cvt_f32_ubyte2 v14, v236
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v94
        v_cvt_f32_ubyte3 v14, v236
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v95
        v_cvt_f32_ubyte0 v14, v237
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v96
        v_cvt_f32_ubyte1 v14, v237
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v97
        v_cvt_f32_ubyte2 v14, v237
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v98
        v_cvt_f32_ubyte3 v14, v237
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v99
        v_cvt_f32_ubyte0 v14, v238
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v100
        v_cvt_f32_ubyte1 v14, v238
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v101
        v_cvt_f32_ubyte2 v14, v238
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v102
        v_cvt_f32_ubyte3 v14, v238
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v103
        v_bfe_i32 v14, v224, 0, 8
        v_cvt_f32_i32 v14, v14
        v_mul_f32 v14, v223, v14
        v_fmac_f32 v9, v14, v12
        v_mov_b32 v12, 0
        v_cvt_f32_ubyte0 v14, v239
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v104
        v_cvt_f32_ubyte1 v14, v239
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v105
        v_cvt_f32_ubyte2 v14, v239
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v106
        v_cvt_f32_ubyte3 v14, v239
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v107
        v_cvt_f32_ubyte0 v14, v240
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v108
        v_cvt_f32_ubyte1 v14, v240
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v109
        v_cvt_f32_ubyte2 v14, v240
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v110
        v_cvt_f32_ubyte3 v14, v240
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v111
        v_cvt_f32_ubyte0 v14, v241
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v112
        v_cvt_f32_ubyte1 v14, v241
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v113
        v_cvt_f32_ubyte2 v14, v241
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v114
        v_cvt_f32_ubyte3 v14, v241
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v115
        v_cvt_f32_ubyte0 v14, v242
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v116
        v_cvt_f32_ubyte1 v14, v242
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v117
        v_cvt_f32_ubyte2 v14, v242
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v118
        v_cvt_f32_ubyte3 v14, v242
        v_add_f32 v14, 0xc2000000, v14
        v_fmac_f32 v12, v14, v119
        v_bfe_i32 v14, v224, 8, 8
        v_cvt_f32_i32 v14, v14
        v_mul_f32 v14, v223, v14
        v_fmac_f32 v9, v14, v12
        v_add_f32_dpp v9, v9, v9 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v9, v9, v9 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v9, v9, v9 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v9, v9, v9 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v12, v9, s40, s41
        v_add_f32 v9, v12, v9
        v_mov_b32 v12, 0
        s_mov_b32 exec_lo, 1
        global_store_dwordx2 v12, v[8:9], s[14:15]
        s_mov_b32 exec_lo, -1
        s_add_u32 s4, s4, 8
        s_addc_u32 s5, s5, 0
        s_add_u32 s14, s14, 8
        s_addc_u32 s15, s15, 0
        s_sub_u32 s19, s19, 1
        s_cmp_lg_u32 s19, 0
        s_cbranch_scc1 batch_2
        s_endpgm
