// =============================================================================
// File: nano_step_route_gfx1201_v1.s
// Description: The ten experts of one Nano token row, their weights, and where each card finds their matrices.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_step_route_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx4 s[20:23], s[0:1], 0x40
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
        v_and_b32 v0, 31, v0
        v_lshlrev_b32 v1, 2, v0
        s_mov_b32 s60, 0x0
        s_mov_b32 s61, 0x42e80000
        s_mov_b32 s62, 0x4b912394
        s_mov_b32 s63, 0x3fac6af8
        s_mov_b32 s64, 0x50fac4f3
        s_mov_b32 s65, 0x3fcebfce
        s_mov_b32 s66, 0xff0c52d6
        s_mov_b32 s67, 0x3fe62e42
        s_mov_b32 s26, 0x652b82fe
        s_mov_b32 s27, 0x3ff71547
        s_wait_kmcnt 0x0
        s_mov_b64 s[68:69], s[18:19]
        s_mul_i32 s46, ttmp9, 2048
        s_add_u32 s4, s4, s46
        s_addc_u32 s5, s5, 0
        s_mul_i32 s46, ttmp9, 40
        s_add_u32 s14, s14, s46
        s_addc_u32 s15, s15, 0
        s_mul_i32 s46, ttmp9, 4
        s_add_u32 s16, s16, s46
        s_addc_u32 s17, s17, 0
        s_mul_i32 s46, ttmp9, 40
        s_add_u32 s22, s22, s46
        s_addc_u32 s23, s23, 0
        global_load_dword v16, v1, s[4:5] offset:0
        global_load_dword v17, v1, s[4:5] offset:128
        global_load_dword v18, v1, s[4:5] offset:256
        global_load_dword v19, v1, s[4:5] offset:384
        global_load_dword v20, v1, s[4:5] offset:512
        global_load_dword v21, v1, s[4:5] offset:640
        global_load_dword v22, v1, s[4:5] offset:768
        global_load_dword v23, v1, s[4:5] offset:896
        global_load_dword v24, v1, s[4:5] offset:1024
        global_load_dword v25, v1, s[4:5] offset:1152
        global_load_dword v26, v1, s[4:5] offset:1280
        global_load_dword v27, v1, s[4:5] offset:1408
        global_load_dword v28, v1, s[4:5] offset:1536
        global_load_dword v29, v1, s[4:5] offset:1664
        global_load_dword v30, v1, s[4:5] offset:1792
        global_load_dword v31, v1, s[4:5] offset:1920
        global_load_dword v32, v1, s[6:7] offset:0
        global_load_dword v33, v1, s[6:7] offset:128
        global_load_dword v34, v1, s[6:7] offset:256
        global_load_dword v35, v1, s[6:7] offset:384
        global_load_dword v36, v1, s[6:7] offset:512
        global_load_dword v37, v1, s[6:7] offset:640
        global_load_dword v38, v1, s[6:7] offset:768
        global_load_dword v39, v1, s[6:7] offset:896
        global_load_dword v40, v1, s[6:7] offset:1024
        global_load_dword v41, v1, s[6:7] offset:1152
        global_load_dword v42, v1, s[6:7] offset:1280
        global_load_dword v43, v1, s[6:7] offset:1408
        global_load_dword v44, v1, s[6:7] offset:1536
        global_load_dword v45, v1, s[6:7] offset:1664
        global_load_dword v46, v1, s[6:7] offset:1792
        global_load_dword v47, v1, s[6:7] offset:1920
        v_mov_b32 v2, 0
        s_wait_loadcnt 0x0
        v_fma_f32 v2, 0, v16, v2
        v_fma_f32 v2, 0, v17, v2
        v_fma_f32 v2, 0, v18, v2
        v_fma_f32 v2, 0, v19, v2
        v_fma_f32 v2, 0, v20, v2
        v_fma_f32 v2, 0, v21, v2
        v_fma_f32 v2, 0, v22, v2
        v_fma_f32 v2, 0, v23, v2
        v_fma_f32 v2, 0, v24, v2
        v_fma_f32 v2, 0, v25, v2
        v_fma_f32 v2, 0, v26, v2
        v_fma_f32 v2, 0, v27, v2
        v_fma_f32 v2, 0, v28, v2
        v_fma_f32 v2, 0, v29, v2
        v_fma_f32 v2, 0, v30, v2
        v_fma_f32 v2, 0, v31, v2
        v_fma_f32 v2, 0, v32, v2
        v_fma_f32 v2, 0, v33, v2
        v_fma_f32 v2, 0, v34, v2
        v_fma_f32 v2, 0, v35, v2
        v_fma_f32 v2, 0, v36, v2
        v_fma_f32 v2, 0, v37, v2
        v_fma_f32 v2, 0, v38, v2
        v_fma_f32 v2, 0, v39, v2
        v_fma_f32 v2, 0, v40, v2
        v_fma_f32 v2, 0, v41, v2
        v_fma_f32 v2, 0, v42, v2
        v_fma_f32 v2, 0, v43, v2
        v_fma_f32 v2, 0, v44, v2
        v_fma_f32 v2, 0, v45, v2
        v_fma_f32 v2, 0, v46, v2
        v_fma_f32 v2, 0, v47, v2
        s_mov_b32 s46, exec_lo
        v_cmpx_class_f32 v2, 0x207
        v_mov_b32 v4, 0
        v_mov_b32 v5, 1
        global_store_dword v4, v5, s[16:17]
        s_mov_b32 exec_lo, s46
        // p = 1 / (1 + exp(-x)), with the C library's expf
        v_max_num_f32 v2, 0xc2dc0000, -v16
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[48:49], v2
        v_mul_f64 v[48:49], v[48:49], s[26:27]
        v_add_f64 v[4:5], v[48:49], s[60:61]
        v_and_b32 v80, 31, v4
        v_lshlrev_b32 v80, 3, v80
        global_load_dwordx2 v[80:81], v80, s[68:69]
        v_lshlrev_b32 v112, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[48:49], v[48:49], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v17
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[50:51], v2
        v_mul_f64 v[50:51], v[50:51], s[26:27]
        v_add_f64 v[4:5], v[50:51], s[60:61]
        v_and_b32 v82, 31, v4
        v_lshlrev_b32 v82, 3, v82
        global_load_dwordx2 v[82:83], v82, s[68:69]
        v_lshlrev_b32 v113, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[50:51], v[50:51], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v18
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[52:53], v2
        v_mul_f64 v[52:53], v[52:53], s[26:27]
        v_add_f64 v[4:5], v[52:53], s[60:61]
        v_and_b32 v84, 31, v4
        v_lshlrev_b32 v84, 3, v84
        global_load_dwordx2 v[84:85], v84, s[68:69]
        v_lshlrev_b32 v114, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[52:53], v[52:53], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v19
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[54:55], v2
        v_mul_f64 v[54:55], v[54:55], s[26:27]
        v_add_f64 v[4:5], v[54:55], s[60:61]
        v_and_b32 v86, 31, v4
        v_lshlrev_b32 v86, 3, v86
        global_load_dwordx2 v[86:87], v86, s[68:69]
        v_lshlrev_b32 v115, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[54:55], v[54:55], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v20
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[56:57], v2
        v_mul_f64 v[56:57], v[56:57], s[26:27]
        v_add_f64 v[4:5], v[56:57], s[60:61]
        v_and_b32 v88, 31, v4
        v_lshlrev_b32 v88, 3, v88
        global_load_dwordx2 v[88:89], v88, s[68:69]
        v_lshlrev_b32 v116, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[56:57], v[56:57], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v21
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[58:59], v2
        v_mul_f64 v[58:59], v[58:59], s[26:27]
        v_add_f64 v[4:5], v[58:59], s[60:61]
        v_and_b32 v90, 31, v4
        v_lshlrev_b32 v90, 3, v90
        global_load_dwordx2 v[90:91], v90, s[68:69]
        v_lshlrev_b32 v117, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[58:59], v[58:59], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v22
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[60:61], v2
        v_mul_f64 v[60:61], v[60:61], s[26:27]
        v_add_f64 v[4:5], v[60:61], s[60:61]
        v_and_b32 v92, 31, v4
        v_lshlrev_b32 v92, 3, v92
        global_load_dwordx2 v[92:93], v92, s[68:69]
        v_lshlrev_b32 v118, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[60:61], v[60:61], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v23
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[62:63], v2
        v_mul_f64 v[62:63], v[62:63], s[26:27]
        v_add_f64 v[4:5], v[62:63], s[60:61]
        v_and_b32 v94, 31, v4
        v_lshlrev_b32 v94, 3, v94
        global_load_dwordx2 v[94:95], v94, s[68:69]
        v_lshlrev_b32 v119, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[62:63], v[62:63], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v24
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[64:65], v2
        v_mul_f64 v[64:65], v[64:65], s[26:27]
        v_add_f64 v[4:5], v[64:65], s[60:61]
        v_and_b32 v96, 31, v4
        v_lshlrev_b32 v96, 3, v96
        global_load_dwordx2 v[96:97], v96, s[68:69]
        v_lshlrev_b32 v120, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[64:65], v[64:65], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v25
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[66:67], v2
        v_mul_f64 v[66:67], v[66:67], s[26:27]
        v_add_f64 v[4:5], v[66:67], s[60:61]
        v_and_b32 v98, 31, v4
        v_lshlrev_b32 v98, 3, v98
        global_load_dwordx2 v[98:99], v98, s[68:69]
        v_lshlrev_b32 v121, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[66:67], v[66:67], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v26
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[68:69], v2
        v_mul_f64 v[68:69], v[68:69], s[26:27]
        v_add_f64 v[4:5], v[68:69], s[60:61]
        v_and_b32 v100, 31, v4
        v_lshlrev_b32 v100, 3, v100
        global_load_dwordx2 v[100:101], v100, s[68:69]
        v_lshlrev_b32 v122, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[68:69], v[68:69], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v27
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[70:71], v2
        v_mul_f64 v[70:71], v[70:71], s[26:27]
        v_add_f64 v[4:5], v[70:71], s[60:61]
        v_and_b32 v102, 31, v4
        v_lshlrev_b32 v102, 3, v102
        global_load_dwordx2 v[102:103], v102, s[68:69]
        v_lshlrev_b32 v123, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[70:71], v[70:71], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v28
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[72:73], v2
        v_mul_f64 v[72:73], v[72:73], s[26:27]
        v_add_f64 v[4:5], v[72:73], s[60:61]
        v_and_b32 v104, 31, v4
        v_lshlrev_b32 v104, 3, v104
        global_load_dwordx2 v[104:105], v104, s[68:69]
        v_lshlrev_b32 v124, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[72:73], v[72:73], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v29
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[74:75], v2
        v_mul_f64 v[74:75], v[74:75], s[26:27]
        v_add_f64 v[4:5], v[74:75], s[60:61]
        v_and_b32 v106, 31, v4
        v_lshlrev_b32 v106, 3, v106
        global_load_dwordx2 v[106:107], v106, s[68:69]
        v_lshlrev_b32 v125, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[74:75], v[74:75], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v30
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[76:77], v2
        v_mul_f64 v[76:77], v[76:77], s[26:27]
        v_add_f64 v[4:5], v[76:77], s[60:61]
        v_and_b32 v108, 31, v4
        v_lshlrev_b32 v108, 3, v108
        global_load_dwordx2 v[108:109], v108, s[68:69]
        v_lshlrev_b32 v126, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[76:77], v[76:77], -v[4:5]
        v_max_num_f32 v2, 0xc2dc0000, -v31
        v_min_num_f32 v2, 0x43000000, v2
        v_cvt_f64_f32 v[78:79], v2
        v_mul_f64 v[78:79], v[78:79], s[26:27]
        v_add_f64 v[4:5], v[78:79], s[60:61]
        v_and_b32 v110, 31, v4
        v_lshlrev_b32 v110, 3, v110
        global_load_dwordx2 v[110:111], v110, s[68:69]
        v_lshlrev_b32 v127, 15, v4
        v_add_f64 v[4:5], v[4:5], -s[60:61]
        v_add_f64 v[78:79], v[78:79], -v[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v3, 1.0
        v_fma_f64 v[6:7], v[48:49], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[48:49], v[48:49]
        v_fma_f64 v[4:5], v[48:49], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v81, v81, v112
        v_mul_f64 v[4:5], v[4:5], v[80:81]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v16, v4, v2, v3
        v_add_f32 v32, v16, v32
        v_fma_f64 v[6:7], v[50:51], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[50:51], v[50:51]
        v_fma_f64 v[4:5], v[50:51], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v83, v83, v113
        v_mul_f64 v[4:5], v[4:5], v[82:83]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v17, v4, v2, v3
        v_add_f32 v33, v17, v33
        v_fma_f64 v[6:7], v[52:53], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[52:53], v[52:53]
        v_fma_f64 v[4:5], v[52:53], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v85, v85, v114
        v_mul_f64 v[4:5], v[4:5], v[84:85]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v18, v4, v2, v3
        v_add_f32 v34, v18, v34
        v_fma_f64 v[6:7], v[54:55], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[54:55], v[54:55]
        v_fma_f64 v[4:5], v[54:55], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v87, v87, v115
        v_mul_f64 v[4:5], v[4:5], v[86:87]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v19, v4, v2, v3
        v_add_f32 v35, v19, v35
        v_fma_f64 v[6:7], v[56:57], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[56:57], v[56:57]
        v_fma_f64 v[4:5], v[56:57], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v89, v89, v116
        v_mul_f64 v[4:5], v[4:5], v[88:89]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v20, v4, v2, v3
        v_add_f32 v36, v20, v36
        v_fma_f64 v[6:7], v[58:59], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[58:59], v[58:59]
        v_fma_f64 v[4:5], v[58:59], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v91, v91, v117
        v_mul_f64 v[4:5], v[4:5], v[90:91]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v21, v4, v2, v3
        v_add_f32 v37, v21, v37
        v_fma_f64 v[6:7], v[60:61], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[60:61], v[60:61]
        v_fma_f64 v[4:5], v[60:61], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v93, v93, v118
        v_mul_f64 v[4:5], v[4:5], v[92:93]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v22, v4, v2, v3
        v_add_f32 v38, v22, v38
        v_fma_f64 v[6:7], v[62:63], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[62:63], v[62:63]
        v_fma_f64 v[4:5], v[62:63], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v95, v95, v119
        v_mul_f64 v[4:5], v[4:5], v[94:95]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v23, v4, v2, v3
        v_add_f32 v39, v23, v39
        v_fma_f64 v[6:7], v[64:65], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[64:65], v[64:65]
        v_fma_f64 v[4:5], v[64:65], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v97, v97, v120
        v_mul_f64 v[4:5], v[4:5], v[96:97]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v24, v4, v2, v3
        v_add_f32 v40, v24, v40
        v_fma_f64 v[6:7], v[66:67], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[66:67], v[66:67]
        v_fma_f64 v[4:5], v[66:67], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v99, v99, v121
        v_mul_f64 v[4:5], v[4:5], v[98:99]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v25, v4, v2, v3
        v_add_f32 v41, v25, v41
        v_fma_f64 v[6:7], v[68:69], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[68:69], v[68:69]
        v_fma_f64 v[4:5], v[68:69], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v101, v101, v122
        v_mul_f64 v[4:5], v[4:5], v[100:101]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v26, v4, v2, v3
        v_add_f32 v42, v26, v42
        v_fma_f64 v[6:7], v[70:71], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[70:71], v[70:71]
        v_fma_f64 v[4:5], v[70:71], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v103, v103, v123
        v_mul_f64 v[4:5], v[4:5], v[102:103]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v27, v4, v2, v3
        v_add_f32 v43, v27, v43
        v_fma_f64 v[6:7], v[72:73], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[72:73], v[72:73]
        v_fma_f64 v[4:5], v[72:73], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v105, v105, v124
        v_mul_f64 v[4:5], v[4:5], v[104:105]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v28, v4, v2, v3
        v_add_f32 v44, v28, v44
        v_fma_f64 v[6:7], v[74:75], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[74:75], v[74:75]
        v_fma_f64 v[4:5], v[74:75], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v107, v107, v125
        v_mul_f64 v[4:5], v[4:5], v[106:107]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v29, v4, v2, v3
        v_add_f32 v45, v29, v45
        v_fma_f64 v[6:7], v[76:77], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[76:77], v[76:77]
        v_fma_f64 v[4:5], v[76:77], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v109, v109, v126
        v_mul_f64 v[4:5], v[4:5], v[108:109]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v30, v4, v2, v3
        v_add_f32 v46, v30, v46
        v_fma_f64 v[6:7], v[78:79], s[62:63], s[64:65]
        v_mul_f64 v[8:9], v[78:79], v[78:79]
        v_fma_f64 v[4:5], v[78:79], s[66:67], 1.0
        v_fma_f64 v[4:5], v[6:7], v[8:9], v[4:5]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v111, v111, v127
        v_mul_f64 v[4:5], v[4:5], v[110:111]
        v_cvt_f32_f64 v2, v[4:5]
        v_add_f32 v2, 1.0, v2
        v_div_scale_f32 v4, null, v2, v2, v3
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v3, v2, v3
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v31, v4, v2, v3
        v_add_f32 v47, v31, v47
        v_mov_b32 v131, 0xff800000
        v_mov_b32 v130, 0
        v_mov_b32 v128, 0
        v_mov_b32 v129, 0
        // gate 0: the highest corrected score that is left, of equal ones the lowest expert
        v_max_num_f32 v2, v32, v33
        v_max_num_f32 v2, v2, v34
        v_max_num_f32 v2, v2, v35
        v_max_num_f32 v2, v2, v36
        v_max_num_f32 v2, v2, v37
        v_max_num_f32 v2, v2, v38
        v_max_num_f32 v2, v2, v39
        v_max_num_f32 v2, v2, v40
        v_max_num_f32 v2, v2, v41
        v_max_num_f32 v2, v2, v42
        v_max_num_f32 v2, v2, v43
        v_max_num_f32 v2, v2, v44
        v_max_num_f32 v2, v2, v45
        v_max_num_f32 v2, v2, v46
        v_max_num_f32 v2, v2, v47
        v_permlanex16_b32 v3, v2, s24, s25
        v_max_num_f32 v2, v3, v2
        v_max_num_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v4, -1
        v_cmp_eq_f32 vcc_lo, v2, v47
        v_mov_b32 v5, 480
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v46
        v_mov_b32 v5, 448
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v45
        v_mov_b32 v5, 416
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v44
        v_mov_b32 v5, 384
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v43
        v_mov_b32 v5, 352
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v42
        v_mov_b32 v5, 320
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v41
        v_mov_b32 v5, 288
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v40
        v_mov_b32 v5, 256
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v39
        v_mov_b32 v5, 224
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v38
        v_mov_b32 v5, 192
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v37
        v_mov_b32 v5, 160
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v36
        v_mov_b32 v5, 128
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v35
        v_mov_b32 v5, 96
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v34
        v_mov_b32 v5, 64
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v33
        v_mov_b32 v5, 32
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v32
        v_mov_b32 v5, 0
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_or_b32 v4, v4, v0
        v_permlanex16_b32 v3, v4, s24, s25
        v_min_u32 v4, v3, v4
        v_min_u32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v6, 0
        v_or_b32 v5, 0, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v16, vcc_lo
        v_cndmask_b32 v32, v32, v131, vcc_lo
        v_or_b32 v5, 32, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v17, vcc_lo
        v_cndmask_b32 v33, v33, v131, vcc_lo
        v_or_b32 v5, 64, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v18, vcc_lo
        v_cndmask_b32 v34, v34, v131, vcc_lo
        v_or_b32 v5, 96, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v19, vcc_lo
        v_cndmask_b32 v35, v35, v131, vcc_lo
        v_or_b32 v5, 128, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v20, vcc_lo
        v_cndmask_b32 v36, v36, v131, vcc_lo
        v_or_b32 v5, 160, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v21, vcc_lo
        v_cndmask_b32 v37, v37, v131, vcc_lo
        v_or_b32 v5, 192, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v22, vcc_lo
        v_cndmask_b32 v38, v38, v131, vcc_lo
        v_or_b32 v5, 224, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v23, vcc_lo
        v_cndmask_b32 v39, v39, v131, vcc_lo
        v_or_b32 v5, 256, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v24, vcc_lo
        v_cndmask_b32 v40, v40, v131, vcc_lo
        v_or_b32 v5, 288, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v25, vcc_lo
        v_cndmask_b32 v41, v41, v131, vcc_lo
        v_or_b32 v5, 320, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v26, vcc_lo
        v_cndmask_b32 v42, v42, v131, vcc_lo
        v_or_b32 v5, 352, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v27, vcc_lo
        v_cndmask_b32 v43, v43, v131, vcc_lo
        v_or_b32 v5, 384, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v28, vcc_lo
        v_cndmask_b32 v44, v44, v131, vcc_lo
        v_or_b32 v5, 416, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v29, vcc_lo
        v_cndmask_b32 v45, v45, v131, vcc_lo
        v_or_b32 v5, 448, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v30, vcc_lo
        v_cndmask_b32 v46, v46, v131, vcc_lo
        v_or_b32 v5, 480, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v31, vcc_lo
        v_cndmask_b32 v47, v47, v131, vcc_lo
        v_permlanex16_b32 v3, v6, s24, s25
        v_max_num_f32 v6, v3, v6
        v_max_num_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v130, v130, v6
        v_cmp_eq_u32 vcc_lo, 0, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v4, vcc_lo
        v_cndmask_b32 v129, v129, v6, vcc_lo
        // gate 1: the highest corrected score that is left, of equal ones the lowest expert
        v_max_num_f32 v2, v32, v33
        v_max_num_f32 v2, v2, v34
        v_max_num_f32 v2, v2, v35
        v_max_num_f32 v2, v2, v36
        v_max_num_f32 v2, v2, v37
        v_max_num_f32 v2, v2, v38
        v_max_num_f32 v2, v2, v39
        v_max_num_f32 v2, v2, v40
        v_max_num_f32 v2, v2, v41
        v_max_num_f32 v2, v2, v42
        v_max_num_f32 v2, v2, v43
        v_max_num_f32 v2, v2, v44
        v_max_num_f32 v2, v2, v45
        v_max_num_f32 v2, v2, v46
        v_max_num_f32 v2, v2, v47
        v_permlanex16_b32 v3, v2, s24, s25
        v_max_num_f32 v2, v3, v2
        v_max_num_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v4, -1
        v_cmp_eq_f32 vcc_lo, v2, v47
        v_mov_b32 v5, 480
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v46
        v_mov_b32 v5, 448
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v45
        v_mov_b32 v5, 416
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v44
        v_mov_b32 v5, 384
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v43
        v_mov_b32 v5, 352
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v42
        v_mov_b32 v5, 320
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v41
        v_mov_b32 v5, 288
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v40
        v_mov_b32 v5, 256
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v39
        v_mov_b32 v5, 224
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v38
        v_mov_b32 v5, 192
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v37
        v_mov_b32 v5, 160
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v36
        v_mov_b32 v5, 128
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v35
        v_mov_b32 v5, 96
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v34
        v_mov_b32 v5, 64
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v33
        v_mov_b32 v5, 32
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v32
        v_mov_b32 v5, 0
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_or_b32 v4, v4, v0
        v_permlanex16_b32 v3, v4, s24, s25
        v_min_u32 v4, v3, v4
        v_min_u32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v6, 0
        v_or_b32 v5, 0, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v16, vcc_lo
        v_cndmask_b32 v32, v32, v131, vcc_lo
        v_or_b32 v5, 32, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v17, vcc_lo
        v_cndmask_b32 v33, v33, v131, vcc_lo
        v_or_b32 v5, 64, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v18, vcc_lo
        v_cndmask_b32 v34, v34, v131, vcc_lo
        v_or_b32 v5, 96, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v19, vcc_lo
        v_cndmask_b32 v35, v35, v131, vcc_lo
        v_or_b32 v5, 128, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v20, vcc_lo
        v_cndmask_b32 v36, v36, v131, vcc_lo
        v_or_b32 v5, 160, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v21, vcc_lo
        v_cndmask_b32 v37, v37, v131, vcc_lo
        v_or_b32 v5, 192, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v22, vcc_lo
        v_cndmask_b32 v38, v38, v131, vcc_lo
        v_or_b32 v5, 224, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v23, vcc_lo
        v_cndmask_b32 v39, v39, v131, vcc_lo
        v_or_b32 v5, 256, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v24, vcc_lo
        v_cndmask_b32 v40, v40, v131, vcc_lo
        v_or_b32 v5, 288, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v25, vcc_lo
        v_cndmask_b32 v41, v41, v131, vcc_lo
        v_or_b32 v5, 320, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v26, vcc_lo
        v_cndmask_b32 v42, v42, v131, vcc_lo
        v_or_b32 v5, 352, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v27, vcc_lo
        v_cndmask_b32 v43, v43, v131, vcc_lo
        v_or_b32 v5, 384, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v28, vcc_lo
        v_cndmask_b32 v44, v44, v131, vcc_lo
        v_or_b32 v5, 416, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v29, vcc_lo
        v_cndmask_b32 v45, v45, v131, vcc_lo
        v_or_b32 v5, 448, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v30, vcc_lo
        v_cndmask_b32 v46, v46, v131, vcc_lo
        v_or_b32 v5, 480, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v31, vcc_lo
        v_cndmask_b32 v47, v47, v131, vcc_lo
        v_permlanex16_b32 v3, v6, s24, s25
        v_max_num_f32 v6, v3, v6
        v_max_num_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v130, v130, v6
        v_cmp_eq_u32 vcc_lo, 1, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v4, vcc_lo
        v_cndmask_b32 v129, v129, v6, vcc_lo
        // gate 2: the highest corrected score that is left, of equal ones the lowest expert
        v_max_num_f32 v2, v32, v33
        v_max_num_f32 v2, v2, v34
        v_max_num_f32 v2, v2, v35
        v_max_num_f32 v2, v2, v36
        v_max_num_f32 v2, v2, v37
        v_max_num_f32 v2, v2, v38
        v_max_num_f32 v2, v2, v39
        v_max_num_f32 v2, v2, v40
        v_max_num_f32 v2, v2, v41
        v_max_num_f32 v2, v2, v42
        v_max_num_f32 v2, v2, v43
        v_max_num_f32 v2, v2, v44
        v_max_num_f32 v2, v2, v45
        v_max_num_f32 v2, v2, v46
        v_max_num_f32 v2, v2, v47
        v_permlanex16_b32 v3, v2, s24, s25
        v_max_num_f32 v2, v3, v2
        v_max_num_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v4, -1
        v_cmp_eq_f32 vcc_lo, v2, v47
        v_mov_b32 v5, 480
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v46
        v_mov_b32 v5, 448
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v45
        v_mov_b32 v5, 416
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v44
        v_mov_b32 v5, 384
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v43
        v_mov_b32 v5, 352
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v42
        v_mov_b32 v5, 320
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v41
        v_mov_b32 v5, 288
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v40
        v_mov_b32 v5, 256
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v39
        v_mov_b32 v5, 224
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v38
        v_mov_b32 v5, 192
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v37
        v_mov_b32 v5, 160
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v36
        v_mov_b32 v5, 128
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v35
        v_mov_b32 v5, 96
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v34
        v_mov_b32 v5, 64
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v33
        v_mov_b32 v5, 32
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v32
        v_mov_b32 v5, 0
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_or_b32 v4, v4, v0
        v_permlanex16_b32 v3, v4, s24, s25
        v_min_u32 v4, v3, v4
        v_min_u32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v6, 0
        v_or_b32 v5, 0, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v16, vcc_lo
        v_cndmask_b32 v32, v32, v131, vcc_lo
        v_or_b32 v5, 32, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v17, vcc_lo
        v_cndmask_b32 v33, v33, v131, vcc_lo
        v_or_b32 v5, 64, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v18, vcc_lo
        v_cndmask_b32 v34, v34, v131, vcc_lo
        v_or_b32 v5, 96, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v19, vcc_lo
        v_cndmask_b32 v35, v35, v131, vcc_lo
        v_or_b32 v5, 128, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v20, vcc_lo
        v_cndmask_b32 v36, v36, v131, vcc_lo
        v_or_b32 v5, 160, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v21, vcc_lo
        v_cndmask_b32 v37, v37, v131, vcc_lo
        v_or_b32 v5, 192, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v22, vcc_lo
        v_cndmask_b32 v38, v38, v131, vcc_lo
        v_or_b32 v5, 224, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v23, vcc_lo
        v_cndmask_b32 v39, v39, v131, vcc_lo
        v_or_b32 v5, 256, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v24, vcc_lo
        v_cndmask_b32 v40, v40, v131, vcc_lo
        v_or_b32 v5, 288, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v25, vcc_lo
        v_cndmask_b32 v41, v41, v131, vcc_lo
        v_or_b32 v5, 320, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v26, vcc_lo
        v_cndmask_b32 v42, v42, v131, vcc_lo
        v_or_b32 v5, 352, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v27, vcc_lo
        v_cndmask_b32 v43, v43, v131, vcc_lo
        v_or_b32 v5, 384, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v28, vcc_lo
        v_cndmask_b32 v44, v44, v131, vcc_lo
        v_or_b32 v5, 416, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v29, vcc_lo
        v_cndmask_b32 v45, v45, v131, vcc_lo
        v_or_b32 v5, 448, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v30, vcc_lo
        v_cndmask_b32 v46, v46, v131, vcc_lo
        v_or_b32 v5, 480, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v31, vcc_lo
        v_cndmask_b32 v47, v47, v131, vcc_lo
        v_permlanex16_b32 v3, v6, s24, s25
        v_max_num_f32 v6, v3, v6
        v_max_num_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v130, v130, v6
        v_cmp_eq_u32 vcc_lo, 2, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v4, vcc_lo
        v_cndmask_b32 v129, v129, v6, vcc_lo
        // gate 3: the highest corrected score that is left, of equal ones the lowest expert
        v_max_num_f32 v2, v32, v33
        v_max_num_f32 v2, v2, v34
        v_max_num_f32 v2, v2, v35
        v_max_num_f32 v2, v2, v36
        v_max_num_f32 v2, v2, v37
        v_max_num_f32 v2, v2, v38
        v_max_num_f32 v2, v2, v39
        v_max_num_f32 v2, v2, v40
        v_max_num_f32 v2, v2, v41
        v_max_num_f32 v2, v2, v42
        v_max_num_f32 v2, v2, v43
        v_max_num_f32 v2, v2, v44
        v_max_num_f32 v2, v2, v45
        v_max_num_f32 v2, v2, v46
        v_max_num_f32 v2, v2, v47
        v_permlanex16_b32 v3, v2, s24, s25
        v_max_num_f32 v2, v3, v2
        v_max_num_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v4, -1
        v_cmp_eq_f32 vcc_lo, v2, v47
        v_mov_b32 v5, 480
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v46
        v_mov_b32 v5, 448
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v45
        v_mov_b32 v5, 416
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v44
        v_mov_b32 v5, 384
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v43
        v_mov_b32 v5, 352
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v42
        v_mov_b32 v5, 320
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v41
        v_mov_b32 v5, 288
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v40
        v_mov_b32 v5, 256
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v39
        v_mov_b32 v5, 224
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v38
        v_mov_b32 v5, 192
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v37
        v_mov_b32 v5, 160
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v36
        v_mov_b32 v5, 128
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v35
        v_mov_b32 v5, 96
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v34
        v_mov_b32 v5, 64
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v33
        v_mov_b32 v5, 32
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v32
        v_mov_b32 v5, 0
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_or_b32 v4, v4, v0
        v_permlanex16_b32 v3, v4, s24, s25
        v_min_u32 v4, v3, v4
        v_min_u32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v6, 0
        v_or_b32 v5, 0, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v16, vcc_lo
        v_cndmask_b32 v32, v32, v131, vcc_lo
        v_or_b32 v5, 32, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v17, vcc_lo
        v_cndmask_b32 v33, v33, v131, vcc_lo
        v_or_b32 v5, 64, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v18, vcc_lo
        v_cndmask_b32 v34, v34, v131, vcc_lo
        v_or_b32 v5, 96, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v19, vcc_lo
        v_cndmask_b32 v35, v35, v131, vcc_lo
        v_or_b32 v5, 128, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v20, vcc_lo
        v_cndmask_b32 v36, v36, v131, vcc_lo
        v_or_b32 v5, 160, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v21, vcc_lo
        v_cndmask_b32 v37, v37, v131, vcc_lo
        v_or_b32 v5, 192, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v22, vcc_lo
        v_cndmask_b32 v38, v38, v131, vcc_lo
        v_or_b32 v5, 224, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v23, vcc_lo
        v_cndmask_b32 v39, v39, v131, vcc_lo
        v_or_b32 v5, 256, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v24, vcc_lo
        v_cndmask_b32 v40, v40, v131, vcc_lo
        v_or_b32 v5, 288, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v25, vcc_lo
        v_cndmask_b32 v41, v41, v131, vcc_lo
        v_or_b32 v5, 320, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v26, vcc_lo
        v_cndmask_b32 v42, v42, v131, vcc_lo
        v_or_b32 v5, 352, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v27, vcc_lo
        v_cndmask_b32 v43, v43, v131, vcc_lo
        v_or_b32 v5, 384, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v28, vcc_lo
        v_cndmask_b32 v44, v44, v131, vcc_lo
        v_or_b32 v5, 416, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v29, vcc_lo
        v_cndmask_b32 v45, v45, v131, vcc_lo
        v_or_b32 v5, 448, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v30, vcc_lo
        v_cndmask_b32 v46, v46, v131, vcc_lo
        v_or_b32 v5, 480, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v31, vcc_lo
        v_cndmask_b32 v47, v47, v131, vcc_lo
        v_permlanex16_b32 v3, v6, s24, s25
        v_max_num_f32 v6, v3, v6
        v_max_num_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v130, v130, v6
        v_cmp_eq_u32 vcc_lo, 3, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v4, vcc_lo
        v_cndmask_b32 v129, v129, v6, vcc_lo
        // gate 4: the highest corrected score that is left, of equal ones the lowest expert
        v_max_num_f32 v2, v32, v33
        v_max_num_f32 v2, v2, v34
        v_max_num_f32 v2, v2, v35
        v_max_num_f32 v2, v2, v36
        v_max_num_f32 v2, v2, v37
        v_max_num_f32 v2, v2, v38
        v_max_num_f32 v2, v2, v39
        v_max_num_f32 v2, v2, v40
        v_max_num_f32 v2, v2, v41
        v_max_num_f32 v2, v2, v42
        v_max_num_f32 v2, v2, v43
        v_max_num_f32 v2, v2, v44
        v_max_num_f32 v2, v2, v45
        v_max_num_f32 v2, v2, v46
        v_max_num_f32 v2, v2, v47
        v_permlanex16_b32 v3, v2, s24, s25
        v_max_num_f32 v2, v3, v2
        v_max_num_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v4, -1
        v_cmp_eq_f32 vcc_lo, v2, v47
        v_mov_b32 v5, 480
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v46
        v_mov_b32 v5, 448
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v45
        v_mov_b32 v5, 416
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v44
        v_mov_b32 v5, 384
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v43
        v_mov_b32 v5, 352
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v42
        v_mov_b32 v5, 320
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v41
        v_mov_b32 v5, 288
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v40
        v_mov_b32 v5, 256
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v39
        v_mov_b32 v5, 224
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v38
        v_mov_b32 v5, 192
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v37
        v_mov_b32 v5, 160
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v36
        v_mov_b32 v5, 128
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v35
        v_mov_b32 v5, 96
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v34
        v_mov_b32 v5, 64
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v33
        v_mov_b32 v5, 32
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v32
        v_mov_b32 v5, 0
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_or_b32 v4, v4, v0
        v_permlanex16_b32 v3, v4, s24, s25
        v_min_u32 v4, v3, v4
        v_min_u32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v6, 0
        v_or_b32 v5, 0, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v16, vcc_lo
        v_cndmask_b32 v32, v32, v131, vcc_lo
        v_or_b32 v5, 32, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v17, vcc_lo
        v_cndmask_b32 v33, v33, v131, vcc_lo
        v_or_b32 v5, 64, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v18, vcc_lo
        v_cndmask_b32 v34, v34, v131, vcc_lo
        v_or_b32 v5, 96, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v19, vcc_lo
        v_cndmask_b32 v35, v35, v131, vcc_lo
        v_or_b32 v5, 128, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v20, vcc_lo
        v_cndmask_b32 v36, v36, v131, vcc_lo
        v_or_b32 v5, 160, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v21, vcc_lo
        v_cndmask_b32 v37, v37, v131, vcc_lo
        v_or_b32 v5, 192, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v22, vcc_lo
        v_cndmask_b32 v38, v38, v131, vcc_lo
        v_or_b32 v5, 224, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v23, vcc_lo
        v_cndmask_b32 v39, v39, v131, vcc_lo
        v_or_b32 v5, 256, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v24, vcc_lo
        v_cndmask_b32 v40, v40, v131, vcc_lo
        v_or_b32 v5, 288, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v25, vcc_lo
        v_cndmask_b32 v41, v41, v131, vcc_lo
        v_or_b32 v5, 320, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v26, vcc_lo
        v_cndmask_b32 v42, v42, v131, vcc_lo
        v_or_b32 v5, 352, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v27, vcc_lo
        v_cndmask_b32 v43, v43, v131, vcc_lo
        v_or_b32 v5, 384, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v28, vcc_lo
        v_cndmask_b32 v44, v44, v131, vcc_lo
        v_or_b32 v5, 416, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v29, vcc_lo
        v_cndmask_b32 v45, v45, v131, vcc_lo
        v_or_b32 v5, 448, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v30, vcc_lo
        v_cndmask_b32 v46, v46, v131, vcc_lo
        v_or_b32 v5, 480, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v31, vcc_lo
        v_cndmask_b32 v47, v47, v131, vcc_lo
        v_permlanex16_b32 v3, v6, s24, s25
        v_max_num_f32 v6, v3, v6
        v_max_num_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v130, v130, v6
        v_cmp_eq_u32 vcc_lo, 4, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v4, vcc_lo
        v_cndmask_b32 v129, v129, v6, vcc_lo
        // gate 5: the highest corrected score that is left, of equal ones the lowest expert
        v_max_num_f32 v2, v32, v33
        v_max_num_f32 v2, v2, v34
        v_max_num_f32 v2, v2, v35
        v_max_num_f32 v2, v2, v36
        v_max_num_f32 v2, v2, v37
        v_max_num_f32 v2, v2, v38
        v_max_num_f32 v2, v2, v39
        v_max_num_f32 v2, v2, v40
        v_max_num_f32 v2, v2, v41
        v_max_num_f32 v2, v2, v42
        v_max_num_f32 v2, v2, v43
        v_max_num_f32 v2, v2, v44
        v_max_num_f32 v2, v2, v45
        v_max_num_f32 v2, v2, v46
        v_max_num_f32 v2, v2, v47
        v_permlanex16_b32 v3, v2, s24, s25
        v_max_num_f32 v2, v3, v2
        v_max_num_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v4, -1
        v_cmp_eq_f32 vcc_lo, v2, v47
        v_mov_b32 v5, 480
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v46
        v_mov_b32 v5, 448
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v45
        v_mov_b32 v5, 416
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v44
        v_mov_b32 v5, 384
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v43
        v_mov_b32 v5, 352
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v42
        v_mov_b32 v5, 320
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v41
        v_mov_b32 v5, 288
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v40
        v_mov_b32 v5, 256
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v39
        v_mov_b32 v5, 224
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v38
        v_mov_b32 v5, 192
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v37
        v_mov_b32 v5, 160
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v36
        v_mov_b32 v5, 128
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v35
        v_mov_b32 v5, 96
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v34
        v_mov_b32 v5, 64
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v33
        v_mov_b32 v5, 32
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v32
        v_mov_b32 v5, 0
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_or_b32 v4, v4, v0
        v_permlanex16_b32 v3, v4, s24, s25
        v_min_u32 v4, v3, v4
        v_min_u32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v6, 0
        v_or_b32 v5, 0, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v16, vcc_lo
        v_cndmask_b32 v32, v32, v131, vcc_lo
        v_or_b32 v5, 32, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v17, vcc_lo
        v_cndmask_b32 v33, v33, v131, vcc_lo
        v_or_b32 v5, 64, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v18, vcc_lo
        v_cndmask_b32 v34, v34, v131, vcc_lo
        v_or_b32 v5, 96, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v19, vcc_lo
        v_cndmask_b32 v35, v35, v131, vcc_lo
        v_or_b32 v5, 128, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v20, vcc_lo
        v_cndmask_b32 v36, v36, v131, vcc_lo
        v_or_b32 v5, 160, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v21, vcc_lo
        v_cndmask_b32 v37, v37, v131, vcc_lo
        v_or_b32 v5, 192, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v22, vcc_lo
        v_cndmask_b32 v38, v38, v131, vcc_lo
        v_or_b32 v5, 224, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v23, vcc_lo
        v_cndmask_b32 v39, v39, v131, vcc_lo
        v_or_b32 v5, 256, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v24, vcc_lo
        v_cndmask_b32 v40, v40, v131, vcc_lo
        v_or_b32 v5, 288, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v25, vcc_lo
        v_cndmask_b32 v41, v41, v131, vcc_lo
        v_or_b32 v5, 320, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v26, vcc_lo
        v_cndmask_b32 v42, v42, v131, vcc_lo
        v_or_b32 v5, 352, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v27, vcc_lo
        v_cndmask_b32 v43, v43, v131, vcc_lo
        v_or_b32 v5, 384, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v28, vcc_lo
        v_cndmask_b32 v44, v44, v131, vcc_lo
        v_or_b32 v5, 416, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v29, vcc_lo
        v_cndmask_b32 v45, v45, v131, vcc_lo
        v_or_b32 v5, 448, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v30, vcc_lo
        v_cndmask_b32 v46, v46, v131, vcc_lo
        v_or_b32 v5, 480, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v31, vcc_lo
        v_cndmask_b32 v47, v47, v131, vcc_lo
        v_permlanex16_b32 v3, v6, s24, s25
        v_max_num_f32 v6, v3, v6
        v_max_num_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v130, v130, v6
        v_cmp_eq_u32 vcc_lo, 5, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v4, vcc_lo
        v_cndmask_b32 v129, v129, v6, vcc_lo
        // gate 6: the highest corrected score that is left, of equal ones the lowest expert
        v_max_num_f32 v2, v32, v33
        v_max_num_f32 v2, v2, v34
        v_max_num_f32 v2, v2, v35
        v_max_num_f32 v2, v2, v36
        v_max_num_f32 v2, v2, v37
        v_max_num_f32 v2, v2, v38
        v_max_num_f32 v2, v2, v39
        v_max_num_f32 v2, v2, v40
        v_max_num_f32 v2, v2, v41
        v_max_num_f32 v2, v2, v42
        v_max_num_f32 v2, v2, v43
        v_max_num_f32 v2, v2, v44
        v_max_num_f32 v2, v2, v45
        v_max_num_f32 v2, v2, v46
        v_max_num_f32 v2, v2, v47
        v_permlanex16_b32 v3, v2, s24, s25
        v_max_num_f32 v2, v3, v2
        v_max_num_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v4, -1
        v_cmp_eq_f32 vcc_lo, v2, v47
        v_mov_b32 v5, 480
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v46
        v_mov_b32 v5, 448
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v45
        v_mov_b32 v5, 416
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v44
        v_mov_b32 v5, 384
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v43
        v_mov_b32 v5, 352
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v42
        v_mov_b32 v5, 320
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v41
        v_mov_b32 v5, 288
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v40
        v_mov_b32 v5, 256
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v39
        v_mov_b32 v5, 224
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v38
        v_mov_b32 v5, 192
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v37
        v_mov_b32 v5, 160
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v36
        v_mov_b32 v5, 128
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v35
        v_mov_b32 v5, 96
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v34
        v_mov_b32 v5, 64
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v33
        v_mov_b32 v5, 32
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v32
        v_mov_b32 v5, 0
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_or_b32 v4, v4, v0
        v_permlanex16_b32 v3, v4, s24, s25
        v_min_u32 v4, v3, v4
        v_min_u32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v6, 0
        v_or_b32 v5, 0, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v16, vcc_lo
        v_cndmask_b32 v32, v32, v131, vcc_lo
        v_or_b32 v5, 32, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v17, vcc_lo
        v_cndmask_b32 v33, v33, v131, vcc_lo
        v_or_b32 v5, 64, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v18, vcc_lo
        v_cndmask_b32 v34, v34, v131, vcc_lo
        v_or_b32 v5, 96, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v19, vcc_lo
        v_cndmask_b32 v35, v35, v131, vcc_lo
        v_or_b32 v5, 128, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v20, vcc_lo
        v_cndmask_b32 v36, v36, v131, vcc_lo
        v_or_b32 v5, 160, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v21, vcc_lo
        v_cndmask_b32 v37, v37, v131, vcc_lo
        v_or_b32 v5, 192, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v22, vcc_lo
        v_cndmask_b32 v38, v38, v131, vcc_lo
        v_or_b32 v5, 224, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v23, vcc_lo
        v_cndmask_b32 v39, v39, v131, vcc_lo
        v_or_b32 v5, 256, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v24, vcc_lo
        v_cndmask_b32 v40, v40, v131, vcc_lo
        v_or_b32 v5, 288, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v25, vcc_lo
        v_cndmask_b32 v41, v41, v131, vcc_lo
        v_or_b32 v5, 320, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v26, vcc_lo
        v_cndmask_b32 v42, v42, v131, vcc_lo
        v_or_b32 v5, 352, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v27, vcc_lo
        v_cndmask_b32 v43, v43, v131, vcc_lo
        v_or_b32 v5, 384, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v28, vcc_lo
        v_cndmask_b32 v44, v44, v131, vcc_lo
        v_or_b32 v5, 416, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v29, vcc_lo
        v_cndmask_b32 v45, v45, v131, vcc_lo
        v_or_b32 v5, 448, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v30, vcc_lo
        v_cndmask_b32 v46, v46, v131, vcc_lo
        v_or_b32 v5, 480, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v31, vcc_lo
        v_cndmask_b32 v47, v47, v131, vcc_lo
        v_permlanex16_b32 v3, v6, s24, s25
        v_max_num_f32 v6, v3, v6
        v_max_num_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v130, v130, v6
        v_cmp_eq_u32 vcc_lo, 6, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v4, vcc_lo
        v_cndmask_b32 v129, v129, v6, vcc_lo
        // gate 7: the highest corrected score that is left, of equal ones the lowest expert
        v_max_num_f32 v2, v32, v33
        v_max_num_f32 v2, v2, v34
        v_max_num_f32 v2, v2, v35
        v_max_num_f32 v2, v2, v36
        v_max_num_f32 v2, v2, v37
        v_max_num_f32 v2, v2, v38
        v_max_num_f32 v2, v2, v39
        v_max_num_f32 v2, v2, v40
        v_max_num_f32 v2, v2, v41
        v_max_num_f32 v2, v2, v42
        v_max_num_f32 v2, v2, v43
        v_max_num_f32 v2, v2, v44
        v_max_num_f32 v2, v2, v45
        v_max_num_f32 v2, v2, v46
        v_max_num_f32 v2, v2, v47
        v_permlanex16_b32 v3, v2, s24, s25
        v_max_num_f32 v2, v3, v2
        v_max_num_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v4, -1
        v_cmp_eq_f32 vcc_lo, v2, v47
        v_mov_b32 v5, 480
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v46
        v_mov_b32 v5, 448
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v45
        v_mov_b32 v5, 416
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v44
        v_mov_b32 v5, 384
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v43
        v_mov_b32 v5, 352
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v42
        v_mov_b32 v5, 320
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v41
        v_mov_b32 v5, 288
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v40
        v_mov_b32 v5, 256
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v39
        v_mov_b32 v5, 224
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v38
        v_mov_b32 v5, 192
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v37
        v_mov_b32 v5, 160
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v36
        v_mov_b32 v5, 128
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v35
        v_mov_b32 v5, 96
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v34
        v_mov_b32 v5, 64
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v33
        v_mov_b32 v5, 32
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v32
        v_mov_b32 v5, 0
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_or_b32 v4, v4, v0
        v_permlanex16_b32 v3, v4, s24, s25
        v_min_u32 v4, v3, v4
        v_min_u32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v6, 0
        v_or_b32 v5, 0, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v16, vcc_lo
        v_cndmask_b32 v32, v32, v131, vcc_lo
        v_or_b32 v5, 32, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v17, vcc_lo
        v_cndmask_b32 v33, v33, v131, vcc_lo
        v_or_b32 v5, 64, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v18, vcc_lo
        v_cndmask_b32 v34, v34, v131, vcc_lo
        v_or_b32 v5, 96, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v19, vcc_lo
        v_cndmask_b32 v35, v35, v131, vcc_lo
        v_or_b32 v5, 128, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v20, vcc_lo
        v_cndmask_b32 v36, v36, v131, vcc_lo
        v_or_b32 v5, 160, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v21, vcc_lo
        v_cndmask_b32 v37, v37, v131, vcc_lo
        v_or_b32 v5, 192, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v22, vcc_lo
        v_cndmask_b32 v38, v38, v131, vcc_lo
        v_or_b32 v5, 224, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v23, vcc_lo
        v_cndmask_b32 v39, v39, v131, vcc_lo
        v_or_b32 v5, 256, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v24, vcc_lo
        v_cndmask_b32 v40, v40, v131, vcc_lo
        v_or_b32 v5, 288, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v25, vcc_lo
        v_cndmask_b32 v41, v41, v131, vcc_lo
        v_or_b32 v5, 320, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v26, vcc_lo
        v_cndmask_b32 v42, v42, v131, vcc_lo
        v_or_b32 v5, 352, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v27, vcc_lo
        v_cndmask_b32 v43, v43, v131, vcc_lo
        v_or_b32 v5, 384, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v28, vcc_lo
        v_cndmask_b32 v44, v44, v131, vcc_lo
        v_or_b32 v5, 416, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v29, vcc_lo
        v_cndmask_b32 v45, v45, v131, vcc_lo
        v_or_b32 v5, 448, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v30, vcc_lo
        v_cndmask_b32 v46, v46, v131, vcc_lo
        v_or_b32 v5, 480, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v31, vcc_lo
        v_cndmask_b32 v47, v47, v131, vcc_lo
        v_permlanex16_b32 v3, v6, s24, s25
        v_max_num_f32 v6, v3, v6
        v_max_num_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v130, v130, v6
        v_cmp_eq_u32 vcc_lo, 7, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v4, vcc_lo
        v_cndmask_b32 v129, v129, v6, vcc_lo
        // gate 8: the highest corrected score that is left, of equal ones the lowest expert
        v_max_num_f32 v2, v32, v33
        v_max_num_f32 v2, v2, v34
        v_max_num_f32 v2, v2, v35
        v_max_num_f32 v2, v2, v36
        v_max_num_f32 v2, v2, v37
        v_max_num_f32 v2, v2, v38
        v_max_num_f32 v2, v2, v39
        v_max_num_f32 v2, v2, v40
        v_max_num_f32 v2, v2, v41
        v_max_num_f32 v2, v2, v42
        v_max_num_f32 v2, v2, v43
        v_max_num_f32 v2, v2, v44
        v_max_num_f32 v2, v2, v45
        v_max_num_f32 v2, v2, v46
        v_max_num_f32 v2, v2, v47
        v_permlanex16_b32 v3, v2, s24, s25
        v_max_num_f32 v2, v3, v2
        v_max_num_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v4, -1
        v_cmp_eq_f32 vcc_lo, v2, v47
        v_mov_b32 v5, 480
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v46
        v_mov_b32 v5, 448
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v45
        v_mov_b32 v5, 416
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v44
        v_mov_b32 v5, 384
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v43
        v_mov_b32 v5, 352
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v42
        v_mov_b32 v5, 320
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v41
        v_mov_b32 v5, 288
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v40
        v_mov_b32 v5, 256
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v39
        v_mov_b32 v5, 224
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v38
        v_mov_b32 v5, 192
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v37
        v_mov_b32 v5, 160
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v36
        v_mov_b32 v5, 128
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v35
        v_mov_b32 v5, 96
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v34
        v_mov_b32 v5, 64
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v33
        v_mov_b32 v5, 32
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v32
        v_mov_b32 v5, 0
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_or_b32 v4, v4, v0
        v_permlanex16_b32 v3, v4, s24, s25
        v_min_u32 v4, v3, v4
        v_min_u32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v6, 0
        v_or_b32 v5, 0, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v16, vcc_lo
        v_cndmask_b32 v32, v32, v131, vcc_lo
        v_or_b32 v5, 32, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v17, vcc_lo
        v_cndmask_b32 v33, v33, v131, vcc_lo
        v_or_b32 v5, 64, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v18, vcc_lo
        v_cndmask_b32 v34, v34, v131, vcc_lo
        v_or_b32 v5, 96, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v19, vcc_lo
        v_cndmask_b32 v35, v35, v131, vcc_lo
        v_or_b32 v5, 128, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v20, vcc_lo
        v_cndmask_b32 v36, v36, v131, vcc_lo
        v_or_b32 v5, 160, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v21, vcc_lo
        v_cndmask_b32 v37, v37, v131, vcc_lo
        v_or_b32 v5, 192, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v22, vcc_lo
        v_cndmask_b32 v38, v38, v131, vcc_lo
        v_or_b32 v5, 224, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v23, vcc_lo
        v_cndmask_b32 v39, v39, v131, vcc_lo
        v_or_b32 v5, 256, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v24, vcc_lo
        v_cndmask_b32 v40, v40, v131, vcc_lo
        v_or_b32 v5, 288, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v25, vcc_lo
        v_cndmask_b32 v41, v41, v131, vcc_lo
        v_or_b32 v5, 320, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v26, vcc_lo
        v_cndmask_b32 v42, v42, v131, vcc_lo
        v_or_b32 v5, 352, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v27, vcc_lo
        v_cndmask_b32 v43, v43, v131, vcc_lo
        v_or_b32 v5, 384, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v28, vcc_lo
        v_cndmask_b32 v44, v44, v131, vcc_lo
        v_or_b32 v5, 416, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v29, vcc_lo
        v_cndmask_b32 v45, v45, v131, vcc_lo
        v_or_b32 v5, 448, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v30, vcc_lo
        v_cndmask_b32 v46, v46, v131, vcc_lo
        v_or_b32 v5, 480, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v31, vcc_lo
        v_cndmask_b32 v47, v47, v131, vcc_lo
        v_permlanex16_b32 v3, v6, s24, s25
        v_max_num_f32 v6, v3, v6
        v_max_num_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v130, v130, v6
        v_cmp_eq_u32 vcc_lo, 8, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v4, vcc_lo
        v_cndmask_b32 v129, v129, v6, vcc_lo
        // gate 9: the highest corrected score that is left, of equal ones the lowest expert
        v_max_num_f32 v2, v32, v33
        v_max_num_f32 v2, v2, v34
        v_max_num_f32 v2, v2, v35
        v_max_num_f32 v2, v2, v36
        v_max_num_f32 v2, v2, v37
        v_max_num_f32 v2, v2, v38
        v_max_num_f32 v2, v2, v39
        v_max_num_f32 v2, v2, v40
        v_max_num_f32 v2, v2, v41
        v_max_num_f32 v2, v2, v42
        v_max_num_f32 v2, v2, v43
        v_max_num_f32 v2, v2, v44
        v_max_num_f32 v2, v2, v45
        v_max_num_f32 v2, v2, v46
        v_max_num_f32 v2, v2, v47
        v_permlanex16_b32 v3, v2, s24, s25
        v_max_num_f32 v2, v3, v2
        v_max_num_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v4, -1
        v_cmp_eq_f32 vcc_lo, v2, v47
        v_mov_b32 v5, 480
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v46
        v_mov_b32 v5, 448
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v45
        v_mov_b32 v5, 416
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v44
        v_mov_b32 v5, 384
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v43
        v_mov_b32 v5, 352
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v42
        v_mov_b32 v5, 320
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v41
        v_mov_b32 v5, 288
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v40
        v_mov_b32 v5, 256
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v39
        v_mov_b32 v5, 224
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v38
        v_mov_b32 v5, 192
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v37
        v_mov_b32 v5, 160
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v36
        v_mov_b32 v5, 128
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v35
        v_mov_b32 v5, 96
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v34
        v_mov_b32 v5, 64
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v33
        v_mov_b32 v5, 32
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_cmp_eq_f32 vcc_lo, v2, v32
        v_mov_b32 v5, 0
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_or_b32 v4, v4, v0
        v_permlanex16_b32 v3, v4, s24, s25
        v_min_u32 v4, v3, v4
        v_min_u32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32_dpp v4, v4, v4 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v6, 0
        v_or_b32 v5, 0, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v16, vcc_lo
        v_cndmask_b32 v32, v32, v131, vcc_lo
        v_or_b32 v5, 32, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v17, vcc_lo
        v_cndmask_b32 v33, v33, v131, vcc_lo
        v_or_b32 v5, 64, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v18, vcc_lo
        v_cndmask_b32 v34, v34, v131, vcc_lo
        v_or_b32 v5, 96, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v19, vcc_lo
        v_cndmask_b32 v35, v35, v131, vcc_lo
        v_or_b32 v5, 128, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v20, vcc_lo
        v_cndmask_b32 v36, v36, v131, vcc_lo
        v_or_b32 v5, 160, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v21, vcc_lo
        v_cndmask_b32 v37, v37, v131, vcc_lo
        v_or_b32 v5, 192, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v22, vcc_lo
        v_cndmask_b32 v38, v38, v131, vcc_lo
        v_or_b32 v5, 224, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v23, vcc_lo
        v_cndmask_b32 v39, v39, v131, vcc_lo
        v_or_b32 v5, 256, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v24, vcc_lo
        v_cndmask_b32 v40, v40, v131, vcc_lo
        v_or_b32 v5, 288, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v25, vcc_lo
        v_cndmask_b32 v41, v41, v131, vcc_lo
        v_or_b32 v5, 320, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v26, vcc_lo
        v_cndmask_b32 v42, v42, v131, vcc_lo
        v_or_b32 v5, 352, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v27, vcc_lo
        v_cndmask_b32 v43, v43, v131, vcc_lo
        v_or_b32 v5, 384, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v28, vcc_lo
        v_cndmask_b32 v44, v44, v131, vcc_lo
        v_or_b32 v5, 416, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v29, vcc_lo
        v_cndmask_b32 v45, v45, v131, vcc_lo
        v_or_b32 v5, 448, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v30, vcc_lo
        v_cndmask_b32 v46, v46, v131, vcc_lo
        v_or_b32 v5, 480, v0
        v_cmp_eq_u32 vcc_lo, v4, v5
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v31, vcc_lo
        v_cndmask_b32 v47, v47, v131, vcc_lo
        v_permlanex16_b32 v3, v6, s24, s25
        v_max_num_f32 v6, v3, v6
        v_max_num_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v130, v130, v6
        v_cmp_eq_u32 vcc_lo, 9, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v4, vcc_lo
        v_cndmask_b32 v129, v129, v6, vcc_lo
        // p * scale / max(mass, 2^-14)
        s_mov_b32 exec_lo, 0x3ff
        v_max_num_f32 v130, 0x38800000, v130
        v_mul_f32 v129, s20, v129
        v_div_scale_f32 v4, null, v130, v130, v129
        v_rcp_f32 v5, v4
        v_xor_b32 v4, 0x80000000, v4
        v_fma_f32 v6, v4, v5, 1.0
        v_fmac_f32 v5, v6, v5
        v_div_scale_f32 v6, vcc_lo, v129, v130, v129
        v_mul_f32 v7, v6, v5
        v_fma_f32 v8, v4, v7, v6
        v_fmac_f32 v7, v8, v5
        v_fmac_f32 v6, v4, v7
        s_wait_alu 0xfffd
        v_div_fmas_f32 v4, v6, v5, v7
        v_div_fixup_f32 v2, v4, v130, v129
        global_store_dword v1, v2, s[14:15]
        v_and_b32 v128, 511, v128
        global_store_dword v1, v128, s[22:23]
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Ldone
        v_lshlrev_b32 v3, 5, v128
        v_lshlrev_b32 v1, 4, v0
        global_load_dwordx4 v[8:11], v3, s[8:9]
        global_load_dwordx4 v[12:15], v3, s[8:9] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        global_store_dwordx2 v1, v[8:9], s[10:11]
        global_store_dwordx2 v1, v[10:11], s[10:11] offset:160
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Ldone
        global_store_dwordx2 v1, v[12:13], s[12:13]
        global_store_dwordx2 v1, v[14:15], s[12:13] offset:160
.Ldone:
        s_endpgm
