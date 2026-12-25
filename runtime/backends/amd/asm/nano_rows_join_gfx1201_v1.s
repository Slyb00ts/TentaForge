// =============================================================================
// File: nano_rows_join_gfx1201_v1.s
// Description: The normalized sum of two cards' parts of a token's experts, eight rows a wave.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_rows_join_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[14:15], s[0:1], 0x20
        s_load_dword s16, s[0:1], 0x28
        v_and_b32 v0, 31, v0
        s_lshl_b32 s43, ttmp9, 3
        v_lshrrev_b32 v5, 2, v0
        s_wait_kmcnt 0x0
        v_or_b32 v5, s43, v5
        v_cmpx_gt_u32 s16, v5
        v_and_b32 v3, 3, v0
        v_lshlrev_b32 v3, 4, v3
        v_mul_u32_u24 v2, 3072, v5
        v_add_nc_u32 v2, v2, v3
        v_lshlrev_b32 v4, 2, v5
        v_mov_b32 v14, 0
        s_mov_b64 s[12:13], s[10:11]
        s_mov_b64 s[48:49], s[8:9]
        global_load_dwordx4 v[80:83], v2, s[4:5] offset:0
        global_load_dwordx4 v[84:87], v2, s[6:7] offset:0
        global_load_dwordx4 v[88:91], v2, s[4:5] offset:64
        global_load_dwordx4 v[92:95], v2, s[6:7] offset:64
        global_load_dwordx4 v[96:99], v2, s[4:5] offset:128
        global_load_dwordx4 v[100:103], v2, s[6:7] offset:128
        global_load_dwordx4 v[104:107], v2, s[4:5] offset:192
        global_load_dwordx4 v[108:111], v2, s[6:7] offset:192
        global_load_dwordx4 v[112:115], v2, s[4:5] offset:256
        global_load_dwordx4 v[116:119], v2, s[6:7] offset:256
        global_load_dwordx4 v[120:123], v2, s[4:5] offset:320
        global_load_dwordx4 v[124:127], v2, s[6:7] offset:320
        global_load_dwordx4 v[128:131], v2, s[4:5] offset:384
        global_load_dwordx4 v[132:135], v2, s[6:7] offset:384
        global_load_dwordx4 v[136:139], v2, s[4:5] offset:448
        global_load_dwordx4 v[140:143], v2, s[6:7] offset:448
        s_mov_b32 s47, 6
.Lwalk:
        s_wait_loadcnt 0xe
        v_add_f32 v48, v80, v84
        v_add_f32 v49, v81, v85
        v_add_f32 v50, v82, v86
        v_add_f32 v51, v83, v87
        global_store_dwordx4 v2, v[48:51], s[8:9] offset:0
        v_mul_f32 v48, v48, v48
        v_mul_f32 v49, v49, v49
        v_mul_f32 v50, v50, v50
        v_mul_f32 v51, v51, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        global_load_dwordx4 v[80:83], v2, s[4:5] offset:512
        global_load_dwordx4 v[84:87], v2, s[6:7] offset:512
        s_wait_loadcnt 0xe
        v_add_f32 v48, v88, v92
        v_add_f32 v49, v89, v93
        v_add_f32 v50, v90, v94
        v_add_f32 v51, v91, v95
        global_store_dwordx4 v2, v[48:51], s[8:9] offset:64
        v_mul_f32 v48, v48, v48
        v_mul_f32 v49, v49, v49
        v_mul_f32 v50, v50, v50
        v_mul_f32 v51, v51, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        global_load_dwordx4 v[88:91], v2, s[4:5] offset:576
        global_load_dwordx4 v[92:95], v2, s[6:7] offset:576
        s_wait_loadcnt 0xe
        v_add_f32 v48, v96, v100
        v_add_f32 v49, v97, v101
        v_add_f32 v50, v98, v102
        v_add_f32 v51, v99, v103
        global_store_dwordx4 v2, v[48:51], s[8:9] offset:128
        v_mul_f32 v48, v48, v48
        v_mul_f32 v49, v49, v49
        v_mul_f32 v50, v50, v50
        v_mul_f32 v51, v51, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        global_load_dwordx4 v[96:99], v2, s[4:5] offset:640
        global_load_dwordx4 v[100:103], v2, s[6:7] offset:640
        s_wait_loadcnt 0xe
        v_add_f32 v48, v104, v108
        v_add_f32 v49, v105, v109
        v_add_f32 v50, v106, v110
        v_add_f32 v51, v107, v111
        global_store_dwordx4 v2, v[48:51], s[8:9] offset:192
        v_mul_f32 v48, v48, v48
        v_mul_f32 v49, v49, v49
        v_mul_f32 v50, v50, v50
        v_mul_f32 v51, v51, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        global_load_dwordx4 v[104:107], v2, s[4:5] offset:704
        global_load_dwordx4 v[108:111], v2, s[6:7] offset:704
        s_wait_loadcnt 0xe
        v_add_f32 v48, v112, v116
        v_add_f32 v49, v113, v117
        v_add_f32 v50, v114, v118
        v_add_f32 v51, v115, v119
        global_store_dwordx4 v2, v[48:51], s[8:9] offset:256
        v_mul_f32 v48, v48, v48
        v_mul_f32 v49, v49, v49
        v_mul_f32 v50, v50, v50
        v_mul_f32 v51, v51, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        global_load_dwordx4 v[112:115], v2, s[4:5] offset:768
        global_load_dwordx4 v[116:119], v2, s[6:7] offset:768
        s_wait_loadcnt 0xe
        v_add_f32 v48, v120, v124
        v_add_f32 v49, v121, v125
        v_add_f32 v50, v122, v126
        v_add_f32 v51, v123, v127
        global_store_dwordx4 v2, v[48:51], s[8:9] offset:320
        v_mul_f32 v48, v48, v48
        v_mul_f32 v49, v49, v49
        v_mul_f32 v50, v50, v50
        v_mul_f32 v51, v51, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        global_load_dwordx4 v[120:123], v2, s[4:5] offset:832
        global_load_dwordx4 v[124:127], v2, s[6:7] offset:832
        s_wait_loadcnt 0xe
        v_add_f32 v48, v128, v132
        v_add_f32 v49, v129, v133
        v_add_f32 v50, v130, v134
        v_add_f32 v51, v131, v135
        global_store_dwordx4 v2, v[48:51], s[8:9] offset:384
        v_mul_f32 v48, v48, v48
        v_mul_f32 v49, v49, v49
        v_mul_f32 v50, v50, v50
        v_mul_f32 v51, v51, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        global_load_dwordx4 v[128:131], v2, s[4:5] offset:896
        global_load_dwordx4 v[132:135], v2, s[6:7] offset:896
        s_wait_loadcnt 0xe
        v_add_f32 v48, v136, v140
        v_add_f32 v49, v137, v141
        v_add_f32 v50, v138, v142
        v_add_f32 v51, v139, v143
        global_store_dwordx4 v2, v[48:51], s[8:9] offset:448
        v_mul_f32 v48, v48, v48
        v_mul_f32 v49, v49, v49
        v_mul_f32 v50, v50, v50
        v_mul_f32 v51, v51, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        global_load_dwordx4 v[136:139], v2, s[4:5] offset:960
        global_load_dwordx4 v[140:143], v2, s[6:7] offset:960
        s_add_u32 s4, s4, 512
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 512
        s_addc_u32 s7, s7, 0
        s_add_u32 s8, s8, 512
        s_addc_u32 s9, s9, 0
        s_sub_u32 s47, s47, 1
        s_cmp_lg_u32 s47, 0
        s_cbranch_scc1 .Lwalk
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32_dpp v14, v14 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
        s_mov_b32 s46, exec_lo
        v_cmpx_class_f32 v14, 0x207
        v_mov_b32 v7, 1
        global_store_dword v4, v7, s[14:15]
        s_mov_b32 exec_lo, s46
        v_mov_b32 v6, 0x44400000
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
        global_load_dwordx4 v[96:99], v3, s[12:13] offset:0
        global_load_dwordx4 v[84:87], v2, s[48:49] offset:64
        global_load_dwordx4 v[100:103], v3, s[12:13] offset:64
        global_load_dwordx4 v[88:91], v2, s[48:49] offset:128
        global_load_dwordx4 v[104:107], v3, s[12:13] offset:128
        global_load_dwordx4 v[92:95], v2, s[48:49] offset:192
        global_load_dwordx4 v[108:111], v3, s[12:13] offset:192
        global_load_dwordx4 v[112:115], v2, s[48:49] offset:256
        global_load_dwordx4 v[128:131], v3, s[12:13] offset:256
        global_load_dwordx4 v[116:119], v2, s[48:49] offset:320
        global_load_dwordx4 v[132:135], v3, s[12:13] offset:320
        global_load_dwordx4 v[120:123], v2, s[48:49] offset:384
        global_load_dwordx4 v[136:139], v3, s[12:13] offset:384
        global_load_dwordx4 v[124:127], v2, s[48:49] offset:448
        global_load_dwordx4 v[140:143], v3, s[12:13] offset:448
        global_load_dwordx4 v[144:147], v2, s[48:49] offset:512
        global_load_dwordx4 v[160:163], v3, s[12:13] offset:512
        global_load_dwordx4 v[148:151], v2, s[48:49] offset:576
        global_load_dwordx4 v[164:167], v3, s[12:13] offset:576
        global_load_dwordx4 v[152:155], v2, s[48:49] offset:640
        global_load_dwordx4 v[168:171], v3, s[12:13] offset:640
        global_load_dwordx4 v[156:159], v2, s[48:49] offset:704
        global_load_dwordx4 v[172:175], v3, s[12:13] offset:704
        global_load_dwordx4 v[176:179], v2, s[48:49] offset:768
        global_load_dwordx4 v[192:195], v3, s[12:13] offset:768
        global_load_dwordx4 v[180:183], v2, s[48:49] offset:832
        global_load_dwordx4 v[196:199], v3, s[12:13] offset:832
        global_load_dwordx4 v[184:187], v2, s[48:49] offset:896
        global_load_dwordx4 v[200:203], v3, s[12:13] offset:896
        global_load_dwordx4 v[188:191], v2, s[48:49] offset:960
        global_load_dwordx4 v[204:207], v3, s[12:13] offset:960
        s_mov_b32 s47, 3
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
        global_load_dwordx4 v[96:99], v3, s[12:13] offset:1024
        global_load_dwordx4 v[84:87], v2, s[48:49] offset:1088
        global_load_dwordx4 v[100:103], v3, s[12:13] offset:1088
        global_load_dwordx4 v[88:91], v2, s[48:49] offset:1152
        global_load_dwordx4 v[104:107], v3, s[12:13] offset:1152
        global_load_dwordx4 v[92:95], v2, s[48:49] offset:1216
        global_load_dwordx4 v[108:111], v3, s[12:13] offset:1216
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
        global_load_dwordx4 v[128:131], v3, s[12:13] offset:1280
        global_load_dwordx4 v[116:119], v2, s[48:49] offset:1344
        global_load_dwordx4 v[132:135], v3, s[12:13] offset:1344
        global_load_dwordx4 v[120:123], v2, s[48:49] offset:1408
        global_load_dwordx4 v[136:139], v3, s[12:13] offset:1408
        global_load_dwordx4 v[124:127], v2, s[48:49] offset:1472
        global_load_dwordx4 v[140:143], v3, s[12:13] offset:1472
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
        global_load_dwordx4 v[160:163], v3, s[12:13] offset:1536
        global_load_dwordx4 v[148:151], v2, s[48:49] offset:1600
        global_load_dwordx4 v[164:167], v3, s[12:13] offset:1600
        global_load_dwordx4 v[152:155], v2, s[48:49] offset:1664
        global_load_dwordx4 v[168:171], v3, s[12:13] offset:1664
        global_load_dwordx4 v[156:159], v2, s[48:49] offset:1728
        global_load_dwordx4 v[172:175], v3, s[12:13] offset:1728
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
        global_load_dwordx4 v[192:195], v3, s[12:13] offset:1792
        global_load_dwordx4 v[180:183], v2, s[48:49] offset:1856
        global_load_dwordx4 v[196:199], v3, s[12:13] offset:1856
        global_load_dwordx4 v[184:187], v2, s[48:49] offset:1920
        global_load_dwordx4 v[200:203], v3, s[12:13] offset:1920
        global_load_dwordx4 v[188:191], v2, s[48:49] offset:1984
        global_load_dwordx4 v[204:207], v3, s[12:13] offset:1984
        s_add_u32 s48, s48, 1024
        s_addc_u32 s49, s49, 0
        s_add_u32 s12, s12, 1024
        s_addc_u32 s13, s13, 0
        s_sub_u32 s47, s47, 1
        s_cmp_lg_u32 s47, 0
        s_cbranch_scc1 .Lnorm
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
