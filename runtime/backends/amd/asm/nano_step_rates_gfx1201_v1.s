// =============================================================================
// File: nano_step_rates_gfx1201_v1.s
// Description: The exponents of four Nano recurrent heads from one residual row, in binary64.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_step_rates_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dword s18, s[0:1], 0x30
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s16, ttmp9, s15
        s_cmp_eq_u32 s14, 1
        s_cselect_b32 s16, ttmp9, s16
        s_mul_i32 s17, s16, s14
        s_sub_u32 s17, ttmp9, s17
        s_mul_i32 s46, s16, 12288
        s_add_u32 s4, s4, s46
        s_addc_u32 s5, s5, 0
        s_mul_i32 s18, s16, s18
        s_lshl_b32 s14, s17, 2
        v_lshrrev_b32 v1, 3, v0
        v_or_b32 v1, s14, v1
        v_lshlrev_b32 v3, 2, v1
        v_and_b32 v0, 7, v0
        v_lshlrev_b32 v0, 2, v0
        v_mul_u32_u24 v1, 12288, v1
        v_add_nc_u32 v1, v1, v0
        v_mov_b32 v62, 0
        v_mov_b32 v63, 0
        global_load_dword v64, v3, s[8:9]
        global_load_dword v65, v3, s[10:11]
        v_add_nc_u32 v3, s18, v3
        global_load_dword v66, v0, s[4:5] offset:0
        global_load_dword v82, v1, s[6:7] offset:0
        global_load_dword v67, v0, s[4:5] offset:32
        global_load_dword v83, v1, s[6:7] offset:32
        global_load_dword v68, v0, s[4:5] offset:64
        global_load_dword v84, v1, s[6:7] offset:64
        global_load_dword v69, v0, s[4:5] offset:96
        global_load_dword v85, v1, s[6:7] offset:96
        global_load_dword v70, v0, s[4:5] offset:128
        global_load_dword v86, v1, s[6:7] offset:128
        global_load_dword v71, v0, s[4:5] offset:160
        global_load_dword v87, v1, s[6:7] offset:160
        global_load_dword v72, v0, s[4:5] offset:192
        global_load_dword v88, v1, s[6:7] offset:192
        global_load_dword v73, v0, s[4:5] offset:224
        global_load_dword v89, v1, s[6:7] offset:224
        global_load_dword v74, v0, s[4:5] offset:256
        global_load_dword v90, v1, s[6:7] offset:256
        global_load_dword v75, v0, s[4:5] offset:288
        global_load_dword v91, v1, s[6:7] offset:288
        global_load_dword v76, v0, s[4:5] offset:320
        global_load_dword v92, v1, s[6:7] offset:320
        global_load_dword v77, v0, s[4:5] offset:352
        global_load_dword v93, v1, s[6:7] offset:352
        global_load_dword v78, v0, s[4:5] offset:384
        global_load_dword v94, v1, s[6:7] offset:384
        global_load_dword v79, v0, s[4:5] offset:416
        global_load_dword v95, v1, s[6:7] offset:416
        global_load_dword v80, v0, s[4:5] offset:448
        global_load_dword v96, v1, s[6:7] offset:448
        global_load_dword v81, v0, s[4:5] offset:480
        global_load_dword v97, v1, s[6:7] offset:480
        global_load_dword v98, v0, s[4:5] offset:512
        global_load_dword v114, v1, s[6:7] offset:512
        global_load_dword v99, v0, s[4:5] offset:544
        global_load_dword v115, v1, s[6:7] offset:544
        global_load_dword v100, v0, s[4:5] offset:576
        global_load_dword v116, v1, s[6:7] offset:576
        global_load_dword v101, v0, s[4:5] offset:608
        global_load_dword v117, v1, s[6:7] offset:608
        global_load_dword v102, v0, s[4:5] offset:640
        global_load_dword v118, v1, s[6:7] offset:640
        global_load_dword v103, v0, s[4:5] offset:672
        global_load_dword v119, v1, s[6:7] offset:672
        global_load_dword v104, v0, s[4:5] offset:704
        global_load_dword v120, v1, s[6:7] offset:704
        global_load_dword v105, v0, s[4:5] offset:736
        global_load_dword v121, v1, s[6:7] offset:736
        global_load_dword v106, v0, s[4:5] offset:768
        global_load_dword v122, v1, s[6:7] offset:768
        global_load_dword v107, v0, s[4:5] offset:800
        global_load_dword v123, v1, s[6:7] offset:800
        global_load_dword v108, v0, s[4:5] offset:832
        global_load_dword v124, v1, s[6:7] offset:832
        global_load_dword v109, v0, s[4:5] offset:864
        global_load_dword v125, v1, s[6:7] offset:864
        global_load_dword v110, v0, s[4:5] offset:896
        global_load_dword v126, v1, s[6:7] offset:896
        global_load_dword v111, v0, s[4:5] offset:928
        global_load_dword v127, v1, s[6:7] offset:928
        global_load_dword v112, v0, s[4:5] offset:960
        global_load_dword v128, v1, s[6:7] offset:960
        global_load_dword v113, v0, s[4:5] offset:992
        global_load_dword v129, v1, s[6:7] offset:992
        s_mov_b32 s15, 12
.Lturn:
        s_wait_loadcnt 0x20
        v_cvt_f64_f32 v[4:5], v66
        v_cvt_f64_f32 v[6:7], v82
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v67
        v_cvt_f64_f32 v[6:7], v83
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v68
        v_cvt_f64_f32 v[6:7], v84
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v69
        v_cvt_f64_f32 v[6:7], v85
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v70
        v_cvt_f64_f32 v[6:7], v86
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v71
        v_cvt_f64_f32 v[6:7], v87
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v72
        v_cvt_f64_f32 v[6:7], v88
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v73
        v_cvt_f64_f32 v[6:7], v89
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v74
        v_cvt_f64_f32 v[6:7], v90
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v75
        v_cvt_f64_f32 v[6:7], v91
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v76
        v_cvt_f64_f32 v[6:7], v92
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v77
        v_cvt_f64_f32 v[6:7], v93
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v78
        v_cvt_f64_f32 v[6:7], v94
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v79
        v_cvt_f64_f32 v[6:7], v95
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v80
        v_cvt_f64_f32 v[6:7], v96
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v81
        v_cvt_f64_f32 v[6:7], v97
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        global_load_dword v66, v0, s[4:5] offset:1024
        global_load_dword v82, v1, s[6:7] offset:1024
        global_load_dword v67, v0, s[4:5] offset:1056
        global_load_dword v83, v1, s[6:7] offset:1056
        global_load_dword v68, v0, s[4:5] offset:1088
        global_load_dword v84, v1, s[6:7] offset:1088
        global_load_dword v69, v0, s[4:5] offset:1120
        global_load_dword v85, v1, s[6:7] offset:1120
        global_load_dword v70, v0, s[4:5] offset:1152
        global_load_dword v86, v1, s[6:7] offset:1152
        global_load_dword v71, v0, s[4:5] offset:1184
        global_load_dword v87, v1, s[6:7] offset:1184
        global_load_dword v72, v0, s[4:5] offset:1216
        global_load_dword v88, v1, s[6:7] offset:1216
        global_load_dword v73, v0, s[4:5] offset:1248
        global_load_dword v89, v1, s[6:7] offset:1248
        global_load_dword v74, v0, s[4:5] offset:1280
        global_load_dword v90, v1, s[6:7] offset:1280
        global_load_dword v75, v0, s[4:5] offset:1312
        global_load_dword v91, v1, s[6:7] offset:1312
        global_load_dword v76, v0, s[4:5] offset:1344
        global_load_dword v92, v1, s[6:7] offset:1344
        global_load_dword v77, v0, s[4:5] offset:1376
        global_load_dword v93, v1, s[6:7] offset:1376
        global_load_dword v78, v0, s[4:5] offset:1408
        global_load_dword v94, v1, s[6:7] offset:1408
        global_load_dword v79, v0, s[4:5] offset:1440
        global_load_dword v95, v1, s[6:7] offset:1440
        global_load_dword v80, v0, s[4:5] offset:1472
        global_load_dword v96, v1, s[6:7] offset:1472
        global_load_dword v81, v0, s[4:5] offset:1504
        global_load_dword v97, v1, s[6:7] offset:1504
        s_wait_loadcnt 0x20
        v_cvt_f64_f32 v[4:5], v98
        v_cvt_f64_f32 v[6:7], v114
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v99
        v_cvt_f64_f32 v[6:7], v115
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v100
        v_cvt_f64_f32 v[6:7], v116
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v101
        v_cvt_f64_f32 v[6:7], v117
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v102
        v_cvt_f64_f32 v[6:7], v118
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v103
        v_cvt_f64_f32 v[6:7], v119
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v104
        v_cvt_f64_f32 v[6:7], v120
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v105
        v_cvt_f64_f32 v[6:7], v121
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v106
        v_cvt_f64_f32 v[6:7], v122
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v107
        v_cvt_f64_f32 v[6:7], v123
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v108
        v_cvt_f64_f32 v[6:7], v124
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v109
        v_cvt_f64_f32 v[6:7], v125
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v110
        v_cvt_f64_f32 v[6:7], v126
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v111
        v_cvt_f64_f32 v[6:7], v127
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v112
        v_cvt_f64_f32 v[6:7], v128
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        v_cvt_f64_f32 v[4:5], v113
        v_cvt_f64_f32 v[6:7], v129
        v_fma_f64 v[62:63], v[4:5], v[6:7], v[62:63]
        global_load_dword v98, v0, s[4:5] offset:1536
        global_load_dword v114, v1, s[6:7] offset:1536
        global_load_dword v99, v0, s[4:5] offset:1568
        global_load_dword v115, v1, s[6:7] offset:1568
        global_load_dword v100, v0, s[4:5] offset:1600
        global_load_dword v116, v1, s[6:7] offset:1600
        global_load_dword v101, v0, s[4:5] offset:1632
        global_load_dword v117, v1, s[6:7] offset:1632
        global_load_dword v102, v0, s[4:5] offset:1664
        global_load_dword v118, v1, s[6:7] offset:1664
        global_load_dword v103, v0, s[4:5] offset:1696
        global_load_dword v119, v1, s[6:7] offset:1696
        global_load_dword v104, v0, s[4:5] offset:1728
        global_load_dword v120, v1, s[6:7] offset:1728
        global_load_dword v105, v0, s[4:5] offset:1760
        global_load_dword v121, v1, s[6:7] offset:1760
        global_load_dword v106, v0, s[4:5] offset:1792
        global_load_dword v122, v1, s[6:7] offset:1792
        global_load_dword v107, v0, s[4:5] offset:1824
        global_load_dword v123, v1, s[6:7] offset:1824
        global_load_dword v108, v0, s[4:5] offset:1856
        global_load_dword v124, v1, s[6:7] offset:1856
        global_load_dword v109, v0, s[4:5] offset:1888
        global_load_dword v125, v1, s[6:7] offset:1888
        global_load_dword v110, v0, s[4:5] offset:1920
        global_load_dword v126, v1, s[6:7] offset:1920
        global_load_dword v111, v0, s[4:5] offset:1952
        global_load_dword v127, v1, s[6:7] offset:1952
        global_load_dword v112, v0, s[4:5] offset:1984
        global_load_dword v128, v1, s[6:7] offset:1984
        global_load_dword v113, v0, s[4:5] offset:2016
        global_load_dword v129, v1, s[6:7] offset:2016
        v_add_nc_u32 v0, 1024, v0
        v_add_nc_u32 v1, 1024, v1
        s_wait_alu 0xfffe
        s_sub_u32 s15, s15, 1
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s15, 0
        s_cbranch_scc1 .Lturn
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the chains of a head in order
        v_mov_b32_dpp v4, v62 dpp8:[0,0,0,0,0,0,0,0]
        v_mov_b32_dpp v5, v63 dpp8:[0,0,0,0,0,0,0,0]
        v_mov_b32_dpp v6, v62 dpp8:[1,1,1,1,1,1,1,1]
        v_mov_b32_dpp v7, v63 dpp8:[1,1,1,1,1,1,1,1]
        v_add_f64 v[4:5], v[4:5], v[6:7]
        v_mov_b32_dpp v6, v62 dpp8:[2,2,2,2,2,2,2,2]
        v_mov_b32_dpp v7, v63 dpp8:[2,2,2,2,2,2,2,2]
        v_add_f64 v[4:5], v[4:5], v[6:7]
        v_mov_b32_dpp v6, v62 dpp8:[3,3,3,3,3,3,3,3]
        v_mov_b32_dpp v7, v63 dpp8:[3,3,3,3,3,3,3,3]
        v_add_f64 v[4:5], v[4:5], v[6:7]
        v_mov_b32_dpp v6, v62 dpp8:[4,4,4,4,4,4,4,4]
        v_mov_b32_dpp v7, v63 dpp8:[4,4,4,4,4,4,4,4]
        v_add_f64 v[4:5], v[4:5], v[6:7]
        v_mov_b32_dpp v6, v62 dpp8:[5,5,5,5,5,5,5,5]
        v_mov_b32_dpp v7, v63 dpp8:[5,5,5,5,5,5,5,5]
        v_add_f64 v[4:5], v[4:5], v[6:7]
        v_mov_b32_dpp v6, v62 dpp8:[6,6,6,6,6,6,6,6]
        v_mov_b32_dpp v7, v63 dpp8:[6,6,6,6,6,6,6,6]
        v_add_f64 v[4:5], v[4:5], v[6:7]
        v_mov_b32_dpp v6, v62 dpp8:[7,7,7,7,7,7,7,7]
        v_mov_b32_dpp v7, v63 dpp8:[7,7,7,7,7,7,7,7]
        v_add_f64 v[4:5], v[4:5], v[6:7]
        v_cvt_f64_f32 v[6:7], v64
        v_add_f64 v[4:5], v[4:5], v[6:7]
        // softplus: y = tenta_exp(x)
        v_mov_b32 v8, v4
        v_mov_b32 v9, v5
        // tenta-exp: the masks of NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s34, v[8:9], v[8:9]
        s_mov_b32 s40, 0xfefa39ef
        s_mov_b32 s41, 0x40862e42
        v_cmp_lt_f64_e64 s35, s[40:41], v[8:9]
        s_mov_b32 s42, 0xd52d3052
        s_mov_b32 s43, 0xc0874910
        v_cmp_gt_f64_e64 s36, s[42:43], v[8:9]
        // k = floor(x * INV_LN2 + 0.5)
        s_mov_b32 s44, 0x652b82fe
        s_mov_b32 s45, 0x3ff71547
        v_mul_f64 v[12:13], s[44:45], v[8:9]
        v_add_f64 v[12:13], 0.5, v[12:13]
        v_floor_f64 v[12:13], v[12:13]
        v_cvt_i32_f64 v14, v[12:13]
        // r = (x - k * LN2_HI) - k * LN2_LO
        s_mov_b32 s46, 0xfee00000
        s_mov_b32 s47, 0x3fe62e42
        v_mul_f64 v[16:17], s[46:47], v[12:13]
        v_add_f64 v[16:17], v[8:9], -v[16:17]
        s_mov_b32 s48, 0x35793c76
        s_mov_b32 s49, 0x3dea39ef
        v_mul_f64 v[18:19], s[48:49], v[12:13]
        v_add_f64 v[16:17], v[16:17], -v[18:19]
        // Horner from c13 down
        v_mov_b32 v10, 0x13a86d09
        v_mov_b32 v11, 0x3de61246
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s50, 0xeff8d898
        s_mov_b32 s51, 0x3e21eed8
        v_add_f64 v[10:11], s[50:51], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s52, 0x67f544e4
        s_mov_b32 s53, 0x3e5ae645
        v_add_f64 v[10:11], s[52:53], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s54, 0xb7789f5c
        s_mov_b32 s55, 0x3e927e4f
        v_add_f64 v[10:11], s[54:55], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s56, 0xa556c734
        s_mov_b32 s57, 0x3ec71de3
        v_add_f64 v[10:11], s[56:57], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s58, 0x1a01a01a
        s_mov_b32 s59, 0x3efa01a0
        v_add_f64 v[10:11], s[58:59], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s60, 0x1a01a01a
        s_mov_b32 s61, 0x3f2a01a0
        v_add_f64 v[10:11], s[60:61], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s62, 0x16c16c17
        s_mov_b32 s63, 0x3f56c16c
        v_add_f64 v[10:11], s[62:63], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s64, 0x11111111
        s_mov_b32 s65, 0x3f811111
        v_add_f64 v[10:11], s[64:65], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s66, 0x55555555
        s_mov_b32 s67, 0x3fa55555
        v_add_f64 v[10:11], s[66:67], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0x3fc55555
        v_add_f64 v[10:11], s[68:69], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s70, 0x00000000
        s_mov_b32 s71, 0x3fe00000
        v_add_f64 v[10:11], s[70:71], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s40, 0x00000000
        s_mov_b32 s41, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[40:41], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s42, 0x00000000
        s_mov_b32 s43, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[42:43], v[10:11]
        // the scaling: a and b, then p = (p * 2^a) * 2^b
        v_mov_b32 v20, v14
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0x3ff
        v_add_nc_u32 v23, 0xfffffc01, v14
        v_cmp_lt_i32 vcc_lo, 0x3ff, v14
        v_cndmask_b32 v20, v20, v22, vcc_lo
        v_cndmask_b32 v21, v21, v23, vcc_lo
        v_mov_b32 v22, 0xfffffc18
        v_add_nc_u32 v23, 0x3e8, v14
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v23, vcc_lo
        v_cndmask_b32 v21, v21, v22, vcc_lo
        v_add_nc_u32 v20, 0x3ff, v20
        v_lshlrev_b32 v25, 20, v20
        v_mov_b32 v24, 0
        v_add_nc_u32 v21, 0x3ff, v21
        v_lshlrev_b32 v27, 20, v21
        v_mov_b32 v26, 0
        v_mul_f64 v[10:11], v[10:11], v[24:25]
        v_mul_f64 v[10:11], v[10:11], v[26:27]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v10, v10, 0, s36
        v_cndmask_b32_e64 v11, v11, 0, s36
        v_cndmask_b32_e64 v10, v10, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v11, v11, v22, s35
        v_cndmask_b32_e64 v10, v10, v8, s34
        v_cndmask_b32_e64 v11, v11, v9, s34
        v_cmp_u_f64_e64 s30, v[4:5], v[4:5]
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0x40430000
        s_wait_alu 0xfffe
        v_cmp_le_f64_e64 s31, s[44:45], v[4:5]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0xc0440000
        s_wait_alu 0xfffe
        v_cmp_ge_f64_e64 s32, s[46:47], v[4:5]
        s_mov_b32 s48, 0x00000000
        s_mov_b32 s49, 0x3fb00000
        s_wait_alu 0xfffe
        v_cmp_gt_f64_e64 s33, s[48:49], v[10:11]
        // y < 0.0625: y * P(y)
        v_mov_b32 v28, 0x00000000
        v_mov_b32 v29, 0xbfb00000
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s50, 0x11111111
        s_mov_b32 s51, 0x3fb11111
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[50:51], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s52, 0x92492492
        s_mov_b32 s53, 0xbfb24924
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[52:53], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s54, 0x13b13b14
        s_mov_b32 s55, 0x3fb3b13b
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[54:55], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0xbfb55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[56:57], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s58, 0x745d1746
        s_mov_b32 s59, 0x3fb745d1
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[58:59], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s60, 0x9999999a
        s_mov_b32 s61, 0xbfb99999
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[60:61], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s62, 0x1c71c71c
        s_mov_b32 s63, 0x3fbc71c7
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[62:63], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s64, 0x00000000
        s_mov_b32 s65, 0xbfc00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[64:65], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s66, 0x92492492
        s_mov_b32 s67, 0x3fc24924
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[66:67], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0xbfc55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[68:69], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s70, 0x9999999a
        s_mov_b32 s71, 0x3fc99999
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[70:71], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s40, 0x00000000
        s_mov_b32 s41, 0xbfd00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[40:41], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s42, 0x55555555
        s_mov_b32 s43, 0x3fd55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[42:43], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0xbfe00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[44:45], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[46:47], v[28:29]
        v_mul_f64 v[28:29], v[10:11], v[28:29]
        // otherwise ln(u), u = 1 + y = m * 2^e with m in [sqrt(2)/2, sqrt(2))
        v_add_f64 v[30:31], 1.0, v[10:11]
        v_bfe_u32 v36, v31, 20, 11
        v_add_nc_u32 v36, 0xfffffc01, v36
        v_mov_b32 v32, v30
        v_and_b32 v33, 0x000fffff, v31
        v_or_b32 v33, 0x3ff00000, v33
        s_mov_b32 s48, 0x667f3bcd
        s_mov_b32 s49, 0x3ff6a09e
        s_wait_alu 0xfffe
        v_cmp_lt_f64_e32 vcc_lo, s[48:49], v[32:33]
        v_mul_f64 v[34:35], 0.5, v[32:33]
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v34, vcc_lo
        v_cndmask_b32 v33, v33, v35, vcc_lo
        v_add_nc_u32 v37, 1, v36
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[38:39], -1.0, v[32:33]
        v_add_f64 v[40:41], 1.0, v[32:33]
        v_div_scale_f64 v[50:51], null, v[40:41], v[40:41], v[38:39]
        v_rcp_f64 v[52:53], v[50:51]
        s_nop 3
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_div_scale_f64 v[56:57], vcc_lo, v[38:39], v[40:41], v[38:39]
        v_mul_f64 v[58:59], v[56:57], v[52:53]
        v_fma_f64 v[60:61], -v[50:51], v[58:59], v[56:57]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[60:61], v[60:61], v[52:53], v[58:59]
        v_div_fixup_f64 v[42:43], v[60:61], v[40:41], v[38:39]
        v_mul_f64 v[44:45], v[42:43], v[42:43]
        v_mov_b32 v46, 0x590b2164
        v_mov_b32 v47, 0x3fa642c8
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s50, 0x18618618
        s_mov_b32 s51, 0x3fa86186
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[50:51], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s52, 0xbca1af28
        s_mov_b32 s53, 0x3faaf286
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[52:53], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s54, 0x1e1e1e1e
        s_mov_b32 s55, 0x3fae1e1e
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[54:55], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s56, 0x11111111
        s_mov_b32 s57, 0x3fb11111
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[56:57], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s58, 0x13b13b14
        s_mov_b32 s59, 0x3fb3b13b
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[58:59], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s60, 0x745d1746
        s_mov_b32 s61, 0x3fb745d1
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[60:61], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s62, 0x1c71c71c
        s_mov_b32 s63, 0x3fbc71c7
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[62:63], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s64, 0x92492492
        s_mov_b32 s65, 0x3fc24924
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[64:65], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s66, 0x9999999a
        s_mov_b32 s67, 0x3fc99999
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[66:67], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0x3fd55555
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[68:69], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s70, 0x00000000
        s_mov_b32 s71, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[70:71], v[46:47]
        v_mul_f64 v[42:43], 2.0, v[42:43]
        v_mul_f64 v[30:31], v[42:43], v[46:47]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[48:49], v36
        s_mov_b32 s40, 0x35793c76
        s_mov_b32 s41, 0x3dea39ef
        s_wait_alu 0xfffe
        v_mul_f64 v[44:45], s[40:41], v[48:49]
        v_add_f64 v[30:31], v[44:45], v[30:31]
        s_mov_b32 s42, 0xfee00000
        s_mov_b32 s43, 0x3fe62e42
        s_wait_alu 0xfffe
        v_mul_f64 v[44:45], s[42:43], v[48:49]
        v_add_f64 v[6:7], v[44:45], v[30:31]
        // the series below 0.0625, e^x from -40 down, x from 38 up, NaN itself
        v_cndmask_b32_e64 v6, v6, v28, s33
        v_cndmask_b32_e64 v7, v7, v29, s33
        v_cndmask_b32_e64 v6, v6, v10, s32
        v_cndmask_b32_e64 v7, v7, v11, s32
        v_cndmask_b32_e64 v6, v6, v4, s31
        v_cndmask_b32_e64 v7, v7, v5, s31
        v_cndmask_b32_e64 v6, v6, v4, s30
        v_cndmask_b32_e64 v7, v7, v5, s30
        v_cvt_f64_f32 v[8:9], v65
        v_mul_f64 v[8:9], v[8:9], v[6:7]
        v_cvt_f32_f64 v2, v[8:9]
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v3, v2, s[12:13]
        s_endpgm
