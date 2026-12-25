// =============================================================================
// File: nano_coarse_list_gfx1201_v1.s
// Description: The 512 best of the rows that the coarse ranks name for a readout of the Nano head.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_coarse_list_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        v_and_b32 v0, 31, v0
        v_lshlrev_b32 v1, 3, v0
        s_mul_i32 s12, ttmp9, 16384
        s_mul_i32 s13, ttmp9, 2048
        s_wait_kmcnt 0x0
        s_add_u32 s4, s4, s12
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s13
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[8:9], v1, s[4:5] offset:0
        global_load_dwordx2 v[10:11], v1, s[4:5] offset:256
        global_load_dwordx2 v[12:13], v1, s[4:5] offset:512
        global_load_dwordx2 v[14:15], v1, s[4:5] offset:768
        global_load_dwordx2 v[16:17], v1, s[4:5] offset:1024
        global_load_dwordx2 v[18:19], v1, s[4:5] offset:1280
        global_load_dwordx2 v[20:21], v1, s[4:5] offset:1536
        global_load_dwordx2 v[22:23], v1, s[4:5] offset:1792
        global_load_dwordx2 v[24:25], v1, s[4:5] offset:2048
        global_load_dwordx2 v[26:27], v1, s[4:5] offset:2304
        global_load_dwordx2 v[28:29], v1, s[4:5] offset:2560
        global_load_dwordx2 v[30:31], v1, s[4:5] offset:2816
        global_load_dwordx2 v[32:33], v1, s[4:5] offset:3072
        global_load_dwordx2 v[34:35], v1, s[4:5] offset:3328
        global_load_dwordx2 v[36:37], v1, s[4:5] offset:3584
        global_load_dwordx2 v[38:39], v1, s[4:5] offset:3840
        global_load_dwordx2 v[40:41], v1, s[4:5] offset:4096
        global_load_dwordx2 v[42:43], v1, s[4:5] offset:4352
        global_load_dwordx2 v[44:45], v1, s[4:5] offset:4608
        global_load_dwordx2 v[46:47], v1, s[4:5] offset:4864
        global_load_dwordx2 v[48:49], v1, s[4:5] offset:5120
        global_load_dwordx2 v[50:51], v1, s[4:5] offset:5376
        global_load_dwordx2 v[52:53], v1, s[4:5] offset:5632
        global_load_dwordx2 v[54:55], v1, s[4:5] offset:5888
        global_load_dwordx2 v[56:57], v1, s[4:5] offset:6144
        global_load_dwordx2 v[58:59], v1, s[4:5] offset:6400
        global_load_dwordx2 v[60:61], v1, s[4:5] offset:6656
        global_load_dwordx2 v[62:63], v1, s[4:5] offset:6912
        global_load_dwordx2 v[64:65], v1, s[4:5] offset:7168
        global_load_dwordx2 v[66:67], v1, s[4:5] offset:7424
        global_load_dwordx2 v[68:69], v1, s[4:5] offset:7680
        global_load_dwordx2 v[70:71], v1, s[4:5] offset:7936
        global_load_dwordx2 v[72:73], v1, s[4:5] offset:8192
        global_load_dwordx2 v[74:75], v1, s[4:5] offset:8448
        global_load_dwordx2 v[76:77], v1, s[4:5] offset:8704
        global_load_dwordx2 v[78:79], v1, s[4:5] offset:8960
        global_load_dwordx2 v[80:81], v1, s[4:5] offset:9216
        global_load_dwordx2 v[82:83], v1, s[4:5] offset:9472
        global_load_dwordx2 v[84:85], v1, s[4:5] offset:9728
        global_load_dwordx2 v[86:87], v1, s[4:5] offset:9984
        global_load_dwordx2 v[88:89], v1, s[4:5] offset:10240
        global_load_dwordx2 v[90:91], v1, s[4:5] offset:10496
        global_load_dwordx2 v[92:93], v1, s[4:5] offset:10752
        global_load_dwordx2 v[94:95], v1, s[4:5] offset:11008
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:11264
        global_load_dwordx2 v[98:99], v1, s[4:5] offset:11520
        global_load_dwordx2 v[100:101], v1, s[4:5] offset:11776
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:12032
        global_load_dwordx2 v[104:105], v1, s[4:5] offset:12288
        global_load_dwordx2 v[106:107], v1, s[4:5] offset:12544
        global_load_dwordx2 v[108:109], v1, s[4:5] offset:12800
        global_load_dwordx2 v[110:111], v1, s[4:5] offset:13056
        global_load_dwordx2 v[112:113], v1, s[4:5] offset:13312
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:13568
        global_load_dwordx2 v[116:117], v1, s[4:5] offset:13824
        global_load_dwordx2 v[118:119], v1, s[4:5] offset:14080
        global_load_dwordx2 v[120:121], v1, s[4:5] offset:14336
        global_load_dwordx2 v[122:123], v1, s[4:5] offset:14592
        global_load_dwordx2 v[124:125], v1, s[4:5] offset:14848
        global_load_dwordx2 v[126:127], v1, s[4:5] offset:15104
        global_load_dwordx2 v[128:129], v1, s[4:5] offset:15360
        global_load_dwordx2 v[130:131], v1, s[4:5] offset:15616
        global_load_dwordx2 v[132:133], v1, s[4:5] offset:15872
        global_load_dwordx2 v[134:135], v1, s[4:5] offset:16128
        // s8 the greatest number that so many keys reach, a bit at a time
        s_mov_b32 s8, 0x80000000
        s_mov_b32 s9, 0x80000000
        s_wait_loadcnt 0x0
.Lbit:
        s_add_u32 s10, s8, s9
        s_mov_b32 s11, 0
        s_wait_alu 0xfffe
        v_cmp_le_i32 s20, s10, v8
        v_cmp_le_i32 s21, s10, v10
        v_cmp_le_i32 s22, s10, v12
        v_cmp_le_i32 s23, s10, v14
        v_cmp_le_i32 s24, s10, v16
        v_cmp_le_i32 s25, s10, v18
        v_cmp_le_i32 s26, s10, v20
        v_cmp_le_i32 s27, s10, v22
        s_bcnt1_i32_b32 s20, s20
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        v_cmp_le_i32 s20, s10, v24
        v_cmp_le_i32 s21, s10, v26
        v_cmp_le_i32 s22, s10, v28
        v_cmp_le_i32 s23, s10, v30
        v_cmp_le_i32 s24, s10, v32
        v_cmp_le_i32 s25, s10, v34
        v_cmp_le_i32 s26, s10, v36
        v_cmp_le_i32 s27, s10, v38
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        v_cmp_le_i32 s20, s10, v40
        v_cmp_le_i32 s21, s10, v42
        v_cmp_le_i32 s22, s10, v44
        v_cmp_le_i32 s23, s10, v46
        v_cmp_le_i32 s24, s10, v48
        v_cmp_le_i32 s25, s10, v50
        v_cmp_le_i32 s26, s10, v52
        v_cmp_le_i32 s27, s10, v54
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        v_cmp_le_i32 s20, s10, v56
        v_cmp_le_i32 s21, s10, v58
        v_cmp_le_i32 s22, s10, v60
        v_cmp_le_i32 s23, s10, v62
        v_cmp_le_i32 s24, s10, v64
        v_cmp_le_i32 s25, s10, v66
        v_cmp_le_i32 s26, s10, v68
        v_cmp_le_i32 s27, s10, v70
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        v_cmp_le_i32 s20, s10, v72
        v_cmp_le_i32 s21, s10, v74
        v_cmp_le_i32 s22, s10, v76
        v_cmp_le_i32 s23, s10, v78
        v_cmp_le_i32 s24, s10, v80
        v_cmp_le_i32 s25, s10, v82
        v_cmp_le_i32 s26, s10, v84
        v_cmp_le_i32 s27, s10, v86
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        v_cmp_le_i32 s20, s10, v88
        v_cmp_le_i32 s21, s10, v90
        v_cmp_le_i32 s22, s10, v92
        v_cmp_le_i32 s23, s10, v94
        v_cmp_le_i32 s24, s10, v96
        v_cmp_le_i32 s25, s10, v98
        v_cmp_le_i32 s26, s10, v100
        v_cmp_le_i32 s27, s10, v102
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        v_cmp_le_i32 s20, s10, v104
        v_cmp_le_i32 s21, s10, v106
        v_cmp_le_i32 s22, s10, v108
        v_cmp_le_i32 s23, s10, v110
        v_cmp_le_i32 s24, s10, v112
        v_cmp_le_i32 s25, s10, v114
        v_cmp_le_i32 s26, s10, v116
        v_cmp_le_i32 s27, s10, v118
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        v_cmp_le_i32 s20, s10, v120
        v_cmp_le_i32 s21, s10, v122
        v_cmp_le_i32 s22, s10, v124
        v_cmp_le_i32 s23, s10, v126
        v_cmp_le_i32 s24, s10, v128
        v_cmp_le_i32 s25, s10, v130
        v_cmp_le_i32 s26, s10, v132
        v_cmp_le_i32 s27, s10, v134
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s11, 512
        s_cselect_b32 s8, s10, s8
        s_lshr_b32 s9, s9, 1
        s_cmp_lg_u32 s9, 0
        s_cbranch_scc1 .Lbit
        // s13 how many that are equal to it still have a place, s14 those seen, s15 the rows listed
        s_mov_b32 s11, 0
        v_cmp_lt_i32 s20, s8, v8
        v_cmp_lt_i32 s21, s8, v10
        v_cmp_lt_i32 s22, s8, v12
        v_cmp_lt_i32 s23, s8, v14
        v_cmp_lt_i32 s24, s8, v16
        v_cmp_lt_i32 s25, s8, v18
        v_cmp_lt_i32 s26, s8, v20
        v_cmp_lt_i32 s27, s8, v22
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        v_cmp_lt_i32 s20, s8, v24
        v_cmp_lt_i32 s21, s8, v26
        v_cmp_lt_i32 s22, s8, v28
        v_cmp_lt_i32 s23, s8, v30
        v_cmp_lt_i32 s24, s8, v32
        v_cmp_lt_i32 s25, s8, v34
        v_cmp_lt_i32 s26, s8, v36
        v_cmp_lt_i32 s27, s8, v38
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        v_cmp_lt_i32 s20, s8, v40
        v_cmp_lt_i32 s21, s8, v42
        v_cmp_lt_i32 s22, s8, v44
        v_cmp_lt_i32 s23, s8, v46
        v_cmp_lt_i32 s24, s8, v48
        v_cmp_lt_i32 s25, s8, v50
        v_cmp_lt_i32 s26, s8, v52
        v_cmp_lt_i32 s27, s8, v54
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        v_cmp_lt_i32 s20, s8, v56
        v_cmp_lt_i32 s21, s8, v58
        v_cmp_lt_i32 s22, s8, v60
        v_cmp_lt_i32 s23, s8, v62
        v_cmp_lt_i32 s24, s8, v64
        v_cmp_lt_i32 s25, s8, v66
        v_cmp_lt_i32 s26, s8, v68
        v_cmp_lt_i32 s27, s8, v70
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        v_cmp_lt_i32 s20, s8, v72
        v_cmp_lt_i32 s21, s8, v74
        v_cmp_lt_i32 s22, s8, v76
        v_cmp_lt_i32 s23, s8, v78
        v_cmp_lt_i32 s24, s8, v80
        v_cmp_lt_i32 s25, s8, v82
        v_cmp_lt_i32 s26, s8, v84
        v_cmp_lt_i32 s27, s8, v86
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        v_cmp_lt_i32 s20, s8, v88
        v_cmp_lt_i32 s21, s8, v90
        v_cmp_lt_i32 s22, s8, v92
        v_cmp_lt_i32 s23, s8, v94
        v_cmp_lt_i32 s24, s8, v96
        v_cmp_lt_i32 s25, s8, v98
        v_cmp_lt_i32 s26, s8, v100
        v_cmp_lt_i32 s27, s8, v102
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        v_cmp_lt_i32 s20, s8, v104
        v_cmp_lt_i32 s21, s8, v106
        v_cmp_lt_i32 s22, s8, v108
        v_cmp_lt_i32 s23, s8, v110
        v_cmp_lt_i32 s24, s8, v112
        v_cmp_lt_i32 s25, s8, v114
        v_cmp_lt_i32 s26, s8, v116
        v_cmp_lt_i32 s27, s8, v118
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        v_cmp_lt_i32 s20, s8, v120
        v_cmp_lt_i32 s21, s8, v122
        v_cmp_lt_i32 s22, s8, v124
        v_cmp_lt_i32 s23, s8, v126
        v_cmp_lt_i32 s24, s8, v128
        v_cmp_lt_i32 s25, s8, v130
        v_cmp_lt_i32 s26, s8, v132
        v_cmp_lt_i32 s27, s8, v134
        s_bcnt1_i32_b32 s20, s20
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s20
        s_bcnt1_i32_b32 s21, s21
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s21
        s_bcnt1_i32_b32 s22, s22
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s22
        s_bcnt1_i32_b32 s23, s23
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s23
        s_bcnt1_i32_b32 s24, s24
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s24
        s_bcnt1_i32_b32 s25, s25
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s25
        s_bcnt1_i32_b32 s26, s26
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s26
        s_bcnt1_i32_b32 s27, s27
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, s27
        s_wait_alu 0xfffe
        s_sub_u32 s13, 512, s11
        s_mov_b32 s14, 0
        s_mov_b32 s15, 0
        v_cmp_lt_i32 s16, s8, v8
        v_cmp_eq_i32 s17, s8, v8
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_or_b32 s19, s16, s18
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v9, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v10
        v_cmp_eq_i32 s17, s8, v10
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v11, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v12
        v_cmp_eq_i32 s17, s8, v12
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v13, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v14
        v_cmp_eq_i32 s17, s8, v14
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v15, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v16
        v_cmp_eq_i32 s17, s8, v16
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v17, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v18
        v_cmp_eq_i32 s17, s8, v18
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v19, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v20
        v_cmp_eq_i32 s17, s8, v20
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v21, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v22
        v_cmp_eq_i32 s17, s8, v22
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v23, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v24
        v_cmp_eq_i32 s17, s8, v24
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v25, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v26
        v_cmp_eq_i32 s17, s8, v26
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v27, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v28
        v_cmp_eq_i32 s17, s8, v28
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v29, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v30
        v_cmp_eq_i32 s17, s8, v30
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v31, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v32
        v_cmp_eq_i32 s17, s8, v32
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v33, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v34
        v_cmp_eq_i32 s17, s8, v34
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v35, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v36
        v_cmp_eq_i32 s17, s8, v36
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v37, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v38
        v_cmp_eq_i32 s17, s8, v38
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v39, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v40
        v_cmp_eq_i32 s17, s8, v40
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v41, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v42
        v_cmp_eq_i32 s17, s8, v42
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v43, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v44
        v_cmp_eq_i32 s17, s8, v44
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v45, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v46
        v_cmp_eq_i32 s17, s8, v46
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v47, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v48
        v_cmp_eq_i32 s17, s8, v48
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v49, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v50
        v_cmp_eq_i32 s17, s8, v50
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v51, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v52
        v_cmp_eq_i32 s17, s8, v52
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v53, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v54
        v_cmp_eq_i32 s17, s8, v54
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v55, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v56
        v_cmp_eq_i32 s17, s8, v56
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v57, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v58
        v_cmp_eq_i32 s17, s8, v58
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v59, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v60
        v_cmp_eq_i32 s17, s8, v60
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v61, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v62
        v_cmp_eq_i32 s17, s8, v62
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v63, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v64
        v_cmp_eq_i32 s17, s8, v64
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v65, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v66
        v_cmp_eq_i32 s17, s8, v66
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v67, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v68
        v_cmp_eq_i32 s17, s8, v68
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v69, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v70
        v_cmp_eq_i32 s17, s8, v70
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v71, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v72
        v_cmp_eq_i32 s17, s8, v72
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v73, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v74
        v_cmp_eq_i32 s17, s8, v74
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v75, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v76
        v_cmp_eq_i32 s17, s8, v76
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v77, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v78
        v_cmp_eq_i32 s17, s8, v78
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v79, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v80
        v_cmp_eq_i32 s17, s8, v80
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v81, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v82
        v_cmp_eq_i32 s17, s8, v82
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v83, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v84
        v_cmp_eq_i32 s17, s8, v84
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v85, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v86
        v_cmp_eq_i32 s17, s8, v86
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v87, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v88
        v_cmp_eq_i32 s17, s8, v88
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v89, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v90
        v_cmp_eq_i32 s17, s8, v90
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v91, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v92
        v_cmp_eq_i32 s17, s8, v92
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v93, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v94
        v_cmp_eq_i32 s17, s8, v94
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v95, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v96
        v_cmp_eq_i32 s17, s8, v96
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v97, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v98
        v_cmp_eq_i32 s17, s8, v98
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v99, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v100
        v_cmp_eq_i32 s17, s8, v100
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v101, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v102
        v_cmp_eq_i32 s17, s8, v102
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v103, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v104
        v_cmp_eq_i32 s17, s8, v104
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v105, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v106
        v_cmp_eq_i32 s17, s8, v106
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v107, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v108
        v_cmp_eq_i32 s17, s8, v108
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v109, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v110
        v_cmp_eq_i32 s17, s8, v110
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v111, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v112
        v_cmp_eq_i32 s17, s8, v112
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v113, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v114
        v_cmp_eq_i32 s17, s8, v114
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v115, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v116
        v_cmp_eq_i32 s17, s8, v116
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v117, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v118
        v_cmp_eq_i32 s17, s8, v118
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v119, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v120
        v_cmp_eq_i32 s17, s8, v120
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v121, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v122
        v_cmp_eq_i32 s17, s8, v122
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v123, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v124
        v_cmp_eq_i32 s17, s8, v124
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v125, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v126
        v_cmp_eq_i32 s17, s8, v126
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v127, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v128
        v_cmp_eq_i32 s17, s8, v128
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v129, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v130
        v_cmp_eq_i32 s17, s8, v130
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v131, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v132
        v_cmp_eq_i32 s17, s8, v132
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v133, s[6:7]
        s_mov_b32 exec_lo, -1
        v_cmp_lt_i32 s16, s8, v134
        v_cmp_eq_i32 s17, s8, v134
        s_wait_alu 0xf1ff
        v_mbcnt_lo_u32_b32 v2, s17, 0
        v_add_nc_u32 v2, s14, v2
        v_cmp_gt_u32 s18, s13, v2
        s_and_b32 s18, s18, s17
        s_wait_alu 0xfffe
        s_or_b32 s19, s16, s18
        s_wait_alu 0xfffe
        v_mbcnt_lo_u32_b32 v3, s19, 0
        v_add_nc_u32 v3, s15, v3
        v_lshlrev_b32 v3, 2, v3
        s_bcnt1_i32_b32 s17, s17
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, s17
        s_bcnt1_i32_b32 s18, s19
        s_wait_alu 0xfffe
        s_add_u32 s15, s15, s18
        s_mov_b32 exec_lo, s19
        global_store_dword v3, v135, s[6:7]
        s_mov_b32 exec_lo, -1
        s_endpgm
