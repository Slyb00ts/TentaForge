// =============================================================================
// File: nano_sparse_shares_gfx1201_v1.s
// Description: The unnormalized softmax weights, peak and mass of two Nano heads over a row's listed positions.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sparse_shares_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        v_and_b32 v0, 31, v0
        s_lshr_b32 s16, ttmp9, 3
        s_and_b32 s17, ttmp9, 7
        s_lshl_b32 s19, s16, 2
        s_wait_kmcnt 0x0
        s_load_dword s18, s[6:7], s19
        s_lshl_b32 s19, s16, 17
        s_lshl_b32 s20, s17, 3
        s_add_u32 s19, s19, s20
        v_lshlrev_b32 v1, 6, v0
        v_add_nc_u32 v1, s19, v1
        v_mov_b32 v2, 0xff800000
        v_mov_b32 v3, 0xff800000
        v_mov_b32 v4, 0
        v_mov_b32 v5, 0
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0
        s_mov_b32 s26, 0xc3480000
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
        s_mov_b32 s30, 0x3931b86a
        s_mov_b32 s31, 0x3ab01a1e
        s_mov_b32 s32, 0x3c1d7e51
        s_mov_b32 s33, 0x3d63561d
        s_mov_b32 s34, 0x3e75fe0f
        s_mov_b32 s35, 0x3f31721a
        s_mov_b32 s36, 0x3f800000
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s18, 0
        s_cbranch_scc1 .Lstore
        s_add_u32 s21, s18, 31
        s_lshr_b32 s21, s21, 5
        s_lshl_b32 s22, s21, 5
        s_sub_u32 s22, s22, s18
        s_lshr_b32 s22, -1, s22
        s_sub_u32 s23, s21, 1
        s_cmp_eq_u32 s23, 0
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[64:65], v1, s[4:5] offset:0
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 1
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[66:67], v1, s[4:5] offset:2048
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 2
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[68:69], v1, s[4:5] offset:4096
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 3
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[70:71], v1, s[4:5] offset:6144
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 4
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[72:73], v1, s[4:5] offset:8192
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 5
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[74:75], v1, s[4:5] offset:10240
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 6
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[76:77], v1, s[4:5] offset:12288
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 7
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[78:79], v1, s[4:5] offset:14336
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 8
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[80:81], v1, s[4:5] offset:16384
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 9
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[82:83], v1, s[4:5] offset:18432
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 10
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[84:85], v1, s[4:5] offset:20480
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 11
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[86:87], v1, s[4:5] offset:22528
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 12
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[88:89], v1, s[4:5] offset:24576
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 13
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[90:91], v1, s[4:5] offset:26624
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 14
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[92:93], v1, s[4:5] offset:28672
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 15
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[94:95], v1, s[4:5] offset:30720
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 16
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:32768
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 17
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[98:99], v1, s[4:5] offset:34816
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 18
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[100:101], v1, s[4:5] offset:36864
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 19
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:38912
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 20
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[104:105], v1, s[4:5] offset:40960
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 21
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[106:107], v1, s[4:5] offset:43008
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 22
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[108:109], v1, s[4:5] offset:45056
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 23
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[110:111], v1, s[4:5] offset:47104
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 24
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[112:113], v1, s[4:5] offset:49152
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 25
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:51200
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 26
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[116:117], v1, s[4:5] offset:53248
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 27
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[118:119], v1, s[4:5] offset:55296
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 28
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[120:121], v1, s[4:5] offset:57344
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 29
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[122:123], v1, s[4:5] offset:59392
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 30
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[124:125], v1, s[4:5] offset:61440
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 31
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[126:127], v1, s[4:5] offset:63488
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 32
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[128:129], v1, s[4:5] offset:65536
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 33
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[130:131], v1, s[4:5] offset:67584
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 34
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[132:133], v1, s[4:5] offset:69632
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 35
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[134:135], v1, s[4:5] offset:71680
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 36
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[136:137], v1, s[4:5] offset:73728
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 37
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[138:139], v1, s[4:5] offset:75776
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 38
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[140:141], v1, s[4:5] offset:77824
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 39
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[142:143], v1, s[4:5] offset:79872
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 40
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[144:145], v1, s[4:5] offset:81920
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 41
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[146:147], v1, s[4:5] offset:83968
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 42
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[148:149], v1, s[4:5] offset:86016
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 43
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[150:151], v1, s[4:5] offset:88064
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 44
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[152:153], v1, s[4:5] offset:90112
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 45
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[154:155], v1, s[4:5] offset:92160
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 46
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[156:157], v1, s[4:5] offset:94208
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 47
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[158:159], v1, s[4:5] offset:96256
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 48
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[160:161], v1, s[4:5] offset:98304
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 49
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[162:163], v1, s[4:5] offset:100352
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 50
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[164:165], v1, s[4:5] offset:102400
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 51
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[166:167], v1, s[4:5] offset:104448
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 52
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[168:169], v1, s[4:5] offset:106496
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 53
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[170:171], v1, s[4:5] offset:108544
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 54
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[172:173], v1, s[4:5] offset:110592
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 55
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[174:175], v1, s[4:5] offset:112640
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 56
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[176:177], v1, s[4:5] offset:114688
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 57
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[178:179], v1, s[4:5] offset:116736
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 58
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[180:181], v1, s[4:5] offset:118784
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 59
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[182:183], v1, s[4:5] offset:120832
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 60
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[184:185], v1, s[4:5] offset:122880
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 61
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[186:187], v1, s[4:5] offset:124928
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 62
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[188:189], v1, s[4:5] offset:126976
        s_cbranch_scc1 .Lloaded
        s_cmp_eq_u32 s23, 63
        s_cselect_b32 exec_lo, s22, -1
        global_load_dwordx2 v[190:191], v1, s[4:5] offset:129024
.Lloaded:
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_eq_u32 s23, 0
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v64
        v_max_num_f32 v3, v3, v65
        v_fma_f32 v4, v64, 0, v4
        v_fma_f32 v5, v65, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 1
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v66
        v_max_num_f32 v3, v3, v67
        v_fma_f32 v4, v66, 0, v4
        v_fma_f32 v5, v67, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 2
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v68
        v_max_num_f32 v3, v3, v69
        v_fma_f32 v4, v68, 0, v4
        v_fma_f32 v5, v69, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 3
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v70
        v_max_num_f32 v3, v3, v71
        v_fma_f32 v4, v70, 0, v4
        v_fma_f32 v5, v71, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 4
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v72
        v_max_num_f32 v3, v3, v73
        v_fma_f32 v4, v72, 0, v4
        v_fma_f32 v5, v73, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 5
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v74
        v_max_num_f32 v3, v3, v75
        v_fma_f32 v4, v74, 0, v4
        v_fma_f32 v5, v75, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 6
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v76
        v_max_num_f32 v3, v3, v77
        v_fma_f32 v4, v76, 0, v4
        v_fma_f32 v5, v77, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 7
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v78
        v_max_num_f32 v3, v3, v79
        v_fma_f32 v4, v78, 0, v4
        v_fma_f32 v5, v79, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 8
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v80
        v_max_num_f32 v3, v3, v81
        v_fma_f32 v4, v80, 0, v4
        v_fma_f32 v5, v81, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 9
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v82
        v_max_num_f32 v3, v3, v83
        v_fma_f32 v4, v82, 0, v4
        v_fma_f32 v5, v83, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 10
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v84
        v_max_num_f32 v3, v3, v85
        v_fma_f32 v4, v84, 0, v4
        v_fma_f32 v5, v85, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 11
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v86
        v_max_num_f32 v3, v3, v87
        v_fma_f32 v4, v86, 0, v4
        v_fma_f32 v5, v87, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 12
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v88
        v_max_num_f32 v3, v3, v89
        v_fma_f32 v4, v88, 0, v4
        v_fma_f32 v5, v89, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 13
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v90
        v_max_num_f32 v3, v3, v91
        v_fma_f32 v4, v90, 0, v4
        v_fma_f32 v5, v91, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 14
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v92
        v_max_num_f32 v3, v3, v93
        v_fma_f32 v4, v92, 0, v4
        v_fma_f32 v5, v93, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 15
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v94
        v_max_num_f32 v3, v3, v95
        v_fma_f32 v4, v94, 0, v4
        v_fma_f32 v5, v95, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 16
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v96
        v_max_num_f32 v3, v3, v97
        v_fma_f32 v4, v96, 0, v4
        v_fma_f32 v5, v97, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 17
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v98
        v_max_num_f32 v3, v3, v99
        v_fma_f32 v4, v98, 0, v4
        v_fma_f32 v5, v99, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 18
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v100
        v_max_num_f32 v3, v3, v101
        v_fma_f32 v4, v100, 0, v4
        v_fma_f32 v5, v101, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 19
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v102
        v_max_num_f32 v3, v3, v103
        v_fma_f32 v4, v102, 0, v4
        v_fma_f32 v5, v103, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 20
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v104
        v_max_num_f32 v3, v3, v105
        v_fma_f32 v4, v104, 0, v4
        v_fma_f32 v5, v105, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 21
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v106
        v_max_num_f32 v3, v3, v107
        v_fma_f32 v4, v106, 0, v4
        v_fma_f32 v5, v107, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 22
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v108
        v_max_num_f32 v3, v3, v109
        v_fma_f32 v4, v108, 0, v4
        v_fma_f32 v5, v109, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 23
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v110
        v_max_num_f32 v3, v3, v111
        v_fma_f32 v4, v110, 0, v4
        v_fma_f32 v5, v111, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 24
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v112
        v_max_num_f32 v3, v3, v113
        v_fma_f32 v4, v112, 0, v4
        v_fma_f32 v5, v113, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 25
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v114
        v_max_num_f32 v3, v3, v115
        v_fma_f32 v4, v114, 0, v4
        v_fma_f32 v5, v115, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 26
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v116
        v_max_num_f32 v3, v3, v117
        v_fma_f32 v4, v116, 0, v4
        v_fma_f32 v5, v117, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 27
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v118
        v_max_num_f32 v3, v3, v119
        v_fma_f32 v4, v118, 0, v4
        v_fma_f32 v5, v119, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 28
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v120
        v_max_num_f32 v3, v3, v121
        v_fma_f32 v4, v120, 0, v4
        v_fma_f32 v5, v121, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 29
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v122
        v_max_num_f32 v3, v3, v123
        v_fma_f32 v4, v122, 0, v4
        v_fma_f32 v5, v123, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 30
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v124
        v_max_num_f32 v3, v3, v125
        v_fma_f32 v4, v124, 0, v4
        v_fma_f32 v5, v125, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 31
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v126
        v_max_num_f32 v3, v3, v127
        v_fma_f32 v4, v126, 0, v4
        v_fma_f32 v5, v127, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 32
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v128
        v_max_num_f32 v3, v3, v129
        v_fma_f32 v4, v128, 0, v4
        v_fma_f32 v5, v129, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 33
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v130
        v_max_num_f32 v3, v3, v131
        v_fma_f32 v4, v130, 0, v4
        v_fma_f32 v5, v131, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 34
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v132
        v_max_num_f32 v3, v3, v133
        v_fma_f32 v4, v132, 0, v4
        v_fma_f32 v5, v133, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 35
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v134
        v_max_num_f32 v3, v3, v135
        v_fma_f32 v4, v134, 0, v4
        v_fma_f32 v5, v135, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 36
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v136
        v_max_num_f32 v3, v3, v137
        v_fma_f32 v4, v136, 0, v4
        v_fma_f32 v5, v137, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 37
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v138
        v_max_num_f32 v3, v3, v139
        v_fma_f32 v4, v138, 0, v4
        v_fma_f32 v5, v139, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 38
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v140
        v_max_num_f32 v3, v3, v141
        v_fma_f32 v4, v140, 0, v4
        v_fma_f32 v5, v141, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 39
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v142
        v_max_num_f32 v3, v3, v143
        v_fma_f32 v4, v142, 0, v4
        v_fma_f32 v5, v143, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 40
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v144
        v_max_num_f32 v3, v3, v145
        v_fma_f32 v4, v144, 0, v4
        v_fma_f32 v5, v145, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 41
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v146
        v_max_num_f32 v3, v3, v147
        v_fma_f32 v4, v146, 0, v4
        v_fma_f32 v5, v147, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 42
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v148
        v_max_num_f32 v3, v3, v149
        v_fma_f32 v4, v148, 0, v4
        v_fma_f32 v5, v149, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 43
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v150
        v_max_num_f32 v3, v3, v151
        v_fma_f32 v4, v150, 0, v4
        v_fma_f32 v5, v151, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 44
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v152
        v_max_num_f32 v3, v3, v153
        v_fma_f32 v4, v152, 0, v4
        v_fma_f32 v5, v153, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 45
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v154
        v_max_num_f32 v3, v3, v155
        v_fma_f32 v4, v154, 0, v4
        v_fma_f32 v5, v155, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 46
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v156
        v_max_num_f32 v3, v3, v157
        v_fma_f32 v4, v156, 0, v4
        v_fma_f32 v5, v157, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 47
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v158
        v_max_num_f32 v3, v3, v159
        v_fma_f32 v4, v158, 0, v4
        v_fma_f32 v5, v159, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 48
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v160
        v_max_num_f32 v3, v3, v161
        v_fma_f32 v4, v160, 0, v4
        v_fma_f32 v5, v161, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 49
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v162
        v_max_num_f32 v3, v3, v163
        v_fma_f32 v4, v162, 0, v4
        v_fma_f32 v5, v163, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 50
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v164
        v_max_num_f32 v3, v3, v165
        v_fma_f32 v4, v164, 0, v4
        v_fma_f32 v5, v165, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 51
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v166
        v_max_num_f32 v3, v3, v167
        v_fma_f32 v4, v166, 0, v4
        v_fma_f32 v5, v167, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 52
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v168
        v_max_num_f32 v3, v3, v169
        v_fma_f32 v4, v168, 0, v4
        v_fma_f32 v5, v169, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 53
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v170
        v_max_num_f32 v3, v3, v171
        v_fma_f32 v4, v170, 0, v4
        v_fma_f32 v5, v171, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 54
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v172
        v_max_num_f32 v3, v3, v173
        v_fma_f32 v4, v172, 0, v4
        v_fma_f32 v5, v173, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 55
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v174
        v_max_num_f32 v3, v3, v175
        v_fma_f32 v4, v174, 0, v4
        v_fma_f32 v5, v175, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 56
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v176
        v_max_num_f32 v3, v3, v177
        v_fma_f32 v4, v176, 0, v4
        v_fma_f32 v5, v177, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 57
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v178
        v_max_num_f32 v3, v3, v179
        v_fma_f32 v4, v178, 0, v4
        v_fma_f32 v5, v179, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 58
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v180
        v_max_num_f32 v3, v3, v181
        v_fma_f32 v4, v180, 0, v4
        v_fma_f32 v5, v181, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 59
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v182
        v_max_num_f32 v3, v3, v183
        v_fma_f32 v4, v182, 0, v4
        v_fma_f32 v5, v183, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 60
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v184
        v_max_num_f32 v3, v3, v185
        v_fma_f32 v4, v184, 0, v4
        v_fma_f32 v5, v185, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 61
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v186
        v_max_num_f32 v3, v3, v187
        v_fma_f32 v4, v186, 0, v4
        v_fma_f32 v5, v187, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 62
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v188
        v_max_num_f32 v3, v3, v189
        v_fma_f32 v4, v188, 0, v4
        v_fma_f32 v5, v189, 0, v5
        s_cbranch_scc1 .Lpeaked
        s_cmp_eq_u32 s23, 63
        s_cselect_b32 exec_lo, s22, -1
        v_max_num_f32 v2, v2, v190
        v_max_num_f32 v3, v3, v191
        v_fma_f32 v4, v190, 0, v4
        v_fma_f32 v5, v191, 0, v5
.Lpeaked:
        s_mov_b32 exec_lo, -1
        v_permlanex16_b32 v8, v2, s24, s25
        v_max_num_f32 v2, v8, v2
        v_max_num_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v2, v2, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v8, v3, s24, s25
        v_max_num_f32 v3, v8, v3
        v_max_num_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v3, v3, v3 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_cmp_eq_u32 s23, 0
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v64, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v64, v12, v10
        v_add_f32 v6, v6, v64
        v_sub_f32 v9, v65, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v65, v13, v11
        v_add_f32 v7, v7, v65
        global_store_dwordx2 v1, v[64:65], s[4:5] offset:0
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 1
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v66, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v66, v12, v10
        v_add_f32 v6, v6, v66
        v_sub_f32 v9, v67, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v67, v13, v11
        v_add_f32 v7, v7, v67
        global_store_dwordx2 v1, v[66:67], s[4:5] offset:2048
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 2
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v68, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v68, v12, v10
        v_add_f32 v6, v6, v68
        v_sub_f32 v9, v69, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v69, v13, v11
        v_add_f32 v7, v7, v69
        global_store_dwordx2 v1, v[68:69], s[4:5] offset:4096
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 3
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v70, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v70, v12, v10
        v_add_f32 v6, v6, v70
        v_sub_f32 v9, v71, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v71, v13, v11
        v_add_f32 v7, v7, v71
        global_store_dwordx2 v1, v[70:71], s[4:5] offset:6144
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 4
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v72, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v72, v12, v10
        v_add_f32 v6, v6, v72
        v_sub_f32 v9, v73, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v73, v13, v11
        v_add_f32 v7, v7, v73
        global_store_dwordx2 v1, v[72:73], s[4:5] offset:8192
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 5
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v74, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v74, v12, v10
        v_add_f32 v6, v6, v74
        v_sub_f32 v9, v75, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v75, v13, v11
        v_add_f32 v7, v7, v75
        global_store_dwordx2 v1, v[74:75], s[4:5] offset:10240
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 6
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v76, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v76, v12, v10
        v_add_f32 v6, v6, v76
        v_sub_f32 v9, v77, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v77, v13, v11
        v_add_f32 v7, v7, v77
        global_store_dwordx2 v1, v[76:77], s[4:5] offset:12288
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 7
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v78, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v78, v12, v10
        v_add_f32 v6, v6, v78
        v_sub_f32 v9, v79, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v79, v13, v11
        v_add_f32 v7, v7, v79
        global_store_dwordx2 v1, v[78:79], s[4:5] offset:14336
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 8
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v80, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v80, v12, v10
        v_add_f32 v6, v6, v80
        v_sub_f32 v9, v81, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v81, v13, v11
        v_add_f32 v7, v7, v81
        global_store_dwordx2 v1, v[80:81], s[4:5] offset:16384
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 9
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v82, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v82, v12, v10
        v_add_f32 v6, v6, v82
        v_sub_f32 v9, v83, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v83, v13, v11
        v_add_f32 v7, v7, v83
        global_store_dwordx2 v1, v[82:83], s[4:5] offset:18432
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 10
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v84, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v84, v12, v10
        v_add_f32 v6, v6, v84
        v_sub_f32 v9, v85, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v85, v13, v11
        v_add_f32 v7, v7, v85
        global_store_dwordx2 v1, v[84:85], s[4:5] offset:20480
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 11
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v86, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v86, v12, v10
        v_add_f32 v6, v6, v86
        v_sub_f32 v9, v87, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v87, v13, v11
        v_add_f32 v7, v7, v87
        global_store_dwordx2 v1, v[86:87], s[4:5] offset:22528
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 12
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v88, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v88, v12, v10
        v_add_f32 v6, v6, v88
        v_sub_f32 v9, v89, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v89, v13, v11
        v_add_f32 v7, v7, v89
        global_store_dwordx2 v1, v[88:89], s[4:5] offset:24576
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 13
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v90, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v90, v12, v10
        v_add_f32 v6, v6, v90
        v_sub_f32 v9, v91, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v91, v13, v11
        v_add_f32 v7, v7, v91
        global_store_dwordx2 v1, v[90:91], s[4:5] offset:26624
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 14
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v92, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v92, v12, v10
        v_add_f32 v6, v6, v92
        v_sub_f32 v9, v93, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v93, v13, v11
        v_add_f32 v7, v7, v93
        global_store_dwordx2 v1, v[92:93], s[4:5] offset:28672
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 15
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v94, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v94, v12, v10
        v_add_f32 v6, v6, v94
        v_sub_f32 v9, v95, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v95, v13, v11
        v_add_f32 v7, v7, v95
        global_store_dwordx2 v1, v[94:95], s[4:5] offset:30720
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 16
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v96, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v96, v12, v10
        v_add_f32 v6, v6, v96
        v_sub_f32 v9, v97, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v97, v13, v11
        v_add_f32 v7, v7, v97
        global_store_dwordx2 v1, v[96:97], s[4:5] offset:32768
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 17
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v98, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v98, v12, v10
        v_add_f32 v6, v6, v98
        v_sub_f32 v9, v99, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v99, v13, v11
        v_add_f32 v7, v7, v99
        global_store_dwordx2 v1, v[98:99], s[4:5] offset:34816
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 18
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v100, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v100, v12, v10
        v_add_f32 v6, v6, v100
        v_sub_f32 v9, v101, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v101, v13, v11
        v_add_f32 v7, v7, v101
        global_store_dwordx2 v1, v[100:101], s[4:5] offset:36864
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 19
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v102, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v102, v12, v10
        v_add_f32 v6, v6, v102
        v_sub_f32 v9, v103, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v103, v13, v11
        v_add_f32 v7, v7, v103
        global_store_dwordx2 v1, v[102:103], s[4:5] offset:38912
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 20
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v104, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v104, v12, v10
        v_add_f32 v6, v6, v104
        v_sub_f32 v9, v105, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v105, v13, v11
        v_add_f32 v7, v7, v105
        global_store_dwordx2 v1, v[104:105], s[4:5] offset:40960
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 21
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v106, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v106, v12, v10
        v_add_f32 v6, v6, v106
        v_sub_f32 v9, v107, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v107, v13, v11
        v_add_f32 v7, v7, v107
        global_store_dwordx2 v1, v[106:107], s[4:5] offset:43008
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 22
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v108, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v108, v12, v10
        v_add_f32 v6, v6, v108
        v_sub_f32 v9, v109, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v109, v13, v11
        v_add_f32 v7, v7, v109
        global_store_dwordx2 v1, v[108:109], s[4:5] offset:45056
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 23
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v110, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v110, v12, v10
        v_add_f32 v6, v6, v110
        v_sub_f32 v9, v111, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v111, v13, v11
        v_add_f32 v7, v7, v111
        global_store_dwordx2 v1, v[110:111], s[4:5] offset:47104
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 24
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v112, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v112, v12, v10
        v_add_f32 v6, v6, v112
        v_sub_f32 v9, v113, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v113, v13, v11
        v_add_f32 v7, v7, v113
        global_store_dwordx2 v1, v[112:113], s[4:5] offset:49152
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 25
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v114, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v114, v12, v10
        v_add_f32 v6, v6, v114
        v_sub_f32 v9, v115, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v115, v13, v11
        v_add_f32 v7, v7, v115
        global_store_dwordx2 v1, v[114:115], s[4:5] offset:51200
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 26
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v116, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v116, v12, v10
        v_add_f32 v6, v6, v116
        v_sub_f32 v9, v117, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v117, v13, v11
        v_add_f32 v7, v7, v117
        global_store_dwordx2 v1, v[116:117], s[4:5] offset:53248
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 27
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v118, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v118, v12, v10
        v_add_f32 v6, v6, v118
        v_sub_f32 v9, v119, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v119, v13, v11
        v_add_f32 v7, v7, v119
        global_store_dwordx2 v1, v[118:119], s[4:5] offset:55296
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 28
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v120, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v120, v12, v10
        v_add_f32 v6, v6, v120
        v_sub_f32 v9, v121, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v121, v13, v11
        v_add_f32 v7, v7, v121
        global_store_dwordx2 v1, v[120:121], s[4:5] offset:57344
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 29
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v122, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v122, v12, v10
        v_add_f32 v6, v6, v122
        v_sub_f32 v9, v123, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v123, v13, v11
        v_add_f32 v7, v7, v123
        global_store_dwordx2 v1, v[122:123], s[4:5] offset:59392
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 30
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v124, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v124, v12, v10
        v_add_f32 v6, v6, v124
        v_sub_f32 v9, v125, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v125, v13, v11
        v_add_f32 v7, v7, v125
        global_store_dwordx2 v1, v[124:125], s[4:5] offset:61440
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 31
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v126, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v126, v12, v10
        v_add_f32 v6, v6, v126
        v_sub_f32 v9, v127, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v127, v13, v11
        v_add_f32 v7, v7, v127
        global_store_dwordx2 v1, v[126:127], s[4:5] offset:63488
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 32
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v128, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v128, v12, v10
        v_add_f32 v6, v6, v128
        v_sub_f32 v9, v129, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v129, v13, v11
        v_add_f32 v7, v7, v129
        global_store_dwordx2 v1, v[128:129], s[4:5] offset:65536
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 33
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v130, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v130, v12, v10
        v_add_f32 v6, v6, v130
        v_sub_f32 v9, v131, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v131, v13, v11
        v_add_f32 v7, v7, v131
        global_store_dwordx2 v1, v[130:131], s[4:5] offset:67584
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 34
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v132, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v132, v12, v10
        v_add_f32 v6, v6, v132
        v_sub_f32 v9, v133, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v133, v13, v11
        v_add_f32 v7, v7, v133
        global_store_dwordx2 v1, v[132:133], s[4:5] offset:69632
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 35
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v134, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v134, v12, v10
        v_add_f32 v6, v6, v134
        v_sub_f32 v9, v135, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v135, v13, v11
        v_add_f32 v7, v7, v135
        global_store_dwordx2 v1, v[134:135], s[4:5] offset:71680
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 36
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v136, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v136, v12, v10
        v_add_f32 v6, v6, v136
        v_sub_f32 v9, v137, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v137, v13, v11
        v_add_f32 v7, v7, v137
        global_store_dwordx2 v1, v[136:137], s[4:5] offset:73728
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 37
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v138, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v138, v12, v10
        v_add_f32 v6, v6, v138
        v_sub_f32 v9, v139, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v139, v13, v11
        v_add_f32 v7, v7, v139
        global_store_dwordx2 v1, v[138:139], s[4:5] offset:75776
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 38
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v140, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v140, v12, v10
        v_add_f32 v6, v6, v140
        v_sub_f32 v9, v141, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v141, v13, v11
        v_add_f32 v7, v7, v141
        global_store_dwordx2 v1, v[140:141], s[4:5] offset:77824
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 39
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v142, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v142, v12, v10
        v_add_f32 v6, v6, v142
        v_sub_f32 v9, v143, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v143, v13, v11
        v_add_f32 v7, v7, v143
        global_store_dwordx2 v1, v[142:143], s[4:5] offset:79872
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 40
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v144, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v144, v12, v10
        v_add_f32 v6, v6, v144
        v_sub_f32 v9, v145, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v145, v13, v11
        v_add_f32 v7, v7, v145
        global_store_dwordx2 v1, v[144:145], s[4:5] offset:81920
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 41
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v146, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v146, v12, v10
        v_add_f32 v6, v6, v146
        v_sub_f32 v9, v147, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v147, v13, v11
        v_add_f32 v7, v7, v147
        global_store_dwordx2 v1, v[146:147], s[4:5] offset:83968
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 42
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v148, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v148, v12, v10
        v_add_f32 v6, v6, v148
        v_sub_f32 v9, v149, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v149, v13, v11
        v_add_f32 v7, v7, v149
        global_store_dwordx2 v1, v[148:149], s[4:5] offset:86016
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 43
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v150, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v150, v12, v10
        v_add_f32 v6, v6, v150
        v_sub_f32 v9, v151, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v151, v13, v11
        v_add_f32 v7, v7, v151
        global_store_dwordx2 v1, v[150:151], s[4:5] offset:88064
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 44
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v152, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v152, v12, v10
        v_add_f32 v6, v6, v152
        v_sub_f32 v9, v153, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v153, v13, v11
        v_add_f32 v7, v7, v153
        global_store_dwordx2 v1, v[152:153], s[4:5] offset:90112
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 45
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v154, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v154, v12, v10
        v_add_f32 v6, v6, v154
        v_sub_f32 v9, v155, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v155, v13, v11
        v_add_f32 v7, v7, v155
        global_store_dwordx2 v1, v[154:155], s[4:5] offset:92160
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 46
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v156, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v156, v12, v10
        v_add_f32 v6, v6, v156
        v_sub_f32 v9, v157, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v157, v13, v11
        v_add_f32 v7, v7, v157
        global_store_dwordx2 v1, v[156:157], s[4:5] offset:94208
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 47
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v158, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v158, v12, v10
        v_add_f32 v6, v6, v158
        v_sub_f32 v9, v159, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v159, v13, v11
        v_add_f32 v7, v7, v159
        global_store_dwordx2 v1, v[158:159], s[4:5] offset:96256
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 48
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v160, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v160, v12, v10
        v_add_f32 v6, v6, v160
        v_sub_f32 v9, v161, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v161, v13, v11
        v_add_f32 v7, v7, v161
        global_store_dwordx2 v1, v[160:161], s[4:5] offset:98304
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 49
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v162, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v162, v12, v10
        v_add_f32 v6, v6, v162
        v_sub_f32 v9, v163, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v163, v13, v11
        v_add_f32 v7, v7, v163
        global_store_dwordx2 v1, v[162:163], s[4:5] offset:100352
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 50
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v164, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v164, v12, v10
        v_add_f32 v6, v6, v164
        v_sub_f32 v9, v165, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v165, v13, v11
        v_add_f32 v7, v7, v165
        global_store_dwordx2 v1, v[164:165], s[4:5] offset:102400
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 51
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v166, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v166, v12, v10
        v_add_f32 v6, v6, v166
        v_sub_f32 v9, v167, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v167, v13, v11
        v_add_f32 v7, v7, v167
        global_store_dwordx2 v1, v[166:167], s[4:5] offset:104448
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 52
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v168, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v168, v12, v10
        v_add_f32 v6, v6, v168
        v_sub_f32 v9, v169, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v169, v13, v11
        v_add_f32 v7, v7, v169
        global_store_dwordx2 v1, v[168:169], s[4:5] offset:106496
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 53
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v170, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v170, v12, v10
        v_add_f32 v6, v6, v170
        v_sub_f32 v9, v171, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v171, v13, v11
        v_add_f32 v7, v7, v171
        global_store_dwordx2 v1, v[170:171], s[4:5] offset:108544
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 54
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v172, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v172, v12, v10
        v_add_f32 v6, v6, v172
        v_sub_f32 v9, v173, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v173, v13, v11
        v_add_f32 v7, v7, v173
        global_store_dwordx2 v1, v[172:173], s[4:5] offset:110592
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 55
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v174, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v174, v12, v10
        v_add_f32 v6, v6, v174
        v_sub_f32 v9, v175, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v175, v13, v11
        v_add_f32 v7, v7, v175
        global_store_dwordx2 v1, v[174:175], s[4:5] offset:112640
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 56
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v176, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v176, v12, v10
        v_add_f32 v6, v6, v176
        v_sub_f32 v9, v177, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v177, v13, v11
        v_add_f32 v7, v7, v177
        global_store_dwordx2 v1, v[176:177], s[4:5] offset:114688
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 57
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v178, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v178, v12, v10
        v_add_f32 v6, v6, v178
        v_sub_f32 v9, v179, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v179, v13, v11
        v_add_f32 v7, v7, v179
        global_store_dwordx2 v1, v[178:179], s[4:5] offset:116736
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 58
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v180, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v180, v12, v10
        v_add_f32 v6, v6, v180
        v_sub_f32 v9, v181, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v181, v13, v11
        v_add_f32 v7, v7, v181
        global_store_dwordx2 v1, v[180:181], s[4:5] offset:118784
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 59
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v182, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v182, v12, v10
        v_add_f32 v6, v6, v182
        v_sub_f32 v9, v183, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v183, v13, v11
        v_add_f32 v7, v7, v183
        global_store_dwordx2 v1, v[182:183], s[4:5] offset:120832
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 60
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v184, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v184, v12, v10
        v_add_f32 v6, v6, v184
        v_sub_f32 v9, v185, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v185, v13, v11
        v_add_f32 v7, v7, v185
        global_store_dwordx2 v1, v[184:185], s[4:5] offset:122880
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 61
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v186, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v186, v12, v10
        v_add_f32 v6, v6, v186
        v_sub_f32 v9, v187, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v187, v13, v11
        v_add_f32 v7, v7, v187
        global_store_dwordx2 v1, v[186:187], s[4:5] offset:124928
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 62
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v188, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v188, v12, v10
        v_add_f32 v6, v6, v188
        v_sub_f32 v9, v189, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v189, v13, v11
        v_add_f32 v7, v7, v189
        global_store_dwordx2 v1, v[188:189], s[4:5] offset:126976
        s_cbranch_scc1 .Lweighed
        s_cmp_eq_u32 s23, 63
        s_cselect_b32 exec_lo, s22, -1
        v_sub_f32 v8, v190, v2
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_max_num_f32 v8, s26, v8
        v_rndne_f32 v10, v8
        v_sub_f32 v8, v8, v10
        v_mov_b32 v12, s30
        v_fma_f32 v12, v12, v8, s31
        v_fma_f32 v12, v12, v8, s32
        v_fma_f32 v12, v12, v8, s33
        v_fma_f32 v12, v12, v8, s34
        v_fma_f32 v12, v12, v8, s35
        v_fma_f32 v12, v12, v8, s36
        v_cvt_i32_f32 v10, v10
        v_ldexp_f32 v190, v12, v10
        v_add_f32 v6, v6, v190
        v_sub_f32 v9, v191, v3
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_max_num_f32 v9, s26, v9
        v_rndne_f32 v11, v9
        v_sub_f32 v9, v9, v11
        v_mov_b32 v13, s30
        v_fma_f32 v13, v13, v9, s31
        v_fma_f32 v13, v13, v9, s32
        v_fma_f32 v13, v13, v9, s33
        v_fma_f32 v13, v13, v9, s34
        v_fma_f32 v13, v13, v9, s35
        v_fma_f32 v13, v13, v9, s36
        v_cvt_i32_f32 v11, v11
        v_ldexp_f32 v191, v13, v11
        v_add_f32 v7, v7, v191
        global_store_dwordx2 v1, v[190:191], s[4:5] offset:129024
.Lweighed:
        s_mov_b32 exec_lo, -1
        v_add_f32 v6, v6, v4
        v_permlanex16_b32 v8, v6, s24, s25
        v_add_f32 v6, v8, v6
        v_add_f32_dpp v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v7, v7, v5
        v_permlanex16_b32 v8, v7, s24, s25
        v_add_f32 v7, v8, v7
        v_add_f32_dpp v7, v7, v7 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v7, v7, v7 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v7, v7, v7 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v7, v7, v7 row_xmask:1 row_mask:0xf bank_mask:0xf
.Lstore:
        s_lshl_b32 s19, ttmp9, 4
        s_wait_alu 0xfffe
        v_mov_b32 v1, s19
        v_mov_b32 v12, v2
        v_mov_b32 v13, v6
        v_mov_b32 v14, v3
        v_mov_b32 v15, v7
        s_mov_b32 exec_lo, 1
        global_store_dwordx4 v1, v[12:15], s[8:9]
        s_endpgm
