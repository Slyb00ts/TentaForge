// =============================================================================
// File: nano_head_sums_gfx1201_v1.s
// Description: The sums of 128 values of a ring of the Nano head by the weights of sixteen heads, 128 columns a wave.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_head_sums_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s15, s[0:1], 0x20
        v_and_b32 v0, 31, v0
        s_lshr_b32 s16, ttmp9, 1
        s_and_b32 s17, ttmp9, 1
        s_wait_kmcnt 0x0
        s_lshr_b32 s20, s16, s15
        s_lshl_b32 s21, s20, s15
        s_sub_u32 s21, s16, s21
        s_lshl_b32 s21, s21, 7
        s_lshl_b32 s19, s20, 2
        s_load_dword s18, s[6:7], s19
        s_lshl_b32 s19, s20, 5
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_load_dwordx2 s[12:13], s[4:5], 0x8
        s_mul_i32 s46, s20, 131072
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, 0
        s_mul_i32 s46, s21, 64
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, 0
        s_lshl_b32 s19, s17, 8
        s_mul_i32 s22, s21, 512
        s_add_u32 s19, s19, s22
        s_add_u32 s19, s19, 1048576
        v_lshlrev_b32 v1, 3, v0
        v_add_nc_u32 v1, s19, v1
        v_mov_b32 v64, 0
        v_mov_b32 v65, 0
        v_mov_b32 v66, 0
        v_mov_b32 v67, 0
        v_mov_b32 v68, 0
        v_mov_b32 v69, 0
        v_mov_b32 v70, 0
        v_mov_b32 v71, 0
        v_mov_b32 v72, 0
        v_mov_b32 v73, 0
        v_mov_b32 v74, 0
        v_mov_b32 v75, 0
        v_mov_b32 v76, 0
        v_mov_b32 v77, 0
        v_mov_b32 v78, 0
        v_mov_b32 v79, 0
        v_mov_b32 v80, 0
        v_mov_b32 v81, 0
        v_mov_b32 v82, 0
        v_mov_b32 v83, 0
        v_mov_b32 v84, 0
        v_mov_b32 v85, 0
        v_mov_b32 v86, 0
        v_mov_b32 v87, 0
        v_mov_b32 v88, 0
        v_mov_b32 v89, 0
        v_mov_b32 v90, 0
        v_mov_b32 v91, 0
        v_mov_b32 v92, 0
        v_mov_b32 v93, 0
        v_mov_b32 v94, 0
        v_mov_b32 v95, 0
        v_mov_b32 v96, 0
        v_mov_b32 v97, 0
        v_mov_b32 v98, 0
        v_mov_b32 v99, 0
        v_mov_b32 v100, 0
        v_mov_b32 v101, 0
        v_mov_b32 v102, 0
        v_mov_b32 v103, 0
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
        v_mov_b32 v116, 0
        v_mov_b32 v117, 0
        v_mov_b32 v118, 0
        v_mov_b32 v119, 0
        v_mov_b32 v120, 0
        v_mov_b32 v121, 0
        v_mov_b32 v122, 0
        v_mov_b32 v123, 0
        v_mov_b32 v124, 0
        v_mov_b32 v125, 0
        v_mov_b32 v126, 0
        v_mov_b32 v127, 0
        s_wait_kmcnt 0x0
        s_cmp_le_u32 s18, s21
        s_cbranch_scc1 .Lstore
        s_sub_u32 s18, s18, s21
        global_load_dwordx2 v[128:129], v1, s[12:13] offset:0
        global_load_dwordx2 v[130:131], v1, s[12:13] offset:512
        global_load_dwordx2 v[132:133], v1, s[12:13] offset:1024
        global_load_dwordx2 v[134:135], v1, s[12:13] offset:1536
        global_load_dwordx2 v[136:137], v1, s[12:13] offset:2048
        global_load_dwordx2 v[138:139], v1, s[12:13] offset:2560
        global_load_dwordx2 v[140:141], v1, s[12:13] offset:3072
        global_load_dwordx2 v[142:143], v1, s[12:13] offset:3584
        global_load_dwordx2 v[144:145], v1, s[12:13] offset:4096
        global_load_dwordx2 v[146:147], v1, s[12:13] offset:4608
        global_load_dwordx2 v[148:149], v1, s[12:13] offset:5120
        global_load_dwordx2 v[150:151], v1, s[12:13] offset:5632
        global_load_dwordx2 v[152:153], v1, s[12:13] offset:6144
        global_load_dwordx2 v[154:155], v1, s[12:13] offset:6656
        global_load_dwordx2 v[156:157], v1, s[12:13] offset:7168
        global_load_dwordx2 v[158:159], v1, s[12:13] offset:7680
        s_load_dwordx16 s[24:39], s[8:9], 0x0
        s_load_dwordx16 s[40:55], s[8:9], 0x40
        s_mov_b32 s23, 3
.Lpasses:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        global_load_dwordx2 v[160:161], v1, s[12:13] offset:8192
        global_load_dwordx2 v[162:163], v1, s[12:13] offset:8704
        global_load_dwordx2 v[164:165], v1, s[12:13] offset:9216
        global_load_dwordx2 v[166:167], v1, s[12:13] offset:9728
        global_load_dwordx2 v[168:169], v1, s[12:13] offset:10240
        global_load_dwordx2 v[170:171], v1, s[12:13] offset:10752
        global_load_dwordx2 v[172:173], v1, s[12:13] offset:11264
        global_load_dwordx2 v[174:175], v1, s[12:13] offset:11776
        global_load_dwordx2 v[176:177], v1, s[12:13] offset:12288
        global_load_dwordx2 v[178:179], v1, s[12:13] offset:12800
        global_load_dwordx2 v[180:181], v1, s[12:13] offset:13312
        global_load_dwordx2 v[182:183], v1, s[12:13] offset:13824
        global_load_dwordx2 v[184:185], v1, s[12:13] offset:14336
        global_load_dwordx2 v[186:187], v1, s[12:13] offset:14848
        global_load_dwordx2 v[188:189], v1, s[12:13] offset:15360
        global_load_dwordx2 v[190:191], v1, s[12:13] offset:15872
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x80
        s_load_dwordx16 s[72:87], s[8:9], 0xc0
        v_cvt_f32_f16 v4, v128.l
        v_cvt_f32_f16 v5, v128.h
        v_cvt_f32_f16 v6, v129.l
        v_cvt_f32_f16 v7, v129.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_wait_alu 0xfffe
        s_cmp_le_u32 s18, 1
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v130.l
        v_cvt_f32_f16 v5, v130.h
        v_cvt_f32_f16 v6, v131.l
        v_cvt_f32_f16 v7, v131.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 2
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x100
        s_load_dwordx16 s[40:55], s[8:9], 0x140
        v_cvt_f32_f16 v4, v132.l
        v_cvt_f32_f16 v5, v132.h
        v_cvt_f32_f16 v6, v133.l
        v_cvt_f32_f16 v7, v133.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 3
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v134.l
        v_cvt_f32_f16 v5, v134.h
        v_cvt_f32_f16 v6, v135.l
        v_cvt_f32_f16 v7, v135.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 4
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x180
        s_load_dwordx16 s[72:87], s[8:9], 0x1c0
        v_cvt_f32_f16 v4, v136.l
        v_cvt_f32_f16 v5, v136.h
        v_cvt_f32_f16 v6, v137.l
        v_cvt_f32_f16 v7, v137.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 5
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v138.l
        v_cvt_f32_f16 v5, v138.h
        v_cvt_f32_f16 v6, v139.l
        v_cvt_f32_f16 v7, v139.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 6
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x200
        s_load_dwordx16 s[40:55], s[8:9], 0x240
        v_cvt_f32_f16 v4, v140.l
        v_cvt_f32_f16 v5, v140.h
        v_cvt_f32_f16 v6, v141.l
        v_cvt_f32_f16 v7, v141.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 7
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v142.l
        v_cvt_f32_f16 v5, v142.h
        v_cvt_f32_f16 v6, v143.l
        v_cvt_f32_f16 v7, v143.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 8
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x280
        s_load_dwordx16 s[72:87], s[8:9], 0x2c0
        v_cvt_f32_f16 v4, v144.l
        v_cvt_f32_f16 v5, v144.h
        v_cvt_f32_f16 v6, v145.l
        v_cvt_f32_f16 v7, v145.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 9
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v146.l
        v_cvt_f32_f16 v5, v146.h
        v_cvt_f32_f16 v6, v147.l
        v_cvt_f32_f16 v7, v147.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 10
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x300
        s_load_dwordx16 s[40:55], s[8:9], 0x340
        v_cvt_f32_f16 v4, v148.l
        v_cvt_f32_f16 v5, v148.h
        v_cvt_f32_f16 v6, v149.l
        v_cvt_f32_f16 v7, v149.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 11
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v150.l
        v_cvt_f32_f16 v5, v150.h
        v_cvt_f32_f16 v6, v151.l
        v_cvt_f32_f16 v7, v151.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 12
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x380
        s_load_dwordx16 s[72:87], s[8:9], 0x3c0
        v_cvt_f32_f16 v4, v152.l
        v_cvt_f32_f16 v5, v152.h
        v_cvt_f32_f16 v6, v153.l
        v_cvt_f32_f16 v7, v153.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 13
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v154.l
        v_cvt_f32_f16 v5, v154.h
        v_cvt_f32_f16 v6, v155.l
        v_cvt_f32_f16 v7, v155.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 14
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x400
        s_load_dwordx16 s[40:55], s[8:9], 0x440
        v_cvt_f32_f16 v4, v156.l
        v_cvt_f32_f16 v5, v156.h
        v_cvt_f32_f16 v6, v157.l
        v_cvt_f32_f16 v7, v157.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 15
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v158.l
        v_cvt_f32_f16 v5, v158.h
        v_cvt_f32_f16 v6, v159.l
        v_cvt_f32_f16 v7, v159.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 16
        s_cbranch_scc1 .Lstore
        s_wait_loadcnt 0x0
        global_load_dwordx2 v[128:129], v1, s[12:13] offset:16384
        global_load_dwordx2 v[130:131], v1, s[12:13] offset:16896
        global_load_dwordx2 v[132:133], v1, s[12:13] offset:17408
        global_load_dwordx2 v[134:135], v1, s[12:13] offset:17920
        global_load_dwordx2 v[136:137], v1, s[12:13] offset:18432
        global_load_dwordx2 v[138:139], v1, s[12:13] offset:18944
        global_load_dwordx2 v[140:141], v1, s[12:13] offset:19456
        global_load_dwordx2 v[142:143], v1, s[12:13] offset:19968
        global_load_dwordx2 v[144:145], v1, s[12:13] offset:20480
        global_load_dwordx2 v[146:147], v1, s[12:13] offset:20992
        global_load_dwordx2 v[148:149], v1, s[12:13] offset:21504
        global_load_dwordx2 v[150:151], v1, s[12:13] offset:22016
        global_load_dwordx2 v[152:153], v1, s[12:13] offset:22528
        global_load_dwordx2 v[154:155], v1, s[12:13] offset:23040
        global_load_dwordx2 v[156:157], v1, s[12:13] offset:23552
        global_load_dwordx2 v[158:159], v1, s[12:13] offset:24064
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x480
        s_load_dwordx16 s[72:87], s[8:9], 0x4c0
        v_cvt_f32_f16 v4, v160.l
        v_cvt_f32_f16 v5, v160.h
        v_cvt_f32_f16 v6, v161.l
        v_cvt_f32_f16 v7, v161.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 17
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v162.l
        v_cvt_f32_f16 v5, v162.h
        v_cvt_f32_f16 v6, v163.l
        v_cvt_f32_f16 v7, v163.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 18
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x500
        s_load_dwordx16 s[40:55], s[8:9], 0x540
        v_cvt_f32_f16 v4, v164.l
        v_cvt_f32_f16 v5, v164.h
        v_cvt_f32_f16 v6, v165.l
        v_cvt_f32_f16 v7, v165.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 19
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v166.l
        v_cvt_f32_f16 v5, v166.h
        v_cvt_f32_f16 v6, v167.l
        v_cvt_f32_f16 v7, v167.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 20
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x580
        s_load_dwordx16 s[72:87], s[8:9], 0x5c0
        v_cvt_f32_f16 v4, v168.l
        v_cvt_f32_f16 v5, v168.h
        v_cvt_f32_f16 v6, v169.l
        v_cvt_f32_f16 v7, v169.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 21
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v170.l
        v_cvt_f32_f16 v5, v170.h
        v_cvt_f32_f16 v6, v171.l
        v_cvt_f32_f16 v7, v171.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 22
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x600
        s_load_dwordx16 s[40:55], s[8:9], 0x640
        v_cvt_f32_f16 v4, v172.l
        v_cvt_f32_f16 v5, v172.h
        v_cvt_f32_f16 v6, v173.l
        v_cvt_f32_f16 v7, v173.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 23
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v174.l
        v_cvt_f32_f16 v5, v174.h
        v_cvt_f32_f16 v6, v175.l
        v_cvt_f32_f16 v7, v175.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 24
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x680
        s_load_dwordx16 s[72:87], s[8:9], 0x6c0
        v_cvt_f32_f16 v4, v176.l
        v_cvt_f32_f16 v5, v176.h
        v_cvt_f32_f16 v6, v177.l
        v_cvt_f32_f16 v7, v177.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 25
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v178.l
        v_cvt_f32_f16 v5, v178.h
        v_cvt_f32_f16 v6, v179.l
        v_cvt_f32_f16 v7, v179.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 26
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x700
        s_load_dwordx16 s[40:55], s[8:9], 0x740
        v_cvt_f32_f16 v4, v180.l
        v_cvt_f32_f16 v5, v180.h
        v_cvt_f32_f16 v6, v181.l
        v_cvt_f32_f16 v7, v181.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 27
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v182.l
        v_cvt_f32_f16 v5, v182.h
        v_cvt_f32_f16 v6, v183.l
        v_cvt_f32_f16 v7, v183.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 28
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x780
        s_load_dwordx16 s[72:87], s[8:9], 0x7c0
        v_cvt_f32_f16 v4, v184.l
        v_cvt_f32_f16 v5, v184.h
        v_cvt_f32_f16 v6, v185.l
        v_cvt_f32_f16 v7, v185.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 29
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v186.l
        v_cvt_f32_f16 v5, v186.h
        v_cvt_f32_f16 v6, v187.l
        v_cvt_f32_f16 v7, v187.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 30
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x800
        s_load_dwordx16 s[40:55], s[8:9], 0x840
        v_cvt_f32_f16 v4, v188.l
        v_cvt_f32_f16 v5, v188.h
        v_cvt_f32_f16 v6, v189.l
        v_cvt_f32_f16 v7, v189.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 31
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v190.l
        v_cvt_f32_f16 v5, v190.h
        v_cvt_f32_f16 v6, v191.l
        v_cvt_f32_f16 v7, v191.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 32
        s_cbranch_scc1 .Lstore
        s_sub_u32 s18, s18, 32
        v_add_nc_u32 v1, 16384, v1
        s_add_u32 s8, s8, 2048
        s_addc_u32 s9, s9, 0
        s_sub_u32 s23, s23, 1
        s_cmp_lg_u32 s23, 0
        s_cbranch_scc1 .Lpasses
        s_wait_loadcnt 0x0
        global_load_dwordx2 v[160:161], v1, s[12:13] offset:8192
        global_load_dwordx2 v[162:163], v1, s[12:13] offset:8704
        global_load_dwordx2 v[164:165], v1, s[12:13] offset:9216
        global_load_dwordx2 v[166:167], v1, s[12:13] offset:9728
        global_load_dwordx2 v[168:169], v1, s[12:13] offset:10240
        global_load_dwordx2 v[170:171], v1, s[12:13] offset:10752
        global_load_dwordx2 v[172:173], v1, s[12:13] offset:11264
        global_load_dwordx2 v[174:175], v1, s[12:13] offset:11776
        global_load_dwordx2 v[176:177], v1, s[12:13] offset:12288
        global_load_dwordx2 v[178:179], v1, s[12:13] offset:12800
        global_load_dwordx2 v[180:181], v1, s[12:13] offset:13312
        global_load_dwordx2 v[182:183], v1, s[12:13] offset:13824
        global_load_dwordx2 v[184:185], v1, s[12:13] offset:14336
        global_load_dwordx2 v[186:187], v1, s[12:13] offset:14848
        global_load_dwordx2 v[188:189], v1, s[12:13] offset:15360
        global_load_dwordx2 v[190:191], v1, s[12:13] offset:15872
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x80
        s_load_dwordx16 s[72:87], s[8:9], 0xc0
        v_cvt_f32_f16 v4, v128.l
        v_cvt_f32_f16 v5, v128.h
        v_cvt_f32_f16 v6, v129.l
        v_cvt_f32_f16 v7, v129.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_wait_alu 0xfffe
        s_cmp_le_u32 s18, 1
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v130.l
        v_cvt_f32_f16 v5, v130.h
        v_cvt_f32_f16 v6, v131.l
        v_cvt_f32_f16 v7, v131.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 2
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x100
        s_load_dwordx16 s[40:55], s[8:9], 0x140
        v_cvt_f32_f16 v4, v132.l
        v_cvt_f32_f16 v5, v132.h
        v_cvt_f32_f16 v6, v133.l
        v_cvt_f32_f16 v7, v133.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 3
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v134.l
        v_cvt_f32_f16 v5, v134.h
        v_cvt_f32_f16 v6, v135.l
        v_cvt_f32_f16 v7, v135.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 4
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x180
        s_load_dwordx16 s[72:87], s[8:9], 0x1c0
        v_cvt_f32_f16 v4, v136.l
        v_cvt_f32_f16 v5, v136.h
        v_cvt_f32_f16 v6, v137.l
        v_cvt_f32_f16 v7, v137.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 5
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v138.l
        v_cvt_f32_f16 v5, v138.h
        v_cvt_f32_f16 v6, v139.l
        v_cvt_f32_f16 v7, v139.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 6
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x200
        s_load_dwordx16 s[40:55], s[8:9], 0x240
        v_cvt_f32_f16 v4, v140.l
        v_cvt_f32_f16 v5, v140.h
        v_cvt_f32_f16 v6, v141.l
        v_cvt_f32_f16 v7, v141.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 7
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v142.l
        v_cvt_f32_f16 v5, v142.h
        v_cvt_f32_f16 v6, v143.l
        v_cvt_f32_f16 v7, v143.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 8
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x280
        s_load_dwordx16 s[72:87], s[8:9], 0x2c0
        v_cvt_f32_f16 v4, v144.l
        v_cvt_f32_f16 v5, v144.h
        v_cvt_f32_f16 v6, v145.l
        v_cvt_f32_f16 v7, v145.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 9
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v146.l
        v_cvt_f32_f16 v5, v146.h
        v_cvt_f32_f16 v6, v147.l
        v_cvt_f32_f16 v7, v147.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 10
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x300
        s_load_dwordx16 s[40:55], s[8:9], 0x340
        v_cvt_f32_f16 v4, v148.l
        v_cvt_f32_f16 v5, v148.h
        v_cvt_f32_f16 v6, v149.l
        v_cvt_f32_f16 v7, v149.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 11
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v150.l
        v_cvt_f32_f16 v5, v150.h
        v_cvt_f32_f16 v6, v151.l
        v_cvt_f32_f16 v7, v151.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 12
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x380
        s_load_dwordx16 s[72:87], s[8:9], 0x3c0
        v_cvt_f32_f16 v4, v152.l
        v_cvt_f32_f16 v5, v152.h
        v_cvt_f32_f16 v6, v153.l
        v_cvt_f32_f16 v7, v153.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 13
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v154.l
        v_cvt_f32_f16 v5, v154.h
        v_cvt_f32_f16 v6, v155.l
        v_cvt_f32_f16 v7, v155.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 14
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x400
        s_load_dwordx16 s[40:55], s[8:9], 0x440
        v_cvt_f32_f16 v4, v156.l
        v_cvt_f32_f16 v5, v156.h
        v_cvt_f32_f16 v6, v157.l
        v_cvt_f32_f16 v7, v157.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 15
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v158.l
        v_cvt_f32_f16 v5, v158.h
        v_cvt_f32_f16 v6, v159.l
        v_cvt_f32_f16 v7, v159.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 16
        s_cbranch_scc1 .Lstore
        s_wait_loadcnt 0x0
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x480
        s_load_dwordx16 s[72:87], s[8:9], 0x4c0
        v_cvt_f32_f16 v4, v160.l
        v_cvt_f32_f16 v5, v160.h
        v_cvt_f32_f16 v6, v161.l
        v_cvt_f32_f16 v7, v161.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 17
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v162.l
        v_cvt_f32_f16 v5, v162.h
        v_cvt_f32_f16 v6, v163.l
        v_cvt_f32_f16 v7, v163.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 18
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x500
        s_load_dwordx16 s[40:55], s[8:9], 0x540
        v_cvt_f32_f16 v4, v164.l
        v_cvt_f32_f16 v5, v164.h
        v_cvt_f32_f16 v6, v165.l
        v_cvt_f32_f16 v7, v165.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 19
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v166.l
        v_cvt_f32_f16 v5, v166.h
        v_cvt_f32_f16 v6, v167.l
        v_cvt_f32_f16 v7, v167.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 20
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x580
        s_load_dwordx16 s[72:87], s[8:9], 0x5c0
        v_cvt_f32_f16 v4, v168.l
        v_cvt_f32_f16 v5, v168.h
        v_cvt_f32_f16 v6, v169.l
        v_cvt_f32_f16 v7, v169.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 21
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v170.l
        v_cvt_f32_f16 v5, v170.h
        v_cvt_f32_f16 v6, v171.l
        v_cvt_f32_f16 v7, v171.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 22
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x600
        s_load_dwordx16 s[40:55], s[8:9], 0x640
        v_cvt_f32_f16 v4, v172.l
        v_cvt_f32_f16 v5, v172.h
        v_cvt_f32_f16 v6, v173.l
        v_cvt_f32_f16 v7, v173.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 23
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v174.l
        v_cvt_f32_f16 v5, v174.h
        v_cvt_f32_f16 v6, v175.l
        v_cvt_f32_f16 v7, v175.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 24
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x680
        s_load_dwordx16 s[72:87], s[8:9], 0x6c0
        v_cvt_f32_f16 v4, v176.l
        v_cvt_f32_f16 v5, v176.h
        v_cvt_f32_f16 v6, v177.l
        v_cvt_f32_f16 v7, v177.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 25
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v178.l
        v_cvt_f32_f16 v5, v178.h
        v_cvt_f32_f16 v6, v179.l
        v_cvt_f32_f16 v7, v179.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 26
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[8:9], 0x700
        s_load_dwordx16 s[40:55], s[8:9], 0x740
        v_cvt_f32_f16 v4, v180.l
        v_cvt_f32_f16 v5, v180.h
        v_cvt_f32_f16 v6, v181.l
        v_cvt_f32_f16 v7, v181.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 27
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v182.l
        v_cvt_f32_f16 v5, v182.h
        v_cvt_f32_f16 v6, v183.l
        v_cvt_f32_f16 v7, v183.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
        s_cmp_le_u32 s18, 28
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[56:71], s[8:9], 0x780
        s_load_dwordx16 s[72:87], s[8:9], 0x7c0
        v_cvt_f32_f16 v4, v184.l
        v_cvt_f32_f16 v5, v184.h
        v_cvt_f32_f16 v6, v185.l
        v_cvt_f32_f16 v7, v185.h
        v_dual_fmac_f32 v64, s24, v4 :: v_dual_fmac_f32 v65, s25, v4
        v_dual_fmac_f32 v66, s24, v5 :: v_dual_fmac_f32 v67, s25, v5
        v_dual_fmac_f32 v68, s24, v6 :: v_dual_fmac_f32 v69, s25, v6
        v_dual_fmac_f32 v70, s24, v7 :: v_dual_fmac_f32 v71, s25, v7
        v_dual_fmac_f32 v72, s26, v4 :: v_dual_fmac_f32 v73, s27, v4
        v_dual_fmac_f32 v74, s26, v5 :: v_dual_fmac_f32 v75, s27, v5
        v_dual_fmac_f32 v76, s26, v6 :: v_dual_fmac_f32 v77, s27, v6
        v_dual_fmac_f32 v78, s26, v7 :: v_dual_fmac_f32 v79, s27, v7
        v_dual_fmac_f32 v80, s28, v4 :: v_dual_fmac_f32 v81, s29, v4
        v_dual_fmac_f32 v82, s28, v5 :: v_dual_fmac_f32 v83, s29, v5
        v_dual_fmac_f32 v84, s28, v6 :: v_dual_fmac_f32 v85, s29, v6
        v_dual_fmac_f32 v86, s28, v7 :: v_dual_fmac_f32 v87, s29, v7
        v_dual_fmac_f32 v88, s30, v4 :: v_dual_fmac_f32 v89, s31, v4
        v_dual_fmac_f32 v90, s30, v5 :: v_dual_fmac_f32 v91, s31, v5
        v_dual_fmac_f32 v92, s30, v6 :: v_dual_fmac_f32 v93, s31, v6
        v_dual_fmac_f32 v94, s30, v7 :: v_dual_fmac_f32 v95, s31, v7
        v_dual_fmac_f32 v96, s32, v4 :: v_dual_fmac_f32 v97, s33, v4
        v_dual_fmac_f32 v98, s32, v5 :: v_dual_fmac_f32 v99, s33, v5
        v_dual_fmac_f32 v100, s32, v6 :: v_dual_fmac_f32 v101, s33, v6
        v_dual_fmac_f32 v102, s32, v7 :: v_dual_fmac_f32 v103, s33, v7
        v_dual_fmac_f32 v104, s34, v4 :: v_dual_fmac_f32 v105, s35, v4
        v_dual_fmac_f32 v106, s34, v5 :: v_dual_fmac_f32 v107, s35, v5
        v_dual_fmac_f32 v108, s34, v6 :: v_dual_fmac_f32 v109, s35, v6
        v_dual_fmac_f32 v110, s34, v7 :: v_dual_fmac_f32 v111, s35, v7
        v_dual_fmac_f32 v112, s36, v4 :: v_dual_fmac_f32 v113, s37, v4
        v_dual_fmac_f32 v114, s36, v5 :: v_dual_fmac_f32 v115, s37, v5
        v_dual_fmac_f32 v116, s36, v6 :: v_dual_fmac_f32 v117, s37, v6
        v_dual_fmac_f32 v118, s36, v7 :: v_dual_fmac_f32 v119, s37, v7
        v_dual_fmac_f32 v120, s38, v4 :: v_dual_fmac_f32 v121, s39, v4
        v_dual_fmac_f32 v122, s38, v5 :: v_dual_fmac_f32 v123, s39, v5
        v_dual_fmac_f32 v124, s38, v6 :: v_dual_fmac_f32 v125, s39, v6
        v_dual_fmac_f32 v126, s38, v7 :: v_dual_fmac_f32 v127, s39, v7
        s_cmp_le_u32 s18, 29
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v186.l
        v_cvt_f32_f16 v5, v186.h
        v_cvt_f32_f16 v6, v187.l
        v_cvt_f32_f16 v7, v187.h
        v_dual_fmac_f32 v64, s40, v4 :: v_dual_fmac_f32 v65, s41, v4
        v_dual_fmac_f32 v66, s40, v5 :: v_dual_fmac_f32 v67, s41, v5
        v_dual_fmac_f32 v68, s40, v6 :: v_dual_fmac_f32 v69, s41, v6
        v_dual_fmac_f32 v70, s40, v7 :: v_dual_fmac_f32 v71, s41, v7
        v_dual_fmac_f32 v72, s42, v4 :: v_dual_fmac_f32 v73, s43, v4
        v_dual_fmac_f32 v74, s42, v5 :: v_dual_fmac_f32 v75, s43, v5
        v_dual_fmac_f32 v76, s42, v6 :: v_dual_fmac_f32 v77, s43, v6
        v_dual_fmac_f32 v78, s42, v7 :: v_dual_fmac_f32 v79, s43, v7
        v_dual_fmac_f32 v80, s44, v4 :: v_dual_fmac_f32 v81, s45, v4
        v_dual_fmac_f32 v82, s44, v5 :: v_dual_fmac_f32 v83, s45, v5
        v_dual_fmac_f32 v84, s44, v6 :: v_dual_fmac_f32 v85, s45, v6
        v_dual_fmac_f32 v86, s44, v7 :: v_dual_fmac_f32 v87, s45, v7
        v_dual_fmac_f32 v88, s46, v4 :: v_dual_fmac_f32 v89, s47, v4
        v_dual_fmac_f32 v90, s46, v5 :: v_dual_fmac_f32 v91, s47, v5
        v_dual_fmac_f32 v92, s46, v6 :: v_dual_fmac_f32 v93, s47, v6
        v_dual_fmac_f32 v94, s46, v7 :: v_dual_fmac_f32 v95, s47, v7
        v_dual_fmac_f32 v96, s48, v4 :: v_dual_fmac_f32 v97, s49, v4
        v_dual_fmac_f32 v98, s48, v5 :: v_dual_fmac_f32 v99, s49, v5
        v_dual_fmac_f32 v100, s48, v6 :: v_dual_fmac_f32 v101, s49, v6
        v_dual_fmac_f32 v102, s48, v7 :: v_dual_fmac_f32 v103, s49, v7
        v_dual_fmac_f32 v104, s50, v4 :: v_dual_fmac_f32 v105, s51, v4
        v_dual_fmac_f32 v106, s50, v5 :: v_dual_fmac_f32 v107, s51, v5
        v_dual_fmac_f32 v108, s50, v6 :: v_dual_fmac_f32 v109, s51, v6
        v_dual_fmac_f32 v110, s50, v7 :: v_dual_fmac_f32 v111, s51, v7
        v_dual_fmac_f32 v112, s52, v4 :: v_dual_fmac_f32 v113, s53, v4
        v_dual_fmac_f32 v114, s52, v5 :: v_dual_fmac_f32 v115, s53, v5
        v_dual_fmac_f32 v116, s52, v6 :: v_dual_fmac_f32 v117, s53, v6
        v_dual_fmac_f32 v118, s52, v7 :: v_dual_fmac_f32 v119, s53, v7
        v_dual_fmac_f32 v120, s54, v4 :: v_dual_fmac_f32 v121, s55, v4
        v_dual_fmac_f32 v122, s54, v5 :: v_dual_fmac_f32 v123, s55, v5
        v_dual_fmac_f32 v124, s54, v6 :: v_dual_fmac_f32 v125, s55, v6
        v_dual_fmac_f32 v126, s54, v7 :: v_dual_fmac_f32 v127, s55, v7
        s_cmp_le_u32 s18, 30
        s_cbranch_scc1 .Lstore
        s_wait_kmcnt 0x0
        v_cvt_f32_f16 v4, v188.l
        v_cvt_f32_f16 v5, v188.h
        v_cvt_f32_f16 v6, v189.l
        v_cvt_f32_f16 v7, v189.h
        v_dual_fmac_f32 v64, s56, v4 :: v_dual_fmac_f32 v65, s57, v4
        v_dual_fmac_f32 v66, s56, v5 :: v_dual_fmac_f32 v67, s57, v5
        v_dual_fmac_f32 v68, s56, v6 :: v_dual_fmac_f32 v69, s57, v6
        v_dual_fmac_f32 v70, s56, v7 :: v_dual_fmac_f32 v71, s57, v7
        v_dual_fmac_f32 v72, s58, v4 :: v_dual_fmac_f32 v73, s59, v4
        v_dual_fmac_f32 v74, s58, v5 :: v_dual_fmac_f32 v75, s59, v5
        v_dual_fmac_f32 v76, s58, v6 :: v_dual_fmac_f32 v77, s59, v6
        v_dual_fmac_f32 v78, s58, v7 :: v_dual_fmac_f32 v79, s59, v7
        v_dual_fmac_f32 v80, s60, v4 :: v_dual_fmac_f32 v81, s61, v4
        v_dual_fmac_f32 v82, s60, v5 :: v_dual_fmac_f32 v83, s61, v5
        v_dual_fmac_f32 v84, s60, v6 :: v_dual_fmac_f32 v85, s61, v6
        v_dual_fmac_f32 v86, s60, v7 :: v_dual_fmac_f32 v87, s61, v7
        v_dual_fmac_f32 v88, s62, v4 :: v_dual_fmac_f32 v89, s63, v4
        v_dual_fmac_f32 v90, s62, v5 :: v_dual_fmac_f32 v91, s63, v5
        v_dual_fmac_f32 v92, s62, v6 :: v_dual_fmac_f32 v93, s63, v6
        v_dual_fmac_f32 v94, s62, v7 :: v_dual_fmac_f32 v95, s63, v7
        v_dual_fmac_f32 v96, s64, v4 :: v_dual_fmac_f32 v97, s65, v4
        v_dual_fmac_f32 v98, s64, v5 :: v_dual_fmac_f32 v99, s65, v5
        v_dual_fmac_f32 v100, s64, v6 :: v_dual_fmac_f32 v101, s65, v6
        v_dual_fmac_f32 v102, s64, v7 :: v_dual_fmac_f32 v103, s65, v7
        v_dual_fmac_f32 v104, s66, v4 :: v_dual_fmac_f32 v105, s67, v4
        v_dual_fmac_f32 v106, s66, v5 :: v_dual_fmac_f32 v107, s67, v5
        v_dual_fmac_f32 v108, s66, v6 :: v_dual_fmac_f32 v109, s67, v6
        v_dual_fmac_f32 v110, s66, v7 :: v_dual_fmac_f32 v111, s67, v7
        v_dual_fmac_f32 v112, s68, v4 :: v_dual_fmac_f32 v113, s69, v4
        v_dual_fmac_f32 v114, s68, v5 :: v_dual_fmac_f32 v115, s69, v5
        v_dual_fmac_f32 v116, s68, v6 :: v_dual_fmac_f32 v117, s69, v6
        v_dual_fmac_f32 v118, s68, v7 :: v_dual_fmac_f32 v119, s69, v7
        v_dual_fmac_f32 v120, s70, v4 :: v_dual_fmac_f32 v121, s71, v4
        v_dual_fmac_f32 v122, s70, v5 :: v_dual_fmac_f32 v123, s71, v5
        v_dual_fmac_f32 v124, s70, v6 :: v_dual_fmac_f32 v125, s71, v6
        v_dual_fmac_f32 v126, s70, v7 :: v_dual_fmac_f32 v127, s71, v7
        s_cmp_le_u32 s18, 31
        s_cbranch_scc1 .Lstore
        v_cvt_f32_f16 v4, v190.l
        v_cvt_f32_f16 v5, v190.h
        v_cvt_f32_f16 v6, v191.l
        v_cvt_f32_f16 v7, v191.h
        v_dual_fmac_f32 v64, s72, v4 :: v_dual_fmac_f32 v65, s73, v4
        v_dual_fmac_f32 v66, s72, v5 :: v_dual_fmac_f32 v67, s73, v5
        v_dual_fmac_f32 v68, s72, v6 :: v_dual_fmac_f32 v69, s73, v6
        v_dual_fmac_f32 v70, s72, v7 :: v_dual_fmac_f32 v71, s73, v7
        v_dual_fmac_f32 v72, s74, v4 :: v_dual_fmac_f32 v73, s75, v4
        v_dual_fmac_f32 v74, s74, v5 :: v_dual_fmac_f32 v75, s75, v5
        v_dual_fmac_f32 v76, s74, v6 :: v_dual_fmac_f32 v77, s75, v6
        v_dual_fmac_f32 v78, s74, v7 :: v_dual_fmac_f32 v79, s75, v7
        v_dual_fmac_f32 v80, s76, v4 :: v_dual_fmac_f32 v81, s77, v4
        v_dual_fmac_f32 v82, s76, v5 :: v_dual_fmac_f32 v83, s77, v5
        v_dual_fmac_f32 v84, s76, v6 :: v_dual_fmac_f32 v85, s77, v6
        v_dual_fmac_f32 v86, s76, v7 :: v_dual_fmac_f32 v87, s77, v7
        v_dual_fmac_f32 v88, s78, v4 :: v_dual_fmac_f32 v89, s79, v4
        v_dual_fmac_f32 v90, s78, v5 :: v_dual_fmac_f32 v91, s79, v5
        v_dual_fmac_f32 v92, s78, v6 :: v_dual_fmac_f32 v93, s79, v6
        v_dual_fmac_f32 v94, s78, v7 :: v_dual_fmac_f32 v95, s79, v7
        v_dual_fmac_f32 v96, s80, v4 :: v_dual_fmac_f32 v97, s81, v4
        v_dual_fmac_f32 v98, s80, v5 :: v_dual_fmac_f32 v99, s81, v5
        v_dual_fmac_f32 v100, s80, v6 :: v_dual_fmac_f32 v101, s81, v6
        v_dual_fmac_f32 v102, s80, v7 :: v_dual_fmac_f32 v103, s81, v7
        v_dual_fmac_f32 v104, s82, v4 :: v_dual_fmac_f32 v105, s83, v4
        v_dual_fmac_f32 v106, s82, v5 :: v_dual_fmac_f32 v107, s83, v5
        v_dual_fmac_f32 v108, s82, v6 :: v_dual_fmac_f32 v109, s83, v6
        v_dual_fmac_f32 v110, s82, v7 :: v_dual_fmac_f32 v111, s83, v7
        v_dual_fmac_f32 v112, s84, v4 :: v_dual_fmac_f32 v113, s85, v4
        v_dual_fmac_f32 v114, s84, v5 :: v_dual_fmac_f32 v115, s85, v5
        v_dual_fmac_f32 v116, s84, v6 :: v_dual_fmac_f32 v117, s85, v6
        v_dual_fmac_f32 v118, s84, v7 :: v_dual_fmac_f32 v119, s85, v7
        v_dual_fmac_f32 v120, s86, v4 :: v_dual_fmac_f32 v121, s87, v4
        v_dual_fmac_f32 v122, s86, v5 :: v_dual_fmac_f32 v123, s87, v5
        v_dual_fmac_f32 v124, s86, v6 :: v_dual_fmac_f32 v125, s87, v6
        v_dual_fmac_f32 v126, s86, v7 :: v_dual_fmac_f32 v127, s87, v7
.Lstore:
        // a lane's four columns of a head lie side by side in the row
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_mul_i32 s46, s16, 16384
        s_wait_alu 0xfffe
        s_add_u32 s10, s10, s46
        s_addc_u32 s11, s11, 0
        s_lshl_b32 s22, s17, 9
        v_lshlrev_b32 v1, 4, v0
        v_add_nc_u32 v1, s22, v1
        v_mov_b32 v4, v64
        v_mov_b32 v5, v66
        v_mov_b32 v6, v68
        v_mov_b32 v7, v70
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:0
        v_mov_b32 v4, v65
        v_mov_b32 v5, v67
        v_mov_b32 v6, v69
        v_mov_b32 v7, v71
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:1024
        v_mov_b32 v4, v72
        v_mov_b32 v5, v74
        v_mov_b32 v6, v76
        v_mov_b32 v7, v78
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:2048
        v_mov_b32 v4, v73
        v_mov_b32 v5, v75
        v_mov_b32 v6, v77
        v_mov_b32 v7, v79
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:3072
        v_mov_b32 v4, v80
        v_mov_b32 v5, v82
        v_mov_b32 v6, v84
        v_mov_b32 v7, v86
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:4096
        v_mov_b32 v4, v81
        v_mov_b32 v5, v83
        v_mov_b32 v6, v85
        v_mov_b32 v7, v87
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:5120
        v_mov_b32 v4, v88
        v_mov_b32 v5, v90
        v_mov_b32 v6, v92
        v_mov_b32 v7, v94
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:6144
        v_mov_b32 v4, v89
        v_mov_b32 v5, v91
        v_mov_b32 v6, v93
        v_mov_b32 v7, v95
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:7168
        v_mov_b32 v4, v96
        v_mov_b32 v5, v98
        v_mov_b32 v6, v100
        v_mov_b32 v7, v102
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:8192
        v_mov_b32 v4, v97
        v_mov_b32 v5, v99
        v_mov_b32 v6, v101
        v_mov_b32 v7, v103
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:9216
        v_mov_b32 v4, v104
        v_mov_b32 v5, v106
        v_mov_b32 v6, v108
        v_mov_b32 v7, v110
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:10240
        v_mov_b32 v4, v105
        v_mov_b32 v5, v107
        v_mov_b32 v6, v109
        v_mov_b32 v7, v111
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:11264
        v_mov_b32 v4, v112
        v_mov_b32 v5, v114
        v_mov_b32 v6, v116
        v_mov_b32 v7, v118
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:12288
        v_mov_b32 v4, v113
        v_mov_b32 v5, v115
        v_mov_b32 v6, v117
        v_mov_b32 v7, v119
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:13312
        v_mov_b32 v4, v120
        v_mov_b32 v5, v122
        v_mov_b32 v6, v124
        v_mov_b32 v7, v126
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:14336
        v_mov_b32 v4, v121
        v_mov_b32 v5, v123
        v_mov_b32 v6, v125
        v_mov_b32 v7, v127
        global_store_dwordx4 v1, v[4:7], s[10:11] offset:15360
        s_endpgm
