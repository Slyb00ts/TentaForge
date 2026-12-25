// =============================================================================
// File: nano_int16_quantize_gfx1201_v1.s
// Description: Q16B32 token tiles of sixteen rows from FP32 rows, eight blocks a wave.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_int16_quantize_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_mov_b32 s60, 0x4b400080
        s_mov_b32 s76, 0x76543210
        s_mov_b32 s77, 0xfedcba98
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s16, ttmp9, s13
        s_cmp_eq_u32 s12, 1
        s_cselect_b32 s16, ttmp9, s16
        s_mul_i32 s17, s16, s12
        s_sub_u32 s17, ttmp9, s17
        // v1 the slot, v2 the source row, v3 the lane's half
        v_and_b32 v1, 15, v0
        s_lshl_b32 s18, s16, 4
        v_or_b32 v1, s18, v1
        v_lshrrev_b32 v3, 4, v0
        v_mov_b32 v2, v1
        v_cmp_gt_u32 vcc_lo, s11, v1
        s_mov_b32 s20, vcc_lo
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lplain
        v_cndmask_b32 v4, 0, v1, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v2, v4, s[8:9]
        s_wait_loadcnt 0x0
        v_cmp_eq_u32 vcc_lo, -2, v2
        s_cbranch_vccnz .Ldone
        v_cmp_ne_u32 vcc_lo, -1, v2
        s_and_b32 s20, s20, vcc_lo
.Lplain:
        // v4 and v5 the lane's two runs of eight values, v6 its codes, v7 its scale
        v_cndmask_b32_e64 v2, 0, v2, s20
        v_mul_lo_u32 v2, v2, s14
        s_lshl_b32 s18, s17, 10
        s_wait_alu 0xfffe
        v_add_nc_u32 v2, s18, v2
        v_lshl_add_u32 v4, v3, 5, v2
        v_add_nc_u32 v5, 64, v4
        s_mul_i32 s18, s16, s10
        s_lshl_b32 s19, s17, 3
        s_wait_alu 0xfffe
        s_add_u32 s18, s18, s19
        s_wait_alu 0xfffe
        s_mul_hi_u32 s19, s18, 1088
        s_mul_i32 s18, s18, 1088
        s_wait_alu 0xfffe
        s_add_u32 s6, s6, s18
        s_addc_u32 s7, s7, s19
        v_lshlrev_b32 v6, 4, v0
        v_lshlrev_b32 v7, 2, v0
        v_mov_b32 v60, 0x46fefe00
        v_mov_b32 v61, 0
        global_load_dwordx4 v[64:67], v4, s[4:5] offset:0
        global_load_dwordx4 v[68:71], v4, s[4:5] offset:16
        global_load_dwordx4 v[72:75], v5, s[4:5] offset:0
        global_load_dwordx4 v[76:79], v5, s[4:5] offset:16
        global_load_dwordx4 v[80:83], v4, s[4:5] offset:128
        global_load_dwordx4 v[84:87], v4, s[4:5] offset:144
        global_load_dwordx4 v[88:91], v5, s[4:5] offset:128
        global_load_dwordx4 v[92:95], v5, s[4:5] offset:144
        global_load_dwordx4 v[96:99], v4, s[4:5] offset:256
        global_load_dwordx4 v[100:103], v4, s[4:5] offset:272
        global_load_dwordx4 v[104:107], v5, s[4:5] offset:256
        global_load_dwordx4 v[108:111], v5, s[4:5] offset:272
        global_load_dwordx4 v[112:115], v4, s[4:5] offset:384
        global_load_dwordx4 v[116:119], v4, s[4:5] offset:400
        global_load_dwordx4 v[120:123], v5, s[4:5] offset:384
        global_load_dwordx4 v[124:127], v5, s[4:5] offset:400
        global_load_dwordx4 v[128:131], v4, s[4:5] offset:512
        global_load_dwordx4 v[132:135], v4, s[4:5] offset:528
        global_load_dwordx4 v[136:139], v5, s[4:5] offset:512
        global_load_dwordx4 v[140:143], v5, s[4:5] offset:528
        global_load_dwordx4 v[144:147], v4, s[4:5] offset:640
        global_load_dwordx4 v[148:151], v4, s[4:5] offset:656
        global_load_dwordx4 v[152:155], v5, s[4:5] offset:640
        global_load_dwordx4 v[156:159], v5, s[4:5] offset:656
        global_load_dwordx4 v[160:163], v4, s[4:5] offset:768
        global_load_dwordx4 v[164:167], v4, s[4:5] offset:784
        global_load_dwordx4 v[168:171], v5, s[4:5] offset:768
        global_load_dwordx4 v[172:175], v5, s[4:5] offset:784
        global_load_dwordx4 v[176:179], v4, s[4:5] offset:896
        global_load_dwordx4 v[180:183], v4, s[4:5] offset:912
        global_load_dwordx4 v[184:187], v5, s[4:5] offset:896
        global_load_dwordx4 v[188:191], v5, s[4:5] offset:912
        s_wait_loadcnt 0x1c
        v_maximum3_f32 v8, |v64|, |v65|, |v66|
        v_maximum3_f32 v8, v8, |v67|, |v68|
        v_maximum3_f32 v8, v8, |v69|, |v70|
        v_maximum3_f32 v8, v8, |v71|, |v72|
        v_maximum3_f32 v8, v8, |v73|, |v74|
        v_maximum3_f32 v8, v8, |v75|, |v76|
        v_maximum3_f32 v8, v8, |v77|, |v78|
        v_maximum_f32 v8, v8, |v79|
        v_permlanex16_b32 v9, v8, s76, s77
        v_maximum_f32 v8, v8, v9
        v_cndmask_b32_e64 v8, 0, v8, s20
        v_div_scale_f32 v11, null, v60, v60, v8
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v8, v60, v8
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v10, v11, v60, v8
        v_div_scale_f32 v11, null, v8, v8, v60
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v60, v8, v60
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v16, v11, v8, v60
        v_cmp_class_f32 s21, v8, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v8
        s_or_b32 vcc_lo, s21, s22
        v_cndmask_b32_e64 v10, v10, 0, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s21
        v_mov_b32 v17, v16
        v_dual_mul_f32 v64, v64, v16 :: v_dual_mul_f32 v65, v65, v17
        v_dual_mul_f32 v66, v66, v16 :: v_dual_mul_f32 v67, v67, v17
        v_dual_mul_f32 v68, v68, v16 :: v_dual_mul_f32 v69, v69, v17
        v_dual_mul_f32 v70, v70, v16 :: v_dual_mul_f32 v71, v71, v17
        v_dual_mul_f32 v72, v72, v16 :: v_dual_mul_f32 v73, v73, v17
        v_dual_mul_f32 v74, v74, v16 :: v_dual_mul_f32 v75, v75, v17
        v_dual_mul_f32 v76, v76, v16 :: v_dual_mul_f32 v77, v77, v17
        v_dual_mul_f32 v78, v78, v16 :: v_dual_mul_f32 v79, v79, v17
        v_dual_add_f32 v64, s60, v64 :: v_dual_add_f32 v65, s60, v65
        v_dual_add_f32 v66, s60, v66 :: v_dual_add_f32 v67, s60, v67
        v_dual_add_f32 v68, s60, v68 :: v_dual_add_f32 v69, s60, v69
        v_dual_add_f32 v70, s60, v70 :: v_dual_add_f32 v71, s60, v71
        v_dual_add_f32 v72, s60, v72 :: v_dual_add_f32 v73, s60, v73
        v_dual_add_f32 v74, s60, v74 :: v_dual_add_f32 v75, s60, v75
        v_dual_add_f32 v76, s60, v76 :: v_dual_add_f32 v77, s60, v77
        v_dual_add_f32 v78, s60, v78 :: v_dual_add_f32 v79, s60, v79
        v_perm_b32 v28, v65, v64, 0x0c0c0501
        v_perm_b32 v29, v67, v66, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v69, v68, 0x0c0c0501
        v_perm_b32 v29, v71, v70, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v73, v72, 0x0c0c0501
        v_perm_b32 v29, v75, v74, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v77, v76, 0x0c0c0501
        v_perm_b32 v29, v79, v78, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v64, v65, v64, 0x0c0c0400
        v_perm_b32 v66, v67, v66, 0x04000c0c
        v_or_b32 v20, v64, v66
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v68, v69, v68, 0x0c0c0400
        v_perm_b32 v70, v71, v70, 0x04000c0c
        v_or_b32 v21, v68, v70
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v72, v73, v72, 0x0c0c0400
        v_perm_b32 v74, v75, v74, 0x04000c0c
        v_or_b32 v22, v72, v74
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v76, v77, v76, 0x0c0c0400
        v_perm_b32 v78, v79, v78, 0x04000c0c
        v_or_b32 v23, v76, v78
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[6:7] offset:64
        global_store_dwordx4 v6, v[20:23], s[6:7] offset:576
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[6:7] offset:0
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x18
        v_maximum3_f32 v8, |v80|, |v81|, |v82|
        v_maximum3_f32 v8, v8, |v83|, |v84|
        v_maximum3_f32 v8, v8, |v85|, |v86|
        v_maximum3_f32 v8, v8, |v87|, |v88|
        v_maximum3_f32 v8, v8, |v89|, |v90|
        v_maximum3_f32 v8, v8, |v91|, |v92|
        v_maximum3_f32 v8, v8, |v93|, |v94|
        v_maximum_f32 v8, v8, |v95|
        v_permlanex16_b32 v9, v8, s76, s77
        v_maximum_f32 v8, v8, v9
        v_cndmask_b32_e64 v8, 0, v8, s20
        v_div_scale_f32 v11, null, v60, v60, v8
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v8, v60, v8
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v10, v11, v60, v8
        v_div_scale_f32 v11, null, v8, v8, v60
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v60, v8, v60
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v16, v11, v8, v60
        v_cmp_class_f32 s21, v8, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v8
        s_or_b32 vcc_lo, s21, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s22
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s21
        v_mov_b32 v17, v16
        v_dual_mul_f32 v80, v80, v16 :: v_dual_mul_f32 v81, v81, v17
        v_dual_mul_f32 v82, v82, v16 :: v_dual_mul_f32 v83, v83, v17
        v_dual_mul_f32 v84, v84, v16 :: v_dual_mul_f32 v85, v85, v17
        v_dual_mul_f32 v86, v86, v16 :: v_dual_mul_f32 v87, v87, v17
        v_dual_mul_f32 v88, v88, v16 :: v_dual_mul_f32 v89, v89, v17
        v_dual_mul_f32 v90, v90, v16 :: v_dual_mul_f32 v91, v91, v17
        v_dual_mul_f32 v92, v92, v16 :: v_dual_mul_f32 v93, v93, v17
        v_dual_mul_f32 v94, v94, v16 :: v_dual_mul_f32 v95, v95, v17
        v_dual_add_f32 v80, s60, v80 :: v_dual_add_f32 v81, s60, v81
        v_dual_add_f32 v82, s60, v82 :: v_dual_add_f32 v83, s60, v83
        v_dual_add_f32 v84, s60, v84 :: v_dual_add_f32 v85, s60, v85
        v_dual_add_f32 v86, s60, v86 :: v_dual_add_f32 v87, s60, v87
        v_dual_add_f32 v88, s60, v88 :: v_dual_add_f32 v89, s60, v89
        v_dual_add_f32 v90, s60, v90 :: v_dual_add_f32 v91, s60, v91
        v_dual_add_f32 v92, s60, v92 :: v_dual_add_f32 v93, s60, v93
        v_dual_add_f32 v94, s60, v94 :: v_dual_add_f32 v95, s60, v95
        v_perm_b32 v28, v81, v80, 0x0c0c0501
        v_perm_b32 v29, v83, v82, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v85, v84, 0x0c0c0501
        v_perm_b32 v29, v87, v86, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v89, v88, 0x0c0c0501
        v_perm_b32 v29, v91, v90, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v93, v92, 0x0c0c0501
        v_perm_b32 v29, v95, v94, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v80, v81, v80, 0x0c0c0400
        v_perm_b32 v82, v83, v82, 0x04000c0c
        v_or_b32 v20, v80, v82
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v84, v85, v84, 0x0c0c0400
        v_perm_b32 v86, v87, v86, 0x04000c0c
        v_or_b32 v21, v84, v86
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v88, v89, v88, 0x0c0c0400
        v_perm_b32 v90, v91, v90, 0x04000c0c
        v_or_b32 v22, v88, v90
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v92, v93, v92, 0x0c0c0400
        v_perm_b32 v94, v95, v94, 0x04000c0c
        v_or_b32 v23, v92, v94
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[6:7] offset:1152
        global_store_dwordx4 v6, v[20:23], s[6:7] offset:1664
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[6:7] offset:1088
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x14
        v_maximum3_f32 v8, |v96|, |v97|, |v98|
        v_maximum3_f32 v8, v8, |v99|, |v100|
        v_maximum3_f32 v8, v8, |v101|, |v102|
        v_maximum3_f32 v8, v8, |v103|, |v104|
        v_maximum3_f32 v8, v8, |v105|, |v106|
        v_maximum3_f32 v8, v8, |v107|, |v108|
        v_maximum3_f32 v8, v8, |v109|, |v110|
        v_maximum_f32 v8, v8, |v111|
        v_permlanex16_b32 v9, v8, s76, s77
        v_maximum_f32 v8, v8, v9
        v_cndmask_b32_e64 v8, 0, v8, s20
        v_div_scale_f32 v11, null, v60, v60, v8
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v8, v60, v8
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v10, v11, v60, v8
        v_div_scale_f32 v11, null, v8, v8, v60
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v60, v8, v60
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v16, v11, v8, v60
        v_cmp_class_f32 s21, v8, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v8
        s_or_b32 vcc_lo, s21, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s22
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s21
        v_mov_b32 v17, v16
        v_dual_mul_f32 v96, v96, v16 :: v_dual_mul_f32 v97, v97, v17
        v_dual_mul_f32 v98, v98, v16 :: v_dual_mul_f32 v99, v99, v17
        v_dual_mul_f32 v100, v100, v16 :: v_dual_mul_f32 v101, v101, v17
        v_dual_mul_f32 v102, v102, v16 :: v_dual_mul_f32 v103, v103, v17
        v_dual_mul_f32 v104, v104, v16 :: v_dual_mul_f32 v105, v105, v17
        v_dual_mul_f32 v106, v106, v16 :: v_dual_mul_f32 v107, v107, v17
        v_dual_mul_f32 v108, v108, v16 :: v_dual_mul_f32 v109, v109, v17
        v_dual_mul_f32 v110, v110, v16 :: v_dual_mul_f32 v111, v111, v17
        v_dual_add_f32 v96, s60, v96 :: v_dual_add_f32 v97, s60, v97
        v_dual_add_f32 v98, s60, v98 :: v_dual_add_f32 v99, s60, v99
        v_dual_add_f32 v100, s60, v100 :: v_dual_add_f32 v101, s60, v101
        v_dual_add_f32 v102, s60, v102 :: v_dual_add_f32 v103, s60, v103
        v_dual_add_f32 v104, s60, v104 :: v_dual_add_f32 v105, s60, v105
        v_dual_add_f32 v106, s60, v106 :: v_dual_add_f32 v107, s60, v107
        v_dual_add_f32 v108, s60, v108 :: v_dual_add_f32 v109, s60, v109
        v_dual_add_f32 v110, s60, v110 :: v_dual_add_f32 v111, s60, v111
        v_perm_b32 v28, v97, v96, 0x0c0c0501
        v_perm_b32 v29, v99, v98, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v101, v100, 0x0c0c0501
        v_perm_b32 v29, v103, v102, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v105, v104, 0x0c0c0501
        v_perm_b32 v29, v107, v106, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v109, v108, 0x0c0c0501
        v_perm_b32 v29, v111, v110, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v96, v97, v96, 0x0c0c0400
        v_perm_b32 v98, v99, v98, 0x04000c0c
        v_or_b32 v20, v96, v98
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v100, v101, v100, 0x0c0c0400
        v_perm_b32 v102, v103, v102, 0x04000c0c
        v_or_b32 v21, v100, v102
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v104, v105, v104, 0x0c0c0400
        v_perm_b32 v106, v107, v106, 0x04000c0c
        v_or_b32 v22, v104, v106
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v108, v109, v108, 0x0c0c0400
        v_perm_b32 v110, v111, v110, 0x04000c0c
        v_or_b32 v23, v108, v110
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[6:7] offset:2240
        global_store_dwordx4 v6, v[20:23], s[6:7] offset:2752
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[6:7] offset:2176
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x10
        v_maximum3_f32 v8, |v112|, |v113|, |v114|
        v_maximum3_f32 v8, v8, |v115|, |v116|
        v_maximum3_f32 v8, v8, |v117|, |v118|
        v_maximum3_f32 v8, v8, |v119|, |v120|
        v_maximum3_f32 v8, v8, |v121|, |v122|
        v_maximum3_f32 v8, v8, |v123|, |v124|
        v_maximum3_f32 v8, v8, |v125|, |v126|
        v_maximum_f32 v8, v8, |v127|
        v_permlanex16_b32 v9, v8, s76, s77
        v_maximum_f32 v8, v8, v9
        v_cndmask_b32_e64 v8, 0, v8, s20
        v_div_scale_f32 v11, null, v60, v60, v8
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v8, v60, v8
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v10, v11, v60, v8
        v_div_scale_f32 v11, null, v8, v8, v60
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v60, v8, v60
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v16, v11, v8, v60
        v_cmp_class_f32 s21, v8, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v8
        s_or_b32 vcc_lo, s21, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s22
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s21
        v_mov_b32 v17, v16
        v_dual_mul_f32 v112, v112, v16 :: v_dual_mul_f32 v113, v113, v17
        v_dual_mul_f32 v114, v114, v16 :: v_dual_mul_f32 v115, v115, v17
        v_dual_mul_f32 v116, v116, v16 :: v_dual_mul_f32 v117, v117, v17
        v_dual_mul_f32 v118, v118, v16 :: v_dual_mul_f32 v119, v119, v17
        v_dual_mul_f32 v120, v120, v16 :: v_dual_mul_f32 v121, v121, v17
        v_dual_mul_f32 v122, v122, v16 :: v_dual_mul_f32 v123, v123, v17
        v_dual_mul_f32 v124, v124, v16 :: v_dual_mul_f32 v125, v125, v17
        v_dual_mul_f32 v126, v126, v16 :: v_dual_mul_f32 v127, v127, v17
        v_dual_add_f32 v112, s60, v112 :: v_dual_add_f32 v113, s60, v113
        v_dual_add_f32 v114, s60, v114 :: v_dual_add_f32 v115, s60, v115
        v_dual_add_f32 v116, s60, v116 :: v_dual_add_f32 v117, s60, v117
        v_dual_add_f32 v118, s60, v118 :: v_dual_add_f32 v119, s60, v119
        v_dual_add_f32 v120, s60, v120 :: v_dual_add_f32 v121, s60, v121
        v_dual_add_f32 v122, s60, v122 :: v_dual_add_f32 v123, s60, v123
        v_dual_add_f32 v124, s60, v124 :: v_dual_add_f32 v125, s60, v125
        v_dual_add_f32 v126, s60, v126 :: v_dual_add_f32 v127, s60, v127
        v_perm_b32 v28, v113, v112, 0x0c0c0501
        v_perm_b32 v29, v115, v114, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v117, v116, 0x0c0c0501
        v_perm_b32 v29, v119, v118, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v121, v120, 0x0c0c0501
        v_perm_b32 v29, v123, v122, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v125, v124, 0x0c0c0501
        v_perm_b32 v29, v127, v126, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v112, v113, v112, 0x0c0c0400
        v_perm_b32 v114, v115, v114, 0x04000c0c
        v_or_b32 v20, v112, v114
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v116, v117, v116, 0x0c0c0400
        v_perm_b32 v118, v119, v118, 0x04000c0c
        v_or_b32 v21, v116, v118
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v120, v121, v120, 0x0c0c0400
        v_perm_b32 v122, v123, v122, 0x04000c0c
        v_or_b32 v22, v120, v122
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v124, v125, v124, 0x0c0c0400
        v_perm_b32 v126, v127, v126, 0x04000c0c
        v_or_b32 v23, v124, v126
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[6:7] offset:3328
        global_store_dwordx4 v6, v[20:23], s[6:7] offset:3840
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[6:7] offset:3264
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0xc
        v_maximum3_f32 v8, |v128|, |v129|, |v130|
        v_maximum3_f32 v8, v8, |v131|, |v132|
        v_maximum3_f32 v8, v8, |v133|, |v134|
        v_maximum3_f32 v8, v8, |v135|, |v136|
        v_maximum3_f32 v8, v8, |v137|, |v138|
        v_maximum3_f32 v8, v8, |v139|, |v140|
        v_maximum3_f32 v8, v8, |v141|, |v142|
        v_maximum_f32 v8, v8, |v143|
        v_permlanex16_b32 v9, v8, s76, s77
        v_maximum_f32 v8, v8, v9
        v_cndmask_b32_e64 v8, 0, v8, s20
        v_div_scale_f32 v11, null, v60, v60, v8
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v8, v60, v8
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v10, v11, v60, v8
        v_div_scale_f32 v11, null, v8, v8, v60
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v60, v8, v60
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v16, v11, v8, v60
        v_cmp_class_f32 s21, v8, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v8
        s_or_b32 vcc_lo, s21, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s22
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s21
        v_mov_b32 v17, v16
        v_dual_mul_f32 v128, v128, v16 :: v_dual_mul_f32 v129, v129, v17
        v_dual_mul_f32 v130, v130, v16 :: v_dual_mul_f32 v131, v131, v17
        v_dual_mul_f32 v132, v132, v16 :: v_dual_mul_f32 v133, v133, v17
        v_dual_mul_f32 v134, v134, v16 :: v_dual_mul_f32 v135, v135, v17
        v_dual_mul_f32 v136, v136, v16 :: v_dual_mul_f32 v137, v137, v17
        v_dual_mul_f32 v138, v138, v16 :: v_dual_mul_f32 v139, v139, v17
        v_dual_mul_f32 v140, v140, v16 :: v_dual_mul_f32 v141, v141, v17
        v_dual_mul_f32 v142, v142, v16 :: v_dual_mul_f32 v143, v143, v17
        v_dual_add_f32 v128, s60, v128 :: v_dual_add_f32 v129, s60, v129
        v_dual_add_f32 v130, s60, v130 :: v_dual_add_f32 v131, s60, v131
        v_dual_add_f32 v132, s60, v132 :: v_dual_add_f32 v133, s60, v133
        v_dual_add_f32 v134, s60, v134 :: v_dual_add_f32 v135, s60, v135
        v_dual_add_f32 v136, s60, v136 :: v_dual_add_f32 v137, s60, v137
        v_dual_add_f32 v138, s60, v138 :: v_dual_add_f32 v139, s60, v139
        v_dual_add_f32 v140, s60, v140 :: v_dual_add_f32 v141, s60, v141
        v_dual_add_f32 v142, s60, v142 :: v_dual_add_f32 v143, s60, v143
        v_perm_b32 v28, v129, v128, 0x0c0c0501
        v_perm_b32 v29, v131, v130, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v133, v132, 0x0c0c0501
        v_perm_b32 v29, v135, v134, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v137, v136, 0x0c0c0501
        v_perm_b32 v29, v139, v138, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v141, v140, 0x0c0c0501
        v_perm_b32 v29, v143, v142, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v128, v129, v128, 0x0c0c0400
        v_perm_b32 v130, v131, v130, 0x04000c0c
        v_or_b32 v20, v128, v130
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v132, v133, v132, 0x0c0c0400
        v_perm_b32 v134, v135, v134, 0x04000c0c
        v_or_b32 v21, v132, v134
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v136, v137, v136, 0x0c0c0400
        v_perm_b32 v138, v139, v138, 0x04000c0c
        v_or_b32 v22, v136, v138
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v140, v141, v140, 0x0c0c0400
        v_perm_b32 v142, v143, v142, 0x04000c0c
        v_or_b32 v23, v140, v142
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[6:7] offset:4416
        global_store_dwordx4 v6, v[20:23], s[6:7] offset:4928
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[6:7] offset:4352
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x8
        v_maximum3_f32 v8, |v144|, |v145|, |v146|
        v_maximum3_f32 v8, v8, |v147|, |v148|
        v_maximum3_f32 v8, v8, |v149|, |v150|
        v_maximum3_f32 v8, v8, |v151|, |v152|
        v_maximum3_f32 v8, v8, |v153|, |v154|
        v_maximum3_f32 v8, v8, |v155|, |v156|
        v_maximum3_f32 v8, v8, |v157|, |v158|
        v_maximum_f32 v8, v8, |v159|
        v_permlanex16_b32 v9, v8, s76, s77
        v_maximum_f32 v8, v8, v9
        v_cndmask_b32_e64 v8, 0, v8, s20
        v_div_scale_f32 v11, null, v60, v60, v8
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v8, v60, v8
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v10, v11, v60, v8
        v_div_scale_f32 v11, null, v8, v8, v60
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v60, v8, v60
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v16, v11, v8, v60
        v_cmp_class_f32 s21, v8, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v8
        s_or_b32 vcc_lo, s21, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s22
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s21
        v_mov_b32 v17, v16
        v_dual_mul_f32 v144, v144, v16 :: v_dual_mul_f32 v145, v145, v17
        v_dual_mul_f32 v146, v146, v16 :: v_dual_mul_f32 v147, v147, v17
        v_dual_mul_f32 v148, v148, v16 :: v_dual_mul_f32 v149, v149, v17
        v_dual_mul_f32 v150, v150, v16 :: v_dual_mul_f32 v151, v151, v17
        v_dual_mul_f32 v152, v152, v16 :: v_dual_mul_f32 v153, v153, v17
        v_dual_mul_f32 v154, v154, v16 :: v_dual_mul_f32 v155, v155, v17
        v_dual_mul_f32 v156, v156, v16 :: v_dual_mul_f32 v157, v157, v17
        v_dual_mul_f32 v158, v158, v16 :: v_dual_mul_f32 v159, v159, v17
        v_dual_add_f32 v144, s60, v144 :: v_dual_add_f32 v145, s60, v145
        v_dual_add_f32 v146, s60, v146 :: v_dual_add_f32 v147, s60, v147
        v_dual_add_f32 v148, s60, v148 :: v_dual_add_f32 v149, s60, v149
        v_dual_add_f32 v150, s60, v150 :: v_dual_add_f32 v151, s60, v151
        v_dual_add_f32 v152, s60, v152 :: v_dual_add_f32 v153, s60, v153
        v_dual_add_f32 v154, s60, v154 :: v_dual_add_f32 v155, s60, v155
        v_dual_add_f32 v156, s60, v156 :: v_dual_add_f32 v157, s60, v157
        v_dual_add_f32 v158, s60, v158 :: v_dual_add_f32 v159, s60, v159
        v_perm_b32 v28, v145, v144, 0x0c0c0501
        v_perm_b32 v29, v147, v146, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v149, v148, 0x0c0c0501
        v_perm_b32 v29, v151, v150, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v153, v152, 0x0c0c0501
        v_perm_b32 v29, v155, v154, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v157, v156, 0x0c0c0501
        v_perm_b32 v29, v159, v158, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v144, v145, v144, 0x0c0c0400
        v_perm_b32 v146, v147, v146, 0x04000c0c
        v_or_b32 v20, v144, v146
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v148, v149, v148, 0x0c0c0400
        v_perm_b32 v150, v151, v150, 0x04000c0c
        v_or_b32 v21, v148, v150
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v152, v153, v152, 0x0c0c0400
        v_perm_b32 v154, v155, v154, 0x04000c0c
        v_or_b32 v22, v152, v154
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v156, v157, v156, 0x0c0c0400
        v_perm_b32 v158, v159, v158, 0x04000c0c
        v_or_b32 v23, v156, v158
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[6:7] offset:5504
        global_store_dwordx4 v6, v[20:23], s[6:7] offset:6016
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[6:7] offset:5440
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x4
        v_maximum3_f32 v8, |v160|, |v161|, |v162|
        v_maximum3_f32 v8, v8, |v163|, |v164|
        v_maximum3_f32 v8, v8, |v165|, |v166|
        v_maximum3_f32 v8, v8, |v167|, |v168|
        v_maximum3_f32 v8, v8, |v169|, |v170|
        v_maximum3_f32 v8, v8, |v171|, |v172|
        v_maximum3_f32 v8, v8, |v173|, |v174|
        v_maximum_f32 v8, v8, |v175|
        v_permlanex16_b32 v9, v8, s76, s77
        v_maximum_f32 v8, v8, v9
        v_cndmask_b32_e64 v8, 0, v8, s20
        v_div_scale_f32 v11, null, v60, v60, v8
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v8, v60, v8
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v10, v11, v60, v8
        v_div_scale_f32 v11, null, v8, v8, v60
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v60, v8, v60
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v16, v11, v8, v60
        v_cmp_class_f32 s21, v8, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v8
        s_or_b32 vcc_lo, s21, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s22
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s21
        v_mov_b32 v17, v16
        v_dual_mul_f32 v160, v160, v16 :: v_dual_mul_f32 v161, v161, v17
        v_dual_mul_f32 v162, v162, v16 :: v_dual_mul_f32 v163, v163, v17
        v_dual_mul_f32 v164, v164, v16 :: v_dual_mul_f32 v165, v165, v17
        v_dual_mul_f32 v166, v166, v16 :: v_dual_mul_f32 v167, v167, v17
        v_dual_mul_f32 v168, v168, v16 :: v_dual_mul_f32 v169, v169, v17
        v_dual_mul_f32 v170, v170, v16 :: v_dual_mul_f32 v171, v171, v17
        v_dual_mul_f32 v172, v172, v16 :: v_dual_mul_f32 v173, v173, v17
        v_dual_mul_f32 v174, v174, v16 :: v_dual_mul_f32 v175, v175, v17
        v_dual_add_f32 v160, s60, v160 :: v_dual_add_f32 v161, s60, v161
        v_dual_add_f32 v162, s60, v162 :: v_dual_add_f32 v163, s60, v163
        v_dual_add_f32 v164, s60, v164 :: v_dual_add_f32 v165, s60, v165
        v_dual_add_f32 v166, s60, v166 :: v_dual_add_f32 v167, s60, v167
        v_dual_add_f32 v168, s60, v168 :: v_dual_add_f32 v169, s60, v169
        v_dual_add_f32 v170, s60, v170 :: v_dual_add_f32 v171, s60, v171
        v_dual_add_f32 v172, s60, v172 :: v_dual_add_f32 v173, s60, v173
        v_dual_add_f32 v174, s60, v174 :: v_dual_add_f32 v175, s60, v175
        v_perm_b32 v28, v161, v160, 0x0c0c0501
        v_perm_b32 v29, v163, v162, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v165, v164, 0x0c0c0501
        v_perm_b32 v29, v167, v166, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v169, v168, 0x0c0c0501
        v_perm_b32 v29, v171, v170, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v173, v172, 0x0c0c0501
        v_perm_b32 v29, v175, v174, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v160, v161, v160, 0x0c0c0400
        v_perm_b32 v162, v163, v162, 0x04000c0c
        v_or_b32 v20, v160, v162
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v164, v165, v164, 0x0c0c0400
        v_perm_b32 v166, v167, v166, 0x04000c0c
        v_or_b32 v21, v164, v166
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v168, v169, v168, 0x0c0c0400
        v_perm_b32 v170, v171, v170, 0x04000c0c
        v_or_b32 v22, v168, v170
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v172, v173, v172, 0x0c0c0400
        v_perm_b32 v174, v175, v174, 0x04000c0c
        v_or_b32 v23, v172, v174
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[6:7] offset:6592
        global_store_dwordx4 v6, v[20:23], s[6:7] offset:7104
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[6:7] offset:6528
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_maximum3_f32 v8, |v176|, |v177|, |v178|
        v_maximum3_f32 v8, v8, |v179|, |v180|
        v_maximum3_f32 v8, v8, |v181|, |v182|
        v_maximum3_f32 v8, v8, |v183|, |v184|
        v_maximum3_f32 v8, v8, |v185|, |v186|
        v_maximum3_f32 v8, v8, |v187|, |v188|
        v_maximum3_f32 v8, v8, |v189|, |v190|
        v_maximum_f32 v8, v8, |v191|
        v_permlanex16_b32 v9, v8, s76, s77
        v_maximum_f32 v8, v8, v9
        v_cndmask_b32_e64 v8, 0, v8, s20
        v_div_scale_f32 v11, null, v60, v60, v8
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v8, v60, v8
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v10, v11, v60, v8
        v_div_scale_f32 v11, null, v8, v8, v60
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v60, v8, v60
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v16, v11, v8, v60
        v_cmp_class_f32 s21, v8, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v8
        s_or_b32 vcc_lo, s21, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s22
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s21
        v_mov_b32 v17, v16
        v_dual_mul_f32 v176, v176, v16 :: v_dual_mul_f32 v177, v177, v17
        v_dual_mul_f32 v178, v178, v16 :: v_dual_mul_f32 v179, v179, v17
        v_dual_mul_f32 v180, v180, v16 :: v_dual_mul_f32 v181, v181, v17
        v_dual_mul_f32 v182, v182, v16 :: v_dual_mul_f32 v183, v183, v17
        v_dual_mul_f32 v184, v184, v16 :: v_dual_mul_f32 v185, v185, v17
        v_dual_mul_f32 v186, v186, v16 :: v_dual_mul_f32 v187, v187, v17
        v_dual_mul_f32 v188, v188, v16 :: v_dual_mul_f32 v189, v189, v17
        v_dual_mul_f32 v190, v190, v16 :: v_dual_mul_f32 v191, v191, v17
        v_dual_add_f32 v176, s60, v176 :: v_dual_add_f32 v177, s60, v177
        v_dual_add_f32 v178, s60, v178 :: v_dual_add_f32 v179, s60, v179
        v_dual_add_f32 v180, s60, v180 :: v_dual_add_f32 v181, s60, v181
        v_dual_add_f32 v182, s60, v182 :: v_dual_add_f32 v183, s60, v183
        v_dual_add_f32 v184, s60, v184 :: v_dual_add_f32 v185, s60, v185
        v_dual_add_f32 v186, s60, v186 :: v_dual_add_f32 v187, s60, v187
        v_dual_add_f32 v188, s60, v188 :: v_dual_add_f32 v189, s60, v189
        v_dual_add_f32 v190, s60, v190 :: v_dual_add_f32 v191, s60, v191
        v_perm_b32 v28, v177, v176, 0x0c0c0501
        v_perm_b32 v29, v179, v178, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v181, v180, 0x0c0c0501
        v_perm_b32 v29, v183, v182, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v185, v184, 0x0c0c0501
        v_perm_b32 v29, v187, v186, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v189, v188, 0x0c0c0501
        v_perm_b32 v29, v191, v190, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v176, v177, v176, 0x0c0c0400
        v_perm_b32 v178, v179, v178, 0x04000c0c
        v_or_b32 v20, v176, v178
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v180, v181, v180, 0x0c0c0400
        v_perm_b32 v182, v183, v182, 0x04000c0c
        v_or_b32 v21, v180, v182
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v184, v185, v184, 0x0c0c0400
        v_perm_b32 v186, v187, v186, 0x04000c0c
        v_or_b32 v22, v184, v186
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v188, v189, v188, 0x0c0c0400
        v_perm_b32 v190, v191, v190, 0x04000c0c
        v_or_b32 v23, v188, v190
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[6:7] offset:7680
        global_store_dwordx4 v6, v[20:23], s[6:7] offset:8192
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[6:7] offset:7616
        s_mov_b32 exec_lo, -1
.Ldone:
        s_endpgm
