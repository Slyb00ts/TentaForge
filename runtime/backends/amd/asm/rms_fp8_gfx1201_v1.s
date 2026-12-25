// =============================================================================
// File: rms_fp8_gfx1201_v1.s
// Description: Prototype gfx1201 hidden-state normalization into the W4A8 product's E4M3 operand (TF-P02-095 S17, lossy, default off): one workgroup a token holds its row in registers, takes the root mean square against the weight and the largest normalized magnitude, and writes the E4M3 codes under max|x|/448 straight into the fragment-tiled tile with the token's scale, and the half-precision tile when another product reads it.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj rms_fp8_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx2 s[16:17], s[0:1], 0x30
        s_load_dwordx2 s[30:31], s[0:1], 0x38
        s_load_dwordx4 s[32:35], s[0:1], 0x40
        s_load_dword s36, s[0:1], 0x50
        s_load_dword s37, s[0:1], 0x58
        s_load_dwordx4 s[52:55], s[0:1], 0x60
        s_load_dwordx2 s[58:59], s[0:1], 0x70
        s_wait_kmcnt 0x0
        s_cmp_lg_u64 s[58:59], 0
        s_cbranch_scc1 .Lgated
        s_mov_b32 s18, ttmp9
        s_lshr_b32 s19, s12, 3
        // the token's row
        s_mul_i32 s20, s18, s12
        s_lshl_b32 s20, s20, 2
        s_add_u32 s4, s4, s20
        s_addc_u32 s5, s5, 0
        // its place in the E4M3 tile: (t / 16) * width * 16 + (t % 16) * 8, then 128 a group
        s_lshr_b32 s21, s18, 4
        s_mul_i32 s21, s21, s12
        s_lshl_b32 s21, s21, 4
        s_and_b32 s22, s18, 15
        s_lshl_b32 s23, s22, 3
        s_add_u32 s21, s21, s23
        // and in the half-precision tile: (t / 16) * width * 32 + (t % 16) * 16, 256 a group
        s_lshr_b32 s24, s18, 4
        s_mul_i32 s24, s24, s12
        s_lshl_b32 s24, s24, 5
        s_lshl_b32 s23, s22, 4
        s_add_u32 s24, s24, s23
        v_lshlrev_b32 v1, 5, v0
        // zeros where a lane holds no group: its values and its weights, which the
        // normalized row multiplies, so a register a lane never loads is never read
        v_mov_b32 v8, 0
        v_mov_b32 v32, 0
        v_mov_b32 v9, 0
        v_mov_b32 v33, 0
        v_mov_b32 v10, 0
        v_mov_b32 v34, 0
        v_mov_b32 v11, 0
        v_mov_b32 v35, 0
        v_mov_b32 v12, 0
        v_mov_b32 v36, 0
        v_mov_b32 v13, 0
        v_mov_b32 v37, 0
        v_mov_b32 v14, 0
        v_mov_b32 v38, 0
        v_mov_b32 v15, 0
        v_mov_b32 v39, 0
        v_mov_b32 v16, 0
        v_mov_b32 v40, 0
        v_mov_b32 v17, 0
        v_mov_b32 v41, 0
        v_mov_b32 v18, 0
        v_mov_b32 v42, 0
        v_mov_b32 v19, 0
        v_mov_b32 v43, 0
        v_mov_b32 v20, 0
        v_mov_b32 v44, 0
        v_mov_b32 v21, 0
        v_mov_b32 v45, 0
        v_mov_b32 v22, 0
        v_mov_b32 v46, 0
        v_mov_b32 v23, 0
        v_mov_b32 v47, 0
        v_mov_b32 v24, 0
        v_mov_b32 v48, 0
        v_mov_b32 v25, 0
        v_mov_b32 v49, 0
        v_mov_b32 v26, 0
        v_mov_b32 v50, 0
        v_mov_b32 v27, 0
        v_mov_b32 v51, 0
        v_mov_b32 v28, 0
        v_mov_b32 v52, 0
        v_mov_b32 v29, 0
        v_mov_b32 v53, 0
        v_mov_b32 v30, 0
        v_mov_b32 v54, 0
        v_mov_b32 v31, 0
        v_mov_b32 v55, 0
        v_add_u32 v2, 0, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_load_dwordx4 v[8:11], v1, s[4:5] offset:0
        global_load_dwordx4 v[32:35], v1, s[6:7] offset:0
        global_load_dwordx4 v[12:15], v1, s[4:5] offset:16
        global_load_dwordx4 v[36:39], v1, s[6:7] offset:16
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 256, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_load_dwordx4 v[16:19], v1, s[4:5] offset:8192
        global_load_dwordx4 v[40:43], v1, s[6:7] offset:8192
        global_load_dwordx4 v[20:23], v1, s[4:5] offset:8208
        global_load_dwordx4 v[44:47], v1, s[6:7] offset:8208
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 512, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_load_dwordx4 v[24:27], v1, s[4:5] offset:16384
        global_load_dwordx4 v[48:51], v1, s[6:7] offset:16384
        global_load_dwordx4 v[28:31], v1, s[4:5] offset:16400
        global_load_dwordx4 v[52:55], v1, s[6:7] offset:16400
        s_mov_b32 exec_lo, s25
        s_wait_loadcnt 0x0
        // a token that carries a tensor-parallel exchange takes the residual plus the sum of
        // the two partials, in the order the elementwise pass adds them, and writes it back
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Lnofold
        s_cmp_ge_u32 s18, s36
        s_cbranch_scc1 .Lnofold
        s_cmp_lg_u32 s37, 0
        s_cbranch_scc1 .Lfoldfp8
        s_add_u32 s32, s32, s20
        s_addc_u32 s33, s33, 0
        s_add_u32 s34, s34, s20
        s_addc_u32 s35, s35, 0
        // zeros where a lane holds no group, as its values are
        v_mov_b32 v64, 0
        v_mov_b32 v72, 0
        v_mov_b32 v65, 0
        v_mov_b32 v73, 0
        v_mov_b32 v66, 0
        v_mov_b32 v74, 0
        v_mov_b32 v67, 0
        v_mov_b32 v75, 0
        v_mov_b32 v68, 0
        v_mov_b32 v76, 0
        v_mov_b32 v69, 0
        v_mov_b32 v77, 0
        v_mov_b32 v70, 0
        v_mov_b32 v78, 0
        v_mov_b32 v71, 0
        v_mov_b32 v79, 0
        v_mov_b32 v80, 0
        v_mov_b32 v88, 0
        v_mov_b32 v81, 0
        v_mov_b32 v89, 0
        v_mov_b32 v82, 0
        v_mov_b32 v90, 0
        v_mov_b32 v83, 0
        v_mov_b32 v91, 0
        v_mov_b32 v84, 0
        v_mov_b32 v92, 0
        v_mov_b32 v85, 0
        v_mov_b32 v93, 0
        v_mov_b32 v86, 0
        v_mov_b32 v94, 0
        v_mov_b32 v87, 0
        v_mov_b32 v95, 0
        v_mov_b32 v96, 0
        v_mov_b32 v104, 0
        v_mov_b32 v97, 0
        v_mov_b32 v105, 0
        v_mov_b32 v98, 0
        v_mov_b32 v106, 0
        v_mov_b32 v99, 0
        v_mov_b32 v107, 0
        v_mov_b32 v100, 0
        v_mov_b32 v108, 0
        v_mov_b32 v101, 0
        v_mov_b32 v109, 0
        v_mov_b32 v102, 0
        v_mov_b32 v110, 0
        v_mov_b32 v103, 0
        v_mov_b32 v111, 0
        v_add_u32 v2, 0, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_load_dwordx4 v[64:67], v1, s[32:33] offset:0
        global_load_dwordx4 v[72:75], v1, s[34:35] offset:0
        global_load_dwordx4 v[68:71], v1, s[32:33] offset:16
        global_load_dwordx4 v[76:79], v1, s[34:35] offset:16
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 256, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_load_dwordx4 v[80:83], v1, s[32:33] offset:8192
        global_load_dwordx4 v[88:91], v1, s[34:35] offset:8192
        global_load_dwordx4 v[84:87], v1, s[32:33] offset:8208
        global_load_dwordx4 v[92:95], v1, s[34:35] offset:8208
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 512, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_load_dwordx4 v[96:99], v1, s[32:33] offset:16384
        global_load_dwordx4 v[104:107], v1, s[34:35] offset:16384
        global_load_dwordx4 v[100:103], v1, s[32:33] offset:16400
        global_load_dwordx4 v[108:111], v1, s[34:35] offset:16400
        s_mov_b32 exec_lo, s25
        s_wait_loadcnt 0x0
        s_branch .Lfoldsum
        // a compressed exchange: E4M3 codes at token * width + k and one scale a token and
        // 64 values at s37 + (token * width / 64 + k / 64) * 4, in both buffers
.Lfoldfp8:
        s_lshr_b32 s50, s20, 2
        s_add_u32 s42, s32, s50
        s_addc_u32 s43, s33, 0
        s_add_u32 s44, s34, s50
        s_addc_u32 s45, s35, 0
        s_lshr_b32 s50, s20, 6
        s_add_u32 s50, s50, s37
        s_add_u32 s46, s32, s50
        s_addc_u32 s47, s33, 0
        s_add_u32 s48, s34, s50
        s_addc_u32 s49, s35, 0
        v_lshlrev_b32 v130, 3, v0
        v_lshrrev_b32 v131, 3, v0
        v_lshlrev_b32 v131, 2, v131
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
        v_mov_b32 v128, 0
        v_mov_b32 v129, 0
        v_add_u32 v2, 0, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_load_dwordx2 v[112:113], v130, s[42:43] offset:0
        global_load_dwordx2 v[114:115], v130, s[44:45] offset:0
        global_load_dword v124, v131, s[46:47] offset:0
        global_load_dword v125, v131, s[48:49] offset:0
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 256, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_load_dwordx2 v[116:117], v130, s[42:43] offset:2048
        global_load_dwordx2 v[118:119], v130, s[44:45] offset:2048
        global_load_dword v126, v131, s[46:47] offset:128
        global_load_dword v127, v131, s[48:49] offset:128
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 512, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_load_dwordx2 v[120:121], v130, s[42:43] offset:4096
        global_load_dwordx2 v[122:123], v130, s[44:45] offset:4096
        global_load_dword v128, v131, s[46:47] offset:256
        global_load_dword v129, v131, s[48:49] offset:256
        s_mov_b32 exec_lo, s25
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_pk_f32_fp8_e64 v[64:65], v112
        v_cvt_pk_f32_fp8_e64 v[66:67], v112 op_sel:[1,0]
        v_cvt_pk_f32_fp8_e64 v[68:69], v113
        v_cvt_pk_f32_fp8_e64 v[70:71], v113 op_sel:[1,0]
        v_mul_f32 v64, v124, v64
        v_mul_f32 v65, v124, v65
        v_mul_f32 v66, v124, v66
        v_mul_f32 v67, v124, v67
        v_mul_f32 v68, v124, v68
        v_mul_f32 v69, v124, v69
        v_mul_f32 v70, v124, v70
        v_mul_f32 v71, v124, v71
        v_cvt_pk_f32_fp8_e64 v[72:73], v114
        v_cvt_pk_f32_fp8_e64 v[74:75], v114 op_sel:[1,0]
        v_cvt_pk_f32_fp8_e64 v[76:77], v115
        v_cvt_pk_f32_fp8_e64 v[78:79], v115 op_sel:[1,0]
        v_mul_f32 v72, v125, v72
        v_mul_f32 v73, v125, v73
        v_mul_f32 v74, v125, v74
        v_mul_f32 v75, v125, v75
        v_mul_f32 v76, v125, v76
        v_mul_f32 v77, v125, v77
        v_mul_f32 v78, v125, v78
        v_mul_f32 v79, v125, v79
        v_cvt_pk_f32_fp8_e64 v[80:81], v116
        v_cvt_pk_f32_fp8_e64 v[82:83], v116 op_sel:[1,0]
        v_cvt_pk_f32_fp8_e64 v[84:85], v117
        v_cvt_pk_f32_fp8_e64 v[86:87], v117 op_sel:[1,0]
        v_mul_f32 v80, v126, v80
        v_mul_f32 v81, v126, v81
        v_mul_f32 v82, v126, v82
        v_mul_f32 v83, v126, v83
        v_mul_f32 v84, v126, v84
        v_mul_f32 v85, v126, v85
        v_mul_f32 v86, v126, v86
        v_mul_f32 v87, v126, v87
        v_cvt_pk_f32_fp8_e64 v[88:89], v118
        v_cvt_pk_f32_fp8_e64 v[90:91], v118 op_sel:[1,0]
        v_cvt_pk_f32_fp8_e64 v[92:93], v119
        v_cvt_pk_f32_fp8_e64 v[94:95], v119 op_sel:[1,0]
        v_mul_f32 v88, v127, v88
        v_mul_f32 v89, v127, v89
        v_mul_f32 v90, v127, v90
        v_mul_f32 v91, v127, v91
        v_mul_f32 v92, v127, v92
        v_mul_f32 v93, v127, v93
        v_mul_f32 v94, v127, v94
        v_mul_f32 v95, v127, v95
        v_cvt_pk_f32_fp8_e64 v[96:97], v120
        v_cvt_pk_f32_fp8_e64 v[98:99], v120 op_sel:[1,0]
        v_cvt_pk_f32_fp8_e64 v[100:101], v121
        v_cvt_pk_f32_fp8_e64 v[102:103], v121 op_sel:[1,0]
        v_mul_f32 v96, v128, v96
        v_mul_f32 v97, v128, v97
        v_mul_f32 v98, v128, v98
        v_mul_f32 v99, v128, v99
        v_mul_f32 v100, v128, v100
        v_mul_f32 v101, v128, v101
        v_mul_f32 v102, v128, v102
        v_mul_f32 v103, v128, v103
        v_cvt_pk_f32_fp8_e64 v[104:105], v122
        v_cvt_pk_f32_fp8_e64 v[106:107], v122 op_sel:[1,0]
        v_cvt_pk_f32_fp8_e64 v[108:109], v123
        v_cvt_pk_f32_fp8_e64 v[110:111], v123 op_sel:[1,0]
        v_mul_f32 v104, v129, v104
        v_mul_f32 v105, v129, v105
        v_mul_f32 v106, v129, v106
        v_mul_f32 v107, v129, v107
        v_mul_f32 v108, v129, v108
        v_mul_f32 v109, v129, v109
        v_mul_f32 v110, v129, v110
        v_mul_f32 v111, v129, v111
        // decompress only (s[52:53], s[54:55] the f32 rows): the two partials as rows, and stop
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lfoldsum
        s_add_u32 s52, s52, s20
        s_addc_u32 s53, s53, 0
        s_add_u32 s54, s54, s20
        s_addc_u32 s55, s55, 0
        v_add_u32 v2, 0, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_store_dwordx4 v1, v[64:67], s[52:53] offset:0
        global_store_dwordx4 v1, v[72:75], s[54:55] offset:0
        global_store_dwordx4 v1, v[68:71], s[52:53] offset:16
        global_store_dwordx4 v1, v[76:79], s[54:55] offset:16
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 256, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_store_dwordx4 v1, v[80:83], s[52:53] offset:8192
        global_store_dwordx4 v1, v[88:91], s[54:55] offset:8192
        global_store_dwordx4 v1, v[84:87], s[52:53] offset:8208
        global_store_dwordx4 v1, v[92:95], s[54:55] offset:8208
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 512, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_store_dwordx4 v1, v[96:99], s[52:53] offset:16384
        global_store_dwordx4 v1, v[104:107], s[54:55] offset:16384
        global_store_dwordx4 v1, v[100:103], s[52:53] offset:16400
        global_store_dwordx4 v1, v[108:111], s[54:55] offset:16400
        s_mov_b32 exec_lo, s25
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
.Lfoldsum:
        v_add_f32 v64, v64, v72
        v_add_f32 v8, v8, v64
        v_add_f32 v65, v65, v73
        v_add_f32 v9, v9, v65
        v_add_f32 v66, v66, v74
        v_add_f32 v10, v10, v66
        v_add_f32 v67, v67, v75
        v_add_f32 v11, v11, v67
        v_add_f32 v68, v68, v76
        v_add_f32 v12, v12, v68
        v_add_f32 v69, v69, v77
        v_add_f32 v13, v13, v69
        v_add_f32 v70, v70, v78
        v_add_f32 v14, v14, v70
        v_add_f32 v71, v71, v79
        v_add_f32 v15, v15, v71
        v_add_f32 v80, v80, v88
        v_add_f32 v16, v16, v80
        v_add_f32 v81, v81, v89
        v_add_f32 v17, v17, v81
        v_add_f32 v82, v82, v90
        v_add_f32 v18, v18, v82
        v_add_f32 v83, v83, v91
        v_add_f32 v19, v19, v83
        v_add_f32 v84, v84, v92
        v_add_f32 v20, v20, v84
        v_add_f32 v85, v85, v93
        v_add_f32 v21, v21, v85
        v_add_f32 v86, v86, v94
        v_add_f32 v22, v22, v86
        v_add_f32 v87, v87, v95
        v_add_f32 v23, v23, v87
        v_add_f32 v96, v96, v104
        v_add_f32 v24, v24, v96
        v_add_f32 v97, v97, v105
        v_add_f32 v25, v25, v97
        v_add_f32 v98, v98, v106
        v_add_f32 v26, v26, v98
        v_add_f32 v99, v99, v107
        v_add_f32 v27, v27, v99
        v_add_f32 v100, v100, v108
        v_add_f32 v28, v28, v100
        v_add_f32 v101, v101, v109
        v_add_f32 v29, v29, v101
        v_add_f32 v102, v102, v110
        v_add_f32 v30, v30, v102
        v_add_f32 v103, v103, v111
        v_add_f32 v31, v31, v103
        v_add_u32 v2, 0, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_store_dwordx4 v1, v[8:11], s[4:5] offset:0
        global_store_dwordx4 v1, v[12:15], s[4:5] offset:16
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 256, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:8192
        global_store_dwordx4 v1, v[20:23], s[4:5] offset:8208
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 512, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:16384
        global_store_dwordx4 v1, v[28:31], s[4:5] offset:16400
        s_mov_b32 exec_lo, s25
.Lnofold:
        v_mov_b32 v3, 0
        v_fmac_f32 v3, v8, v8
        v_fmac_f32 v3, v9, v9
        v_fmac_f32 v3, v10, v10
        v_fmac_f32 v3, v11, v11
        v_fmac_f32 v3, v12, v12
        v_fmac_f32 v3, v13, v13
        v_fmac_f32 v3, v14, v14
        v_fmac_f32 v3, v15, v15
        v_fmac_f32 v3, v16, v16
        v_fmac_f32 v3, v17, v17
        v_fmac_f32 v3, v18, v18
        v_fmac_f32 v3, v19, v19
        v_fmac_f32 v3, v20, v20
        v_fmac_f32 v3, v21, v21
        v_fmac_f32 v3, v22, v22
        v_fmac_f32 v3, v23, v23
        v_fmac_f32 v3, v24, v24
        v_fmac_f32 v3, v25, v25
        v_fmac_f32 v3, v26, v26
        v_fmac_f32 v3, v27, v27
        v_fmac_f32 v3, v28, v28
        v_fmac_f32 v3, v29, v29
        v_fmac_f32 v3, v30, v30
        v_fmac_f32 v3, v31, v31
        v_add_f32 v3, v3, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v3, v3, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v3, v3, v3 row_half_mirror row_mask:0xf bank_mask:0xf
        v_add_f32 v3, v3, v3 row_mirror row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v4, v3, 0, 0
        v_add_f32 v3, v3, v4
        // the eight waves' sums through the group segment, added in wave order
        v_lshrrev_b32 v5, 5, v0
        v_and_b32 v6, 31, v0
        v_lshlrev_b32 v5, 2, v5
        v_cmp_eq_u32_e32 vcc_lo, 0, v6
        s_and_saveexec_b32 s25, vcc_lo
        ds_store_b32 v5, v3
        s_mov_b32 exec_lo, s25
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v7, 0
        v_mov_b32 v3, 0
        ds_load_b32 v4, v7 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v4
        ds_load_b32 v4, v7 offset:4
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v4
        ds_load_b32 v4, v7 offset:8
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v4
        ds_load_b32 v4, v7 offset:12
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v4
        ds_load_b32 v4, v7 offset:16
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v4
        ds_load_b32 v4, v7 offset:20
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v4
        ds_load_b32 v4, v7 offset:24
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v4
        ds_load_b32 v4, v7 offset:28
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v4
        v_mul_f32 v3, s14, v3
        v_add_f32 v3, s13, v3
        v_sqrt_f32 v3, v3
        v_rcp_f32 v3, v3
        // normalized and weighted, and the row's largest magnitude
        v_mov_b32 v4, 0
        v_mul_f32 v8, v3, v8
        v_mul_f32 v8, v32, v8
        v_maximum_f32 v4, |v8|, v4
        v_mul_f32 v9, v3, v9
        v_mul_f32 v9, v33, v9
        v_maximum_f32 v4, |v9|, v4
        v_mul_f32 v10, v3, v10
        v_mul_f32 v10, v34, v10
        v_maximum_f32 v4, |v10|, v4
        v_mul_f32 v11, v3, v11
        v_mul_f32 v11, v35, v11
        v_maximum_f32 v4, |v11|, v4
        v_mul_f32 v12, v3, v12
        v_mul_f32 v12, v36, v12
        v_maximum_f32 v4, |v12|, v4
        v_mul_f32 v13, v3, v13
        v_mul_f32 v13, v37, v13
        v_maximum_f32 v4, |v13|, v4
        v_mul_f32 v14, v3, v14
        v_mul_f32 v14, v38, v14
        v_maximum_f32 v4, |v14|, v4
        v_mul_f32 v15, v3, v15
        v_mul_f32 v15, v39, v15
        v_maximum_f32 v4, |v15|, v4
        v_mul_f32 v16, v3, v16
        v_mul_f32 v16, v40, v16
        v_maximum_f32 v4, |v16|, v4
        v_mul_f32 v17, v3, v17
        v_mul_f32 v17, v41, v17
        v_maximum_f32 v4, |v17|, v4
        v_mul_f32 v18, v3, v18
        v_mul_f32 v18, v42, v18
        v_maximum_f32 v4, |v18|, v4
        v_mul_f32 v19, v3, v19
        v_mul_f32 v19, v43, v19
        v_maximum_f32 v4, |v19|, v4
        v_mul_f32 v20, v3, v20
        v_mul_f32 v20, v44, v20
        v_maximum_f32 v4, |v20|, v4
        v_mul_f32 v21, v3, v21
        v_mul_f32 v21, v45, v21
        v_maximum_f32 v4, |v21|, v4
        v_mul_f32 v22, v3, v22
        v_mul_f32 v22, v46, v22
        v_maximum_f32 v4, |v22|, v4
        v_mul_f32 v23, v3, v23
        v_mul_f32 v23, v47, v23
        v_maximum_f32 v4, |v23|, v4
        v_mul_f32 v24, v3, v24
        v_mul_f32 v24, v48, v24
        v_maximum_f32 v4, |v24|, v4
        v_mul_f32 v25, v3, v25
        v_mul_f32 v25, v49, v25
        v_maximum_f32 v4, |v25|, v4
        v_mul_f32 v26, v3, v26
        v_mul_f32 v26, v50, v26
        v_maximum_f32 v4, |v26|, v4
        v_mul_f32 v27, v3, v27
        v_mul_f32 v27, v51, v27
        v_maximum_f32 v4, |v27|, v4
        v_mul_f32 v28, v3, v28
        v_mul_f32 v28, v52, v28
        v_maximum_f32 v4, |v28|, v4
        v_mul_f32 v29, v3, v29
        v_mul_f32 v29, v53, v29
        v_maximum_f32 v4, |v29|, v4
        v_mul_f32 v30, v3, v30
        v_mul_f32 v30, v54, v30
        v_maximum_f32 v4, |v30|, v4
        v_mul_f32 v31, v3, v31
        v_mul_f32 v31, v55, v31
        v_maximum_f32 v4, |v31|, v4
        v_maximum_f32 v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v4, v4, v4 row_half_mirror row_mask:0xf bank_mask:0xf
        v_maximum_f32 v4, v4, v4 row_mirror row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v4, 0, 0
        v_maximum_f32 v4, v4, v6
        v_and_b32 v6, 31, v0
        v_cmp_eq_u32_e32 vcc_lo, 0, v6
        s_and_saveexec_b32 s25, vcc_lo
        ds_store_b32 v5, v4 offset:32
        s_mov_b32 exec_lo, s25
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v4, 0
        ds_load_b32 v6, v7 offset:32
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        ds_load_b32 v6, v7 offset:36
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        ds_load_b32 v6, v7 offset:40
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        ds_load_b32 v6, v7 offset:44
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        ds_load_b32 v6, v7 offset:48
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        ds_load_b32 v6, v7 offset:52
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        ds_load_b32 v6, v7 offset:56
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        ds_load_b32 v6, v7 offset:60
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        // the scale, kept from zero, and its reciprocal; thread zero writes the scale
        v_maximum_f32 v4, 0x0da24260, v4
        v_mul_f32 v4, 0x3b124925, v4
        v_rcp_f32 v6, v4
        v_cmp_eq_u32_e32 vcc_lo, 0, v0
        s_and_saveexec_b32 s25, vcc_lo
        s_lshl_b32 s26, s18, 2
        v_mov_b32 v7, s26
        global_store_dword v7, v4, s[10:11]
        // and clears the token's maximum for the gated product that follows, when asked
        s_cmp_eq_u64 s[30:31], 0
        s_cbranch_scc1 .Lnoclear
        v_mov_b32 v62, 0
        global_store_dword v7, v62, s[30:31]
.Lnoclear:
        s_mov_b32 exec_lo, s25
        s_mov_b32 s26, 0x43e00000
        s_mov_b32 s27, 0xc3e00000
        s_cmp_eq_u64 s[16:17], 0
        s_cselect_b32 s28, 0, 1
        v_add_u32 v2, 0, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        // the half-precision tile first, a lane's halves in the order 0 2 1 3 4 6 5 7
        s_cmp_eq_u32 s28, 0
        s_cbranch_scc1 .Lnohalf0
        v_cvt_f16_f32 v62, v8
        v_cvt_f16_f32 v63, v10
        v_pack_b32_f16 v56, v62, v63
        v_cvt_f16_f32 v62, v9
        v_cvt_f16_f32 v63, v11
        v_pack_b32_f16 v57, v62, v63
        v_cvt_f16_f32 v62, v12
        v_cvt_f16_f32 v63, v14
        v_pack_b32_f16 v58, v62, v63
        v_cvt_f16_f32 v62, v13
        v_cvt_f16_f32 v63, v15
        v_pack_b32_f16 v59, v62, v63
        v_lshlrev_b32 v7, 8, v2
        v_add_u32 v7, s24, v7
        global_store_dwordx4 v7, v[56:59], s[16:17]
.Lnohalf0:
        v_mul_f32 v8, v6, v8
        s_wait_alu 0xfffe
        v_maximum_f32 v8, s27, v8
        v_minimum_f32 v8, s26, v8
        v_mul_f32 v9, v6, v9
        v_maximum_f32 v9, s27, v9
        v_minimum_f32 v9, s26, v9
        v_mul_f32 v10, v6, v10
        v_maximum_f32 v10, s27, v10
        v_minimum_f32 v10, s26, v10
        v_mul_f32 v11, v6, v11
        v_maximum_f32 v11, s27, v11
        v_minimum_f32 v11, s26, v11
        v_mul_f32 v12, v6, v12
        v_maximum_f32 v12, s27, v12
        v_minimum_f32 v12, s26, v12
        v_mul_f32 v13, v6, v13
        v_maximum_f32 v13, s27, v13
        v_minimum_f32 v13, s26, v13
        v_mul_f32 v14, v6, v14
        v_maximum_f32 v14, s27, v14
        v_minimum_f32 v14, s26, v14
        v_mul_f32 v15, v6, v15
        v_maximum_f32 v15, s27, v15
        v_minimum_f32 v15, s26, v15
        v_cvt_pk_fp8_f32 v60, v8, v9
        v_cvt_pk_fp8_f32 v60, v10, v11 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v61, v12, v13
        v_cvt_pk_fp8_f32 v61, v14, v15 op_sel:[0,0,1]
        v_lshlrev_b32 v7, 7, v2
        v_add_u32 v7, s21, v7
        global_store_dwordx2 v7, v[60:61], s[8:9]
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 256, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        // the half-precision tile first, a lane's halves in the order 0 2 1 3 4 6 5 7
        s_cmp_eq_u32 s28, 0
        s_cbranch_scc1 .Lnohalf1
        v_cvt_f16_f32 v62, v16
        v_cvt_f16_f32 v63, v18
        v_pack_b32_f16 v56, v62, v63
        v_cvt_f16_f32 v62, v17
        v_cvt_f16_f32 v63, v19
        v_pack_b32_f16 v57, v62, v63
        v_cvt_f16_f32 v62, v20
        v_cvt_f16_f32 v63, v22
        v_pack_b32_f16 v58, v62, v63
        v_cvt_f16_f32 v62, v21
        v_cvt_f16_f32 v63, v23
        v_pack_b32_f16 v59, v62, v63
        v_lshlrev_b32 v7, 8, v2
        v_add_u32 v7, s24, v7
        global_store_dwordx4 v7, v[56:59], s[16:17]
.Lnohalf1:
        v_mul_f32 v16, v6, v16
        v_maximum_f32 v16, s27, v16
        v_minimum_f32 v16, s26, v16
        v_mul_f32 v17, v6, v17
        v_maximum_f32 v17, s27, v17
        v_minimum_f32 v17, s26, v17
        v_mul_f32 v18, v6, v18
        v_maximum_f32 v18, s27, v18
        v_minimum_f32 v18, s26, v18
        v_mul_f32 v19, v6, v19
        v_maximum_f32 v19, s27, v19
        v_minimum_f32 v19, s26, v19
        v_mul_f32 v20, v6, v20
        v_maximum_f32 v20, s27, v20
        v_minimum_f32 v20, s26, v20
        v_mul_f32 v21, v6, v21
        v_maximum_f32 v21, s27, v21
        v_minimum_f32 v21, s26, v21
        v_mul_f32 v22, v6, v22
        v_maximum_f32 v22, s27, v22
        v_minimum_f32 v22, s26, v22
        v_mul_f32 v23, v6, v23
        v_maximum_f32 v23, s27, v23
        v_minimum_f32 v23, s26, v23
        v_cvt_pk_fp8_f32 v60, v16, v17
        v_cvt_pk_fp8_f32 v60, v18, v19 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v61, v20, v21
        v_cvt_pk_fp8_f32 v61, v22, v23 op_sel:[0,0,1]
        v_lshlrev_b32 v7, 7, v2
        v_add_u32 v7, s21, v7
        global_store_dwordx2 v7, v[60:61], s[8:9]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 512, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        // the half-precision tile first, a lane's halves in the order 0 2 1 3 4 6 5 7
        s_cmp_eq_u32 s28, 0
        s_cbranch_scc1 .Lnohalf2
        v_cvt_f16_f32 v62, v24
        v_cvt_f16_f32 v63, v26
        v_pack_b32_f16 v56, v62, v63
        v_cvt_f16_f32 v62, v25
        v_cvt_f16_f32 v63, v27
        v_pack_b32_f16 v57, v62, v63
        v_cvt_f16_f32 v62, v28
        v_cvt_f16_f32 v63, v30
        v_pack_b32_f16 v58, v62, v63
        v_cvt_f16_f32 v62, v29
        v_cvt_f16_f32 v63, v31
        v_pack_b32_f16 v59, v62, v63
        v_lshlrev_b32 v7, 8, v2
        v_add_u32 v7, s24, v7
        global_store_dwordx4 v7, v[56:59], s[16:17]
.Lnohalf2:
        v_mul_f32 v24, v6, v24
        v_maximum_f32 v24, s27, v24
        v_minimum_f32 v24, s26, v24
        v_mul_f32 v25, v6, v25
        v_maximum_f32 v25, s27, v25
        v_minimum_f32 v25, s26, v25
        v_mul_f32 v26, v6, v26
        v_maximum_f32 v26, s27, v26
        v_minimum_f32 v26, s26, v26
        v_mul_f32 v27, v6, v27
        v_maximum_f32 v27, s27, v27
        v_minimum_f32 v27, s26, v27
        v_mul_f32 v28, v6, v28
        v_maximum_f32 v28, s27, v28
        v_minimum_f32 v28, s26, v28
        v_mul_f32 v29, v6, v29
        v_maximum_f32 v29, s27, v29
        v_minimum_f32 v29, s26, v29
        v_mul_f32 v30, v6, v30
        v_maximum_f32 v30, s27, v30
        v_minimum_f32 v30, s26, v30
        v_mul_f32 v31, v6, v31
        v_maximum_f32 v31, s27, v31
        v_minimum_f32 v31, s26, v31
        v_cvt_pk_fp8_f32 v60, v24, v25
        v_cvt_pk_fp8_f32 v60, v26, v27 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v61, v28, v29
        v_cvt_pk_fp8_f32 v61, v30, v31 op_sel:[0,0,1]
        v_lshlrev_b32 v7, 7, v2
        v_add_u32 v7, s21, v7
        global_store_dwordx2 v7, v[60:61], s[8:9]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s25
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
.Lgated:
        s_mov_b32 s18, ttmp9
        s_lshr_b32 s19, s12, 3
        // the token's rows, and its place in the E4M3 tile, as the plain form's
        s_mul_i32 s20, s18, s12
        s_lshl_b32 s20, s20, 2
        s_add_u32 s4, s4, s20
        s_addc_u32 s5, s5, 0
        s_add_u32 s58, s58, s20
        s_addc_u32 s59, s59, 0
        s_lshr_b32 s21, s18, 4
        s_mul_i32 s21, s21, s12
        s_lshl_b32 s21, s21, 4
        s_and_b32 s22, s18, 15
        s_lshl_b32 s23, s22, 3
        s_add_u32 s21, s21, s23
        v_lshlrev_b32 v1, 5, v0
        // the head's weight: thread t holds its columns 8 * (t % 16) ..
        v_and_b32 v2, 15, v0
        v_lshlrev_b32 v2, 5, v2
        global_load_dwordx4 v[56:59], v2, s[6:7] offset:0
        global_load_dwordx4 v[60:63], v2, s[6:7] offset:16
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_add_u32 v2, 0, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_load_dwordx4 v[8:11], v1, s[4:5] offset:0
        global_load_dwordx4 v[32:35], v1, s[58:59] offset:0
        global_load_dwordx4 v[12:15], v1, s[4:5] offset:16
        global_load_dwordx4 v[36:39], v1, s[58:59] offset:16
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 256, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_load_dwordx4 v[16:19], v1, s[4:5] offset:8192
        global_load_dwordx4 v[40:43], v1, s[58:59] offset:8192
        global_load_dwordx4 v[20:23], v1, s[4:5] offset:8208
        global_load_dwordx4 v[44:47], v1, s[58:59] offset:8208
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 512, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_load_dwordx4 v[24:27], v1, s[4:5] offset:16384
        global_load_dwordx4 v[48:51], v1, s[58:59] offset:16384
        global_load_dwordx4 v[28:31], v1, s[4:5] offset:16400
        global_load_dwordx4 v[52:55], v1, s[58:59] offset:16400
        s_mov_b32 exec_lo, s25
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v4, 0
        v_add_u32 v2, 0, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        // group 0: the one-row program's two lanes, their pair, the tree
        v_mov_b32 v80, 0
        v_fmac_f32 v80, v8, v8
        v_fmac_f32 v80, v9, v9
        v_fmac_f32 v80, v10, v10
        v_fmac_f32 v80, v11, v11
        v_mov_b32 v81, 0
        v_fmac_f32 v81, v12, v12
        v_fmac_f32 v81, v13, v13
        v_fmac_f32 v81, v14, v14
        v_fmac_f32 v81, v15, v15
        v_add_f32 v80, v81, v80
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_mov_b32_dpp v82, v80 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v83, v80 row_share:15 row_mask:0xf bank_mask:0xf
        v_add_f32 v84, v83, v82
        v_mul_f32 v84, s14, v84
        v_add_f32 v84, s13, v84
        v_sqrt_f32 v84, v84
        v_rcp_f32 v84, v84
        v_mul_f32 v8, v84, v8
        v_mul_f32 v8, v56, v8
        v_mul_f32 v85, 0xbfb8aa3b, v32
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v32, v85
        v_mul_f32 v8, v85, v8
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v8, v8
        v_cvt_f32_f16 v8, v8
        v_maximum_f32 v4, |v8|, v4
        v_mul_f32 v9, v84, v9
        v_mul_f32 v9, v57, v9
        v_mul_f32 v85, 0xbfb8aa3b, v33
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v33, v85
        v_mul_f32 v9, v85, v9
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v9, v9
        v_cvt_f32_f16 v9, v9
        v_maximum_f32 v4, |v9|, v4
        v_mul_f32 v10, v84, v10
        v_mul_f32 v10, v58, v10
        v_mul_f32 v85, 0xbfb8aa3b, v34
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v34, v85
        v_mul_f32 v10, v85, v10
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v10, v10
        v_cvt_f32_f16 v10, v10
        v_maximum_f32 v4, |v10|, v4
        v_mul_f32 v11, v84, v11
        v_mul_f32 v11, v59, v11
        v_mul_f32 v85, 0xbfb8aa3b, v35
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v35, v85
        v_mul_f32 v11, v85, v11
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v11, v11
        v_cvt_f32_f16 v11, v11
        v_maximum_f32 v4, |v11|, v4
        v_mul_f32 v12, v84, v12
        v_mul_f32 v12, v60, v12
        v_mul_f32 v85, 0xbfb8aa3b, v36
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v36, v85
        v_mul_f32 v12, v85, v12
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v12, v12
        v_cvt_f32_f16 v12, v12
        v_maximum_f32 v4, |v12|, v4
        v_mul_f32 v13, v84, v13
        v_mul_f32 v13, v61, v13
        v_mul_f32 v85, 0xbfb8aa3b, v37
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v37, v85
        v_mul_f32 v13, v85, v13
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v13, v13
        v_cvt_f32_f16 v13, v13
        v_maximum_f32 v4, |v13|, v4
        v_mul_f32 v14, v84, v14
        v_mul_f32 v14, v62, v14
        v_mul_f32 v85, 0xbfb8aa3b, v38
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v38, v85
        v_mul_f32 v14, v85, v14
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v14, v14
        v_cvt_f32_f16 v14, v14
        v_maximum_f32 v4, |v14|, v4
        v_mul_f32 v15, v84, v15
        v_mul_f32 v15, v63, v15
        v_mul_f32 v85, 0xbfb8aa3b, v39
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v39, v85
        v_mul_f32 v15, v85, v15
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v15, v15
        v_cvt_f32_f16 v15, v15
        v_maximum_f32 v4, |v15|, v4
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 256, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        // group 1: the one-row program's two lanes, their pair, the tree
        v_mov_b32 v80, 0
        v_fmac_f32 v80, v16, v16
        v_fmac_f32 v80, v17, v17
        v_fmac_f32 v80, v18, v18
        v_fmac_f32 v80, v19, v19
        v_mov_b32 v81, 0
        v_fmac_f32 v81, v20, v20
        v_fmac_f32 v81, v21, v21
        v_fmac_f32 v81, v22, v22
        v_fmac_f32 v81, v23, v23
        v_add_f32 v80, v81, v80
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_mov_b32_dpp v82, v80 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v83, v80 row_share:15 row_mask:0xf bank_mask:0xf
        v_add_f32 v84, v83, v82
        v_mul_f32 v84, s14, v84
        v_add_f32 v84, s13, v84
        v_sqrt_f32 v84, v84
        v_rcp_f32 v84, v84
        v_mul_f32 v16, v84, v16
        v_mul_f32 v16, v56, v16
        v_mul_f32 v85, 0xbfb8aa3b, v40
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v40, v85
        v_mul_f32 v16, v85, v16
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v16, v16
        v_cvt_f32_f16 v16, v16
        v_maximum_f32 v4, |v16|, v4
        v_mul_f32 v17, v84, v17
        v_mul_f32 v17, v57, v17
        v_mul_f32 v85, 0xbfb8aa3b, v41
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v41, v85
        v_mul_f32 v17, v85, v17
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v17, v17
        v_cvt_f32_f16 v17, v17
        v_maximum_f32 v4, |v17|, v4
        v_mul_f32 v18, v84, v18
        v_mul_f32 v18, v58, v18
        v_mul_f32 v85, 0xbfb8aa3b, v42
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v42, v85
        v_mul_f32 v18, v85, v18
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v18, v18
        v_cvt_f32_f16 v18, v18
        v_maximum_f32 v4, |v18|, v4
        v_mul_f32 v19, v84, v19
        v_mul_f32 v19, v59, v19
        v_mul_f32 v85, 0xbfb8aa3b, v43
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v43, v85
        v_mul_f32 v19, v85, v19
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v19, v19
        v_cvt_f32_f16 v19, v19
        v_maximum_f32 v4, |v19|, v4
        v_mul_f32 v20, v84, v20
        v_mul_f32 v20, v60, v20
        v_mul_f32 v85, 0xbfb8aa3b, v44
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v44, v85
        v_mul_f32 v20, v85, v20
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v20, v20
        v_cvt_f32_f16 v20, v20
        v_maximum_f32 v4, |v20|, v4
        v_mul_f32 v21, v84, v21
        v_mul_f32 v21, v61, v21
        v_mul_f32 v85, 0xbfb8aa3b, v45
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v45, v85
        v_mul_f32 v21, v85, v21
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v21, v21
        v_cvt_f32_f16 v21, v21
        v_maximum_f32 v4, |v21|, v4
        v_mul_f32 v22, v84, v22
        v_mul_f32 v22, v62, v22
        v_mul_f32 v85, 0xbfb8aa3b, v46
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v46, v85
        v_mul_f32 v22, v85, v22
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v22, v22
        v_cvt_f32_f16 v22, v22
        v_maximum_f32 v4, |v22|, v4
        v_mul_f32 v23, v84, v23
        v_mul_f32 v23, v63, v23
        v_mul_f32 v85, 0xbfb8aa3b, v47
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v47, v85
        v_mul_f32 v23, v85, v23
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v23, v23
        v_cvt_f32_f16 v23, v23
        v_maximum_f32 v4, |v23|, v4
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 512, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        // group 2: the one-row program's two lanes, their pair, the tree
        v_mov_b32 v80, 0
        v_fmac_f32 v80, v24, v24
        v_fmac_f32 v80, v25, v25
        v_fmac_f32 v80, v26, v26
        v_fmac_f32 v80, v27, v27
        v_mov_b32 v81, 0
        v_fmac_f32 v81, v28, v28
        v_fmac_f32 v81, v29, v29
        v_fmac_f32 v81, v30, v30
        v_fmac_f32 v81, v31, v31
        v_add_f32 v80, v81, v80
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_mov_b32_dpp v82, v80 row_share:7 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v83, v80 row_share:15 row_mask:0xf bank_mask:0xf
        v_add_f32 v84, v83, v82
        v_mul_f32 v84, s14, v84
        v_add_f32 v84, s13, v84
        v_sqrt_f32 v84, v84
        v_rcp_f32 v84, v84
        v_mul_f32 v24, v84, v24
        v_mul_f32 v24, v56, v24
        v_mul_f32 v85, 0xbfb8aa3b, v48
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v48, v85
        v_mul_f32 v24, v85, v24
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v24, v24
        v_cvt_f32_f16 v24, v24
        v_maximum_f32 v4, |v24|, v4
        v_mul_f32 v25, v84, v25
        v_mul_f32 v25, v57, v25
        v_mul_f32 v85, 0xbfb8aa3b, v49
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v49, v85
        v_mul_f32 v25, v85, v25
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v25, v25
        v_cvt_f32_f16 v25, v25
        v_maximum_f32 v4, |v25|, v4
        v_mul_f32 v26, v84, v26
        v_mul_f32 v26, v58, v26
        v_mul_f32 v85, 0xbfb8aa3b, v50
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v50, v85
        v_mul_f32 v26, v85, v26
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v26, v26
        v_cvt_f32_f16 v26, v26
        v_maximum_f32 v4, |v26|, v4
        v_mul_f32 v27, v84, v27
        v_mul_f32 v27, v59, v27
        v_mul_f32 v85, 0xbfb8aa3b, v51
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v51, v85
        v_mul_f32 v27, v85, v27
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v27, v27
        v_cvt_f32_f16 v27, v27
        v_maximum_f32 v4, |v27|, v4
        v_mul_f32 v28, v84, v28
        v_mul_f32 v28, v60, v28
        v_mul_f32 v85, 0xbfb8aa3b, v52
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v52, v85
        v_mul_f32 v28, v85, v28
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v28, v28
        v_cvt_f32_f16 v28, v28
        v_maximum_f32 v4, |v28|, v4
        v_mul_f32 v29, v84, v29
        v_mul_f32 v29, v61, v29
        v_mul_f32 v85, 0xbfb8aa3b, v53
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v53, v85
        v_mul_f32 v29, v85, v29
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v29, v29
        v_cvt_f32_f16 v29, v29
        v_maximum_f32 v4, |v29|, v4
        v_mul_f32 v30, v84, v30
        v_mul_f32 v30, v62, v30
        v_mul_f32 v85, 0xbfb8aa3b, v54
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v54, v85
        v_mul_f32 v30, v85, v30
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v30, v30
        v_cvt_f32_f16 v30, v30
        v_maximum_f32 v4, |v30|, v4
        v_mul_f32 v31, v84, v31
        v_mul_f32 v31, v63, v31
        v_mul_f32 v85, 0xbfb8aa3b, v55
        v_exp_f32 v85, v85
        v_add_f32 v85, 1.0, v85
        v_rcp_f32 v85, v85
        v_mul_f32 v85, v55, v85
        v_mul_f32 v31, v85, v31
        // rounded to half precision, as the half-precision tile holds it
        v_cvt_f16_f32 v31, v31
        v_cvt_f32_f16 v31, v31
        v_maximum_f32 v4, |v31|, v4
        s_mov_b32 exec_lo, s25
        // the token's largest magnitude over the eight waves, as the plain form takes it
        v_maximum_f32 v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v4, v4, v4 row_half_mirror row_mask:0xf bank_mask:0xf
        v_maximum_f32 v4, v4, v4 row_mirror row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v4, 0, 0
        v_maximum_f32 v4, v4, v6
        v_lshrrev_b32 v5, 5, v0
        v_lshlrev_b32 v5, 2, v5
        v_and_b32 v6, 31, v0
        v_cmp_eq_u32_e32 vcc_lo, 0, v6
        s_and_saveexec_b32 s25, vcc_lo
        ds_store_b32 v5, v4 offset:32
        s_mov_b32 exec_lo, s25
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v7, 0
        v_mov_b32 v4, 0
        ds_load_b32 v6, v7 offset:32
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        ds_load_b32 v6, v7 offset:36
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        ds_load_b32 v6, v7 offset:40
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        ds_load_b32 v6, v7 offset:44
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        ds_load_b32 v6, v7 offset:48
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        ds_load_b32 v6, v7 offset:52
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        ds_load_b32 v6, v7 offset:56
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        ds_load_b32 v6, v7 offset:60
        s_wait_dscnt 0x0
        v_maximum_f32 v4, v6, v4
        v_maximum_f32 v4, 0x0da24260, v4
        v_mul_f32 v4, 0x3b124925, v4
        v_rcp_f32 v6, v4
        v_cmp_eq_u32_e32 vcc_lo, 0, v0
        s_and_saveexec_b32 s25, vcc_lo
        s_lshl_b32 s26, s18, 2
        v_mov_b32 v7, s26
        global_store_dword v7, v4, s[10:11]
        s_mov_b32 exec_lo, s25
        s_mov_b32 s26, 0x43e00000
        s_mov_b32 s27, 0xc3e00000
        v_add_u32 v2, 0, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        v_mul_f32 v8, v6, v8
        s_wait_alu 0xfffe
        v_maximum_f32 v8, s27, v8
        v_minimum_f32 v8, s26, v8
        v_mul_f32 v9, v6, v9
        v_maximum_f32 v9, s27, v9
        v_minimum_f32 v9, s26, v9
        v_mul_f32 v10, v6, v10
        v_maximum_f32 v10, s27, v10
        v_minimum_f32 v10, s26, v10
        v_mul_f32 v11, v6, v11
        v_maximum_f32 v11, s27, v11
        v_minimum_f32 v11, s26, v11
        v_mul_f32 v12, v6, v12
        v_maximum_f32 v12, s27, v12
        v_minimum_f32 v12, s26, v12
        v_mul_f32 v13, v6, v13
        v_maximum_f32 v13, s27, v13
        v_minimum_f32 v13, s26, v13
        v_mul_f32 v14, v6, v14
        v_maximum_f32 v14, s27, v14
        v_minimum_f32 v14, s26, v14
        v_mul_f32 v15, v6, v15
        v_maximum_f32 v15, s27, v15
        v_minimum_f32 v15, s26, v15
        v_cvt_pk_fp8_f32 v60, v8, v9
        v_cvt_pk_fp8_f32 v60, v10, v11 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v61, v12, v13
        v_cvt_pk_fp8_f32 v61, v14, v15 op_sel:[0,0,1]
        v_lshlrev_b32 v7, 7, v2
        v_add_u32 v7, s21, v7
        global_store_dwordx2 v7, v[60:61], s[8:9]
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 256, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        v_mul_f32 v16, v6, v16
        v_maximum_f32 v16, s27, v16
        v_minimum_f32 v16, s26, v16
        v_mul_f32 v17, v6, v17
        v_maximum_f32 v17, s27, v17
        v_minimum_f32 v17, s26, v17
        v_mul_f32 v18, v6, v18
        v_maximum_f32 v18, s27, v18
        v_minimum_f32 v18, s26, v18
        v_mul_f32 v19, v6, v19
        v_maximum_f32 v19, s27, v19
        v_minimum_f32 v19, s26, v19
        v_mul_f32 v20, v6, v20
        v_maximum_f32 v20, s27, v20
        v_minimum_f32 v20, s26, v20
        v_mul_f32 v21, v6, v21
        v_maximum_f32 v21, s27, v21
        v_minimum_f32 v21, s26, v21
        v_mul_f32 v22, v6, v22
        v_maximum_f32 v22, s27, v22
        v_minimum_f32 v22, s26, v22
        v_mul_f32 v23, v6, v23
        v_maximum_f32 v23, s27, v23
        v_minimum_f32 v23, s26, v23
        v_cvt_pk_fp8_f32 v60, v16, v17
        v_cvt_pk_fp8_f32 v60, v18, v19 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v61, v20, v21
        v_cvt_pk_fp8_f32 v61, v22, v23 op_sel:[0,0,1]
        v_lshlrev_b32 v7, 7, v2
        v_add_u32 v7, s21, v7
        global_store_dwordx2 v7, v[60:61], s[8:9]
        s_mov_b32 exec_lo, s25
        v_add_u32 v2, 512, v0
        v_cmp_gt_u32_e32 vcc_lo, s19, v2
        s_and_saveexec_b32 s25, vcc_lo
        v_mul_f32 v24, v6, v24
        v_maximum_f32 v24, s27, v24
        v_minimum_f32 v24, s26, v24
        v_mul_f32 v25, v6, v25
        v_maximum_f32 v25, s27, v25
        v_minimum_f32 v25, s26, v25
        v_mul_f32 v26, v6, v26
        v_maximum_f32 v26, s27, v26
        v_minimum_f32 v26, s26, v26
        v_mul_f32 v27, v6, v27
        v_maximum_f32 v27, s27, v27
        v_minimum_f32 v27, s26, v27
        v_mul_f32 v28, v6, v28
        v_maximum_f32 v28, s27, v28
        v_minimum_f32 v28, s26, v28
        v_mul_f32 v29, v6, v29
        v_maximum_f32 v29, s27, v29
        v_minimum_f32 v29, s26, v29
        v_mul_f32 v30, v6, v30
        v_maximum_f32 v30, s27, v30
        v_minimum_f32 v30, s26, v30
        v_mul_f32 v31, v6, v31
        v_maximum_f32 v31, s27, v31
        v_minimum_f32 v31, s26, v31
        v_cvt_pk_fp8_f32 v60, v24, v25
        v_cvt_pk_fp8_f32 v60, v26, v27 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v61, v28, v29
        v_cvt_pk_fp8_f32 v61, v30, v31 op_sel:[0,0,1]
        v_lshlrev_b32 v7, 7, v2
        v_add_u32 v7, s21, v7
        global_store_dwordx2 v7, v[60:61], s[8:9]
        s_mov_b32 exec_lo, s25
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
