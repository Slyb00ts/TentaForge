// =============================================================================
// File: whisper_layer_norm_gfx1201_v1.s
// Description: gfx1201 Whisper LayerNorm with gain and bias, one row a single-wave workgroup, f32 in and half precision out, the sums in a fixed order folded by the xor butterfly.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj whisper_layer_norm_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // s12 width, s13 1 / width, s14 epsilon; s16 the chunks of 128
        s_lshr_b32 s16, s12, 7
        s_mul_i32 s17, ttmp9, s12
        s_lshl_b32 s18, s17, 2
        s_add_u32 s4, s4, s18
        s_addc_u32 s5, s5, 0
        s_lshl_b32 s18, s17, 1
        s_add_u32 s10, s10, s18
        s_addc_u32 s11, s11, 0
        v_lshlrev_b32 v1, 4, v0
        v_lshlrev_b32 v2, 2, v0
        s_cmp_le_u32 s16, 0
        s_cbranch_scc1 .Lloaded_0
        global_load_dwordx4 v[8:11], v1, s[4:5] offset:0
        global_load_dwordx4 v[48:51], v1, s[6:7] offset:0
        global_load_dwordx4 v[88:91], v1, s[8:9] offset:0
        s_cmp_le_u32 s16, 1
        s_cbranch_scc1 .Lloaded_1
        global_load_dwordx4 v[12:15], v1, s[4:5] offset:512
        global_load_dwordx4 v[52:55], v1, s[6:7] offset:512
        global_load_dwordx4 v[92:95], v1, s[8:9] offset:512
        s_cmp_le_u32 s16, 2
        s_cbranch_scc1 .Lloaded_2
        global_load_dwordx4 v[16:19], v1, s[4:5] offset:1024
        global_load_dwordx4 v[56:59], v1, s[6:7] offset:1024
        global_load_dwordx4 v[96:99], v1, s[8:9] offset:1024
        s_cmp_le_u32 s16, 3
        s_cbranch_scc1 .Lloaded_3
        global_load_dwordx4 v[20:23], v1, s[4:5] offset:1536
        global_load_dwordx4 v[60:63], v1, s[6:7] offset:1536
        global_load_dwordx4 v[100:103], v1, s[8:9] offset:1536
        s_cmp_le_u32 s16, 4
        s_cbranch_scc1 .Lloaded_4
        global_load_dwordx4 v[24:27], v1, s[4:5] offset:2048
        global_load_dwordx4 v[64:67], v1, s[6:7] offset:2048
        global_load_dwordx4 v[104:107], v1, s[8:9] offset:2048
        s_cmp_le_u32 s16, 5
        s_cbranch_scc1 .Lloaded_5
        global_load_dwordx4 v[28:31], v1, s[4:5] offset:2560
        global_load_dwordx4 v[68:71], v1, s[6:7] offset:2560
        global_load_dwordx4 v[108:111], v1, s[8:9] offset:2560
        s_cmp_le_u32 s16, 6
        s_cbranch_scc1 .Lloaded_6
        global_load_dwordx4 v[32:35], v1, s[4:5] offset:3072
        global_load_dwordx4 v[72:75], v1, s[6:7] offset:3072
        global_load_dwordx4 v[112:115], v1, s[8:9] offset:3072
        s_cmp_le_u32 s16, 7
        s_cbranch_scc1 .Lloaded_7
        global_load_dwordx4 v[36:39], v1, s[4:5] offset:3584
        global_load_dwordx4 v[76:79], v1, s[6:7] offset:3584
        global_load_dwordx4 v[116:119], v1, s[8:9] offset:3584
        s_cmp_le_u32 s16, 8
        s_cbranch_scc1 .Lloaded_8
        global_load_dwordx4 v[40:43], v1, s[4:5] offset:4096
        global_load_dwordx4 v[80:83], v1, s[6:7] offset:4096
        global_load_dwordx4 v[120:123], v1, s[8:9] offset:4096
        s_cmp_le_u32 s16, 9
        s_cbranch_scc1 .Lloaded_9
        global_load_dwordx4 v[44:47], v1, s[4:5] offset:4608
        global_load_dwordx4 v[84:87], v1, s[6:7] offset:4608
        global_load_dwordx4 v[124:127], v1, s[8:9] offset:4608
.Lloaded_0:
.Lloaded_1:
.Lloaded_2:
.Lloaded_3:
.Lloaded_4:
.Lloaded_5:
.Lloaded_6:
.Lloaded_7:
.Lloaded_8:
.Lloaded_9:
        s_wait_loadcnt 0x0
        v_mov_b32 v3, 0
        s_cmp_le_u32 s16, 0
        s_cbranch_scc1 .Lsummed_0
        v_add_f32 v3, v3, v8
        v_add_f32 v3, v3, v9
        v_add_f32 v3, v3, v10
        v_add_f32 v3, v3, v11
        s_cmp_le_u32 s16, 1
        s_cbranch_scc1 .Lsummed_1
        v_add_f32 v3, v3, v12
        v_add_f32 v3, v3, v13
        v_add_f32 v3, v3, v14
        v_add_f32 v3, v3, v15
        s_cmp_le_u32 s16, 2
        s_cbranch_scc1 .Lsummed_2
        v_add_f32 v3, v3, v16
        v_add_f32 v3, v3, v17
        v_add_f32 v3, v3, v18
        v_add_f32 v3, v3, v19
        s_cmp_le_u32 s16, 3
        s_cbranch_scc1 .Lsummed_3
        v_add_f32 v3, v3, v20
        v_add_f32 v3, v3, v21
        v_add_f32 v3, v3, v22
        v_add_f32 v3, v3, v23
        s_cmp_le_u32 s16, 4
        s_cbranch_scc1 .Lsummed_4
        v_add_f32 v3, v3, v24
        v_add_f32 v3, v3, v25
        v_add_f32 v3, v3, v26
        v_add_f32 v3, v3, v27
        s_cmp_le_u32 s16, 5
        s_cbranch_scc1 .Lsummed_5
        v_add_f32 v3, v3, v28
        v_add_f32 v3, v3, v29
        v_add_f32 v3, v3, v30
        v_add_f32 v3, v3, v31
        s_cmp_le_u32 s16, 6
        s_cbranch_scc1 .Lsummed_6
        v_add_f32 v3, v3, v32
        v_add_f32 v3, v3, v33
        v_add_f32 v3, v3, v34
        v_add_f32 v3, v3, v35
        s_cmp_le_u32 s16, 7
        s_cbranch_scc1 .Lsummed_7
        v_add_f32 v3, v3, v36
        v_add_f32 v3, v3, v37
        v_add_f32 v3, v3, v38
        v_add_f32 v3, v3, v39
        s_cmp_le_u32 s16, 8
        s_cbranch_scc1 .Lsummed_8
        v_add_f32 v3, v3, v40
        v_add_f32 v3, v3, v41
        v_add_f32 v3, v3, v42
        v_add_f32 v3, v3, v43
        s_cmp_le_u32 s16, 9
        s_cbranch_scc1 .Lsummed_9
        v_add_f32 v3, v3, v44
        v_add_f32 v3, v3, v45
        v_add_f32 v3, v3, v46
        v_add_f32 v3, v3, v47
.Lsummed_0:
.Lsummed_1:
.Lsummed_2:
.Lsummed_3:
.Lsummed_4:
.Lsummed_5:
.Lsummed_6:
.Lsummed_7:
.Lsummed_8:
.Lsummed_9:
        ds_store_b32 v2, v3 offset:0
        v_xor_b32 v6, 64, v2
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v7
        ds_store_b32 v2, v3 offset:0
        v_xor_b32 v6, 32, v2
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v7
        ds_store_b32 v2, v3 offset:0
        v_xor_b32 v6, 16, v2
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v7
        ds_store_b32 v2, v3 offset:0
        v_xor_b32 v6, 8, v2
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v7
        ds_store_b32 v2, v3 offset:0
        v_xor_b32 v6, 4, v2
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v7
        v_mul_f32 v4, s13, v3
        v_mov_b32 v3, 0
        s_cmp_le_u32 s16, 0
        s_cbranch_scc1 .Lvaried_0
        v_sub_f32 v8, v8, v4
        v_fma_f32 v3, v8, v8, v3
        v_sub_f32 v9, v9, v4
        v_fma_f32 v3, v9, v9, v3
        v_sub_f32 v10, v10, v4
        v_fma_f32 v3, v10, v10, v3
        v_sub_f32 v11, v11, v4
        v_fma_f32 v3, v11, v11, v3
        s_cmp_le_u32 s16, 1
        s_cbranch_scc1 .Lvaried_1
        v_sub_f32 v12, v12, v4
        v_fma_f32 v3, v12, v12, v3
        v_sub_f32 v13, v13, v4
        v_fma_f32 v3, v13, v13, v3
        v_sub_f32 v14, v14, v4
        v_fma_f32 v3, v14, v14, v3
        v_sub_f32 v15, v15, v4
        v_fma_f32 v3, v15, v15, v3
        s_cmp_le_u32 s16, 2
        s_cbranch_scc1 .Lvaried_2
        v_sub_f32 v16, v16, v4
        v_fma_f32 v3, v16, v16, v3
        v_sub_f32 v17, v17, v4
        v_fma_f32 v3, v17, v17, v3
        v_sub_f32 v18, v18, v4
        v_fma_f32 v3, v18, v18, v3
        v_sub_f32 v19, v19, v4
        v_fma_f32 v3, v19, v19, v3
        s_cmp_le_u32 s16, 3
        s_cbranch_scc1 .Lvaried_3
        v_sub_f32 v20, v20, v4
        v_fma_f32 v3, v20, v20, v3
        v_sub_f32 v21, v21, v4
        v_fma_f32 v3, v21, v21, v3
        v_sub_f32 v22, v22, v4
        v_fma_f32 v3, v22, v22, v3
        v_sub_f32 v23, v23, v4
        v_fma_f32 v3, v23, v23, v3
        s_cmp_le_u32 s16, 4
        s_cbranch_scc1 .Lvaried_4
        v_sub_f32 v24, v24, v4
        v_fma_f32 v3, v24, v24, v3
        v_sub_f32 v25, v25, v4
        v_fma_f32 v3, v25, v25, v3
        v_sub_f32 v26, v26, v4
        v_fma_f32 v3, v26, v26, v3
        v_sub_f32 v27, v27, v4
        v_fma_f32 v3, v27, v27, v3
        s_cmp_le_u32 s16, 5
        s_cbranch_scc1 .Lvaried_5
        v_sub_f32 v28, v28, v4
        v_fma_f32 v3, v28, v28, v3
        v_sub_f32 v29, v29, v4
        v_fma_f32 v3, v29, v29, v3
        v_sub_f32 v30, v30, v4
        v_fma_f32 v3, v30, v30, v3
        v_sub_f32 v31, v31, v4
        v_fma_f32 v3, v31, v31, v3
        s_cmp_le_u32 s16, 6
        s_cbranch_scc1 .Lvaried_6
        v_sub_f32 v32, v32, v4
        v_fma_f32 v3, v32, v32, v3
        v_sub_f32 v33, v33, v4
        v_fma_f32 v3, v33, v33, v3
        v_sub_f32 v34, v34, v4
        v_fma_f32 v3, v34, v34, v3
        v_sub_f32 v35, v35, v4
        v_fma_f32 v3, v35, v35, v3
        s_cmp_le_u32 s16, 7
        s_cbranch_scc1 .Lvaried_7
        v_sub_f32 v36, v36, v4
        v_fma_f32 v3, v36, v36, v3
        v_sub_f32 v37, v37, v4
        v_fma_f32 v3, v37, v37, v3
        v_sub_f32 v38, v38, v4
        v_fma_f32 v3, v38, v38, v3
        v_sub_f32 v39, v39, v4
        v_fma_f32 v3, v39, v39, v3
        s_cmp_le_u32 s16, 8
        s_cbranch_scc1 .Lvaried_8
        v_sub_f32 v40, v40, v4
        v_fma_f32 v3, v40, v40, v3
        v_sub_f32 v41, v41, v4
        v_fma_f32 v3, v41, v41, v3
        v_sub_f32 v42, v42, v4
        v_fma_f32 v3, v42, v42, v3
        v_sub_f32 v43, v43, v4
        v_fma_f32 v3, v43, v43, v3
        s_cmp_le_u32 s16, 9
        s_cbranch_scc1 .Lvaried_9
        v_sub_f32 v44, v44, v4
        v_fma_f32 v3, v44, v44, v3
        v_sub_f32 v45, v45, v4
        v_fma_f32 v3, v45, v45, v3
        v_sub_f32 v46, v46, v4
        v_fma_f32 v3, v46, v46, v3
        v_sub_f32 v47, v47, v4
        v_fma_f32 v3, v47, v47, v3
.Lvaried_0:
.Lvaried_1:
.Lvaried_2:
.Lvaried_3:
.Lvaried_4:
.Lvaried_5:
.Lvaried_6:
.Lvaried_7:
.Lvaried_8:
.Lvaried_9:
        ds_store_b32 v2, v3 offset:0
        v_xor_b32 v6, 64, v2
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v7
        ds_store_b32 v2, v3 offset:0
        v_xor_b32 v6, 32, v2
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v7
        ds_store_b32 v2, v3 offset:0
        v_xor_b32 v6, 16, v2
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v7
        ds_store_b32 v2, v3 offset:0
        v_xor_b32 v6, 8, v2
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v7
        ds_store_b32 v2, v3 offset:0
        v_xor_b32 v6, 4, v2
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v7
        v_mul_f32 v3, s13, v3
        v_add_f32 v3, s14, v3
        v_rsq_f32 v4, v3
        v_lshlrev_b32 v1, 3, v0
        s_cmp_le_u32 s16, 0
        s_cbranch_scc1 .Lstored_0
        v_mul_f32 v8, v8, v4
        v_fma_f32 v8, v8, v48, v88
        v_cvt_f16_f32 v8, v8
        v_mul_f32 v9, v9, v4
        v_fma_f32 v9, v9, v49, v89
        v_cvt_f16_f32 v9, v9
        v_mul_f32 v10, v10, v4
        v_fma_f32 v10, v10, v50, v90
        v_cvt_f16_f32 v10, v10
        v_mul_f32 v11, v11, v4
        v_fma_f32 v11, v11, v51, v91
        v_cvt_f16_f32 v11, v11
        v_pack_b32_f16 v48, v8, v9
        v_pack_b32_f16 v49, v10, v11
        global_store_dwordx2 v1, v[48:49], s[10:11] offset:0
        s_cmp_le_u32 s16, 1
        s_cbranch_scc1 .Lstored_1
        v_mul_f32 v12, v12, v4
        v_fma_f32 v12, v12, v52, v92
        v_cvt_f16_f32 v12, v12
        v_mul_f32 v13, v13, v4
        v_fma_f32 v13, v13, v53, v93
        v_cvt_f16_f32 v13, v13
        v_mul_f32 v14, v14, v4
        v_fma_f32 v14, v14, v54, v94
        v_cvt_f16_f32 v14, v14
        v_mul_f32 v15, v15, v4
        v_fma_f32 v15, v15, v55, v95
        v_cvt_f16_f32 v15, v15
        v_pack_b32_f16 v52, v12, v13
        v_pack_b32_f16 v53, v14, v15
        global_store_dwordx2 v1, v[52:53], s[10:11] offset:256
        s_cmp_le_u32 s16, 2
        s_cbranch_scc1 .Lstored_2
        v_mul_f32 v16, v16, v4
        v_fma_f32 v16, v16, v56, v96
        v_cvt_f16_f32 v16, v16
        v_mul_f32 v17, v17, v4
        v_fma_f32 v17, v17, v57, v97
        v_cvt_f16_f32 v17, v17
        v_mul_f32 v18, v18, v4
        v_fma_f32 v18, v18, v58, v98
        v_cvt_f16_f32 v18, v18
        v_mul_f32 v19, v19, v4
        v_fma_f32 v19, v19, v59, v99
        v_cvt_f16_f32 v19, v19
        v_pack_b32_f16 v56, v16, v17
        v_pack_b32_f16 v57, v18, v19
        global_store_dwordx2 v1, v[56:57], s[10:11] offset:512
        s_cmp_le_u32 s16, 3
        s_cbranch_scc1 .Lstored_3
        v_mul_f32 v20, v20, v4
        v_fma_f32 v20, v20, v60, v100
        v_cvt_f16_f32 v20, v20
        v_mul_f32 v21, v21, v4
        v_fma_f32 v21, v21, v61, v101
        v_cvt_f16_f32 v21, v21
        v_mul_f32 v22, v22, v4
        v_fma_f32 v22, v22, v62, v102
        v_cvt_f16_f32 v22, v22
        v_mul_f32 v23, v23, v4
        v_fma_f32 v23, v23, v63, v103
        v_cvt_f16_f32 v23, v23
        v_pack_b32_f16 v60, v20, v21
        v_pack_b32_f16 v61, v22, v23
        global_store_dwordx2 v1, v[60:61], s[10:11] offset:768
        s_cmp_le_u32 s16, 4
        s_cbranch_scc1 .Lstored_4
        v_mul_f32 v24, v24, v4
        v_fma_f32 v24, v24, v64, v104
        v_cvt_f16_f32 v24, v24
        v_mul_f32 v25, v25, v4
        v_fma_f32 v25, v25, v65, v105
        v_cvt_f16_f32 v25, v25
        v_mul_f32 v26, v26, v4
        v_fma_f32 v26, v26, v66, v106
        v_cvt_f16_f32 v26, v26
        v_mul_f32 v27, v27, v4
        v_fma_f32 v27, v27, v67, v107
        v_cvt_f16_f32 v27, v27
        v_pack_b32_f16 v64, v24, v25
        v_pack_b32_f16 v65, v26, v27
        global_store_dwordx2 v1, v[64:65], s[10:11] offset:1024
        s_cmp_le_u32 s16, 5
        s_cbranch_scc1 .Lstored_5
        v_mul_f32 v28, v28, v4
        v_fma_f32 v28, v28, v68, v108
        v_cvt_f16_f32 v28, v28
        v_mul_f32 v29, v29, v4
        v_fma_f32 v29, v29, v69, v109
        v_cvt_f16_f32 v29, v29
        v_mul_f32 v30, v30, v4
        v_fma_f32 v30, v30, v70, v110
        v_cvt_f16_f32 v30, v30
        v_mul_f32 v31, v31, v4
        v_fma_f32 v31, v31, v71, v111
        v_cvt_f16_f32 v31, v31
        v_pack_b32_f16 v68, v28, v29
        v_pack_b32_f16 v69, v30, v31
        global_store_dwordx2 v1, v[68:69], s[10:11] offset:1280
        s_cmp_le_u32 s16, 6
        s_cbranch_scc1 .Lstored_6
        v_mul_f32 v32, v32, v4
        v_fma_f32 v32, v32, v72, v112
        v_cvt_f16_f32 v32, v32
        v_mul_f32 v33, v33, v4
        v_fma_f32 v33, v33, v73, v113
        v_cvt_f16_f32 v33, v33
        v_mul_f32 v34, v34, v4
        v_fma_f32 v34, v34, v74, v114
        v_cvt_f16_f32 v34, v34
        v_mul_f32 v35, v35, v4
        v_fma_f32 v35, v35, v75, v115
        v_cvt_f16_f32 v35, v35
        v_pack_b32_f16 v72, v32, v33
        v_pack_b32_f16 v73, v34, v35
        global_store_dwordx2 v1, v[72:73], s[10:11] offset:1536
        s_cmp_le_u32 s16, 7
        s_cbranch_scc1 .Lstored_7
        v_mul_f32 v36, v36, v4
        v_fma_f32 v36, v36, v76, v116
        v_cvt_f16_f32 v36, v36
        v_mul_f32 v37, v37, v4
        v_fma_f32 v37, v37, v77, v117
        v_cvt_f16_f32 v37, v37
        v_mul_f32 v38, v38, v4
        v_fma_f32 v38, v38, v78, v118
        v_cvt_f16_f32 v38, v38
        v_mul_f32 v39, v39, v4
        v_fma_f32 v39, v39, v79, v119
        v_cvt_f16_f32 v39, v39
        v_pack_b32_f16 v76, v36, v37
        v_pack_b32_f16 v77, v38, v39
        global_store_dwordx2 v1, v[76:77], s[10:11] offset:1792
        s_cmp_le_u32 s16, 8
        s_cbranch_scc1 .Lstored_8
        v_mul_f32 v40, v40, v4
        v_fma_f32 v40, v40, v80, v120
        v_cvt_f16_f32 v40, v40
        v_mul_f32 v41, v41, v4
        v_fma_f32 v41, v41, v81, v121
        v_cvt_f16_f32 v41, v41
        v_mul_f32 v42, v42, v4
        v_fma_f32 v42, v42, v82, v122
        v_cvt_f16_f32 v42, v42
        v_mul_f32 v43, v43, v4
        v_fma_f32 v43, v43, v83, v123
        v_cvt_f16_f32 v43, v43
        v_pack_b32_f16 v80, v40, v41
        v_pack_b32_f16 v81, v42, v43
        global_store_dwordx2 v1, v[80:81], s[10:11] offset:2048
        s_cmp_le_u32 s16, 9
        s_cbranch_scc1 .Lstored_9
        v_mul_f32 v44, v44, v4
        v_fma_f32 v44, v44, v84, v124
        v_cvt_f16_f32 v44, v44
        v_mul_f32 v45, v45, v4
        v_fma_f32 v45, v45, v85, v125
        v_cvt_f16_f32 v45, v45
        v_mul_f32 v46, v46, v4
        v_fma_f32 v46, v46, v86, v126
        v_cvt_f16_f32 v46, v46
        v_mul_f32 v47, v47, v4
        v_fma_f32 v47, v47, v87, v127
        v_cvt_f16_f32 v47, v47
        v_pack_b32_f16 v84, v44, v45
        v_pack_b32_f16 v85, v46, v47
        global_store_dwordx2 v1, v[84:85], s[10:11] offset:2304
.Lstored_0:
.Lstored_1:
.Lstored_2:
.Lstored_3:
.Lstored_4:
.Lstored_5:
.Lstored_6:
.Lstored_7:
.Lstored_8:
.Lstored_9:
        s_endpgm
