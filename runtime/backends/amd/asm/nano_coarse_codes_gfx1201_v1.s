// =============================================================================
// File: nano_coarse_codes_gfx1201_v1.s
// Description: The eight-bit codes of a readout and their total, for the coarse pick of the Nano head.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_coarse_codes_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        v_and_b32 v0, 31, v0
        v_lshlrev_b32 v1, 2, v0
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        s_mul_i32 s12, ttmp9, 12288
        s_lshr_b32 s13, ttmp9, 4
        s_mul_i32 s13, s13, 49216
        s_and_b32 s14, ttmp9, 15
        s_wait_kmcnt 0x0
        s_add_u32 s4, s4, s12
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s13
        s_addc_u32 s7, s7, 0
        global_load_dword v8, v1, s[4:5] offset:0
        global_load_dword v9, v1, s[4:5] offset:128
        global_load_dword v10, v1, s[4:5] offset:256
        global_load_dword v11, v1, s[4:5] offset:384
        global_load_dword v12, v1, s[4:5] offset:512
        global_load_dword v13, v1, s[4:5] offset:640
        global_load_dword v14, v1, s[4:5] offset:768
        global_load_dword v15, v1, s[4:5] offset:896
        global_load_dword v16, v1, s[4:5] offset:1024
        global_load_dword v17, v1, s[4:5] offset:1152
        global_load_dword v18, v1, s[4:5] offset:1280
        global_load_dword v19, v1, s[4:5] offset:1408
        global_load_dword v20, v1, s[4:5] offset:1536
        global_load_dword v21, v1, s[4:5] offset:1664
        global_load_dword v22, v1, s[4:5] offset:1792
        global_load_dword v23, v1, s[4:5] offset:1920
        global_load_dword v24, v1, s[4:5] offset:2048
        global_load_dword v25, v1, s[4:5] offset:2176
        global_load_dword v26, v1, s[4:5] offset:2304
        global_load_dword v27, v1, s[4:5] offset:2432
        global_load_dword v28, v1, s[4:5] offset:2560
        global_load_dword v29, v1, s[4:5] offset:2688
        global_load_dword v30, v1, s[4:5] offset:2816
        global_load_dword v31, v1, s[4:5] offset:2944
        global_load_dword v32, v1, s[4:5] offset:3072
        global_load_dword v33, v1, s[4:5] offset:3200
        global_load_dword v34, v1, s[4:5] offset:3328
        global_load_dword v35, v1, s[4:5] offset:3456
        global_load_dword v36, v1, s[4:5] offset:3584
        global_load_dword v37, v1, s[4:5] offset:3712
        global_load_dword v38, v1, s[4:5] offset:3840
        global_load_dword v39, v1, s[4:5] offset:3968
        global_load_dword v40, v1, s[4:5] offset:4096
        global_load_dword v41, v1, s[4:5] offset:4224
        global_load_dword v42, v1, s[4:5] offset:4352
        global_load_dword v43, v1, s[4:5] offset:4480
        global_load_dword v44, v1, s[4:5] offset:4608
        global_load_dword v45, v1, s[4:5] offset:4736
        global_load_dword v46, v1, s[4:5] offset:4864
        global_load_dword v47, v1, s[4:5] offset:4992
        global_load_dword v48, v1, s[4:5] offset:5120
        global_load_dword v49, v1, s[4:5] offset:5248
        global_load_dword v50, v1, s[4:5] offset:5376
        global_load_dword v51, v1, s[4:5] offset:5504
        global_load_dword v52, v1, s[4:5] offset:5632
        global_load_dword v53, v1, s[4:5] offset:5760
        global_load_dword v54, v1, s[4:5] offset:5888
        global_load_dword v55, v1, s[4:5] offset:6016
        global_load_dword v56, v1, s[4:5] offset:6144
        global_load_dword v57, v1, s[4:5] offset:6272
        global_load_dword v58, v1, s[4:5] offset:6400
        global_load_dword v59, v1, s[4:5] offset:6528
        global_load_dword v60, v1, s[4:5] offset:6656
        global_load_dword v61, v1, s[4:5] offset:6784
        global_load_dword v62, v1, s[4:5] offset:6912
        global_load_dword v63, v1, s[4:5] offset:7040
        global_load_dword v64, v1, s[4:5] offset:7168
        global_load_dword v65, v1, s[4:5] offset:7296
        global_load_dword v66, v1, s[4:5] offset:7424
        global_load_dword v67, v1, s[4:5] offset:7552
        global_load_dword v68, v1, s[4:5] offset:7680
        global_load_dword v69, v1, s[4:5] offset:7808
        global_load_dword v70, v1, s[4:5] offset:7936
        global_load_dword v71, v1, s[4:5] offset:8064
        global_load_dword v72, v1, s[4:5] offset:8192
        global_load_dword v73, v1, s[4:5] offset:8320
        global_load_dword v74, v1, s[4:5] offset:8448
        global_load_dword v75, v1, s[4:5] offset:8576
        global_load_dword v76, v1, s[4:5] offset:8704
        global_load_dword v77, v1, s[4:5] offset:8832
        global_load_dword v78, v1, s[4:5] offset:8960
        global_load_dword v79, v1, s[4:5] offset:9088
        global_load_dword v80, v1, s[4:5] offset:9216
        global_load_dword v81, v1, s[4:5] offset:9344
        global_load_dword v82, v1, s[4:5] offset:9472
        global_load_dword v83, v1, s[4:5] offset:9600
        global_load_dword v84, v1, s[4:5] offset:9728
        global_load_dword v85, v1, s[4:5] offset:9856
        global_load_dword v86, v1, s[4:5] offset:9984
        global_load_dword v87, v1, s[4:5] offset:10112
        global_load_dword v88, v1, s[4:5] offset:10240
        global_load_dword v89, v1, s[4:5] offset:10368
        global_load_dword v90, v1, s[4:5] offset:10496
        global_load_dword v91, v1, s[4:5] offset:10624
        global_load_dword v92, v1, s[4:5] offset:10752
        global_load_dword v93, v1, s[4:5] offset:10880
        global_load_dword v94, v1, s[4:5] offset:11008
        global_load_dword v95, v1, s[4:5] offset:11136
        global_load_dword v96, v1, s[4:5] offset:11264
        global_load_dword v97, v1, s[4:5] offset:11392
        global_load_dword v98, v1, s[4:5] offset:11520
        global_load_dword v99, v1, s[4:5] offset:11648
        global_load_dword v100, v1, s[4:5] offset:11776
        global_load_dword v101, v1, s[4:5] offset:11904
        global_load_dword v102, v1, s[4:5] offset:12032
        global_load_dword v103, v1, s[4:5] offset:12160
        v_mov_b32 v2, 0
        s_wait_loadcnt 0x0
        v_max_num_f32_e64 v2, v2, |v8|
        v_max_num_f32_e64 v2, v2, |v9|
        v_max_num_f32_e64 v2, v2, |v10|
        v_max_num_f32_e64 v2, v2, |v11|
        v_max_num_f32_e64 v2, v2, |v12|
        v_max_num_f32_e64 v2, v2, |v13|
        v_max_num_f32_e64 v2, v2, |v14|
        v_max_num_f32_e64 v2, v2, |v15|
        v_max_num_f32_e64 v2, v2, |v16|
        v_max_num_f32_e64 v2, v2, |v17|
        v_max_num_f32_e64 v2, v2, |v18|
        v_max_num_f32_e64 v2, v2, |v19|
        v_max_num_f32_e64 v2, v2, |v20|
        v_max_num_f32_e64 v2, v2, |v21|
        v_max_num_f32_e64 v2, v2, |v22|
        v_max_num_f32_e64 v2, v2, |v23|
        v_max_num_f32_e64 v2, v2, |v24|
        v_max_num_f32_e64 v2, v2, |v25|
        v_max_num_f32_e64 v2, v2, |v26|
        v_max_num_f32_e64 v2, v2, |v27|
        v_max_num_f32_e64 v2, v2, |v28|
        v_max_num_f32_e64 v2, v2, |v29|
        v_max_num_f32_e64 v2, v2, |v30|
        v_max_num_f32_e64 v2, v2, |v31|
        v_max_num_f32_e64 v2, v2, |v32|
        v_max_num_f32_e64 v2, v2, |v33|
        v_max_num_f32_e64 v2, v2, |v34|
        v_max_num_f32_e64 v2, v2, |v35|
        v_max_num_f32_e64 v2, v2, |v36|
        v_max_num_f32_e64 v2, v2, |v37|
        v_max_num_f32_e64 v2, v2, |v38|
        v_max_num_f32_e64 v2, v2, |v39|
        v_max_num_f32_e64 v2, v2, |v40|
        v_max_num_f32_e64 v2, v2, |v41|
        v_max_num_f32_e64 v2, v2, |v42|
        v_max_num_f32_e64 v2, v2, |v43|
        v_max_num_f32_e64 v2, v2, |v44|
        v_max_num_f32_e64 v2, v2, |v45|
        v_max_num_f32_e64 v2, v2, |v46|
        v_max_num_f32_e64 v2, v2, |v47|
        v_max_num_f32_e64 v2, v2, |v48|
        v_max_num_f32_e64 v2, v2, |v49|
        v_max_num_f32_e64 v2, v2, |v50|
        v_max_num_f32_e64 v2, v2, |v51|
        v_max_num_f32_e64 v2, v2, |v52|
        v_max_num_f32_e64 v2, v2, |v53|
        v_max_num_f32_e64 v2, v2, |v54|
        v_max_num_f32_e64 v2, v2, |v55|
        v_max_num_f32_e64 v2, v2, |v56|
        v_max_num_f32_e64 v2, v2, |v57|
        v_max_num_f32_e64 v2, v2, |v58|
        v_max_num_f32_e64 v2, v2, |v59|
        v_max_num_f32_e64 v2, v2, |v60|
        v_max_num_f32_e64 v2, v2, |v61|
        v_max_num_f32_e64 v2, v2, |v62|
        v_max_num_f32_e64 v2, v2, |v63|
        v_max_num_f32_e64 v2, v2, |v64|
        v_max_num_f32_e64 v2, v2, |v65|
        v_max_num_f32_e64 v2, v2, |v66|
        v_max_num_f32_e64 v2, v2, |v67|
        v_max_num_f32_e64 v2, v2, |v68|
        v_max_num_f32_e64 v2, v2, |v69|
        v_max_num_f32_e64 v2, v2, |v70|
        v_max_num_f32_e64 v2, v2, |v71|
        v_max_num_f32_e64 v2, v2, |v72|
        v_max_num_f32_e64 v2, v2, |v73|
        v_max_num_f32_e64 v2, v2, |v74|
        v_max_num_f32_e64 v2, v2, |v75|
        v_max_num_f32_e64 v2, v2, |v76|
        v_max_num_f32_e64 v2, v2, |v77|
        v_max_num_f32_e64 v2, v2, |v78|
        v_max_num_f32_e64 v2, v2, |v79|
        v_max_num_f32_e64 v2, v2, |v80|
        v_max_num_f32_e64 v2, v2, |v81|
        v_max_num_f32_e64 v2, v2, |v82|
        v_max_num_f32_e64 v2, v2, |v83|
        v_max_num_f32_e64 v2, v2, |v84|
        v_max_num_f32_e64 v2, v2, |v85|
        v_max_num_f32_e64 v2, v2, |v86|
        v_max_num_f32_e64 v2, v2, |v87|
        v_max_num_f32_e64 v2, v2, |v88|
        v_max_num_f32_e64 v2, v2, |v89|
        v_max_num_f32_e64 v2, v2, |v90|
        v_max_num_f32_e64 v2, v2, |v91|
        v_max_num_f32_e64 v2, v2, |v92|
        v_max_num_f32_e64 v2, v2, |v93|
        v_max_num_f32_e64 v2, v2, |v94|
        v_max_num_f32_e64 v2, v2, |v95|
        v_max_num_f32_e64 v2, v2, |v96|
        v_max_num_f32_e64 v2, v2, |v97|
        v_max_num_f32_e64 v2, v2, |v98|
        v_max_num_f32_e64 v2, v2, |v99|
        v_max_num_f32_e64 v2, v2, |v100|
        v_max_num_f32_e64 v2, v2, |v101|
        v_max_num_f32_e64 v2, v2, |v102|
        v_max_num_f32_e64 v2, v2, |v103|
        v_mov_b32_dpp v3, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v2, v3, v2
        v_mov_b32_dpp v3, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v2, v3, v2
        v_mov_b32_dpp v3, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v2, v3, v2
        v_mov_b32_dpp v3, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v2, v3, v2
        v_permlanex16_b32 v3, v2, s40, s41
        v_max_num_f32 v2, v3, v2
        v_max_num_f32 v2, 0x1e3ce508, v2
        v_mov_b32 v3, 0x42fe0000
        v_div_scale_f32 v104, null, v2, v2, v3
        v_rcp_f32 v105, v104
        v_xor_b32 v104, 0x80000000, v104
        v_fma_f32 v106, v104, v105, 1.0
        v_fmac_f32 v105, v106, v105
        v_div_scale_f32 v106, vcc_lo, v3, v2, v3
        v_mul_f32 v5, v106, v105
        v_fma_f32 v6, v104, v5, v106
        v_fmac_f32 v5, v6, v105
        v_fmac_f32 v106, v104, v5
        v_div_fmas_f32 v104, v106, v105, v5
        v_div_fixup_f32 v4, v104, v2, v3
        // v3 the place of the lane's column in a step: its eight, its sixteen, the readout
        v_and_b32 v3, 7, v0
        v_bfe_u32 v5, v0, 3, 1
        v_lshl_or_b32 v3, v5, 8, v3
        v_bfe_u32 v5, v0, 4, 1
        v_lshl_or_b32 v3, v5, 3, v3
        s_lshl_b32 s15, s14, 4
        v_or_b32 v3, s15, v3
        v_mov_b32 v2, 0
        v_mul_f32 v8, v8, v4
        v_rndne_f32 v8, v8
        v_cvt_i32_f32 v8, v8
        v_add_nc_u32 v2, v2, v8
        global_store_byte v3, v8, s[6:7] offset:0
        v_mul_f32 v9, v9, v4
        v_rndne_f32 v9, v9
        v_cvt_i32_f32 v9, v9
        v_add_nc_u32 v2, v2, v9
        global_store_byte v3, v9, s[6:7] offset:512
        v_mul_f32 v10, v10, v4
        v_rndne_f32 v10, v10
        v_cvt_i32_f32 v10, v10
        v_add_nc_u32 v2, v2, v10
        global_store_byte v3, v10, s[6:7] offset:1024
        v_mul_f32 v11, v11, v4
        v_rndne_f32 v11, v11
        v_cvt_i32_f32 v11, v11
        v_add_nc_u32 v2, v2, v11
        global_store_byte v3, v11, s[6:7] offset:1536
        v_mul_f32 v12, v12, v4
        v_rndne_f32 v12, v12
        v_cvt_i32_f32 v12, v12
        v_add_nc_u32 v2, v2, v12
        global_store_byte v3, v12, s[6:7] offset:2048
        v_mul_f32 v13, v13, v4
        v_rndne_f32 v13, v13
        v_cvt_i32_f32 v13, v13
        v_add_nc_u32 v2, v2, v13
        global_store_byte v3, v13, s[6:7] offset:2560
        v_mul_f32 v14, v14, v4
        v_rndne_f32 v14, v14
        v_cvt_i32_f32 v14, v14
        v_add_nc_u32 v2, v2, v14
        global_store_byte v3, v14, s[6:7] offset:3072
        v_mul_f32 v15, v15, v4
        v_rndne_f32 v15, v15
        v_cvt_i32_f32 v15, v15
        v_add_nc_u32 v2, v2, v15
        global_store_byte v3, v15, s[6:7] offset:3584
        v_mul_f32 v16, v16, v4
        v_rndne_f32 v16, v16
        v_cvt_i32_f32 v16, v16
        v_add_nc_u32 v2, v2, v16
        global_store_byte v3, v16, s[6:7] offset:4096
        v_mul_f32 v17, v17, v4
        v_rndne_f32 v17, v17
        v_cvt_i32_f32 v17, v17
        v_add_nc_u32 v2, v2, v17
        global_store_byte v3, v17, s[6:7] offset:4608
        v_mul_f32 v18, v18, v4
        v_rndne_f32 v18, v18
        v_cvt_i32_f32 v18, v18
        v_add_nc_u32 v2, v2, v18
        global_store_byte v3, v18, s[6:7] offset:5120
        v_mul_f32 v19, v19, v4
        v_rndne_f32 v19, v19
        v_cvt_i32_f32 v19, v19
        v_add_nc_u32 v2, v2, v19
        global_store_byte v3, v19, s[6:7] offset:5632
        v_mul_f32 v20, v20, v4
        v_rndne_f32 v20, v20
        v_cvt_i32_f32 v20, v20
        v_add_nc_u32 v2, v2, v20
        global_store_byte v3, v20, s[6:7] offset:6144
        v_mul_f32 v21, v21, v4
        v_rndne_f32 v21, v21
        v_cvt_i32_f32 v21, v21
        v_add_nc_u32 v2, v2, v21
        global_store_byte v3, v21, s[6:7] offset:6656
        v_mul_f32 v22, v22, v4
        v_rndne_f32 v22, v22
        v_cvt_i32_f32 v22, v22
        v_add_nc_u32 v2, v2, v22
        global_store_byte v3, v22, s[6:7] offset:7168
        v_mul_f32 v23, v23, v4
        v_rndne_f32 v23, v23
        v_cvt_i32_f32 v23, v23
        v_add_nc_u32 v2, v2, v23
        global_store_byte v3, v23, s[6:7] offset:7680
        v_mul_f32 v24, v24, v4
        v_rndne_f32 v24, v24
        v_cvt_i32_f32 v24, v24
        v_add_nc_u32 v2, v2, v24
        global_store_byte v3, v24, s[6:7] offset:8192
        v_mul_f32 v25, v25, v4
        v_rndne_f32 v25, v25
        v_cvt_i32_f32 v25, v25
        v_add_nc_u32 v2, v2, v25
        global_store_byte v3, v25, s[6:7] offset:8704
        v_mul_f32 v26, v26, v4
        v_rndne_f32 v26, v26
        v_cvt_i32_f32 v26, v26
        v_add_nc_u32 v2, v2, v26
        global_store_byte v3, v26, s[6:7] offset:9216
        v_mul_f32 v27, v27, v4
        v_rndne_f32 v27, v27
        v_cvt_i32_f32 v27, v27
        v_add_nc_u32 v2, v2, v27
        global_store_byte v3, v27, s[6:7] offset:9728
        v_mul_f32 v28, v28, v4
        v_rndne_f32 v28, v28
        v_cvt_i32_f32 v28, v28
        v_add_nc_u32 v2, v2, v28
        global_store_byte v3, v28, s[6:7] offset:10240
        v_mul_f32 v29, v29, v4
        v_rndne_f32 v29, v29
        v_cvt_i32_f32 v29, v29
        v_add_nc_u32 v2, v2, v29
        global_store_byte v3, v29, s[6:7] offset:10752
        v_mul_f32 v30, v30, v4
        v_rndne_f32 v30, v30
        v_cvt_i32_f32 v30, v30
        v_add_nc_u32 v2, v2, v30
        global_store_byte v3, v30, s[6:7] offset:11264
        v_mul_f32 v31, v31, v4
        v_rndne_f32 v31, v31
        v_cvt_i32_f32 v31, v31
        v_add_nc_u32 v2, v2, v31
        global_store_byte v3, v31, s[6:7] offset:11776
        v_mul_f32 v32, v32, v4
        v_rndne_f32 v32, v32
        v_cvt_i32_f32 v32, v32
        v_add_nc_u32 v2, v2, v32
        global_store_byte v3, v32, s[6:7] offset:12288
        v_mul_f32 v33, v33, v4
        v_rndne_f32 v33, v33
        v_cvt_i32_f32 v33, v33
        v_add_nc_u32 v2, v2, v33
        global_store_byte v3, v33, s[6:7] offset:12800
        v_mul_f32 v34, v34, v4
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_add_nc_u32 v2, v2, v34
        global_store_byte v3, v34, s[6:7] offset:13312
        v_mul_f32 v35, v35, v4
        v_rndne_f32 v35, v35
        v_cvt_i32_f32 v35, v35
        v_add_nc_u32 v2, v2, v35
        global_store_byte v3, v35, s[6:7] offset:13824
        v_mul_f32 v36, v36, v4
        v_rndne_f32 v36, v36
        v_cvt_i32_f32 v36, v36
        v_add_nc_u32 v2, v2, v36
        global_store_byte v3, v36, s[6:7] offset:14336
        v_mul_f32 v37, v37, v4
        v_rndne_f32 v37, v37
        v_cvt_i32_f32 v37, v37
        v_add_nc_u32 v2, v2, v37
        global_store_byte v3, v37, s[6:7] offset:14848
        v_mul_f32 v38, v38, v4
        v_rndne_f32 v38, v38
        v_cvt_i32_f32 v38, v38
        v_add_nc_u32 v2, v2, v38
        global_store_byte v3, v38, s[6:7] offset:15360
        v_mul_f32 v39, v39, v4
        v_rndne_f32 v39, v39
        v_cvt_i32_f32 v39, v39
        v_add_nc_u32 v2, v2, v39
        global_store_byte v3, v39, s[6:7] offset:15872
        v_mul_f32 v40, v40, v4
        v_rndne_f32 v40, v40
        v_cvt_i32_f32 v40, v40
        v_add_nc_u32 v2, v2, v40
        global_store_byte v3, v40, s[6:7] offset:16384
        v_mul_f32 v41, v41, v4
        v_rndne_f32 v41, v41
        v_cvt_i32_f32 v41, v41
        v_add_nc_u32 v2, v2, v41
        global_store_byte v3, v41, s[6:7] offset:16896
        v_mul_f32 v42, v42, v4
        v_rndne_f32 v42, v42
        v_cvt_i32_f32 v42, v42
        v_add_nc_u32 v2, v2, v42
        global_store_byte v3, v42, s[6:7] offset:17408
        v_mul_f32 v43, v43, v4
        v_rndne_f32 v43, v43
        v_cvt_i32_f32 v43, v43
        v_add_nc_u32 v2, v2, v43
        global_store_byte v3, v43, s[6:7] offset:17920
        v_mul_f32 v44, v44, v4
        v_rndne_f32 v44, v44
        v_cvt_i32_f32 v44, v44
        v_add_nc_u32 v2, v2, v44
        global_store_byte v3, v44, s[6:7] offset:18432
        v_mul_f32 v45, v45, v4
        v_rndne_f32 v45, v45
        v_cvt_i32_f32 v45, v45
        v_add_nc_u32 v2, v2, v45
        global_store_byte v3, v45, s[6:7] offset:18944
        v_mul_f32 v46, v46, v4
        v_rndne_f32 v46, v46
        v_cvt_i32_f32 v46, v46
        v_add_nc_u32 v2, v2, v46
        global_store_byte v3, v46, s[6:7] offset:19456
        v_mul_f32 v47, v47, v4
        v_rndne_f32 v47, v47
        v_cvt_i32_f32 v47, v47
        v_add_nc_u32 v2, v2, v47
        global_store_byte v3, v47, s[6:7] offset:19968
        v_mul_f32 v48, v48, v4
        v_rndne_f32 v48, v48
        v_cvt_i32_f32 v48, v48
        v_add_nc_u32 v2, v2, v48
        global_store_byte v3, v48, s[6:7] offset:20480
        v_mul_f32 v49, v49, v4
        v_rndne_f32 v49, v49
        v_cvt_i32_f32 v49, v49
        v_add_nc_u32 v2, v2, v49
        global_store_byte v3, v49, s[6:7] offset:20992
        v_mul_f32 v50, v50, v4
        v_rndne_f32 v50, v50
        v_cvt_i32_f32 v50, v50
        v_add_nc_u32 v2, v2, v50
        global_store_byte v3, v50, s[6:7] offset:21504
        v_mul_f32 v51, v51, v4
        v_rndne_f32 v51, v51
        v_cvt_i32_f32 v51, v51
        v_add_nc_u32 v2, v2, v51
        global_store_byte v3, v51, s[6:7] offset:22016
        v_mul_f32 v52, v52, v4
        v_rndne_f32 v52, v52
        v_cvt_i32_f32 v52, v52
        v_add_nc_u32 v2, v2, v52
        global_store_byte v3, v52, s[6:7] offset:22528
        v_mul_f32 v53, v53, v4
        v_rndne_f32 v53, v53
        v_cvt_i32_f32 v53, v53
        v_add_nc_u32 v2, v2, v53
        global_store_byte v3, v53, s[6:7] offset:23040
        v_mul_f32 v54, v54, v4
        v_rndne_f32 v54, v54
        v_cvt_i32_f32 v54, v54
        v_add_nc_u32 v2, v2, v54
        global_store_byte v3, v54, s[6:7] offset:23552
        v_mul_f32 v55, v55, v4
        v_rndne_f32 v55, v55
        v_cvt_i32_f32 v55, v55
        v_add_nc_u32 v2, v2, v55
        global_store_byte v3, v55, s[6:7] offset:24064
        v_mul_f32 v56, v56, v4
        v_rndne_f32 v56, v56
        v_cvt_i32_f32 v56, v56
        v_add_nc_u32 v2, v2, v56
        global_store_byte v3, v56, s[6:7] offset:24576
        v_mul_f32 v57, v57, v4
        v_rndne_f32 v57, v57
        v_cvt_i32_f32 v57, v57
        v_add_nc_u32 v2, v2, v57
        global_store_byte v3, v57, s[6:7] offset:25088
        v_mul_f32 v58, v58, v4
        v_rndne_f32 v58, v58
        v_cvt_i32_f32 v58, v58
        v_add_nc_u32 v2, v2, v58
        global_store_byte v3, v58, s[6:7] offset:25600
        v_mul_f32 v59, v59, v4
        v_rndne_f32 v59, v59
        v_cvt_i32_f32 v59, v59
        v_add_nc_u32 v2, v2, v59
        global_store_byte v3, v59, s[6:7] offset:26112
        v_mul_f32 v60, v60, v4
        v_rndne_f32 v60, v60
        v_cvt_i32_f32 v60, v60
        v_add_nc_u32 v2, v2, v60
        global_store_byte v3, v60, s[6:7] offset:26624
        v_mul_f32 v61, v61, v4
        v_rndne_f32 v61, v61
        v_cvt_i32_f32 v61, v61
        v_add_nc_u32 v2, v2, v61
        global_store_byte v3, v61, s[6:7] offset:27136
        v_mul_f32 v62, v62, v4
        v_rndne_f32 v62, v62
        v_cvt_i32_f32 v62, v62
        v_add_nc_u32 v2, v2, v62
        global_store_byte v3, v62, s[6:7] offset:27648
        v_mul_f32 v63, v63, v4
        v_rndne_f32 v63, v63
        v_cvt_i32_f32 v63, v63
        v_add_nc_u32 v2, v2, v63
        global_store_byte v3, v63, s[6:7] offset:28160
        v_mul_f32 v64, v64, v4
        v_rndne_f32 v64, v64
        v_cvt_i32_f32 v64, v64
        v_add_nc_u32 v2, v2, v64
        global_store_byte v3, v64, s[6:7] offset:28672
        v_mul_f32 v65, v65, v4
        v_rndne_f32 v65, v65
        v_cvt_i32_f32 v65, v65
        v_add_nc_u32 v2, v2, v65
        global_store_byte v3, v65, s[6:7] offset:29184
        v_mul_f32 v66, v66, v4
        v_rndne_f32 v66, v66
        v_cvt_i32_f32 v66, v66
        v_add_nc_u32 v2, v2, v66
        global_store_byte v3, v66, s[6:7] offset:29696
        v_mul_f32 v67, v67, v4
        v_rndne_f32 v67, v67
        v_cvt_i32_f32 v67, v67
        v_add_nc_u32 v2, v2, v67
        global_store_byte v3, v67, s[6:7] offset:30208
        v_mul_f32 v68, v68, v4
        v_rndne_f32 v68, v68
        v_cvt_i32_f32 v68, v68
        v_add_nc_u32 v2, v2, v68
        global_store_byte v3, v68, s[6:7] offset:30720
        v_mul_f32 v69, v69, v4
        v_rndne_f32 v69, v69
        v_cvt_i32_f32 v69, v69
        v_add_nc_u32 v2, v2, v69
        global_store_byte v3, v69, s[6:7] offset:31232
        v_mul_f32 v70, v70, v4
        v_rndne_f32 v70, v70
        v_cvt_i32_f32 v70, v70
        v_add_nc_u32 v2, v2, v70
        global_store_byte v3, v70, s[6:7] offset:31744
        v_mul_f32 v71, v71, v4
        v_rndne_f32 v71, v71
        v_cvt_i32_f32 v71, v71
        v_add_nc_u32 v2, v2, v71
        global_store_byte v3, v71, s[6:7] offset:32256
        v_mul_f32 v72, v72, v4
        v_rndne_f32 v72, v72
        v_cvt_i32_f32 v72, v72
        v_add_nc_u32 v2, v2, v72
        global_store_byte v3, v72, s[6:7] offset:32768
        v_mul_f32 v73, v73, v4
        v_rndne_f32 v73, v73
        v_cvt_i32_f32 v73, v73
        v_add_nc_u32 v2, v2, v73
        global_store_byte v3, v73, s[6:7] offset:33280
        v_mul_f32 v74, v74, v4
        v_rndne_f32 v74, v74
        v_cvt_i32_f32 v74, v74
        v_add_nc_u32 v2, v2, v74
        global_store_byte v3, v74, s[6:7] offset:33792
        v_mul_f32 v75, v75, v4
        v_rndne_f32 v75, v75
        v_cvt_i32_f32 v75, v75
        v_add_nc_u32 v2, v2, v75
        global_store_byte v3, v75, s[6:7] offset:34304
        v_mul_f32 v76, v76, v4
        v_rndne_f32 v76, v76
        v_cvt_i32_f32 v76, v76
        v_add_nc_u32 v2, v2, v76
        global_store_byte v3, v76, s[6:7] offset:34816
        v_mul_f32 v77, v77, v4
        v_rndne_f32 v77, v77
        v_cvt_i32_f32 v77, v77
        v_add_nc_u32 v2, v2, v77
        global_store_byte v3, v77, s[6:7] offset:35328
        v_mul_f32 v78, v78, v4
        v_rndne_f32 v78, v78
        v_cvt_i32_f32 v78, v78
        v_add_nc_u32 v2, v2, v78
        global_store_byte v3, v78, s[6:7] offset:35840
        v_mul_f32 v79, v79, v4
        v_rndne_f32 v79, v79
        v_cvt_i32_f32 v79, v79
        v_add_nc_u32 v2, v2, v79
        global_store_byte v3, v79, s[6:7] offset:36352
        v_mul_f32 v80, v80, v4
        v_rndne_f32 v80, v80
        v_cvt_i32_f32 v80, v80
        v_add_nc_u32 v2, v2, v80
        global_store_byte v3, v80, s[6:7] offset:36864
        v_mul_f32 v81, v81, v4
        v_rndne_f32 v81, v81
        v_cvt_i32_f32 v81, v81
        v_add_nc_u32 v2, v2, v81
        global_store_byte v3, v81, s[6:7] offset:37376
        v_mul_f32 v82, v82, v4
        v_rndne_f32 v82, v82
        v_cvt_i32_f32 v82, v82
        v_add_nc_u32 v2, v2, v82
        global_store_byte v3, v82, s[6:7] offset:37888
        v_mul_f32 v83, v83, v4
        v_rndne_f32 v83, v83
        v_cvt_i32_f32 v83, v83
        v_add_nc_u32 v2, v2, v83
        global_store_byte v3, v83, s[6:7] offset:38400
        v_mul_f32 v84, v84, v4
        v_rndne_f32 v84, v84
        v_cvt_i32_f32 v84, v84
        v_add_nc_u32 v2, v2, v84
        global_store_byte v3, v84, s[6:7] offset:38912
        v_mul_f32 v85, v85, v4
        v_rndne_f32 v85, v85
        v_cvt_i32_f32 v85, v85
        v_add_nc_u32 v2, v2, v85
        global_store_byte v3, v85, s[6:7] offset:39424
        v_mul_f32 v86, v86, v4
        v_rndne_f32 v86, v86
        v_cvt_i32_f32 v86, v86
        v_add_nc_u32 v2, v2, v86
        global_store_byte v3, v86, s[6:7] offset:39936
        v_mul_f32 v87, v87, v4
        v_rndne_f32 v87, v87
        v_cvt_i32_f32 v87, v87
        v_add_nc_u32 v2, v2, v87
        global_store_byte v3, v87, s[6:7] offset:40448
        v_mul_f32 v88, v88, v4
        v_rndne_f32 v88, v88
        v_cvt_i32_f32 v88, v88
        v_add_nc_u32 v2, v2, v88
        global_store_byte v3, v88, s[6:7] offset:40960
        v_mul_f32 v89, v89, v4
        v_rndne_f32 v89, v89
        v_cvt_i32_f32 v89, v89
        v_add_nc_u32 v2, v2, v89
        global_store_byte v3, v89, s[6:7] offset:41472
        v_mul_f32 v90, v90, v4
        v_rndne_f32 v90, v90
        v_cvt_i32_f32 v90, v90
        v_add_nc_u32 v2, v2, v90
        global_store_byte v3, v90, s[6:7] offset:41984
        v_mul_f32 v91, v91, v4
        v_rndne_f32 v91, v91
        v_cvt_i32_f32 v91, v91
        v_add_nc_u32 v2, v2, v91
        global_store_byte v3, v91, s[6:7] offset:42496
        v_mul_f32 v92, v92, v4
        v_rndne_f32 v92, v92
        v_cvt_i32_f32 v92, v92
        v_add_nc_u32 v2, v2, v92
        global_store_byte v3, v92, s[6:7] offset:43008
        v_mul_f32 v93, v93, v4
        v_rndne_f32 v93, v93
        v_cvt_i32_f32 v93, v93
        v_add_nc_u32 v2, v2, v93
        global_store_byte v3, v93, s[6:7] offset:43520
        v_mul_f32 v94, v94, v4
        v_rndne_f32 v94, v94
        v_cvt_i32_f32 v94, v94
        v_add_nc_u32 v2, v2, v94
        global_store_byte v3, v94, s[6:7] offset:44032
        v_mul_f32 v95, v95, v4
        v_rndne_f32 v95, v95
        v_cvt_i32_f32 v95, v95
        v_add_nc_u32 v2, v2, v95
        global_store_byte v3, v95, s[6:7] offset:44544
        v_mul_f32 v96, v96, v4
        v_rndne_f32 v96, v96
        v_cvt_i32_f32 v96, v96
        v_add_nc_u32 v2, v2, v96
        global_store_byte v3, v96, s[6:7] offset:45056
        v_mul_f32 v97, v97, v4
        v_rndne_f32 v97, v97
        v_cvt_i32_f32 v97, v97
        v_add_nc_u32 v2, v2, v97
        global_store_byte v3, v97, s[6:7] offset:45568
        v_mul_f32 v98, v98, v4
        v_rndne_f32 v98, v98
        v_cvt_i32_f32 v98, v98
        v_add_nc_u32 v2, v2, v98
        global_store_byte v3, v98, s[6:7] offset:46080
        v_mul_f32 v99, v99, v4
        v_rndne_f32 v99, v99
        v_cvt_i32_f32 v99, v99
        v_add_nc_u32 v2, v2, v99
        global_store_byte v3, v99, s[6:7] offset:46592
        v_mul_f32 v100, v100, v4
        v_rndne_f32 v100, v100
        v_cvt_i32_f32 v100, v100
        v_add_nc_u32 v2, v2, v100
        global_store_byte v3, v100, s[6:7] offset:47104
        v_mul_f32 v101, v101, v4
        v_rndne_f32 v101, v101
        v_cvt_i32_f32 v101, v101
        v_add_nc_u32 v2, v2, v101
        global_store_byte v3, v101, s[6:7] offset:47616
        v_mul_f32 v102, v102, v4
        v_rndne_f32 v102, v102
        v_cvt_i32_f32 v102, v102
        v_add_nc_u32 v2, v2, v102
        global_store_byte v3, v102, s[6:7] offset:48128
        v_mul_f32 v103, v103, v4
        v_rndne_f32 v103, v103
        v_cvt_i32_f32 v103, v103
        v_add_nc_u32 v2, v2, v103
        global_store_byte v3, v103, s[6:7] offset:48640
        v_mov_b32_dpp v5, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_nc_u32 v2, v5, v2
        v_mov_b32_dpp v5, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32 v2, v5, v2
        v_mov_b32_dpp v5, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32 v2, v5, v2
        v_mov_b32_dpp v5, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32 v2, v5, v2
        v_permlanex16_b32 v5, v2, s40, s41
        v_add_nc_u32 v2, v5, v2
        s_lshl_b32 s14, s14, 2
        s_mov_b32 exec_lo, 1
        s_wait_alu 0xfffe
        v_mov_b32 v3, s14
        global_store_dword v3, v2, s[6:7] offset:49152
        s_endpgm
