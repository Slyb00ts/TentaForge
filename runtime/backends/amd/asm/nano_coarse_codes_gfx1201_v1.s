// =============================================================================
// File: nano_coarse_codes_gfx1201_v1.s
// Description: The eight-bit codes of a readout as planes of bits, for the coarse pick of the Nano head.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_coarse_codes_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        v_and_b32 v0, 31, v0
        v_lshlrev_b32 v1, 2, v0
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        s_mul_i32 s12, ttmp9, 12288
        s_mul_i32 s13, ttmp9, 4096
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
        v_mov_b32 v2, 0
        v_mul_f32 v8, v8, v4
        v_rndne_f32 v8, v8
        v_cvt_i32_f32 v8, v8
        v_add_nc_u32 v2, v2, v8
        v_mul_f32 v9, v9, v4
        v_rndne_f32 v9, v9
        v_cvt_i32_f32 v9, v9
        v_add_nc_u32 v2, v2, v9
        v_mul_f32 v10, v10, v4
        v_rndne_f32 v10, v10
        v_cvt_i32_f32 v10, v10
        v_add_nc_u32 v2, v2, v10
        v_mul_f32 v11, v11, v4
        v_rndne_f32 v11, v11
        v_cvt_i32_f32 v11, v11
        v_add_nc_u32 v2, v2, v11
        v_mul_f32 v12, v12, v4
        v_rndne_f32 v12, v12
        v_cvt_i32_f32 v12, v12
        v_add_nc_u32 v2, v2, v12
        v_mul_f32 v13, v13, v4
        v_rndne_f32 v13, v13
        v_cvt_i32_f32 v13, v13
        v_add_nc_u32 v2, v2, v13
        v_mul_f32 v14, v14, v4
        v_rndne_f32 v14, v14
        v_cvt_i32_f32 v14, v14
        v_add_nc_u32 v2, v2, v14
        v_mul_f32 v15, v15, v4
        v_rndne_f32 v15, v15
        v_cvt_i32_f32 v15, v15
        v_add_nc_u32 v2, v2, v15
        v_mul_f32 v16, v16, v4
        v_rndne_f32 v16, v16
        v_cvt_i32_f32 v16, v16
        v_add_nc_u32 v2, v2, v16
        v_mul_f32 v17, v17, v4
        v_rndne_f32 v17, v17
        v_cvt_i32_f32 v17, v17
        v_add_nc_u32 v2, v2, v17
        v_mul_f32 v18, v18, v4
        v_rndne_f32 v18, v18
        v_cvt_i32_f32 v18, v18
        v_add_nc_u32 v2, v2, v18
        v_mul_f32 v19, v19, v4
        v_rndne_f32 v19, v19
        v_cvt_i32_f32 v19, v19
        v_add_nc_u32 v2, v2, v19
        v_mul_f32 v20, v20, v4
        v_rndne_f32 v20, v20
        v_cvt_i32_f32 v20, v20
        v_add_nc_u32 v2, v2, v20
        v_mul_f32 v21, v21, v4
        v_rndne_f32 v21, v21
        v_cvt_i32_f32 v21, v21
        v_add_nc_u32 v2, v2, v21
        v_mul_f32 v22, v22, v4
        v_rndne_f32 v22, v22
        v_cvt_i32_f32 v22, v22
        v_add_nc_u32 v2, v2, v22
        v_mul_f32 v23, v23, v4
        v_rndne_f32 v23, v23
        v_cvt_i32_f32 v23, v23
        v_add_nc_u32 v2, v2, v23
        v_mul_f32 v24, v24, v4
        v_rndne_f32 v24, v24
        v_cvt_i32_f32 v24, v24
        v_add_nc_u32 v2, v2, v24
        v_mul_f32 v25, v25, v4
        v_rndne_f32 v25, v25
        v_cvt_i32_f32 v25, v25
        v_add_nc_u32 v2, v2, v25
        v_mul_f32 v26, v26, v4
        v_rndne_f32 v26, v26
        v_cvt_i32_f32 v26, v26
        v_add_nc_u32 v2, v2, v26
        v_mul_f32 v27, v27, v4
        v_rndne_f32 v27, v27
        v_cvt_i32_f32 v27, v27
        v_add_nc_u32 v2, v2, v27
        v_mul_f32 v28, v28, v4
        v_rndne_f32 v28, v28
        v_cvt_i32_f32 v28, v28
        v_add_nc_u32 v2, v2, v28
        v_mul_f32 v29, v29, v4
        v_rndne_f32 v29, v29
        v_cvt_i32_f32 v29, v29
        v_add_nc_u32 v2, v2, v29
        v_mul_f32 v30, v30, v4
        v_rndne_f32 v30, v30
        v_cvt_i32_f32 v30, v30
        v_add_nc_u32 v2, v2, v30
        v_mul_f32 v31, v31, v4
        v_rndne_f32 v31, v31
        v_cvt_i32_f32 v31, v31
        v_add_nc_u32 v2, v2, v31
        v_mul_f32 v32, v32, v4
        v_rndne_f32 v32, v32
        v_cvt_i32_f32 v32, v32
        v_add_nc_u32 v2, v2, v32
        v_mul_f32 v33, v33, v4
        v_rndne_f32 v33, v33
        v_cvt_i32_f32 v33, v33
        v_add_nc_u32 v2, v2, v33
        v_mul_f32 v34, v34, v4
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_add_nc_u32 v2, v2, v34
        v_mul_f32 v35, v35, v4
        v_rndne_f32 v35, v35
        v_cvt_i32_f32 v35, v35
        v_add_nc_u32 v2, v2, v35
        v_mul_f32 v36, v36, v4
        v_rndne_f32 v36, v36
        v_cvt_i32_f32 v36, v36
        v_add_nc_u32 v2, v2, v36
        v_mul_f32 v37, v37, v4
        v_rndne_f32 v37, v37
        v_cvt_i32_f32 v37, v37
        v_add_nc_u32 v2, v2, v37
        v_mul_f32 v38, v38, v4
        v_rndne_f32 v38, v38
        v_cvt_i32_f32 v38, v38
        v_add_nc_u32 v2, v2, v38
        v_mul_f32 v39, v39, v4
        v_rndne_f32 v39, v39
        v_cvt_i32_f32 v39, v39
        v_add_nc_u32 v2, v2, v39
        v_mul_f32 v40, v40, v4
        v_rndne_f32 v40, v40
        v_cvt_i32_f32 v40, v40
        v_add_nc_u32 v2, v2, v40
        v_mul_f32 v41, v41, v4
        v_rndne_f32 v41, v41
        v_cvt_i32_f32 v41, v41
        v_add_nc_u32 v2, v2, v41
        v_mul_f32 v42, v42, v4
        v_rndne_f32 v42, v42
        v_cvt_i32_f32 v42, v42
        v_add_nc_u32 v2, v2, v42
        v_mul_f32 v43, v43, v4
        v_rndne_f32 v43, v43
        v_cvt_i32_f32 v43, v43
        v_add_nc_u32 v2, v2, v43
        v_mul_f32 v44, v44, v4
        v_rndne_f32 v44, v44
        v_cvt_i32_f32 v44, v44
        v_add_nc_u32 v2, v2, v44
        v_mul_f32 v45, v45, v4
        v_rndne_f32 v45, v45
        v_cvt_i32_f32 v45, v45
        v_add_nc_u32 v2, v2, v45
        v_mul_f32 v46, v46, v4
        v_rndne_f32 v46, v46
        v_cvt_i32_f32 v46, v46
        v_add_nc_u32 v2, v2, v46
        v_mul_f32 v47, v47, v4
        v_rndne_f32 v47, v47
        v_cvt_i32_f32 v47, v47
        v_add_nc_u32 v2, v2, v47
        v_mul_f32 v48, v48, v4
        v_rndne_f32 v48, v48
        v_cvt_i32_f32 v48, v48
        v_add_nc_u32 v2, v2, v48
        v_mul_f32 v49, v49, v4
        v_rndne_f32 v49, v49
        v_cvt_i32_f32 v49, v49
        v_add_nc_u32 v2, v2, v49
        v_mul_f32 v50, v50, v4
        v_rndne_f32 v50, v50
        v_cvt_i32_f32 v50, v50
        v_add_nc_u32 v2, v2, v50
        v_mul_f32 v51, v51, v4
        v_rndne_f32 v51, v51
        v_cvt_i32_f32 v51, v51
        v_add_nc_u32 v2, v2, v51
        v_mul_f32 v52, v52, v4
        v_rndne_f32 v52, v52
        v_cvt_i32_f32 v52, v52
        v_add_nc_u32 v2, v2, v52
        v_mul_f32 v53, v53, v4
        v_rndne_f32 v53, v53
        v_cvt_i32_f32 v53, v53
        v_add_nc_u32 v2, v2, v53
        v_mul_f32 v54, v54, v4
        v_rndne_f32 v54, v54
        v_cvt_i32_f32 v54, v54
        v_add_nc_u32 v2, v2, v54
        v_mul_f32 v55, v55, v4
        v_rndne_f32 v55, v55
        v_cvt_i32_f32 v55, v55
        v_add_nc_u32 v2, v2, v55
        v_mul_f32 v56, v56, v4
        v_rndne_f32 v56, v56
        v_cvt_i32_f32 v56, v56
        v_add_nc_u32 v2, v2, v56
        v_mul_f32 v57, v57, v4
        v_rndne_f32 v57, v57
        v_cvt_i32_f32 v57, v57
        v_add_nc_u32 v2, v2, v57
        v_mul_f32 v58, v58, v4
        v_rndne_f32 v58, v58
        v_cvt_i32_f32 v58, v58
        v_add_nc_u32 v2, v2, v58
        v_mul_f32 v59, v59, v4
        v_rndne_f32 v59, v59
        v_cvt_i32_f32 v59, v59
        v_add_nc_u32 v2, v2, v59
        v_mul_f32 v60, v60, v4
        v_rndne_f32 v60, v60
        v_cvt_i32_f32 v60, v60
        v_add_nc_u32 v2, v2, v60
        v_mul_f32 v61, v61, v4
        v_rndne_f32 v61, v61
        v_cvt_i32_f32 v61, v61
        v_add_nc_u32 v2, v2, v61
        v_mul_f32 v62, v62, v4
        v_rndne_f32 v62, v62
        v_cvt_i32_f32 v62, v62
        v_add_nc_u32 v2, v2, v62
        v_mul_f32 v63, v63, v4
        v_rndne_f32 v63, v63
        v_cvt_i32_f32 v63, v63
        v_add_nc_u32 v2, v2, v63
        v_mul_f32 v64, v64, v4
        v_rndne_f32 v64, v64
        v_cvt_i32_f32 v64, v64
        v_add_nc_u32 v2, v2, v64
        v_mul_f32 v65, v65, v4
        v_rndne_f32 v65, v65
        v_cvt_i32_f32 v65, v65
        v_add_nc_u32 v2, v2, v65
        v_mul_f32 v66, v66, v4
        v_rndne_f32 v66, v66
        v_cvt_i32_f32 v66, v66
        v_add_nc_u32 v2, v2, v66
        v_mul_f32 v67, v67, v4
        v_rndne_f32 v67, v67
        v_cvt_i32_f32 v67, v67
        v_add_nc_u32 v2, v2, v67
        v_mul_f32 v68, v68, v4
        v_rndne_f32 v68, v68
        v_cvt_i32_f32 v68, v68
        v_add_nc_u32 v2, v2, v68
        v_mul_f32 v69, v69, v4
        v_rndne_f32 v69, v69
        v_cvt_i32_f32 v69, v69
        v_add_nc_u32 v2, v2, v69
        v_mul_f32 v70, v70, v4
        v_rndne_f32 v70, v70
        v_cvt_i32_f32 v70, v70
        v_add_nc_u32 v2, v2, v70
        v_mul_f32 v71, v71, v4
        v_rndne_f32 v71, v71
        v_cvt_i32_f32 v71, v71
        v_add_nc_u32 v2, v2, v71
        v_mul_f32 v72, v72, v4
        v_rndne_f32 v72, v72
        v_cvt_i32_f32 v72, v72
        v_add_nc_u32 v2, v2, v72
        v_mul_f32 v73, v73, v4
        v_rndne_f32 v73, v73
        v_cvt_i32_f32 v73, v73
        v_add_nc_u32 v2, v2, v73
        v_mul_f32 v74, v74, v4
        v_rndne_f32 v74, v74
        v_cvt_i32_f32 v74, v74
        v_add_nc_u32 v2, v2, v74
        v_mul_f32 v75, v75, v4
        v_rndne_f32 v75, v75
        v_cvt_i32_f32 v75, v75
        v_add_nc_u32 v2, v2, v75
        v_mul_f32 v76, v76, v4
        v_rndne_f32 v76, v76
        v_cvt_i32_f32 v76, v76
        v_add_nc_u32 v2, v2, v76
        v_mul_f32 v77, v77, v4
        v_rndne_f32 v77, v77
        v_cvt_i32_f32 v77, v77
        v_add_nc_u32 v2, v2, v77
        v_mul_f32 v78, v78, v4
        v_rndne_f32 v78, v78
        v_cvt_i32_f32 v78, v78
        v_add_nc_u32 v2, v2, v78
        v_mul_f32 v79, v79, v4
        v_rndne_f32 v79, v79
        v_cvt_i32_f32 v79, v79
        v_add_nc_u32 v2, v2, v79
        v_mul_f32 v80, v80, v4
        v_rndne_f32 v80, v80
        v_cvt_i32_f32 v80, v80
        v_add_nc_u32 v2, v2, v80
        v_mul_f32 v81, v81, v4
        v_rndne_f32 v81, v81
        v_cvt_i32_f32 v81, v81
        v_add_nc_u32 v2, v2, v81
        v_mul_f32 v82, v82, v4
        v_rndne_f32 v82, v82
        v_cvt_i32_f32 v82, v82
        v_add_nc_u32 v2, v2, v82
        v_mul_f32 v83, v83, v4
        v_rndne_f32 v83, v83
        v_cvt_i32_f32 v83, v83
        v_add_nc_u32 v2, v2, v83
        v_mul_f32 v84, v84, v4
        v_rndne_f32 v84, v84
        v_cvt_i32_f32 v84, v84
        v_add_nc_u32 v2, v2, v84
        v_mul_f32 v85, v85, v4
        v_rndne_f32 v85, v85
        v_cvt_i32_f32 v85, v85
        v_add_nc_u32 v2, v2, v85
        v_mul_f32 v86, v86, v4
        v_rndne_f32 v86, v86
        v_cvt_i32_f32 v86, v86
        v_add_nc_u32 v2, v2, v86
        v_mul_f32 v87, v87, v4
        v_rndne_f32 v87, v87
        v_cvt_i32_f32 v87, v87
        v_add_nc_u32 v2, v2, v87
        v_mul_f32 v88, v88, v4
        v_rndne_f32 v88, v88
        v_cvt_i32_f32 v88, v88
        v_add_nc_u32 v2, v2, v88
        v_mul_f32 v89, v89, v4
        v_rndne_f32 v89, v89
        v_cvt_i32_f32 v89, v89
        v_add_nc_u32 v2, v2, v89
        v_mul_f32 v90, v90, v4
        v_rndne_f32 v90, v90
        v_cvt_i32_f32 v90, v90
        v_add_nc_u32 v2, v2, v90
        v_mul_f32 v91, v91, v4
        v_rndne_f32 v91, v91
        v_cvt_i32_f32 v91, v91
        v_add_nc_u32 v2, v2, v91
        v_mul_f32 v92, v92, v4
        v_rndne_f32 v92, v92
        v_cvt_i32_f32 v92, v92
        v_add_nc_u32 v2, v2, v92
        v_mul_f32 v93, v93, v4
        v_rndne_f32 v93, v93
        v_cvt_i32_f32 v93, v93
        v_add_nc_u32 v2, v2, v93
        v_mul_f32 v94, v94, v4
        v_rndne_f32 v94, v94
        v_cvt_i32_f32 v94, v94
        v_add_nc_u32 v2, v2, v94
        v_mul_f32 v95, v95, v4
        v_rndne_f32 v95, v95
        v_cvt_i32_f32 v95, v95
        v_add_nc_u32 v2, v2, v95
        v_mul_f32 v96, v96, v4
        v_rndne_f32 v96, v96
        v_cvt_i32_f32 v96, v96
        v_add_nc_u32 v2, v2, v96
        v_mul_f32 v97, v97, v4
        v_rndne_f32 v97, v97
        v_cvt_i32_f32 v97, v97
        v_add_nc_u32 v2, v2, v97
        v_mul_f32 v98, v98, v4
        v_rndne_f32 v98, v98
        v_cvt_i32_f32 v98, v98
        v_add_nc_u32 v2, v2, v98
        v_mul_f32 v99, v99, v4
        v_rndne_f32 v99, v99
        v_cvt_i32_f32 v99, v99
        v_add_nc_u32 v2, v2, v99
        v_mul_f32 v100, v100, v4
        v_rndne_f32 v100, v100
        v_cvt_i32_f32 v100, v100
        v_add_nc_u32 v2, v2, v100
        v_mul_f32 v101, v101, v4
        v_rndne_f32 v101, v101
        v_cvt_i32_f32 v101, v101
        v_add_nc_u32 v2, v2, v101
        v_mul_f32 v102, v102, v4
        v_rndne_f32 v102, v102
        v_cvt_i32_f32 v102, v102
        v_add_nc_u32 v2, v2, v102
        v_mul_f32 v103, v103, v4
        v_rndne_f32 v103, v103
        v_cvt_i32_f32 v103, v103
        v_add_nc_u32 v2, v2, v103
        v_mov_b32_dpp v3, v2 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_nc_u32 v2, v3, v2
        v_mov_b32_dpp v3, v2 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_nc_u32 v2, v3, v2
        v_mov_b32_dpp v3, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_nc_u32 v2, v3, v2
        v_mov_b32_dpp v3, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_nc_u32 v2, v3, v2
        v_permlanex16_b32 v3, v2, s40, s41
        v_add_nc_u32 v2, v3, v2
        v_lshlrev_b32 v5, 31, v8
        v_cmp_gt_i32 s44, 0, v5
        v_writelane_b32 v104, s44, 0
        v_lshlrev_b32 v5, 30, v8
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s45, 1
        v_lshlrev_b32 v5, 29, v8
        v_cmp_gt_i32 s46, 0, v5
        v_writelane_b32 v104, s46, 2
        v_lshlrev_b32 v5, 28, v8
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s47, 3
        v_lshlrev_b32 v5, 27, v8
        v_cmp_gt_i32 s48, 0, v5
        v_writelane_b32 v104, s48, 4
        v_lshlrev_b32 v5, 26, v8
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s49, 5
        v_lshlrev_b32 v5, 25, v8
        v_cmp_gt_i32 s50, 0, v5
        v_writelane_b32 v104, s50, 6
        v_lshlrev_b32 v5, 24, v8
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s51, 7
        v_lshlrev_b32 v5, 31, v9
        v_cmp_gt_i32 s52, 0, v5
        v_writelane_b32 v104, s52, 8
        v_lshlrev_b32 v5, 30, v9
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s53, 9
        v_lshlrev_b32 v5, 29, v9
        v_cmp_gt_i32 s54, 0, v5
        v_writelane_b32 v104, s54, 10
        v_lshlrev_b32 v5, 28, v9
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s55, 11
        v_lshlrev_b32 v5, 27, v9
        v_cmp_gt_i32 s56, 0, v5
        v_writelane_b32 v104, s56, 12
        v_lshlrev_b32 v5, 26, v9
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s57, 13
        v_lshlrev_b32 v5, 25, v9
        v_cmp_gt_i32 s58, 0, v5
        v_writelane_b32 v104, s58, 14
        v_lshlrev_b32 v5, 24, v9
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s59, 15
        v_lshlrev_b32 v5, 31, v10
        v_cmp_gt_i32 s60, 0, v5
        v_writelane_b32 v104, s60, 16
        v_lshlrev_b32 v5, 30, v10
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s61, 17
        v_lshlrev_b32 v5, 29, v10
        v_cmp_gt_i32 s62, 0, v5
        v_writelane_b32 v104, s62, 18
        v_lshlrev_b32 v5, 28, v10
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s63, 19
        v_lshlrev_b32 v5, 27, v10
        v_cmp_gt_i32 s64, 0, v5
        v_writelane_b32 v104, s64, 20
        v_lshlrev_b32 v5, 26, v10
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s65, 21
        v_lshlrev_b32 v5, 25, v10
        v_cmp_gt_i32 s66, 0, v5
        v_writelane_b32 v104, s66, 22
        v_lshlrev_b32 v5, 24, v10
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s67, 23
        v_lshlrev_b32 v5, 31, v11
        v_cmp_gt_i32 s68, 0, v5
        v_writelane_b32 v104, s68, 24
        v_lshlrev_b32 v5, 30, v11
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s69, 25
        v_lshlrev_b32 v5, 29, v11
        v_cmp_gt_i32 s70, 0, v5
        v_writelane_b32 v104, s70, 26
        v_lshlrev_b32 v5, 28, v11
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s71, 27
        v_lshlrev_b32 v5, 27, v11
        v_cmp_gt_i32 s72, 0, v5
        v_writelane_b32 v104, s72, 28
        v_lshlrev_b32 v5, 26, v11
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s73, 29
        v_lshlrev_b32 v5, 25, v11
        v_cmp_gt_i32 s74, 0, v5
        v_writelane_b32 v104, s74, 30
        v_lshlrev_b32 v5, 24, v11
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v104, s75, 31
        v_lshlrev_b32 v5, 31, v12
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s44, 0
        v_lshlrev_b32 v5, 30, v12
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s45, 1
        v_lshlrev_b32 v5, 29, v12
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s46, 2
        v_lshlrev_b32 v5, 28, v12
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s47, 3
        v_lshlrev_b32 v5, 27, v12
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s48, 4
        v_lshlrev_b32 v5, 26, v12
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s49, 5
        v_lshlrev_b32 v5, 25, v12
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s50, 6
        v_lshlrev_b32 v5, 24, v12
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s51, 7
        v_lshlrev_b32 v5, 31, v13
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s52, 8
        v_lshlrev_b32 v5, 30, v13
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s53, 9
        v_lshlrev_b32 v5, 29, v13
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s54, 10
        v_lshlrev_b32 v5, 28, v13
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s55, 11
        v_lshlrev_b32 v5, 27, v13
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s56, 12
        v_lshlrev_b32 v5, 26, v13
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s57, 13
        v_lshlrev_b32 v5, 25, v13
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s58, 14
        v_lshlrev_b32 v5, 24, v13
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s59, 15
        v_lshlrev_b32 v5, 31, v14
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s60, 16
        v_lshlrev_b32 v5, 30, v14
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s61, 17
        v_lshlrev_b32 v5, 29, v14
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s62, 18
        v_lshlrev_b32 v5, 28, v14
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s63, 19
        v_lshlrev_b32 v5, 27, v14
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s64, 20
        v_lshlrev_b32 v5, 26, v14
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s65, 21
        v_lshlrev_b32 v5, 25, v14
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s66, 22
        v_lshlrev_b32 v5, 24, v14
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s67, 23
        v_lshlrev_b32 v5, 31, v15
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s68, 24
        v_lshlrev_b32 v5, 30, v15
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s69, 25
        v_lshlrev_b32 v5, 29, v15
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s70, 26
        v_lshlrev_b32 v5, 28, v15
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s71, 27
        v_lshlrev_b32 v5, 27, v15
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s72, 28
        v_lshlrev_b32 v5, 26, v15
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s73, 29
        v_lshlrev_b32 v5, 25, v15
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s74, 30
        v_lshlrev_b32 v5, 24, v15
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v105, s75, 31
        v_lshlrev_b32 v5, 31, v16
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s44, 0
        v_lshlrev_b32 v5, 30, v16
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s45, 1
        v_lshlrev_b32 v5, 29, v16
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s46, 2
        v_lshlrev_b32 v5, 28, v16
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s47, 3
        v_lshlrev_b32 v5, 27, v16
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s48, 4
        v_lshlrev_b32 v5, 26, v16
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s49, 5
        v_lshlrev_b32 v5, 25, v16
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s50, 6
        v_lshlrev_b32 v5, 24, v16
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s51, 7
        v_lshlrev_b32 v5, 31, v17
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s52, 8
        v_lshlrev_b32 v5, 30, v17
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s53, 9
        v_lshlrev_b32 v5, 29, v17
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s54, 10
        v_lshlrev_b32 v5, 28, v17
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s55, 11
        v_lshlrev_b32 v5, 27, v17
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s56, 12
        v_lshlrev_b32 v5, 26, v17
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s57, 13
        v_lshlrev_b32 v5, 25, v17
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s58, 14
        v_lshlrev_b32 v5, 24, v17
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s59, 15
        v_lshlrev_b32 v5, 31, v18
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s60, 16
        v_lshlrev_b32 v5, 30, v18
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s61, 17
        v_lshlrev_b32 v5, 29, v18
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s62, 18
        v_lshlrev_b32 v5, 28, v18
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s63, 19
        v_lshlrev_b32 v5, 27, v18
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s64, 20
        v_lshlrev_b32 v5, 26, v18
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s65, 21
        v_lshlrev_b32 v5, 25, v18
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s66, 22
        v_lshlrev_b32 v5, 24, v18
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s67, 23
        v_lshlrev_b32 v5, 31, v19
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s68, 24
        v_lshlrev_b32 v5, 30, v19
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s69, 25
        v_lshlrev_b32 v5, 29, v19
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s70, 26
        v_lshlrev_b32 v5, 28, v19
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s71, 27
        v_lshlrev_b32 v5, 27, v19
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s72, 28
        v_lshlrev_b32 v5, 26, v19
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s73, 29
        v_lshlrev_b32 v5, 25, v19
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s74, 30
        v_lshlrev_b32 v5, 24, v19
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v106, s75, 31
        v_lshlrev_b32 v5, 31, v20
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s44, 0
        v_lshlrev_b32 v5, 30, v20
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s45, 1
        v_lshlrev_b32 v5, 29, v20
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s46, 2
        v_lshlrev_b32 v5, 28, v20
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s47, 3
        v_lshlrev_b32 v5, 27, v20
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s48, 4
        v_lshlrev_b32 v5, 26, v20
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s49, 5
        v_lshlrev_b32 v5, 25, v20
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s50, 6
        v_lshlrev_b32 v5, 24, v20
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s51, 7
        v_lshlrev_b32 v5, 31, v21
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s52, 8
        v_lshlrev_b32 v5, 30, v21
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s53, 9
        v_lshlrev_b32 v5, 29, v21
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s54, 10
        v_lshlrev_b32 v5, 28, v21
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s55, 11
        v_lshlrev_b32 v5, 27, v21
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s56, 12
        v_lshlrev_b32 v5, 26, v21
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s57, 13
        v_lshlrev_b32 v5, 25, v21
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s58, 14
        v_lshlrev_b32 v5, 24, v21
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s59, 15
        v_lshlrev_b32 v5, 31, v22
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s60, 16
        v_lshlrev_b32 v5, 30, v22
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s61, 17
        v_lshlrev_b32 v5, 29, v22
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s62, 18
        v_lshlrev_b32 v5, 28, v22
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s63, 19
        v_lshlrev_b32 v5, 27, v22
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s64, 20
        v_lshlrev_b32 v5, 26, v22
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s65, 21
        v_lshlrev_b32 v5, 25, v22
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s66, 22
        v_lshlrev_b32 v5, 24, v22
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s67, 23
        v_lshlrev_b32 v5, 31, v23
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s68, 24
        v_lshlrev_b32 v5, 30, v23
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s69, 25
        v_lshlrev_b32 v5, 29, v23
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s70, 26
        v_lshlrev_b32 v5, 28, v23
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s71, 27
        v_lshlrev_b32 v5, 27, v23
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s72, 28
        v_lshlrev_b32 v5, 26, v23
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s73, 29
        v_lshlrev_b32 v5, 25, v23
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s74, 30
        v_lshlrev_b32 v5, 24, v23
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v107, s75, 31
        v_lshlrev_b32 v5, 31, v24
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s44, 0
        v_lshlrev_b32 v5, 30, v24
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s45, 1
        v_lshlrev_b32 v5, 29, v24
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s46, 2
        v_lshlrev_b32 v5, 28, v24
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s47, 3
        v_lshlrev_b32 v5, 27, v24
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s48, 4
        v_lshlrev_b32 v5, 26, v24
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s49, 5
        v_lshlrev_b32 v5, 25, v24
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s50, 6
        v_lshlrev_b32 v5, 24, v24
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s51, 7
        v_lshlrev_b32 v5, 31, v25
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s52, 8
        v_lshlrev_b32 v5, 30, v25
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s53, 9
        v_lshlrev_b32 v5, 29, v25
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s54, 10
        v_lshlrev_b32 v5, 28, v25
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s55, 11
        v_lshlrev_b32 v5, 27, v25
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s56, 12
        v_lshlrev_b32 v5, 26, v25
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s57, 13
        v_lshlrev_b32 v5, 25, v25
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s58, 14
        v_lshlrev_b32 v5, 24, v25
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s59, 15
        v_lshlrev_b32 v5, 31, v26
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s60, 16
        v_lshlrev_b32 v5, 30, v26
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s61, 17
        v_lshlrev_b32 v5, 29, v26
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s62, 18
        v_lshlrev_b32 v5, 28, v26
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s63, 19
        v_lshlrev_b32 v5, 27, v26
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s64, 20
        v_lshlrev_b32 v5, 26, v26
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s65, 21
        v_lshlrev_b32 v5, 25, v26
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s66, 22
        v_lshlrev_b32 v5, 24, v26
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s67, 23
        v_lshlrev_b32 v5, 31, v27
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s68, 24
        v_lshlrev_b32 v5, 30, v27
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s69, 25
        v_lshlrev_b32 v5, 29, v27
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s70, 26
        v_lshlrev_b32 v5, 28, v27
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s71, 27
        v_lshlrev_b32 v5, 27, v27
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s72, 28
        v_lshlrev_b32 v5, 26, v27
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s73, 29
        v_lshlrev_b32 v5, 25, v27
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s74, 30
        v_lshlrev_b32 v5, 24, v27
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v108, s75, 31
        v_lshlrev_b32 v5, 31, v28
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s44, 0
        v_lshlrev_b32 v5, 30, v28
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s45, 1
        v_lshlrev_b32 v5, 29, v28
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s46, 2
        v_lshlrev_b32 v5, 28, v28
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s47, 3
        v_lshlrev_b32 v5, 27, v28
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s48, 4
        v_lshlrev_b32 v5, 26, v28
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s49, 5
        v_lshlrev_b32 v5, 25, v28
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s50, 6
        v_lshlrev_b32 v5, 24, v28
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s51, 7
        v_lshlrev_b32 v5, 31, v29
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s52, 8
        v_lshlrev_b32 v5, 30, v29
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s53, 9
        v_lshlrev_b32 v5, 29, v29
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s54, 10
        v_lshlrev_b32 v5, 28, v29
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s55, 11
        v_lshlrev_b32 v5, 27, v29
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s56, 12
        v_lshlrev_b32 v5, 26, v29
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s57, 13
        v_lshlrev_b32 v5, 25, v29
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s58, 14
        v_lshlrev_b32 v5, 24, v29
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s59, 15
        v_lshlrev_b32 v5, 31, v30
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s60, 16
        v_lshlrev_b32 v5, 30, v30
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s61, 17
        v_lshlrev_b32 v5, 29, v30
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s62, 18
        v_lshlrev_b32 v5, 28, v30
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s63, 19
        v_lshlrev_b32 v5, 27, v30
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s64, 20
        v_lshlrev_b32 v5, 26, v30
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s65, 21
        v_lshlrev_b32 v5, 25, v30
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s66, 22
        v_lshlrev_b32 v5, 24, v30
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s67, 23
        v_lshlrev_b32 v5, 31, v31
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s68, 24
        v_lshlrev_b32 v5, 30, v31
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s69, 25
        v_lshlrev_b32 v5, 29, v31
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s70, 26
        v_lshlrev_b32 v5, 28, v31
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s71, 27
        v_lshlrev_b32 v5, 27, v31
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s72, 28
        v_lshlrev_b32 v5, 26, v31
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s73, 29
        v_lshlrev_b32 v5, 25, v31
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s74, 30
        v_lshlrev_b32 v5, 24, v31
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v109, s75, 31
        v_lshlrev_b32 v5, 31, v32
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s44, 0
        v_lshlrev_b32 v5, 30, v32
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s45, 1
        v_lshlrev_b32 v5, 29, v32
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s46, 2
        v_lshlrev_b32 v5, 28, v32
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s47, 3
        v_lshlrev_b32 v5, 27, v32
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s48, 4
        v_lshlrev_b32 v5, 26, v32
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s49, 5
        v_lshlrev_b32 v5, 25, v32
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s50, 6
        v_lshlrev_b32 v5, 24, v32
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s51, 7
        v_lshlrev_b32 v5, 31, v33
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s52, 8
        v_lshlrev_b32 v5, 30, v33
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s53, 9
        v_lshlrev_b32 v5, 29, v33
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s54, 10
        v_lshlrev_b32 v5, 28, v33
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s55, 11
        v_lshlrev_b32 v5, 27, v33
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s56, 12
        v_lshlrev_b32 v5, 26, v33
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s57, 13
        v_lshlrev_b32 v5, 25, v33
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s58, 14
        v_lshlrev_b32 v5, 24, v33
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s59, 15
        v_lshlrev_b32 v5, 31, v34
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s60, 16
        v_lshlrev_b32 v5, 30, v34
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s61, 17
        v_lshlrev_b32 v5, 29, v34
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s62, 18
        v_lshlrev_b32 v5, 28, v34
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s63, 19
        v_lshlrev_b32 v5, 27, v34
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s64, 20
        v_lshlrev_b32 v5, 26, v34
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s65, 21
        v_lshlrev_b32 v5, 25, v34
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s66, 22
        v_lshlrev_b32 v5, 24, v34
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s67, 23
        v_lshlrev_b32 v5, 31, v35
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s68, 24
        v_lshlrev_b32 v5, 30, v35
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s69, 25
        v_lshlrev_b32 v5, 29, v35
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s70, 26
        v_lshlrev_b32 v5, 28, v35
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s71, 27
        v_lshlrev_b32 v5, 27, v35
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s72, 28
        v_lshlrev_b32 v5, 26, v35
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s73, 29
        v_lshlrev_b32 v5, 25, v35
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s74, 30
        v_lshlrev_b32 v5, 24, v35
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v110, s75, 31
        v_lshlrev_b32 v5, 31, v36
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s44, 0
        v_lshlrev_b32 v5, 30, v36
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s45, 1
        v_lshlrev_b32 v5, 29, v36
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s46, 2
        v_lshlrev_b32 v5, 28, v36
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s47, 3
        v_lshlrev_b32 v5, 27, v36
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s48, 4
        v_lshlrev_b32 v5, 26, v36
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s49, 5
        v_lshlrev_b32 v5, 25, v36
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s50, 6
        v_lshlrev_b32 v5, 24, v36
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s51, 7
        v_lshlrev_b32 v5, 31, v37
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s52, 8
        v_lshlrev_b32 v5, 30, v37
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s53, 9
        v_lshlrev_b32 v5, 29, v37
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s54, 10
        v_lshlrev_b32 v5, 28, v37
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s55, 11
        v_lshlrev_b32 v5, 27, v37
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s56, 12
        v_lshlrev_b32 v5, 26, v37
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s57, 13
        v_lshlrev_b32 v5, 25, v37
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s58, 14
        v_lshlrev_b32 v5, 24, v37
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s59, 15
        v_lshlrev_b32 v5, 31, v38
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s60, 16
        v_lshlrev_b32 v5, 30, v38
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s61, 17
        v_lshlrev_b32 v5, 29, v38
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s62, 18
        v_lshlrev_b32 v5, 28, v38
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s63, 19
        v_lshlrev_b32 v5, 27, v38
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s64, 20
        v_lshlrev_b32 v5, 26, v38
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s65, 21
        v_lshlrev_b32 v5, 25, v38
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s66, 22
        v_lshlrev_b32 v5, 24, v38
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s67, 23
        v_lshlrev_b32 v5, 31, v39
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s68, 24
        v_lshlrev_b32 v5, 30, v39
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s69, 25
        v_lshlrev_b32 v5, 29, v39
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s70, 26
        v_lshlrev_b32 v5, 28, v39
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s71, 27
        v_lshlrev_b32 v5, 27, v39
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s72, 28
        v_lshlrev_b32 v5, 26, v39
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s73, 29
        v_lshlrev_b32 v5, 25, v39
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s74, 30
        v_lshlrev_b32 v5, 24, v39
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v111, s75, 31
        v_lshlrev_b32 v5, 31, v40
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s44, 0
        v_lshlrev_b32 v5, 30, v40
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s45, 1
        v_lshlrev_b32 v5, 29, v40
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s46, 2
        v_lshlrev_b32 v5, 28, v40
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s47, 3
        v_lshlrev_b32 v5, 27, v40
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s48, 4
        v_lshlrev_b32 v5, 26, v40
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s49, 5
        v_lshlrev_b32 v5, 25, v40
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s50, 6
        v_lshlrev_b32 v5, 24, v40
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s51, 7
        v_lshlrev_b32 v5, 31, v41
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s52, 8
        v_lshlrev_b32 v5, 30, v41
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s53, 9
        v_lshlrev_b32 v5, 29, v41
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s54, 10
        v_lshlrev_b32 v5, 28, v41
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s55, 11
        v_lshlrev_b32 v5, 27, v41
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s56, 12
        v_lshlrev_b32 v5, 26, v41
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s57, 13
        v_lshlrev_b32 v5, 25, v41
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s58, 14
        v_lshlrev_b32 v5, 24, v41
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s59, 15
        v_lshlrev_b32 v5, 31, v42
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s60, 16
        v_lshlrev_b32 v5, 30, v42
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s61, 17
        v_lshlrev_b32 v5, 29, v42
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s62, 18
        v_lshlrev_b32 v5, 28, v42
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s63, 19
        v_lshlrev_b32 v5, 27, v42
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s64, 20
        v_lshlrev_b32 v5, 26, v42
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s65, 21
        v_lshlrev_b32 v5, 25, v42
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s66, 22
        v_lshlrev_b32 v5, 24, v42
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s67, 23
        v_lshlrev_b32 v5, 31, v43
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s68, 24
        v_lshlrev_b32 v5, 30, v43
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s69, 25
        v_lshlrev_b32 v5, 29, v43
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s70, 26
        v_lshlrev_b32 v5, 28, v43
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s71, 27
        v_lshlrev_b32 v5, 27, v43
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s72, 28
        v_lshlrev_b32 v5, 26, v43
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s73, 29
        v_lshlrev_b32 v5, 25, v43
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s74, 30
        v_lshlrev_b32 v5, 24, v43
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v112, s75, 31
        v_lshlrev_b32 v5, 31, v44
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s44, 0
        v_lshlrev_b32 v5, 30, v44
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s45, 1
        v_lshlrev_b32 v5, 29, v44
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s46, 2
        v_lshlrev_b32 v5, 28, v44
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s47, 3
        v_lshlrev_b32 v5, 27, v44
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s48, 4
        v_lshlrev_b32 v5, 26, v44
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s49, 5
        v_lshlrev_b32 v5, 25, v44
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s50, 6
        v_lshlrev_b32 v5, 24, v44
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s51, 7
        v_lshlrev_b32 v5, 31, v45
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s52, 8
        v_lshlrev_b32 v5, 30, v45
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s53, 9
        v_lshlrev_b32 v5, 29, v45
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s54, 10
        v_lshlrev_b32 v5, 28, v45
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s55, 11
        v_lshlrev_b32 v5, 27, v45
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s56, 12
        v_lshlrev_b32 v5, 26, v45
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s57, 13
        v_lshlrev_b32 v5, 25, v45
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s58, 14
        v_lshlrev_b32 v5, 24, v45
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s59, 15
        v_lshlrev_b32 v5, 31, v46
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s60, 16
        v_lshlrev_b32 v5, 30, v46
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s61, 17
        v_lshlrev_b32 v5, 29, v46
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s62, 18
        v_lshlrev_b32 v5, 28, v46
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s63, 19
        v_lshlrev_b32 v5, 27, v46
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s64, 20
        v_lshlrev_b32 v5, 26, v46
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s65, 21
        v_lshlrev_b32 v5, 25, v46
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s66, 22
        v_lshlrev_b32 v5, 24, v46
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s67, 23
        v_lshlrev_b32 v5, 31, v47
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s68, 24
        v_lshlrev_b32 v5, 30, v47
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s69, 25
        v_lshlrev_b32 v5, 29, v47
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s70, 26
        v_lshlrev_b32 v5, 28, v47
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s71, 27
        v_lshlrev_b32 v5, 27, v47
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s72, 28
        v_lshlrev_b32 v5, 26, v47
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s73, 29
        v_lshlrev_b32 v5, 25, v47
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s74, 30
        v_lshlrev_b32 v5, 24, v47
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v113, s75, 31
        v_lshlrev_b32 v5, 31, v48
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s44, 0
        v_lshlrev_b32 v5, 30, v48
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s45, 1
        v_lshlrev_b32 v5, 29, v48
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s46, 2
        v_lshlrev_b32 v5, 28, v48
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s47, 3
        v_lshlrev_b32 v5, 27, v48
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s48, 4
        v_lshlrev_b32 v5, 26, v48
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s49, 5
        v_lshlrev_b32 v5, 25, v48
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s50, 6
        v_lshlrev_b32 v5, 24, v48
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s51, 7
        v_lshlrev_b32 v5, 31, v49
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s52, 8
        v_lshlrev_b32 v5, 30, v49
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s53, 9
        v_lshlrev_b32 v5, 29, v49
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s54, 10
        v_lshlrev_b32 v5, 28, v49
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s55, 11
        v_lshlrev_b32 v5, 27, v49
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s56, 12
        v_lshlrev_b32 v5, 26, v49
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s57, 13
        v_lshlrev_b32 v5, 25, v49
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s58, 14
        v_lshlrev_b32 v5, 24, v49
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s59, 15
        v_lshlrev_b32 v5, 31, v50
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s60, 16
        v_lshlrev_b32 v5, 30, v50
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s61, 17
        v_lshlrev_b32 v5, 29, v50
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s62, 18
        v_lshlrev_b32 v5, 28, v50
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s63, 19
        v_lshlrev_b32 v5, 27, v50
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s64, 20
        v_lshlrev_b32 v5, 26, v50
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s65, 21
        v_lshlrev_b32 v5, 25, v50
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s66, 22
        v_lshlrev_b32 v5, 24, v50
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s67, 23
        v_lshlrev_b32 v5, 31, v51
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s68, 24
        v_lshlrev_b32 v5, 30, v51
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s69, 25
        v_lshlrev_b32 v5, 29, v51
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s70, 26
        v_lshlrev_b32 v5, 28, v51
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s71, 27
        v_lshlrev_b32 v5, 27, v51
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s72, 28
        v_lshlrev_b32 v5, 26, v51
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s73, 29
        v_lshlrev_b32 v5, 25, v51
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s74, 30
        v_lshlrev_b32 v5, 24, v51
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v114, s75, 31
        v_lshlrev_b32 v5, 31, v52
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s44, 0
        v_lshlrev_b32 v5, 30, v52
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s45, 1
        v_lshlrev_b32 v5, 29, v52
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s46, 2
        v_lshlrev_b32 v5, 28, v52
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s47, 3
        v_lshlrev_b32 v5, 27, v52
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s48, 4
        v_lshlrev_b32 v5, 26, v52
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s49, 5
        v_lshlrev_b32 v5, 25, v52
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s50, 6
        v_lshlrev_b32 v5, 24, v52
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s51, 7
        v_lshlrev_b32 v5, 31, v53
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s52, 8
        v_lshlrev_b32 v5, 30, v53
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s53, 9
        v_lshlrev_b32 v5, 29, v53
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s54, 10
        v_lshlrev_b32 v5, 28, v53
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s55, 11
        v_lshlrev_b32 v5, 27, v53
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s56, 12
        v_lshlrev_b32 v5, 26, v53
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s57, 13
        v_lshlrev_b32 v5, 25, v53
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s58, 14
        v_lshlrev_b32 v5, 24, v53
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s59, 15
        v_lshlrev_b32 v5, 31, v54
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s60, 16
        v_lshlrev_b32 v5, 30, v54
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s61, 17
        v_lshlrev_b32 v5, 29, v54
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s62, 18
        v_lshlrev_b32 v5, 28, v54
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s63, 19
        v_lshlrev_b32 v5, 27, v54
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s64, 20
        v_lshlrev_b32 v5, 26, v54
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s65, 21
        v_lshlrev_b32 v5, 25, v54
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s66, 22
        v_lshlrev_b32 v5, 24, v54
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s67, 23
        v_lshlrev_b32 v5, 31, v55
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s68, 24
        v_lshlrev_b32 v5, 30, v55
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s69, 25
        v_lshlrev_b32 v5, 29, v55
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s70, 26
        v_lshlrev_b32 v5, 28, v55
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s71, 27
        v_lshlrev_b32 v5, 27, v55
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s72, 28
        v_lshlrev_b32 v5, 26, v55
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s73, 29
        v_lshlrev_b32 v5, 25, v55
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s74, 30
        v_lshlrev_b32 v5, 24, v55
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v115, s75, 31
        v_lshlrev_b32 v5, 31, v56
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s44, 0
        v_lshlrev_b32 v5, 30, v56
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s45, 1
        v_lshlrev_b32 v5, 29, v56
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s46, 2
        v_lshlrev_b32 v5, 28, v56
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s47, 3
        v_lshlrev_b32 v5, 27, v56
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s48, 4
        v_lshlrev_b32 v5, 26, v56
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s49, 5
        v_lshlrev_b32 v5, 25, v56
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s50, 6
        v_lshlrev_b32 v5, 24, v56
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s51, 7
        v_lshlrev_b32 v5, 31, v57
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s52, 8
        v_lshlrev_b32 v5, 30, v57
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s53, 9
        v_lshlrev_b32 v5, 29, v57
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s54, 10
        v_lshlrev_b32 v5, 28, v57
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s55, 11
        v_lshlrev_b32 v5, 27, v57
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s56, 12
        v_lshlrev_b32 v5, 26, v57
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s57, 13
        v_lshlrev_b32 v5, 25, v57
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s58, 14
        v_lshlrev_b32 v5, 24, v57
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s59, 15
        v_lshlrev_b32 v5, 31, v58
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s60, 16
        v_lshlrev_b32 v5, 30, v58
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s61, 17
        v_lshlrev_b32 v5, 29, v58
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s62, 18
        v_lshlrev_b32 v5, 28, v58
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s63, 19
        v_lshlrev_b32 v5, 27, v58
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s64, 20
        v_lshlrev_b32 v5, 26, v58
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s65, 21
        v_lshlrev_b32 v5, 25, v58
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s66, 22
        v_lshlrev_b32 v5, 24, v58
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s67, 23
        v_lshlrev_b32 v5, 31, v59
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s68, 24
        v_lshlrev_b32 v5, 30, v59
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s69, 25
        v_lshlrev_b32 v5, 29, v59
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s70, 26
        v_lshlrev_b32 v5, 28, v59
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s71, 27
        v_lshlrev_b32 v5, 27, v59
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s72, 28
        v_lshlrev_b32 v5, 26, v59
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s73, 29
        v_lshlrev_b32 v5, 25, v59
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s74, 30
        v_lshlrev_b32 v5, 24, v59
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v116, s75, 31
        v_lshlrev_b32 v5, 31, v60
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s44, 0
        v_lshlrev_b32 v5, 30, v60
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s45, 1
        v_lshlrev_b32 v5, 29, v60
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s46, 2
        v_lshlrev_b32 v5, 28, v60
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s47, 3
        v_lshlrev_b32 v5, 27, v60
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s48, 4
        v_lshlrev_b32 v5, 26, v60
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s49, 5
        v_lshlrev_b32 v5, 25, v60
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s50, 6
        v_lshlrev_b32 v5, 24, v60
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s51, 7
        v_lshlrev_b32 v5, 31, v61
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s52, 8
        v_lshlrev_b32 v5, 30, v61
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s53, 9
        v_lshlrev_b32 v5, 29, v61
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s54, 10
        v_lshlrev_b32 v5, 28, v61
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s55, 11
        v_lshlrev_b32 v5, 27, v61
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s56, 12
        v_lshlrev_b32 v5, 26, v61
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s57, 13
        v_lshlrev_b32 v5, 25, v61
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s58, 14
        v_lshlrev_b32 v5, 24, v61
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s59, 15
        v_lshlrev_b32 v5, 31, v62
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s60, 16
        v_lshlrev_b32 v5, 30, v62
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s61, 17
        v_lshlrev_b32 v5, 29, v62
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s62, 18
        v_lshlrev_b32 v5, 28, v62
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s63, 19
        v_lshlrev_b32 v5, 27, v62
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s64, 20
        v_lshlrev_b32 v5, 26, v62
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s65, 21
        v_lshlrev_b32 v5, 25, v62
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s66, 22
        v_lshlrev_b32 v5, 24, v62
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s67, 23
        v_lshlrev_b32 v5, 31, v63
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s68, 24
        v_lshlrev_b32 v5, 30, v63
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s69, 25
        v_lshlrev_b32 v5, 29, v63
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s70, 26
        v_lshlrev_b32 v5, 28, v63
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s71, 27
        v_lshlrev_b32 v5, 27, v63
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s72, 28
        v_lshlrev_b32 v5, 26, v63
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s73, 29
        v_lshlrev_b32 v5, 25, v63
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s74, 30
        v_lshlrev_b32 v5, 24, v63
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v117, s75, 31
        v_lshlrev_b32 v5, 31, v64
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s44, 0
        v_lshlrev_b32 v5, 30, v64
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s45, 1
        v_lshlrev_b32 v5, 29, v64
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s46, 2
        v_lshlrev_b32 v5, 28, v64
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s47, 3
        v_lshlrev_b32 v5, 27, v64
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s48, 4
        v_lshlrev_b32 v5, 26, v64
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s49, 5
        v_lshlrev_b32 v5, 25, v64
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s50, 6
        v_lshlrev_b32 v5, 24, v64
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s51, 7
        v_lshlrev_b32 v5, 31, v65
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s52, 8
        v_lshlrev_b32 v5, 30, v65
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s53, 9
        v_lshlrev_b32 v5, 29, v65
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s54, 10
        v_lshlrev_b32 v5, 28, v65
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s55, 11
        v_lshlrev_b32 v5, 27, v65
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s56, 12
        v_lshlrev_b32 v5, 26, v65
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s57, 13
        v_lshlrev_b32 v5, 25, v65
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s58, 14
        v_lshlrev_b32 v5, 24, v65
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s59, 15
        v_lshlrev_b32 v5, 31, v66
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s60, 16
        v_lshlrev_b32 v5, 30, v66
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s61, 17
        v_lshlrev_b32 v5, 29, v66
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s62, 18
        v_lshlrev_b32 v5, 28, v66
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s63, 19
        v_lshlrev_b32 v5, 27, v66
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s64, 20
        v_lshlrev_b32 v5, 26, v66
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s65, 21
        v_lshlrev_b32 v5, 25, v66
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s66, 22
        v_lshlrev_b32 v5, 24, v66
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s67, 23
        v_lshlrev_b32 v5, 31, v67
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s68, 24
        v_lshlrev_b32 v5, 30, v67
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s69, 25
        v_lshlrev_b32 v5, 29, v67
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s70, 26
        v_lshlrev_b32 v5, 28, v67
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s71, 27
        v_lshlrev_b32 v5, 27, v67
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s72, 28
        v_lshlrev_b32 v5, 26, v67
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s73, 29
        v_lshlrev_b32 v5, 25, v67
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s74, 30
        v_lshlrev_b32 v5, 24, v67
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v118, s75, 31
        v_lshlrev_b32 v5, 31, v68
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s44, 0
        v_lshlrev_b32 v5, 30, v68
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s45, 1
        v_lshlrev_b32 v5, 29, v68
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s46, 2
        v_lshlrev_b32 v5, 28, v68
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s47, 3
        v_lshlrev_b32 v5, 27, v68
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s48, 4
        v_lshlrev_b32 v5, 26, v68
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s49, 5
        v_lshlrev_b32 v5, 25, v68
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s50, 6
        v_lshlrev_b32 v5, 24, v68
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s51, 7
        v_lshlrev_b32 v5, 31, v69
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s52, 8
        v_lshlrev_b32 v5, 30, v69
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s53, 9
        v_lshlrev_b32 v5, 29, v69
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s54, 10
        v_lshlrev_b32 v5, 28, v69
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s55, 11
        v_lshlrev_b32 v5, 27, v69
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s56, 12
        v_lshlrev_b32 v5, 26, v69
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s57, 13
        v_lshlrev_b32 v5, 25, v69
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s58, 14
        v_lshlrev_b32 v5, 24, v69
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s59, 15
        v_lshlrev_b32 v5, 31, v70
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s60, 16
        v_lshlrev_b32 v5, 30, v70
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s61, 17
        v_lshlrev_b32 v5, 29, v70
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s62, 18
        v_lshlrev_b32 v5, 28, v70
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s63, 19
        v_lshlrev_b32 v5, 27, v70
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s64, 20
        v_lshlrev_b32 v5, 26, v70
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s65, 21
        v_lshlrev_b32 v5, 25, v70
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s66, 22
        v_lshlrev_b32 v5, 24, v70
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s67, 23
        v_lshlrev_b32 v5, 31, v71
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s68, 24
        v_lshlrev_b32 v5, 30, v71
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s69, 25
        v_lshlrev_b32 v5, 29, v71
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s70, 26
        v_lshlrev_b32 v5, 28, v71
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s71, 27
        v_lshlrev_b32 v5, 27, v71
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s72, 28
        v_lshlrev_b32 v5, 26, v71
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s73, 29
        v_lshlrev_b32 v5, 25, v71
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s74, 30
        v_lshlrev_b32 v5, 24, v71
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v119, s75, 31
        v_lshlrev_b32 v5, 31, v72
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s44, 0
        v_lshlrev_b32 v5, 30, v72
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s45, 1
        v_lshlrev_b32 v5, 29, v72
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s46, 2
        v_lshlrev_b32 v5, 28, v72
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s47, 3
        v_lshlrev_b32 v5, 27, v72
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s48, 4
        v_lshlrev_b32 v5, 26, v72
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s49, 5
        v_lshlrev_b32 v5, 25, v72
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s50, 6
        v_lshlrev_b32 v5, 24, v72
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s51, 7
        v_lshlrev_b32 v5, 31, v73
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s52, 8
        v_lshlrev_b32 v5, 30, v73
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s53, 9
        v_lshlrev_b32 v5, 29, v73
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s54, 10
        v_lshlrev_b32 v5, 28, v73
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s55, 11
        v_lshlrev_b32 v5, 27, v73
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s56, 12
        v_lshlrev_b32 v5, 26, v73
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s57, 13
        v_lshlrev_b32 v5, 25, v73
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s58, 14
        v_lshlrev_b32 v5, 24, v73
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s59, 15
        v_lshlrev_b32 v5, 31, v74
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s60, 16
        v_lshlrev_b32 v5, 30, v74
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s61, 17
        v_lshlrev_b32 v5, 29, v74
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s62, 18
        v_lshlrev_b32 v5, 28, v74
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s63, 19
        v_lshlrev_b32 v5, 27, v74
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s64, 20
        v_lshlrev_b32 v5, 26, v74
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s65, 21
        v_lshlrev_b32 v5, 25, v74
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s66, 22
        v_lshlrev_b32 v5, 24, v74
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s67, 23
        v_lshlrev_b32 v5, 31, v75
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s68, 24
        v_lshlrev_b32 v5, 30, v75
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s69, 25
        v_lshlrev_b32 v5, 29, v75
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s70, 26
        v_lshlrev_b32 v5, 28, v75
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s71, 27
        v_lshlrev_b32 v5, 27, v75
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s72, 28
        v_lshlrev_b32 v5, 26, v75
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s73, 29
        v_lshlrev_b32 v5, 25, v75
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s74, 30
        v_lshlrev_b32 v5, 24, v75
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v120, s75, 31
        v_lshlrev_b32 v5, 31, v76
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s44, 0
        v_lshlrev_b32 v5, 30, v76
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s45, 1
        v_lshlrev_b32 v5, 29, v76
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s46, 2
        v_lshlrev_b32 v5, 28, v76
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s47, 3
        v_lshlrev_b32 v5, 27, v76
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s48, 4
        v_lshlrev_b32 v5, 26, v76
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s49, 5
        v_lshlrev_b32 v5, 25, v76
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s50, 6
        v_lshlrev_b32 v5, 24, v76
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s51, 7
        v_lshlrev_b32 v5, 31, v77
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s52, 8
        v_lshlrev_b32 v5, 30, v77
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s53, 9
        v_lshlrev_b32 v5, 29, v77
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s54, 10
        v_lshlrev_b32 v5, 28, v77
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s55, 11
        v_lshlrev_b32 v5, 27, v77
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s56, 12
        v_lshlrev_b32 v5, 26, v77
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s57, 13
        v_lshlrev_b32 v5, 25, v77
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s58, 14
        v_lshlrev_b32 v5, 24, v77
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s59, 15
        v_lshlrev_b32 v5, 31, v78
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s60, 16
        v_lshlrev_b32 v5, 30, v78
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s61, 17
        v_lshlrev_b32 v5, 29, v78
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s62, 18
        v_lshlrev_b32 v5, 28, v78
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s63, 19
        v_lshlrev_b32 v5, 27, v78
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s64, 20
        v_lshlrev_b32 v5, 26, v78
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s65, 21
        v_lshlrev_b32 v5, 25, v78
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s66, 22
        v_lshlrev_b32 v5, 24, v78
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s67, 23
        v_lshlrev_b32 v5, 31, v79
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s68, 24
        v_lshlrev_b32 v5, 30, v79
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s69, 25
        v_lshlrev_b32 v5, 29, v79
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s70, 26
        v_lshlrev_b32 v5, 28, v79
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s71, 27
        v_lshlrev_b32 v5, 27, v79
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s72, 28
        v_lshlrev_b32 v5, 26, v79
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s73, 29
        v_lshlrev_b32 v5, 25, v79
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s74, 30
        v_lshlrev_b32 v5, 24, v79
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v121, s75, 31
        v_lshlrev_b32 v5, 31, v80
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s44, 0
        v_lshlrev_b32 v5, 30, v80
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s45, 1
        v_lshlrev_b32 v5, 29, v80
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s46, 2
        v_lshlrev_b32 v5, 28, v80
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s47, 3
        v_lshlrev_b32 v5, 27, v80
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s48, 4
        v_lshlrev_b32 v5, 26, v80
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s49, 5
        v_lshlrev_b32 v5, 25, v80
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s50, 6
        v_lshlrev_b32 v5, 24, v80
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s51, 7
        v_lshlrev_b32 v5, 31, v81
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s52, 8
        v_lshlrev_b32 v5, 30, v81
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s53, 9
        v_lshlrev_b32 v5, 29, v81
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s54, 10
        v_lshlrev_b32 v5, 28, v81
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s55, 11
        v_lshlrev_b32 v5, 27, v81
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s56, 12
        v_lshlrev_b32 v5, 26, v81
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s57, 13
        v_lshlrev_b32 v5, 25, v81
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s58, 14
        v_lshlrev_b32 v5, 24, v81
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s59, 15
        v_lshlrev_b32 v5, 31, v82
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s60, 16
        v_lshlrev_b32 v5, 30, v82
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s61, 17
        v_lshlrev_b32 v5, 29, v82
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s62, 18
        v_lshlrev_b32 v5, 28, v82
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s63, 19
        v_lshlrev_b32 v5, 27, v82
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s64, 20
        v_lshlrev_b32 v5, 26, v82
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s65, 21
        v_lshlrev_b32 v5, 25, v82
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s66, 22
        v_lshlrev_b32 v5, 24, v82
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s67, 23
        v_lshlrev_b32 v5, 31, v83
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s68, 24
        v_lshlrev_b32 v5, 30, v83
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s69, 25
        v_lshlrev_b32 v5, 29, v83
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s70, 26
        v_lshlrev_b32 v5, 28, v83
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s71, 27
        v_lshlrev_b32 v5, 27, v83
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s72, 28
        v_lshlrev_b32 v5, 26, v83
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s73, 29
        v_lshlrev_b32 v5, 25, v83
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s74, 30
        v_lshlrev_b32 v5, 24, v83
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v122, s75, 31
        v_lshlrev_b32 v5, 31, v84
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s44, 0
        v_lshlrev_b32 v5, 30, v84
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s45, 1
        v_lshlrev_b32 v5, 29, v84
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s46, 2
        v_lshlrev_b32 v5, 28, v84
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s47, 3
        v_lshlrev_b32 v5, 27, v84
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s48, 4
        v_lshlrev_b32 v5, 26, v84
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s49, 5
        v_lshlrev_b32 v5, 25, v84
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s50, 6
        v_lshlrev_b32 v5, 24, v84
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s51, 7
        v_lshlrev_b32 v5, 31, v85
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s52, 8
        v_lshlrev_b32 v5, 30, v85
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s53, 9
        v_lshlrev_b32 v5, 29, v85
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s54, 10
        v_lshlrev_b32 v5, 28, v85
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s55, 11
        v_lshlrev_b32 v5, 27, v85
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s56, 12
        v_lshlrev_b32 v5, 26, v85
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s57, 13
        v_lshlrev_b32 v5, 25, v85
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s58, 14
        v_lshlrev_b32 v5, 24, v85
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s59, 15
        v_lshlrev_b32 v5, 31, v86
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s60, 16
        v_lshlrev_b32 v5, 30, v86
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s61, 17
        v_lshlrev_b32 v5, 29, v86
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s62, 18
        v_lshlrev_b32 v5, 28, v86
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s63, 19
        v_lshlrev_b32 v5, 27, v86
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s64, 20
        v_lshlrev_b32 v5, 26, v86
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s65, 21
        v_lshlrev_b32 v5, 25, v86
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s66, 22
        v_lshlrev_b32 v5, 24, v86
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s67, 23
        v_lshlrev_b32 v5, 31, v87
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s68, 24
        v_lshlrev_b32 v5, 30, v87
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s69, 25
        v_lshlrev_b32 v5, 29, v87
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s70, 26
        v_lshlrev_b32 v5, 28, v87
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s71, 27
        v_lshlrev_b32 v5, 27, v87
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s72, 28
        v_lshlrev_b32 v5, 26, v87
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s73, 29
        v_lshlrev_b32 v5, 25, v87
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s74, 30
        v_lshlrev_b32 v5, 24, v87
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v123, s75, 31
        v_lshlrev_b32 v5, 31, v88
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s44, 0
        v_lshlrev_b32 v5, 30, v88
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s45, 1
        v_lshlrev_b32 v5, 29, v88
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s46, 2
        v_lshlrev_b32 v5, 28, v88
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s47, 3
        v_lshlrev_b32 v5, 27, v88
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s48, 4
        v_lshlrev_b32 v5, 26, v88
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s49, 5
        v_lshlrev_b32 v5, 25, v88
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s50, 6
        v_lshlrev_b32 v5, 24, v88
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s51, 7
        v_lshlrev_b32 v5, 31, v89
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s52, 8
        v_lshlrev_b32 v5, 30, v89
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s53, 9
        v_lshlrev_b32 v5, 29, v89
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s54, 10
        v_lshlrev_b32 v5, 28, v89
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s55, 11
        v_lshlrev_b32 v5, 27, v89
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s56, 12
        v_lshlrev_b32 v5, 26, v89
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s57, 13
        v_lshlrev_b32 v5, 25, v89
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s58, 14
        v_lshlrev_b32 v5, 24, v89
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s59, 15
        v_lshlrev_b32 v5, 31, v90
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s60, 16
        v_lshlrev_b32 v5, 30, v90
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s61, 17
        v_lshlrev_b32 v5, 29, v90
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s62, 18
        v_lshlrev_b32 v5, 28, v90
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s63, 19
        v_lshlrev_b32 v5, 27, v90
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s64, 20
        v_lshlrev_b32 v5, 26, v90
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s65, 21
        v_lshlrev_b32 v5, 25, v90
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s66, 22
        v_lshlrev_b32 v5, 24, v90
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s67, 23
        v_lshlrev_b32 v5, 31, v91
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s68, 24
        v_lshlrev_b32 v5, 30, v91
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s69, 25
        v_lshlrev_b32 v5, 29, v91
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s70, 26
        v_lshlrev_b32 v5, 28, v91
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s71, 27
        v_lshlrev_b32 v5, 27, v91
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s72, 28
        v_lshlrev_b32 v5, 26, v91
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s73, 29
        v_lshlrev_b32 v5, 25, v91
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s74, 30
        v_lshlrev_b32 v5, 24, v91
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v124, s75, 31
        v_lshlrev_b32 v5, 31, v92
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s44, 0
        v_lshlrev_b32 v5, 30, v92
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s45, 1
        v_lshlrev_b32 v5, 29, v92
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s46, 2
        v_lshlrev_b32 v5, 28, v92
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s47, 3
        v_lshlrev_b32 v5, 27, v92
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s48, 4
        v_lshlrev_b32 v5, 26, v92
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s49, 5
        v_lshlrev_b32 v5, 25, v92
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s50, 6
        v_lshlrev_b32 v5, 24, v92
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s51, 7
        v_lshlrev_b32 v5, 31, v93
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s52, 8
        v_lshlrev_b32 v5, 30, v93
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s53, 9
        v_lshlrev_b32 v5, 29, v93
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s54, 10
        v_lshlrev_b32 v5, 28, v93
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s55, 11
        v_lshlrev_b32 v5, 27, v93
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s56, 12
        v_lshlrev_b32 v5, 26, v93
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s57, 13
        v_lshlrev_b32 v5, 25, v93
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s58, 14
        v_lshlrev_b32 v5, 24, v93
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s59, 15
        v_lshlrev_b32 v5, 31, v94
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s60, 16
        v_lshlrev_b32 v5, 30, v94
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s61, 17
        v_lshlrev_b32 v5, 29, v94
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s62, 18
        v_lshlrev_b32 v5, 28, v94
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s63, 19
        v_lshlrev_b32 v5, 27, v94
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s64, 20
        v_lshlrev_b32 v5, 26, v94
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s65, 21
        v_lshlrev_b32 v5, 25, v94
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s66, 22
        v_lshlrev_b32 v5, 24, v94
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s67, 23
        v_lshlrev_b32 v5, 31, v95
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s68, 24
        v_lshlrev_b32 v5, 30, v95
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s69, 25
        v_lshlrev_b32 v5, 29, v95
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s70, 26
        v_lshlrev_b32 v5, 28, v95
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s71, 27
        v_lshlrev_b32 v5, 27, v95
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s72, 28
        v_lshlrev_b32 v5, 26, v95
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s73, 29
        v_lshlrev_b32 v5, 25, v95
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s74, 30
        v_lshlrev_b32 v5, 24, v95
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v125, s75, 31
        v_lshlrev_b32 v5, 31, v96
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s44, 0
        v_lshlrev_b32 v5, 30, v96
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s45, 1
        v_lshlrev_b32 v5, 29, v96
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s46, 2
        v_lshlrev_b32 v5, 28, v96
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s47, 3
        v_lshlrev_b32 v5, 27, v96
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s48, 4
        v_lshlrev_b32 v5, 26, v96
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s49, 5
        v_lshlrev_b32 v5, 25, v96
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s50, 6
        v_lshlrev_b32 v5, 24, v96
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s51, 7
        v_lshlrev_b32 v5, 31, v97
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s52, 8
        v_lshlrev_b32 v5, 30, v97
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s53, 9
        v_lshlrev_b32 v5, 29, v97
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s54, 10
        v_lshlrev_b32 v5, 28, v97
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s55, 11
        v_lshlrev_b32 v5, 27, v97
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s56, 12
        v_lshlrev_b32 v5, 26, v97
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s57, 13
        v_lshlrev_b32 v5, 25, v97
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s58, 14
        v_lshlrev_b32 v5, 24, v97
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s59, 15
        v_lshlrev_b32 v5, 31, v98
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s60, 16
        v_lshlrev_b32 v5, 30, v98
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s61, 17
        v_lshlrev_b32 v5, 29, v98
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s62, 18
        v_lshlrev_b32 v5, 28, v98
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s63, 19
        v_lshlrev_b32 v5, 27, v98
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s64, 20
        v_lshlrev_b32 v5, 26, v98
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s65, 21
        v_lshlrev_b32 v5, 25, v98
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s66, 22
        v_lshlrev_b32 v5, 24, v98
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s67, 23
        v_lshlrev_b32 v5, 31, v99
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s68, 24
        v_lshlrev_b32 v5, 30, v99
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s69, 25
        v_lshlrev_b32 v5, 29, v99
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s70, 26
        v_lshlrev_b32 v5, 28, v99
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s71, 27
        v_lshlrev_b32 v5, 27, v99
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s72, 28
        v_lshlrev_b32 v5, 26, v99
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s73, 29
        v_lshlrev_b32 v5, 25, v99
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s74, 30
        v_lshlrev_b32 v5, 24, v99
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v126, s75, 31
        v_lshlrev_b32 v5, 31, v100
        v_cmp_gt_i32 s44, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s44, 0
        v_lshlrev_b32 v5, 30, v100
        v_cmp_gt_i32 s45, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s45, 1
        v_lshlrev_b32 v5, 29, v100
        v_cmp_gt_i32 s46, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s46, 2
        v_lshlrev_b32 v5, 28, v100
        v_cmp_gt_i32 s47, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s47, 3
        v_lshlrev_b32 v5, 27, v100
        v_cmp_gt_i32 s48, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s48, 4
        v_lshlrev_b32 v5, 26, v100
        v_cmp_gt_i32 s49, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s49, 5
        v_lshlrev_b32 v5, 25, v100
        v_cmp_gt_i32 s50, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s50, 6
        v_lshlrev_b32 v5, 24, v100
        v_cmp_gt_i32 s51, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s51, 7
        v_lshlrev_b32 v5, 31, v101
        v_cmp_gt_i32 s52, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s52, 8
        v_lshlrev_b32 v5, 30, v101
        v_cmp_gt_i32 s53, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s53, 9
        v_lshlrev_b32 v5, 29, v101
        v_cmp_gt_i32 s54, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s54, 10
        v_lshlrev_b32 v5, 28, v101
        v_cmp_gt_i32 s55, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s55, 11
        v_lshlrev_b32 v5, 27, v101
        v_cmp_gt_i32 s56, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s56, 12
        v_lshlrev_b32 v5, 26, v101
        v_cmp_gt_i32 s57, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s57, 13
        v_lshlrev_b32 v5, 25, v101
        v_cmp_gt_i32 s58, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s58, 14
        v_lshlrev_b32 v5, 24, v101
        v_cmp_gt_i32 s59, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s59, 15
        v_lshlrev_b32 v5, 31, v102
        v_cmp_gt_i32 s60, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s60, 16
        v_lshlrev_b32 v5, 30, v102
        v_cmp_gt_i32 s61, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s61, 17
        v_lshlrev_b32 v5, 29, v102
        v_cmp_gt_i32 s62, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s62, 18
        v_lshlrev_b32 v5, 28, v102
        v_cmp_gt_i32 s63, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s63, 19
        v_lshlrev_b32 v5, 27, v102
        v_cmp_gt_i32 s64, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s64, 20
        v_lshlrev_b32 v5, 26, v102
        v_cmp_gt_i32 s65, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s65, 21
        v_lshlrev_b32 v5, 25, v102
        v_cmp_gt_i32 s66, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s66, 22
        v_lshlrev_b32 v5, 24, v102
        v_cmp_gt_i32 s67, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s67, 23
        v_lshlrev_b32 v5, 31, v103
        v_cmp_gt_i32 s68, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s68, 24
        v_lshlrev_b32 v5, 30, v103
        v_cmp_gt_i32 s69, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s69, 25
        v_lshlrev_b32 v5, 29, v103
        v_cmp_gt_i32 s70, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s70, 26
        v_lshlrev_b32 v5, 28, v103
        v_cmp_gt_i32 s71, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s71, 27
        v_lshlrev_b32 v5, 27, v103
        v_cmp_gt_i32 s72, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s72, 28
        v_lshlrev_b32 v5, 26, v103
        v_cmp_gt_i32 s73, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s73, 29
        v_lshlrev_b32 v5, 25, v103
        v_cmp_gt_i32 s74, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s74, 30
        v_lshlrev_b32 v5, 24, v103
        v_cmp_gt_i32 s75, 0, v5
        s_wait_alu 0xf1ff
        v_writelane_b32 v127, s75, 31
        global_store_dword v1, v104, s[6:7] offset:0
        global_store_dword v1, v105, s[6:7] offset:128
        global_store_dword v1, v106, s[6:7] offset:256
        global_store_dword v1, v107, s[6:7] offset:384
        global_store_dword v1, v108, s[6:7] offset:512
        global_store_dword v1, v109, s[6:7] offset:640
        global_store_dword v1, v110, s[6:7] offset:768
        global_store_dword v1, v111, s[6:7] offset:896
        global_store_dword v1, v112, s[6:7] offset:1024
        global_store_dword v1, v113, s[6:7] offset:1152
        global_store_dword v1, v114, s[6:7] offset:1280
        global_store_dword v1, v115, s[6:7] offset:1408
        global_store_dword v1, v116, s[6:7] offset:1536
        global_store_dword v1, v117, s[6:7] offset:1664
        global_store_dword v1, v118, s[6:7] offset:1792
        global_store_dword v1, v119, s[6:7] offset:1920
        global_store_dword v1, v120, s[6:7] offset:2048
        global_store_dword v1, v121, s[6:7] offset:2176
        global_store_dword v1, v122, s[6:7] offset:2304
        global_store_dword v1, v123, s[6:7] offset:2432
        global_store_dword v1, v124, s[6:7] offset:2560
        global_store_dword v1, v125, s[6:7] offset:2688
        global_store_dword v1, v126, s[6:7] offset:2816
        global_store_dword v1, v127, s[6:7] offset:2944
        global_store_dword v1, v2, s[6:7] offset:3072
        s_endpgm
