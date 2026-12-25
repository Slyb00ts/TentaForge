// =============================================================================
// File: graph_global_average_pool_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph GlobalAveragePool-1 as the shared fixed tree (256 strided partials of a plane's 256-lane workgroup, a 32-lane butterfly a wave, the eight wave sums left to right, one correctly rounded division by f32(H * W)), and ReduceMean-11 and ReduceSum-13 over the last axis in row-major order (one row a thread, or a wave staging chunks in local memory for one lane's in-order additions); single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_global_average_pool_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] src, s8 planes, s9 plane (H * W), s10 f32(H * W)
        // s11 the road: zero the lane road, one the wave road, two the fixed tree
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s11, 2
        s_cbranch_scc0 .Lserial
        // the plane is the workgroup; v2 = the byte of lane t's first element t
        s_mul_i32 s12, ttmp9, s9
        s_lshl_b32 s12, s12, 2
        v_lshlrev_b32 v2, 2, v0
        v_add_nc_u32 v2, s12, v2
        v_mov_b32 v3, 0
        // s13 = the elements every lane has (N / 256), s14 = the lanes with one more (N mod 256)
        s_lshr_b32 s13, s9, 8
        s_and_b32 s14, s9, 255
.Ltree_batch:
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s13, 8
        s_cbranch_scc1 .Ltree_single
        global_load_dword v4, v2, s[6:7]
        v_add_nc_u32 v2, 1024, v2
        global_load_dword v5, v2, s[6:7]
        v_add_nc_u32 v2, 1024, v2
        global_load_dword v6, v2, s[6:7]
        v_add_nc_u32 v2, 1024, v2
        global_load_dword v7, v2, s[6:7]
        v_add_nc_u32 v2, 1024, v2
        global_load_dword v8, v2, s[6:7]
        v_add_nc_u32 v2, 1024, v2
        global_load_dword v9, v2, s[6:7]
        v_add_nc_u32 v2, 1024, v2
        global_load_dword v10, v2, s[6:7]
        v_add_nc_u32 v2, 1024, v2
        global_load_dword v11, v2, s[6:7]
        v_add_nc_u32 v2, 1024, v2
        s_wait_loadcnt 0x0
        v_add_f32 v3, v3, v4
        v_add_f32 v3, v3, v5
        v_add_f32 v3, v3, v6
        v_add_f32 v3, v3, v7
        v_add_f32 v3, v3, v8
        v_add_f32 v3, v3, v9
        v_add_f32 v3, v3, v10
        v_add_f32 v3, v3, v11
        s_sub_co_u32 s13, s13, 8
        s_branch .Ltree_batch
.Ltree_single:
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Ltree_extra
        global_load_dword v4, v2, s[6:7]
        v_add_nc_u32 v2, 1024, v2
        s_wait_loadcnt 0x0
        v_add_f32 v3, v3, v4
        s_sub_co_u32 s13, s13, 1
        s_branch .Ltree_single
.Ltree_extra:
        // the lanes below N mod 256 take one element more
        v_cmp_gt_u32 vcc_lo, s14, v0
        s_and_saveexec_b32 s15, vcc_lo
        s_cbranch_execz .Ltree_partials
        global_load_dword v4, v2, s[6:7]
        s_wait_loadcnt 0x0
        v_add_f32 v3, v3, v4
.Ltree_partials:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s15
        // the 256 partials into local memory, partial t at 4t
        v_lshlrev_b32 v5, 2, v0
        ds_store_b32 v5, v3
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the first wave alone goes on: lane w folds wave w's 32 partials
        v_lshrrev_b32 v6, 5, v0
        v_readfirstlane_b32 s16, v6
        s_cmp_lg_u32 s16, 0
        s_cbranch_scc1 .Ldone
        s_mov_b32 exec_lo, 255
        v_lshlrev_b32 v7, 7, v0
        ds_load_b128 v[16:19], v7 offset:0
        ds_load_b128 v[20:23], v7 offset:16
        ds_load_b128 v[24:27], v7 offset:32
        ds_load_b128 v[28:31], v7 offset:48
        ds_load_b128 v[32:35], v7 offset:64
        ds_load_b128 v[36:39], v7 offset:80
        ds_load_b128 v[40:43], v7 offset:96
        ds_load_b128 v[44:47], v7 offset:112
        s_wait_dscnt 0x0
        // the butterfly's lane 0: the pairs nested as the steps d = 16, 8, 4, 2, 1 build them
        v_add_f32 v48, v16, v32
        v_add_f32 v49, v24, v40
        v_add_f32 v50, v48, v49
        v_add_f32 v51, v20, v36
        v_add_f32 v52, v28, v44
        v_add_f32 v53, v51, v52
        v_add_f32 v54, v50, v53
        v_add_f32 v55, v18, v34
        v_add_f32 v56, v26, v42
        v_add_f32 v57, v55, v56
        v_add_f32 v58, v22, v38
        v_add_f32 v59, v30, v46
        v_add_f32 v60, v58, v59
        v_add_f32 v61, v57, v60
        v_add_f32 v62, v54, v61
        v_add_f32 v63, v17, v33
        v_add_f32 v64, v25, v41
        v_add_f32 v65, v63, v64
        v_add_f32 v66, v21, v37
        v_add_f32 v67, v29, v45
        v_add_f32 v68, v66, v67
        v_add_f32 v69, v65, v68
        v_add_f32 v70, v19, v35
        v_add_f32 v71, v27, v43
        v_add_f32 v72, v70, v71
        v_add_f32 v73, v23, v39
        v_add_f32 v74, v31, v47
        v_add_f32 v75, v73, v74
        v_add_f32 v76, v72, v75
        v_add_f32 v77, v69, v76
        v_add_f32 v78, v62, v77
        // the eight wave sums into local memory after the partials, then lane 0 adds them in order
        v_lshlrev_b32 v8, 2, v0
        ds_store_b32 v8, v78 offset:1024
        s_wait_dscnt 0x0
        s_mov_b32 exec_lo, 1
        v_mov_b32 v9, 0
        ds_load_b128 v[24:27], v9 offset:1024
        ds_load_b128 v[28:31], v9 offset:1040
        s_wait_dscnt 0x0
        v_mov_b32 v40, v24
        v_add_f32 v40, v40, v25
        v_add_f32 v40, v40, v26
        v_add_f32 v40, v40, v27
        v_add_f32 v40, v40, v28
        v_add_f32 v40, v40, v29
        v_add_f32 v40, v40, v30
        v_add_f32 v40, v40, v31
        // the mean: one correctly rounded division by f32(H * W)
        v_mov_b32 v41, s10
        v_div_scale_f32 v42, null, v41, v41, v40
        v_rcp_f32 v43, v42
        v_xor_b32 v42, 0x80000000, v42
        v_fma_f32 v44, v42, v43, 1.0
        v_fmac_f32 v43, v44, v43
        v_div_scale_f32 v44, vcc_lo, v40, v41, v40
        v_mul_f32 v45, v44, v43
        v_fma_f32 v46, v42, v45, v44
        v_fmac_f32 v45, v46, v43
        v_fmac_f32 v44, v42, v45
        v_div_fmas_f32 v42, v44, v43, v45
        v_div_fixup_f32 v40, v42, v41, v40
        s_lshl_b32 s17, ttmp9, 2
        v_mov_b32 v1, s17
        global_store_dword v1, v40, s[4:5]
        s_endpgm
.Lserial:
        s_cmp_lg_u32 s11, 0
        s_cbranch_scc0 .Llane
        // s15 = the plane: the workgroup's first, then the wave; a wave past the planes ends
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s16, v1
        s_mul_i32 s15, ttmp9, 8
        s_add_co_u32 s15, s15, s16
        s_cmp_ge_u32 s15, s8
        s_cbranch_scc1 .Ldone
        // v2 = the byte of this lane's first element, v20 = its local-memory slot, v21 = the wave's chunk
        s_mul_i32 s17, s15, s9
        s_lshl_b32 s17, s17, 2
        v_and_b32 v1, 31, v0
        v_lshlrev_b32 v1, 2, v1
        v_add_nc_u32 v2, s17, v1
        s_mul_i32 s18, s16, 2048
        v_add_nc_u32 v20, s18, v1
        v_mov_b32 v21, s18
        v_mov_b32 v3, 0
        s_mov_b32 s14, s9
        s_mov_b32 s19, exec_lo
        s_cmp_lt_u32 s14, 512
        s_cbranch_scc1 .Lwave_rest
        global_load_b32 v4, v2, s[6:7] offset:0
        global_load_b32 v5, v2, s[6:7] offset:128
        global_load_b32 v6, v2, s[6:7] offset:256
        global_load_b32 v7, v2, s[6:7] offset:384
        global_load_b32 v8, v2, s[6:7] offset:512
        global_load_b32 v9, v2, s[6:7] offset:640
        global_load_b32 v10, v2, s[6:7] offset:768
        global_load_b32 v11, v2, s[6:7] offset:896
        global_load_b32 v12, v2, s[6:7] offset:1024
        global_load_b32 v13, v2, s[6:7] offset:1152
        global_load_b32 v14, v2, s[6:7] offset:1280
        global_load_b32 v15, v2, s[6:7] offset:1408
        global_load_b32 v16, v2, s[6:7] offset:1536
        global_load_b32 v17, v2, s[6:7] offset:1664
        global_load_b32 v18, v2, s[6:7] offset:1792
        global_load_b32 v19, v2, s[6:7] offset:1920
.Lwave_chunk:
        // the chunk into the wave's local memory, element e at 4 * e
        s_wait_loadcnt 0x0
        ds_store_b32 v20, v4 offset:0
        ds_store_b32 v20, v5 offset:128
        ds_store_b32 v20, v6 offset:256
        ds_store_b32 v20, v7 offset:384
        ds_store_b32 v20, v8 offset:512
        ds_store_b32 v20, v9 offset:640
        ds_store_b32 v20, v10 offset:768
        ds_store_b32 v20, v11 offset:896
        ds_store_b32 v20, v12 offset:1024
        ds_store_b32 v20, v13 offset:1152
        ds_store_b32 v20, v14 offset:1280
        ds_store_b32 v20, v15 offset:1408
        ds_store_b32 v20, v16 offset:1536
        ds_store_b32 v20, v17 offset:1664
        ds_store_b32 v20, v18 offset:1792
        ds_store_b32 v20, v19 offset:1920
        s_wait_dscnt 0x0
        s_sub_co_u32 s14, s14, 512
        v_add_nc_u32 v2, 2048, v2
        // s20 = whether another whole chunk follows; its loads go out before the additions
        s_mov_b32 s20, 0
        s_cmp_lt_u32 s14, 512
        s_cbranch_scc1 .Lwave_add
        s_mov_b32 s20, 1
        global_load_b32 v4, v2, s[6:7] offset:0
        global_load_b32 v5, v2, s[6:7] offset:128
        global_load_b32 v6, v2, s[6:7] offset:256
        global_load_b32 v7, v2, s[6:7] offset:384
        global_load_b32 v8, v2, s[6:7] offset:512
        global_load_b32 v9, v2, s[6:7] offset:640
        global_load_b32 v10, v2, s[6:7] offset:768
        global_load_b32 v11, v2, s[6:7] offset:896
        global_load_b32 v12, v2, s[6:7] offset:1024
        global_load_b32 v13, v2, s[6:7] offset:1152
        global_load_b32 v14, v2, s[6:7] offset:1280
        global_load_b32 v15, v2, s[6:7] offset:1408
        global_load_b32 v16, v2, s[6:7] offset:1536
        global_load_b32 v17, v2, s[6:7] offset:1664
        global_load_b32 v18, v2, s[6:7] offset:1792
        global_load_b32 v19, v2, s[6:7] offset:1920
.Lwave_add:
        // lane 0 adds the chunk in order, two batches of reads in flight
        s_mov_b32 exec_lo, 1
        ds_load_b128 v[24:27], v21 offset:0
        ds_load_b128 v[28:31], v21 offset:16
        ds_load_b128 v[32:35], v21 offset:32
        ds_load_b128 v[36:39], v21 offset:48
        ds_load_b128 v[40:43], v21 offset:64
        ds_load_b128 v[44:47], v21 offset:80
        ds_load_b128 v[48:51], v21 offset:96
        ds_load_b128 v[52:55], v21 offset:112
        ds_load_b128 v[56:59], v21 offset:128
        ds_load_b128 v[60:63], v21 offset:144
        ds_load_b128 v[64:67], v21 offset:160
        ds_load_b128 v[68:71], v21 offset:176
        ds_load_b128 v[72:75], v21 offset:192
        ds_load_b128 v[76:79], v21 offset:208
        ds_load_b128 v[80:83], v21 offset:224
        ds_load_b128 v[84:87], v21 offset:240
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v24
        v_add_f32 v3, v3, v25
        v_add_f32 v3, v3, v26
        v_add_f32 v3, v3, v27
        v_add_f32 v3, v3, v28
        v_add_f32 v3, v3, v29
        v_add_f32 v3, v3, v30
        v_add_f32 v3, v3, v31
        v_add_f32 v3, v3, v32
        v_add_f32 v3, v3, v33
        v_add_f32 v3, v3, v34
        v_add_f32 v3, v3, v35
        v_add_f32 v3, v3, v36
        v_add_f32 v3, v3, v37
        v_add_f32 v3, v3, v38
        v_add_f32 v3, v3, v39
        v_add_f32 v3, v3, v40
        v_add_f32 v3, v3, v41
        v_add_f32 v3, v3, v42
        v_add_f32 v3, v3, v43
        v_add_f32 v3, v3, v44
        v_add_f32 v3, v3, v45
        v_add_f32 v3, v3, v46
        v_add_f32 v3, v3, v47
        v_add_f32 v3, v3, v48
        v_add_f32 v3, v3, v49
        v_add_f32 v3, v3, v50
        v_add_f32 v3, v3, v51
        v_add_f32 v3, v3, v52
        v_add_f32 v3, v3, v53
        v_add_f32 v3, v3, v54
        v_add_f32 v3, v3, v55
        ds_load_b128 v[24:27], v21 offset:256
        ds_load_b128 v[28:31], v21 offset:272
        ds_load_b128 v[32:35], v21 offset:288
        ds_load_b128 v[36:39], v21 offset:304
        ds_load_b128 v[40:43], v21 offset:320
        ds_load_b128 v[44:47], v21 offset:336
        ds_load_b128 v[48:51], v21 offset:352
        ds_load_b128 v[52:55], v21 offset:368
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v56
        v_add_f32 v3, v3, v57
        v_add_f32 v3, v3, v58
        v_add_f32 v3, v3, v59
        v_add_f32 v3, v3, v60
        v_add_f32 v3, v3, v61
        v_add_f32 v3, v3, v62
        v_add_f32 v3, v3, v63
        v_add_f32 v3, v3, v64
        v_add_f32 v3, v3, v65
        v_add_f32 v3, v3, v66
        v_add_f32 v3, v3, v67
        v_add_f32 v3, v3, v68
        v_add_f32 v3, v3, v69
        v_add_f32 v3, v3, v70
        v_add_f32 v3, v3, v71
        v_add_f32 v3, v3, v72
        v_add_f32 v3, v3, v73
        v_add_f32 v3, v3, v74
        v_add_f32 v3, v3, v75
        v_add_f32 v3, v3, v76
        v_add_f32 v3, v3, v77
        v_add_f32 v3, v3, v78
        v_add_f32 v3, v3, v79
        v_add_f32 v3, v3, v80
        v_add_f32 v3, v3, v81
        v_add_f32 v3, v3, v82
        v_add_f32 v3, v3, v83
        v_add_f32 v3, v3, v84
        v_add_f32 v3, v3, v85
        v_add_f32 v3, v3, v86
        v_add_f32 v3, v3, v87
        ds_load_b128 v[56:59], v21 offset:384
        ds_load_b128 v[60:63], v21 offset:400
        ds_load_b128 v[64:67], v21 offset:416
        ds_load_b128 v[68:71], v21 offset:432
        ds_load_b128 v[72:75], v21 offset:448
        ds_load_b128 v[76:79], v21 offset:464
        ds_load_b128 v[80:83], v21 offset:480
        ds_load_b128 v[84:87], v21 offset:496
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v24
        v_add_f32 v3, v3, v25
        v_add_f32 v3, v3, v26
        v_add_f32 v3, v3, v27
        v_add_f32 v3, v3, v28
        v_add_f32 v3, v3, v29
        v_add_f32 v3, v3, v30
        v_add_f32 v3, v3, v31
        v_add_f32 v3, v3, v32
        v_add_f32 v3, v3, v33
        v_add_f32 v3, v3, v34
        v_add_f32 v3, v3, v35
        v_add_f32 v3, v3, v36
        v_add_f32 v3, v3, v37
        v_add_f32 v3, v3, v38
        v_add_f32 v3, v3, v39
        v_add_f32 v3, v3, v40
        v_add_f32 v3, v3, v41
        v_add_f32 v3, v3, v42
        v_add_f32 v3, v3, v43
        v_add_f32 v3, v3, v44
        v_add_f32 v3, v3, v45
        v_add_f32 v3, v3, v46
        v_add_f32 v3, v3, v47
        v_add_f32 v3, v3, v48
        v_add_f32 v3, v3, v49
        v_add_f32 v3, v3, v50
        v_add_f32 v3, v3, v51
        v_add_f32 v3, v3, v52
        v_add_f32 v3, v3, v53
        v_add_f32 v3, v3, v54
        v_add_f32 v3, v3, v55
        ds_load_b128 v[24:27], v21 offset:512
        ds_load_b128 v[28:31], v21 offset:528
        ds_load_b128 v[32:35], v21 offset:544
        ds_load_b128 v[36:39], v21 offset:560
        ds_load_b128 v[40:43], v21 offset:576
        ds_load_b128 v[44:47], v21 offset:592
        ds_load_b128 v[48:51], v21 offset:608
        ds_load_b128 v[52:55], v21 offset:624
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v56
        v_add_f32 v3, v3, v57
        v_add_f32 v3, v3, v58
        v_add_f32 v3, v3, v59
        v_add_f32 v3, v3, v60
        v_add_f32 v3, v3, v61
        v_add_f32 v3, v3, v62
        v_add_f32 v3, v3, v63
        v_add_f32 v3, v3, v64
        v_add_f32 v3, v3, v65
        v_add_f32 v3, v3, v66
        v_add_f32 v3, v3, v67
        v_add_f32 v3, v3, v68
        v_add_f32 v3, v3, v69
        v_add_f32 v3, v3, v70
        v_add_f32 v3, v3, v71
        v_add_f32 v3, v3, v72
        v_add_f32 v3, v3, v73
        v_add_f32 v3, v3, v74
        v_add_f32 v3, v3, v75
        v_add_f32 v3, v3, v76
        v_add_f32 v3, v3, v77
        v_add_f32 v3, v3, v78
        v_add_f32 v3, v3, v79
        v_add_f32 v3, v3, v80
        v_add_f32 v3, v3, v81
        v_add_f32 v3, v3, v82
        v_add_f32 v3, v3, v83
        v_add_f32 v3, v3, v84
        v_add_f32 v3, v3, v85
        v_add_f32 v3, v3, v86
        v_add_f32 v3, v3, v87
        ds_load_b128 v[56:59], v21 offset:640
        ds_load_b128 v[60:63], v21 offset:656
        ds_load_b128 v[64:67], v21 offset:672
        ds_load_b128 v[68:71], v21 offset:688
        ds_load_b128 v[72:75], v21 offset:704
        ds_load_b128 v[76:79], v21 offset:720
        ds_load_b128 v[80:83], v21 offset:736
        ds_load_b128 v[84:87], v21 offset:752
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v24
        v_add_f32 v3, v3, v25
        v_add_f32 v3, v3, v26
        v_add_f32 v3, v3, v27
        v_add_f32 v3, v3, v28
        v_add_f32 v3, v3, v29
        v_add_f32 v3, v3, v30
        v_add_f32 v3, v3, v31
        v_add_f32 v3, v3, v32
        v_add_f32 v3, v3, v33
        v_add_f32 v3, v3, v34
        v_add_f32 v3, v3, v35
        v_add_f32 v3, v3, v36
        v_add_f32 v3, v3, v37
        v_add_f32 v3, v3, v38
        v_add_f32 v3, v3, v39
        v_add_f32 v3, v3, v40
        v_add_f32 v3, v3, v41
        v_add_f32 v3, v3, v42
        v_add_f32 v3, v3, v43
        v_add_f32 v3, v3, v44
        v_add_f32 v3, v3, v45
        v_add_f32 v3, v3, v46
        v_add_f32 v3, v3, v47
        v_add_f32 v3, v3, v48
        v_add_f32 v3, v3, v49
        v_add_f32 v3, v3, v50
        v_add_f32 v3, v3, v51
        v_add_f32 v3, v3, v52
        v_add_f32 v3, v3, v53
        v_add_f32 v3, v3, v54
        v_add_f32 v3, v3, v55
        ds_load_b128 v[24:27], v21 offset:768
        ds_load_b128 v[28:31], v21 offset:784
        ds_load_b128 v[32:35], v21 offset:800
        ds_load_b128 v[36:39], v21 offset:816
        ds_load_b128 v[40:43], v21 offset:832
        ds_load_b128 v[44:47], v21 offset:848
        ds_load_b128 v[48:51], v21 offset:864
        ds_load_b128 v[52:55], v21 offset:880
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v56
        v_add_f32 v3, v3, v57
        v_add_f32 v3, v3, v58
        v_add_f32 v3, v3, v59
        v_add_f32 v3, v3, v60
        v_add_f32 v3, v3, v61
        v_add_f32 v3, v3, v62
        v_add_f32 v3, v3, v63
        v_add_f32 v3, v3, v64
        v_add_f32 v3, v3, v65
        v_add_f32 v3, v3, v66
        v_add_f32 v3, v3, v67
        v_add_f32 v3, v3, v68
        v_add_f32 v3, v3, v69
        v_add_f32 v3, v3, v70
        v_add_f32 v3, v3, v71
        v_add_f32 v3, v3, v72
        v_add_f32 v3, v3, v73
        v_add_f32 v3, v3, v74
        v_add_f32 v3, v3, v75
        v_add_f32 v3, v3, v76
        v_add_f32 v3, v3, v77
        v_add_f32 v3, v3, v78
        v_add_f32 v3, v3, v79
        v_add_f32 v3, v3, v80
        v_add_f32 v3, v3, v81
        v_add_f32 v3, v3, v82
        v_add_f32 v3, v3, v83
        v_add_f32 v3, v3, v84
        v_add_f32 v3, v3, v85
        v_add_f32 v3, v3, v86
        v_add_f32 v3, v3, v87
        ds_load_b128 v[56:59], v21 offset:896
        ds_load_b128 v[60:63], v21 offset:912
        ds_load_b128 v[64:67], v21 offset:928
        ds_load_b128 v[68:71], v21 offset:944
        ds_load_b128 v[72:75], v21 offset:960
        ds_load_b128 v[76:79], v21 offset:976
        ds_load_b128 v[80:83], v21 offset:992
        ds_load_b128 v[84:87], v21 offset:1008
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v24
        v_add_f32 v3, v3, v25
        v_add_f32 v3, v3, v26
        v_add_f32 v3, v3, v27
        v_add_f32 v3, v3, v28
        v_add_f32 v3, v3, v29
        v_add_f32 v3, v3, v30
        v_add_f32 v3, v3, v31
        v_add_f32 v3, v3, v32
        v_add_f32 v3, v3, v33
        v_add_f32 v3, v3, v34
        v_add_f32 v3, v3, v35
        v_add_f32 v3, v3, v36
        v_add_f32 v3, v3, v37
        v_add_f32 v3, v3, v38
        v_add_f32 v3, v3, v39
        v_add_f32 v3, v3, v40
        v_add_f32 v3, v3, v41
        v_add_f32 v3, v3, v42
        v_add_f32 v3, v3, v43
        v_add_f32 v3, v3, v44
        v_add_f32 v3, v3, v45
        v_add_f32 v3, v3, v46
        v_add_f32 v3, v3, v47
        v_add_f32 v3, v3, v48
        v_add_f32 v3, v3, v49
        v_add_f32 v3, v3, v50
        v_add_f32 v3, v3, v51
        v_add_f32 v3, v3, v52
        v_add_f32 v3, v3, v53
        v_add_f32 v3, v3, v54
        v_add_f32 v3, v3, v55
        ds_load_b128 v[24:27], v21 offset:1024
        ds_load_b128 v[28:31], v21 offset:1040
        ds_load_b128 v[32:35], v21 offset:1056
        ds_load_b128 v[36:39], v21 offset:1072
        ds_load_b128 v[40:43], v21 offset:1088
        ds_load_b128 v[44:47], v21 offset:1104
        ds_load_b128 v[48:51], v21 offset:1120
        ds_load_b128 v[52:55], v21 offset:1136
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v56
        v_add_f32 v3, v3, v57
        v_add_f32 v3, v3, v58
        v_add_f32 v3, v3, v59
        v_add_f32 v3, v3, v60
        v_add_f32 v3, v3, v61
        v_add_f32 v3, v3, v62
        v_add_f32 v3, v3, v63
        v_add_f32 v3, v3, v64
        v_add_f32 v3, v3, v65
        v_add_f32 v3, v3, v66
        v_add_f32 v3, v3, v67
        v_add_f32 v3, v3, v68
        v_add_f32 v3, v3, v69
        v_add_f32 v3, v3, v70
        v_add_f32 v3, v3, v71
        v_add_f32 v3, v3, v72
        v_add_f32 v3, v3, v73
        v_add_f32 v3, v3, v74
        v_add_f32 v3, v3, v75
        v_add_f32 v3, v3, v76
        v_add_f32 v3, v3, v77
        v_add_f32 v3, v3, v78
        v_add_f32 v3, v3, v79
        v_add_f32 v3, v3, v80
        v_add_f32 v3, v3, v81
        v_add_f32 v3, v3, v82
        v_add_f32 v3, v3, v83
        v_add_f32 v3, v3, v84
        v_add_f32 v3, v3, v85
        v_add_f32 v3, v3, v86
        v_add_f32 v3, v3, v87
        ds_load_b128 v[56:59], v21 offset:1152
        ds_load_b128 v[60:63], v21 offset:1168
        ds_load_b128 v[64:67], v21 offset:1184
        ds_load_b128 v[68:71], v21 offset:1200
        ds_load_b128 v[72:75], v21 offset:1216
        ds_load_b128 v[76:79], v21 offset:1232
        ds_load_b128 v[80:83], v21 offset:1248
        ds_load_b128 v[84:87], v21 offset:1264
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v24
        v_add_f32 v3, v3, v25
        v_add_f32 v3, v3, v26
        v_add_f32 v3, v3, v27
        v_add_f32 v3, v3, v28
        v_add_f32 v3, v3, v29
        v_add_f32 v3, v3, v30
        v_add_f32 v3, v3, v31
        v_add_f32 v3, v3, v32
        v_add_f32 v3, v3, v33
        v_add_f32 v3, v3, v34
        v_add_f32 v3, v3, v35
        v_add_f32 v3, v3, v36
        v_add_f32 v3, v3, v37
        v_add_f32 v3, v3, v38
        v_add_f32 v3, v3, v39
        v_add_f32 v3, v3, v40
        v_add_f32 v3, v3, v41
        v_add_f32 v3, v3, v42
        v_add_f32 v3, v3, v43
        v_add_f32 v3, v3, v44
        v_add_f32 v3, v3, v45
        v_add_f32 v3, v3, v46
        v_add_f32 v3, v3, v47
        v_add_f32 v3, v3, v48
        v_add_f32 v3, v3, v49
        v_add_f32 v3, v3, v50
        v_add_f32 v3, v3, v51
        v_add_f32 v3, v3, v52
        v_add_f32 v3, v3, v53
        v_add_f32 v3, v3, v54
        v_add_f32 v3, v3, v55
        ds_load_b128 v[24:27], v21 offset:1280
        ds_load_b128 v[28:31], v21 offset:1296
        ds_load_b128 v[32:35], v21 offset:1312
        ds_load_b128 v[36:39], v21 offset:1328
        ds_load_b128 v[40:43], v21 offset:1344
        ds_load_b128 v[44:47], v21 offset:1360
        ds_load_b128 v[48:51], v21 offset:1376
        ds_load_b128 v[52:55], v21 offset:1392
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v56
        v_add_f32 v3, v3, v57
        v_add_f32 v3, v3, v58
        v_add_f32 v3, v3, v59
        v_add_f32 v3, v3, v60
        v_add_f32 v3, v3, v61
        v_add_f32 v3, v3, v62
        v_add_f32 v3, v3, v63
        v_add_f32 v3, v3, v64
        v_add_f32 v3, v3, v65
        v_add_f32 v3, v3, v66
        v_add_f32 v3, v3, v67
        v_add_f32 v3, v3, v68
        v_add_f32 v3, v3, v69
        v_add_f32 v3, v3, v70
        v_add_f32 v3, v3, v71
        v_add_f32 v3, v3, v72
        v_add_f32 v3, v3, v73
        v_add_f32 v3, v3, v74
        v_add_f32 v3, v3, v75
        v_add_f32 v3, v3, v76
        v_add_f32 v3, v3, v77
        v_add_f32 v3, v3, v78
        v_add_f32 v3, v3, v79
        v_add_f32 v3, v3, v80
        v_add_f32 v3, v3, v81
        v_add_f32 v3, v3, v82
        v_add_f32 v3, v3, v83
        v_add_f32 v3, v3, v84
        v_add_f32 v3, v3, v85
        v_add_f32 v3, v3, v86
        v_add_f32 v3, v3, v87
        ds_load_b128 v[56:59], v21 offset:1408
        ds_load_b128 v[60:63], v21 offset:1424
        ds_load_b128 v[64:67], v21 offset:1440
        ds_load_b128 v[68:71], v21 offset:1456
        ds_load_b128 v[72:75], v21 offset:1472
        ds_load_b128 v[76:79], v21 offset:1488
        ds_load_b128 v[80:83], v21 offset:1504
        ds_load_b128 v[84:87], v21 offset:1520
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v24
        v_add_f32 v3, v3, v25
        v_add_f32 v3, v3, v26
        v_add_f32 v3, v3, v27
        v_add_f32 v3, v3, v28
        v_add_f32 v3, v3, v29
        v_add_f32 v3, v3, v30
        v_add_f32 v3, v3, v31
        v_add_f32 v3, v3, v32
        v_add_f32 v3, v3, v33
        v_add_f32 v3, v3, v34
        v_add_f32 v3, v3, v35
        v_add_f32 v3, v3, v36
        v_add_f32 v3, v3, v37
        v_add_f32 v3, v3, v38
        v_add_f32 v3, v3, v39
        v_add_f32 v3, v3, v40
        v_add_f32 v3, v3, v41
        v_add_f32 v3, v3, v42
        v_add_f32 v3, v3, v43
        v_add_f32 v3, v3, v44
        v_add_f32 v3, v3, v45
        v_add_f32 v3, v3, v46
        v_add_f32 v3, v3, v47
        v_add_f32 v3, v3, v48
        v_add_f32 v3, v3, v49
        v_add_f32 v3, v3, v50
        v_add_f32 v3, v3, v51
        v_add_f32 v3, v3, v52
        v_add_f32 v3, v3, v53
        v_add_f32 v3, v3, v54
        v_add_f32 v3, v3, v55
        ds_load_b128 v[24:27], v21 offset:1536
        ds_load_b128 v[28:31], v21 offset:1552
        ds_load_b128 v[32:35], v21 offset:1568
        ds_load_b128 v[36:39], v21 offset:1584
        ds_load_b128 v[40:43], v21 offset:1600
        ds_load_b128 v[44:47], v21 offset:1616
        ds_load_b128 v[48:51], v21 offset:1632
        ds_load_b128 v[52:55], v21 offset:1648
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v56
        v_add_f32 v3, v3, v57
        v_add_f32 v3, v3, v58
        v_add_f32 v3, v3, v59
        v_add_f32 v3, v3, v60
        v_add_f32 v3, v3, v61
        v_add_f32 v3, v3, v62
        v_add_f32 v3, v3, v63
        v_add_f32 v3, v3, v64
        v_add_f32 v3, v3, v65
        v_add_f32 v3, v3, v66
        v_add_f32 v3, v3, v67
        v_add_f32 v3, v3, v68
        v_add_f32 v3, v3, v69
        v_add_f32 v3, v3, v70
        v_add_f32 v3, v3, v71
        v_add_f32 v3, v3, v72
        v_add_f32 v3, v3, v73
        v_add_f32 v3, v3, v74
        v_add_f32 v3, v3, v75
        v_add_f32 v3, v3, v76
        v_add_f32 v3, v3, v77
        v_add_f32 v3, v3, v78
        v_add_f32 v3, v3, v79
        v_add_f32 v3, v3, v80
        v_add_f32 v3, v3, v81
        v_add_f32 v3, v3, v82
        v_add_f32 v3, v3, v83
        v_add_f32 v3, v3, v84
        v_add_f32 v3, v3, v85
        v_add_f32 v3, v3, v86
        v_add_f32 v3, v3, v87
        ds_load_b128 v[56:59], v21 offset:1664
        ds_load_b128 v[60:63], v21 offset:1680
        ds_load_b128 v[64:67], v21 offset:1696
        ds_load_b128 v[68:71], v21 offset:1712
        ds_load_b128 v[72:75], v21 offset:1728
        ds_load_b128 v[76:79], v21 offset:1744
        ds_load_b128 v[80:83], v21 offset:1760
        ds_load_b128 v[84:87], v21 offset:1776
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v24
        v_add_f32 v3, v3, v25
        v_add_f32 v3, v3, v26
        v_add_f32 v3, v3, v27
        v_add_f32 v3, v3, v28
        v_add_f32 v3, v3, v29
        v_add_f32 v3, v3, v30
        v_add_f32 v3, v3, v31
        v_add_f32 v3, v3, v32
        v_add_f32 v3, v3, v33
        v_add_f32 v3, v3, v34
        v_add_f32 v3, v3, v35
        v_add_f32 v3, v3, v36
        v_add_f32 v3, v3, v37
        v_add_f32 v3, v3, v38
        v_add_f32 v3, v3, v39
        v_add_f32 v3, v3, v40
        v_add_f32 v3, v3, v41
        v_add_f32 v3, v3, v42
        v_add_f32 v3, v3, v43
        v_add_f32 v3, v3, v44
        v_add_f32 v3, v3, v45
        v_add_f32 v3, v3, v46
        v_add_f32 v3, v3, v47
        v_add_f32 v3, v3, v48
        v_add_f32 v3, v3, v49
        v_add_f32 v3, v3, v50
        v_add_f32 v3, v3, v51
        v_add_f32 v3, v3, v52
        v_add_f32 v3, v3, v53
        v_add_f32 v3, v3, v54
        v_add_f32 v3, v3, v55
        ds_load_b128 v[24:27], v21 offset:1792
        ds_load_b128 v[28:31], v21 offset:1808
        ds_load_b128 v[32:35], v21 offset:1824
        ds_load_b128 v[36:39], v21 offset:1840
        ds_load_b128 v[40:43], v21 offset:1856
        ds_load_b128 v[44:47], v21 offset:1872
        ds_load_b128 v[48:51], v21 offset:1888
        ds_load_b128 v[52:55], v21 offset:1904
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v56
        v_add_f32 v3, v3, v57
        v_add_f32 v3, v3, v58
        v_add_f32 v3, v3, v59
        v_add_f32 v3, v3, v60
        v_add_f32 v3, v3, v61
        v_add_f32 v3, v3, v62
        v_add_f32 v3, v3, v63
        v_add_f32 v3, v3, v64
        v_add_f32 v3, v3, v65
        v_add_f32 v3, v3, v66
        v_add_f32 v3, v3, v67
        v_add_f32 v3, v3, v68
        v_add_f32 v3, v3, v69
        v_add_f32 v3, v3, v70
        v_add_f32 v3, v3, v71
        v_add_f32 v3, v3, v72
        v_add_f32 v3, v3, v73
        v_add_f32 v3, v3, v74
        v_add_f32 v3, v3, v75
        v_add_f32 v3, v3, v76
        v_add_f32 v3, v3, v77
        v_add_f32 v3, v3, v78
        v_add_f32 v3, v3, v79
        v_add_f32 v3, v3, v80
        v_add_f32 v3, v3, v81
        v_add_f32 v3, v3, v82
        v_add_f32 v3, v3, v83
        v_add_f32 v3, v3, v84
        v_add_f32 v3, v3, v85
        v_add_f32 v3, v3, v86
        v_add_f32 v3, v3, v87
        ds_load_b128 v[56:59], v21 offset:1920
        ds_load_b128 v[60:63], v21 offset:1936
        ds_load_b128 v[64:67], v21 offset:1952
        ds_load_b128 v[68:71], v21 offset:1968
        ds_load_b128 v[72:75], v21 offset:1984
        ds_load_b128 v[76:79], v21 offset:2000
        ds_load_b128 v[80:83], v21 offset:2016
        ds_load_b128 v[84:87], v21 offset:2032
        s_wait_dscnt 0x8
        v_add_f32 v3, v3, v24
        v_add_f32 v3, v3, v25
        v_add_f32 v3, v3, v26
        v_add_f32 v3, v3, v27
        v_add_f32 v3, v3, v28
        v_add_f32 v3, v3, v29
        v_add_f32 v3, v3, v30
        v_add_f32 v3, v3, v31
        v_add_f32 v3, v3, v32
        v_add_f32 v3, v3, v33
        v_add_f32 v3, v3, v34
        v_add_f32 v3, v3, v35
        v_add_f32 v3, v3, v36
        v_add_f32 v3, v3, v37
        v_add_f32 v3, v3, v38
        v_add_f32 v3, v3, v39
        v_add_f32 v3, v3, v40
        v_add_f32 v3, v3, v41
        v_add_f32 v3, v3, v42
        v_add_f32 v3, v3, v43
        v_add_f32 v3, v3, v44
        v_add_f32 v3, v3, v45
        v_add_f32 v3, v3, v46
        v_add_f32 v3, v3, v47
        v_add_f32 v3, v3, v48
        v_add_f32 v3, v3, v49
        v_add_f32 v3, v3, v50
        v_add_f32 v3, v3, v51
        v_add_f32 v3, v3, v52
        v_add_f32 v3, v3, v53
        v_add_f32 v3, v3, v54
        v_add_f32 v3, v3, v55
        s_wait_dscnt 0x0
        v_add_f32 v3, v3, v56
        v_add_f32 v3, v3, v57
        v_add_f32 v3, v3, v58
        v_add_f32 v3, v3, v59
        v_add_f32 v3, v3, v60
        v_add_f32 v3, v3, v61
        v_add_f32 v3, v3, v62
        v_add_f32 v3, v3, v63
        v_add_f32 v3, v3, v64
        v_add_f32 v3, v3, v65
        v_add_f32 v3, v3, v66
        v_add_f32 v3, v3, v67
        v_add_f32 v3, v3, v68
        v_add_f32 v3, v3, v69
        v_add_f32 v3, v3, v70
        v_add_f32 v3, v3, v71
        v_add_f32 v3, v3, v72
        v_add_f32 v3, v3, v73
        v_add_f32 v3, v3, v74
        v_add_f32 v3, v3, v75
        v_add_f32 v3, v3, v76
        v_add_f32 v3, v3, v77
        v_add_f32 v3, v3, v78
        v_add_f32 v3, v3, v79
        v_add_f32 v3, v3, v80
        v_add_f32 v3, v3, v81
        v_add_f32 v3, v3, v82
        v_add_f32 v3, v3, v83
        v_add_f32 v3, v3, v84
        v_add_f32 v3, v3, v85
        v_add_f32 v3, v3, v86
        v_add_f32 v3, v3, v87
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s19
        s_cmp_lg_u32 s20, 0
        s_cbranch_scc1 .Lwave_chunk
.Lwave_rest:
        // the plane's last elements: lane 0 on the lane road's loop, v1 its plane
        s_mov_b32 exec_lo, 1
        v_mov_b32 v1, s15
        s_branch .Lbatch
.Llane:
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s12, ttmp9, 8
        v_add_u32 v1, s12, v0
        v_cmp_gt_u32 vcc_lo, s8, v1
        s_and_saveexec_b32 s13, vcc_lo
        s_cbranch_execz .Ldone
        // v2 = the plane's first byte; v3 = the sum, from +0
        v_mul_lo_u32 v2, v1, s9
        v_lshlrev_b32 v2, 2, v2
        v_mov_b32 v3, 0
        s_mov_b32 s14, s9
.Lbatch:
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s14, 8
        s_cbranch_scc1 .Ltail
        global_load_dword v4, v2, s[6:7] offset:0
        global_load_dword v5, v2, s[6:7] offset:4
        global_load_dword v6, v2, s[6:7] offset:8
        global_load_dword v7, v2, s[6:7] offset:12
        global_load_dword v8, v2, s[6:7] offset:16
        global_load_dword v9, v2, s[6:7] offset:20
        global_load_dword v10, v2, s[6:7] offset:24
        global_load_dword v11, v2, s[6:7] offset:28
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v3, v3, v4
        v_add_f32 v3, v3, v5
        v_add_f32 v3, v3, v6
        v_add_f32 v3, v3, v7
        v_add_f32 v3, v3, v8
        v_add_f32 v3, v3, v9
        v_add_f32 v3, v3, v10
        v_add_f32 v3, v3, v11
        v_add_nc_u32 v2, 32, v2
        s_sub_u32 s14, s14, 8
        s_branch .Lbatch
.Ltail:
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s14, 0
        s_cbranch_scc1 .Lmean
        global_load_dword v4, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v3, v3, v4
        v_add_nc_u32 v2, 4, v2
        s_sub_u32 s14, s14, 1
        s_branch .Ltail
.Lmean:
        // the mean: one correctly rounded division by f32(H * W)
        v_mov_b32 v12, s10
        v_div_scale_f32 v13, null, v12, v12, v3
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v3, v12, v3
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v3, v13, v12, v3
        v_lshlrev_b32 v1, 2, v1
        global_store_dword v1, v3, s[4:5]
.Ldone:
        s_endpgm
