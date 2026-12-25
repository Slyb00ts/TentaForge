// =============================================================================
// File: post_norm_linear_narrow_gfx1201_v1.s
// Description: gfx1201 post-norm f32 product of token-major rows by a row-major weight, a tile of 64 tokens by 64 outputs, eight by eight a lane of 64: an output one fma a column ascending from +0, then the bias, then the optional residual, each rounded once; sixteen k a stage in local memory, double-buffered, the products as dual-issue fmac pairs.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj post_norm_linear_narrow_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] c, s[6:7] x, s[8:9] w, s[10:11] bias, s[12:13] residual (0: none)
        // s36 rows, s37 K, s38 O, s39 the shift of the output tiles a grid row, s47 the row stride of c and the residual, s51 the GELU (0: none)
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dwordx4 s[36:39], s[0:1], 0x28
        s_load_dword s47, s[0:1], 0x38
        s_load_dword s51, s[0:1], 0x3c
        s_wait_kmcnt 0x0
        s_mov_b32 s31, exec_lo
        // s40 = the tile's first token, s41 = its first output
        s_lshl_b32 s42, 1, s39
        s_sub_u32 s42, s42, 1
        s_and_b32 s41, ttmp9, s42
        s_mul_i32 s41, s41, 64
        s_lshr_b32 s40, ttmp9, s39
        s_mul_i32 s40, s40, 64
        // v1 = t0 + 4 tx, v2 = o0 + 4 ty (tx the lane's token quad, ty its output quad)
        v_and_b32 v1, 7, v0
        v_lshrrev_b32 v2, 3, v0
        v_lshlrev_b32 v1, 4, v1
        v_lshlrev_b32 v2, 4, v2
        // the local reads: 16 tx and 16 ty bytes into a row
        v_mov_b32 v3, v1
        v_mov_b32 v4, v2
        v_lshrrev_b32 v1, 2, v1
        v_lshrrev_b32 v2, 2, v2
        v_add_nc_u32 v1, s40, v1
        v_add_nc_u32 v2, s41, v2
        // the staging: quad q = lane & 3 of row lane >> 2 (+ lanes / 4 a pass)
        v_and_b32 v20, 3, v0
        v_lshrrev_b32 v21, 2, v0
        // local stores: (4 q (side + 4) + row) 4 bytes
        v_mul_u32_u24 v5, 272, v20
        v_add_nc_u32 v5, v5, v21
        v_lshlrev_b32 v5, 2, v5
        v_mul_u32_u24 v6, 272, v20
        v_add_nc_u32 v6, v6, v21
        v_lshlrev_b32 v6, 2, v6
        // global offsets: ((row, clamped below the rows) K + 4 q) 4 bytes
        s_sub_u32 s43, s36, 1
        v_lshlrev_b32 v20, 2, v20
        v_add_nc_u32 v22, 0, v21
        v_add_nc_u32 v22, s40, v22
        v_min_u32 v22, s43, v22
        v_mul_lo_u32 v8, v22, s37
        v_add_nc_u32 v8, v8, v20
        v_lshlrev_b32 v8, 2, v8
        v_add_nc_u32 v22, 16, v21
        v_add_nc_u32 v22, s40, v22
        v_min_u32 v22, s43, v22
        v_mul_lo_u32 v9, v22, s37
        v_add_nc_u32 v9, v9, v20
        v_lshlrev_b32 v9, 2, v9
        v_add_nc_u32 v22, 32, v21
        v_add_nc_u32 v22, s40, v22
        v_min_u32 v22, s43, v22
        v_mul_lo_u32 v10, v22, s37
        v_add_nc_u32 v10, v10, v20
        v_lshlrev_b32 v10, 2, v10
        v_add_nc_u32 v22, 48, v21
        v_add_nc_u32 v22, s40, v22
        v_min_u32 v22, s43, v22
        v_mul_lo_u32 v11, v22, s37
        v_add_nc_u32 v11, v11, v20
        v_lshlrev_b32 v11, 2, v11
        v_add_nc_u32 v22, 0, v21
        v_add_nc_u32 v22, s41, v22
        v_mul_lo_u32 v12, v22, s37
        v_add_nc_u32 v12, v12, v20
        v_lshlrev_b32 v12, 2, v12
        v_add_nc_u32 v22, 16, v21
        v_add_nc_u32 v22, s41, v22
        v_mul_lo_u32 v13, v22, s37
        v_add_nc_u32 v13, v13, v20
        v_lshlrev_b32 v13, 2, v13
        v_add_nc_u32 v22, 32, v21
        v_add_nc_u32 v22, s41, v22
        v_mul_lo_u32 v14, v22, s37
        v_add_nc_u32 v14, v14, v20
        v_lshlrev_b32 v14, 2, v14
        v_add_nc_u32 v22, 48, v21
        v_add_nc_u32 v22, s41, v22
        v_mul_lo_u32 v15, v22, s37
        v_add_nc_u32 v15, v15, v20
        v_lshlrev_b32 v15, 2, v15
        // every sum from +0
        v_dual_mov_b32 v64, 0 :: v_dual_mov_b32 v65, 0
        v_dual_mov_b32 v66, 0 :: v_dual_mov_b32 v67, 0
        v_dual_mov_b32 v68, 0 :: v_dual_mov_b32 v69, 0
        v_dual_mov_b32 v70, 0 :: v_dual_mov_b32 v71, 0
        v_dual_mov_b32 v72, 0 :: v_dual_mov_b32 v73, 0
        v_dual_mov_b32 v74, 0 :: v_dual_mov_b32 v75, 0
        v_dual_mov_b32 v76, 0 :: v_dual_mov_b32 v77, 0
        v_dual_mov_b32 v78, 0 :: v_dual_mov_b32 v79, 0
        v_dual_mov_b32 v80, 0 :: v_dual_mov_b32 v81, 0
        v_dual_mov_b32 v82, 0 :: v_dual_mov_b32 v83, 0
        v_dual_mov_b32 v84, 0 :: v_dual_mov_b32 v85, 0
        v_dual_mov_b32 v86, 0 :: v_dual_mov_b32 v87, 0
        v_dual_mov_b32 v88, 0 :: v_dual_mov_b32 v89, 0
        v_dual_mov_b32 v90, 0 :: v_dual_mov_b32 v91, 0
        v_dual_mov_b32 v92, 0 :: v_dual_mov_b32 v93, 0
        v_dual_mov_b32 v94, 0 :: v_dual_mov_b32 v95, 0
        v_dual_mov_b32 v96, 0 :: v_dual_mov_b32 v97, 0
        v_dual_mov_b32 v98, 0 :: v_dual_mov_b32 v99, 0
        v_dual_mov_b32 v100, 0 :: v_dual_mov_b32 v101, 0
        v_dual_mov_b32 v102, 0 :: v_dual_mov_b32 v103, 0
        v_dual_mov_b32 v104, 0 :: v_dual_mov_b32 v105, 0
        v_dual_mov_b32 v106, 0 :: v_dual_mov_b32 v107, 0
        v_dual_mov_b32 v108, 0 :: v_dual_mov_b32 v109, 0
        v_dual_mov_b32 v110, 0 :: v_dual_mov_b32 v111, 0
        v_dual_mov_b32 v112, 0 :: v_dual_mov_b32 v113, 0
        v_dual_mov_b32 v114, 0 :: v_dual_mov_b32 v115, 0
        v_dual_mov_b32 v116, 0 :: v_dual_mov_b32 v117, 0
        v_dual_mov_b32 v118, 0 :: v_dual_mov_b32 v119, 0
        v_dual_mov_b32 v120, 0 :: v_dual_mov_b32 v121, 0
        v_dual_mov_b32 v122, 0 :: v_dual_mov_b32 v123, 0
        v_dual_mov_b32 v124, 0 :: v_dual_mov_b32 v125, 0
        v_dual_mov_b32 v126, 0 :: v_dual_mov_b32 v127, 0
        // chunk 0 into buffer 0
        global_load_b128 v[128:131], v8, s[6:7]
        global_load_b128 v[132:135], v9, s[6:7]
        global_load_b128 v[136:139], v10, s[6:7]
        global_load_b128 v[140:143], v11, s[6:7]
        global_load_b128 v[144:147], v12, s[8:9]
        global_load_b128 v[148:151], v13, s[8:9]
        global_load_b128 v[152:155], v14, s[8:9]
        global_load_b128 v[156:159], v15, s[8:9]
        v_add_nc_u32 v8, 64, v8
        v_add_nc_u32 v9, 64, v9
        v_add_nc_u32 v10, 64, v10
        v_add_nc_u32 v11, 64, v11
        v_add_nc_u32 v12, 64, v12
        v_add_nc_u32 v13, 64, v13
        v_add_nc_u32 v14, 64, v14
        v_add_nc_u32 v15, 64, v15
        s_wait_loadcnt 0x0
        ds_store_b32 v5, v128 offset:0
        ds_store_b32 v5, v129 offset:272
        ds_store_b32 v5, v130 offset:544
        ds_store_b32 v5, v131 offset:816
        ds_store_b32 v5, v132 offset:64
        ds_store_b32 v5, v133 offset:336
        ds_store_b32 v5, v134 offset:608
        ds_store_b32 v5, v135 offset:880
        ds_store_b32 v5, v136 offset:128
        ds_store_b32 v5, v137 offset:400
        ds_store_b32 v5, v138 offset:672
        ds_store_b32 v5, v139 offset:944
        ds_store_b32 v5, v140 offset:192
        ds_store_b32 v5, v141 offset:464
        ds_store_b32 v5, v142 offset:736
        ds_store_b32 v5, v143 offset:1008
        ds_store_b32 v6, v144 offset:4352
        ds_store_b32 v6, v145 offset:4624
        ds_store_b32 v6, v146 offset:4896
        ds_store_b32 v6, v147 offset:5168
        ds_store_b32 v6, v148 offset:4416
        ds_store_b32 v6, v149 offset:4688
        ds_store_b32 v6, v150 offset:4960
        ds_store_b32 v6, v151 offset:5232
        ds_store_b32 v6, v152 offset:4480
        ds_store_b32 v6, v153 offset:4752
        ds_store_b32 v6, v154 offset:5024
        ds_store_b32 v6, v155 offset:5296
        ds_store_b32 v6, v156 offset:4544
        ds_store_b32 v6, v157 offset:4816
        ds_store_b32 v6, v158 offset:5088
        ds_store_b32 v6, v159 offset:5360
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // s44 = the chunks K / 16 (even), s45 = the chunk in hand
        s_lshr_b32 s44, s37, 4
        s_mov_b32 s45, 0
.Lpair:
        // an even chunk: buffer 0, the next one always follows
        global_load_b128 v[128:131], v8, s[6:7]
        global_load_b128 v[132:135], v9, s[6:7]
        global_load_b128 v[136:139], v10, s[6:7]
        global_load_b128 v[140:143], v11, s[6:7]
        global_load_b128 v[144:147], v12, s[8:9]
        global_load_b128 v[148:151], v13, s[8:9]
        global_load_b128 v[152:155], v14, s[8:9]
        global_load_b128 v[156:159], v15, s[8:9]
        v_add_nc_u32 v8, 64, v8
        v_add_nc_u32 v9, 64, v9
        v_add_nc_u32 v10, 64, v10
        v_add_nc_u32 v11, 64, v11
        v_add_nc_u32 v12, 64, v12
        v_add_nc_u32 v13, 64, v13
        v_add_nc_u32 v14, 64, v14
        v_add_nc_u32 v15, 64, v15
        ds_load_b128 v[32:35], v3 offset:0
        ds_load_b128 v[36:39], v3 offset:128
        ds_load_b128 v[40:43], v4 offset:4352
        ds_load_b128 v[44:47], v4 offset:4480
        ds_load_b128 v[48:51], v3 offset:272
        ds_load_b128 v[52:55], v3 offset:400
        ds_load_b128 v[56:59], v4 offset:4624
        ds_load_b128 v[60:63], v4 offset:4752
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:544
        ds_load_b128 v[36:39], v3 offset:672
        ds_load_b128 v[40:43], v4 offset:4896
        ds_load_b128 v[44:47], v4 offset:5024
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:816
        ds_load_b128 v[52:55], v3 offset:944
        ds_load_b128 v[56:59], v4 offset:5168
        ds_load_b128 v[60:63], v4 offset:5296
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:1088
        ds_load_b128 v[36:39], v3 offset:1216
        ds_load_b128 v[40:43], v4 offset:5440
        ds_load_b128 v[44:47], v4 offset:5568
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:1360
        ds_load_b128 v[52:55], v3 offset:1488
        ds_load_b128 v[56:59], v4 offset:5712
        ds_load_b128 v[60:63], v4 offset:5840
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:1632
        ds_load_b128 v[36:39], v3 offset:1760
        ds_load_b128 v[40:43], v4 offset:5984
        ds_load_b128 v[44:47], v4 offset:6112
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:1904
        ds_load_b128 v[52:55], v3 offset:2032
        ds_load_b128 v[56:59], v4 offset:6256
        ds_load_b128 v[60:63], v4 offset:6384
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:2176
        ds_load_b128 v[36:39], v3 offset:2304
        ds_load_b128 v[40:43], v4 offset:6528
        ds_load_b128 v[44:47], v4 offset:6656
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:2448
        ds_load_b128 v[52:55], v3 offset:2576
        ds_load_b128 v[56:59], v4 offset:6800
        ds_load_b128 v[60:63], v4 offset:6928
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:2720
        ds_load_b128 v[36:39], v3 offset:2848
        ds_load_b128 v[40:43], v4 offset:7072
        ds_load_b128 v[44:47], v4 offset:7200
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:2992
        ds_load_b128 v[52:55], v3 offset:3120
        ds_load_b128 v[56:59], v4 offset:7344
        ds_load_b128 v[60:63], v4 offset:7472
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:3264
        ds_load_b128 v[36:39], v3 offset:3392
        ds_load_b128 v[40:43], v4 offset:7616
        ds_load_b128 v[44:47], v4 offset:7744
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:3536
        ds_load_b128 v[52:55], v3 offset:3664
        ds_load_b128 v[56:59], v4 offset:7888
        ds_load_b128 v[60:63], v4 offset:8016
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:3808
        ds_load_b128 v[36:39], v3 offset:3936
        ds_load_b128 v[40:43], v4 offset:8160
        ds_load_b128 v[44:47], v4 offset:8288
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:4080
        ds_load_b128 v[52:55], v3 offset:4208
        ds_load_b128 v[56:59], v4 offset:8432
        ds_load_b128 v[60:63], v4 offset:8560
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        s_wait_dscnt 0x0
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        s_wait_loadcnt 0x0
        ds_store_b32 v5, v128 offset:8704
        ds_store_b32 v5, v129 offset:8976
        ds_store_b32 v5, v130 offset:9248
        ds_store_b32 v5, v131 offset:9520
        ds_store_b32 v5, v132 offset:8768
        ds_store_b32 v5, v133 offset:9040
        ds_store_b32 v5, v134 offset:9312
        ds_store_b32 v5, v135 offset:9584
        ds_store_b32 v5, v136 offset:8832
        ds_store_b32 v5, v137 offset:9104
        ds_store_b32 v5, v138 offset:9376
        ds_store_b32 v5, v139 offset:9648
        ds_store_b32 v5, v140 offset:8896
        ds_store_b32 v5, v141 offset:9168
        ds_store_b32 v5, v142 offset:9440
        ds_store_b32 v5, v143 offset:9712
        ds_store_b32 v6, v144 offset:13056
        ds_store_b32 v6, v145 offset:13328
        ds_store_b32 v6, v146 offset:13600
        ds_store_b32 v6, v147 offset:13872
        ds_store_b32 v6, v148 offset:13120
        ds_store_b32 v6, v149 offset:13392
        ds_store_b32 v6, v150 offset:13664
        ds_store_b32 v6, v151 offset:13936
        ds_store_b32 v6, v152 offset:13184
        ds_store_b32 v6, v153 offset:13456
        ds_store_b32 v6, v154 offset:13728
        ds_store_b32 v6, v155 offset:14000
        ds_store_b32 v6, v156 offset:13248
        ds_store_b32 v6, v157 offset:13520
        ds_store_b32 v6, v158 offset:13792
        ds_store_b32 v6, v159 offset:14064
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_add_u32 s45, s45, 1
        // an odd chunk: buffer 1, the next one unless it was the last
        s_add_u32 s46, s45, 1
        s_cmp_lt_u32 s46, s44
        s_cbranch_scc0 .Llast
        global_load_b128 v[128:131], v8, s[6:7]
        global_load_b128 v[132:135], v9, s[6:7]
        global_load_b128 v[136:139], v10, s[6:7]
        global_load_b128 v[140:143], v11, s[6:7]
        global_load_b128 v[144:147], v12, s[8:9]
        global_load_b128 v[148:151], v13, s[8:9]
        global_load_b128 v[152:155], v14, s[8:9]
        global_load_b128 v[156:159], v15, s[8:9]
        v_add_nc_u32 v8, 64, v8
        v_add_nc_u32 v9, 64, v9
        v_add_nc_u32 v10, 64, v10
        v_add_nc_u32 v11, 64, v11
        v_add_nc_u32 v12, 64, v12
        v_add_nc_u32 v13, 64, v13
        v_add_nc_u32 v14, 64, v14
        v_add_nc_u32 v15, 64, v15
        ds_load_b128 v[32:35], v3 offset:8704
        ds_load_b128 v[36:39], v3 offset:8832
        ds_load_b128 v[40:43], v4 offset:13056
        ds_load_b128 v[44:47], v4 offset:13184
        ds_load_b128 v[48:51], v3 offset:8976
        ds_load_b128 v[52:55], v3 offset:9104
        ds_load_b128 v[56:59], v4 offset:13328
        ds_load_b128 v[60:63], v4 offset:13456
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:9248
        ds_load_b128 v[36:39], v3 offset:9376
        ds_load_b128 v[40:43], v4 offset:13600
        ds_load_b128 v[44:47], v4 offset:13728
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:9520
        ds_load_b128 v[52:55], v3 offset:9648
        ds_load_b128 v[56:59], v4 offset:13872
        ds_load_b128 v[60:63], v4 offset:14000
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:9792
        ds_load_b128 v[36:39], v3 offset:9920
        ds_load_b128 v[40:43], v4 offset:14144
        ds_load_b128 v[44:47], v4 offset:14272
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:10064
        ds_load_b128 v[52:55], v3 offset:10192
        ds_load_b128 v[56:59], v4 offset:14416
        ds_load_b128 v[60:63], v4 offset:14544
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:10336
        ds_load_b128 v[36:39], v3 offset:10464
        ds_load_b128 v[40:43], v4 offset:14688
        ds_load_b128 v[44:47], v4 offset:14816
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:10608
        ds_load_b128 v[52:55], v3 offset:10736
        ds_load_b128 v[56:59], v4 offset:14960
        ds_load_b128 v[60:63], v4 offset:15088
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:10880
        ds_load_b128 v[36:39], v3 offset:11008
        ds_load_b128 v[40:43], v4 offset:15232
        ds_load_b128 v[44:47], v4 offset:15360
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:11152
        ds_load_b128 v[52:55], v3 offset:11280
        ds_load_b128 v[56:59], v4 offset:15504
        ds_load_b128 v[60:63], v4 offset:15632
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:11424
        ds_load_b128 v[36:39], v3 offset:11552
        ds_load_b128 v[40:43], v4 offset:15776
        ds_load_b128 v[44:47], v4 offset:15904
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:11696
        ds_load_b128 v[52:55], v3 offset:11824
        ds_load_b128 v[56:59], v4 offset:16048
        ds_load_b128 v[60:63], v4 offset:16176
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:11968
        ds_load_b128 v[36:39], v3 offset:12096
        ds_load_b128 v[40:43], v4 offset:16320
        ds_load_b128 v[44:47], v4 offset:16448
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:12240
        ds_load_b128 v[52:55], v3 offset:12368
        ds_load_b128 v[56:59], v4 offset:16592
        ds_load_b128 v[60:63], v4 offset:16720
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:12512
        ds_load_b128 v[36:39], v3 offset:12640
        ds_load_b128 v[40:43], v4 offset:16864
        ds_load_b128 v[44:47], v4 offset:16992
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:12784
        ds_load_b128 v[52:55], v3 offset:12912
        ds_load_b128 v[56:59], v4 offset:17136
        ds_load_b128 v[60:63], v4 offset:17264
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        s_wait_dscnt 0x0
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        s_wait_loadcnt 0x0
        ds_store_b32 v5, v128 offset:0
        ds_store_b32 v5, v129 offset:272
        ds_store_b32 v5, v130 offset:544
        ds_store_b32 v5, v131 offset:816
        ds_store_b32 v5, v132 offset:64
        ds_store_b32 v5, v133 offset:336
        ds_store_b32 v5, v134 offset:608
        ds_store_b32 v5, v135 offset:880
        ds_store_b32 v5, v136 offset:128
        ds_store_b32 v5, v137 offset:400
        ds_store_b32 v5, v138 offset:672
        ds_store_b32 v5, v139 offset:944
        ds_store_b32 v5, v140 offset:192
        ds_store_b32 v5, v141 offset:464
        ds_store_b32 v5, v142 offset:736
        ds_store_b32 v5, v143 offset:1008
        ds_store_b32 v6, v144 offset:4352
        ds_store_b32 v6, v145 offset:4624
        ds_store_b32 v6, v146 offset:4896
        ds_store_b32 v6, v147 offset:5168
        ds_store_b32 v6, v148 offset:4416
        ds_store_b32 v6, v149 offset:4688
        ds_store_b32 v6, v150 offset:4960
        ds_store_b32 v6, v151 offset:5232
        ds_store_b32 v6, v152 offset:4480
        ds_store_b32 v6, v153 offset:4752
        ds_store_b32 v6, v154 offset:5024
        ds_store_b32 v6, v155 offset:5296
        ds_store_b32 v6, v156 offset:4544
        ds_store_b32 v6, v157 offset:4816
        ds_store_b32 v6, v158 offset:5088
        ds_store_b32 v6, v159 offset:5360
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_add_u32 s45, s45, 1
        s_branch .Lpair
.Llast:
        ds_load_b128 v[32:35], v3 offset:8704
        ds_load_b128 v[36:39], v3 offset:8832
        ds_load_b128 v[40:43], v4 offset:13056
        ds_load_b128 v[44:47], v4 offset:13184
        ds_load_b128 v[48:51], v3 offset:8976
        ds_load_b128 v[52:55], v3 offset:9104
        ds_load_b128 v[56:59], v4 offset:13328
        ds_load_b128 v[60:63], v4 offset:13456
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:9248
        ds_load_b128 v[36:39], v3 offset:9376
        ds_load_b128 v[40:43], v4 offset:13600
        ds_load_b128 v[44:47], v4 offset:13728
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:9520
        ds_load_b128 v[52:55], v3 offset:9648
        ds_load_b128 v[56:59], v4 offset:13872
        ds_load_b128 v[60:63], v4 offset:14000
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:9792
        ds_load_b128 v[36:39], v3 offset:9920
        ds_load_b128 v[40:43], v4 offset:14144
        ds_load_b128 v[44:47], v4 offset:14272
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:10064
        ds_load_b128 v[52:55], v3 offset:10192
        ds_load_b128 v[56:59], v4 offset:14416
        ds_load_b128 v[60:63], v4 offset:14544
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:10336
        ds_load_b128 v[36:39], v3 offset:10464
        ds_load_b128 v[40:43], v4 offset:14688
        ds_load_b128 v[44:47], v4 offset:14816
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:10608
        ds_load_b128 v[52:55], v3 offset:10736
        ds_load_b128 v[56:59], v4 offset:14960
        ds_load_b128 v[60:63], v4 offset:15088
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:10880
        ds_load_b128 v[36:39], v3 offset:11008
        ds_load_b128 v[40:43], v4 offset:15232
        ds_load_b128 v[44:47], v4 offset:15360
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:11152
        ds_load_b128 v[52:55], v3 offset:11280
        ds_load_b128 v[56:59], v4 offset:15504
        ds_load_b128 v[60:63], v4 offset:15632
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:11424
        ds_load_b128 v[36:39], v3 offset:11552
        ds_load_b128 v[40:43], v4 offset:15776
        ds_load_b128 v[44:47], v4 offset:15904
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:11696
        ds_load_b128 v[52:55], v3 offset:11824
        ds_load_b128 v[56:59], v4 offset:16048
        ds_load_b128 v[60:63], v4 offset:16176
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:11968
        ds_load_b128 v[36:39], v3 offset:12096
        ds_load_b128 v[40:43], v4 offset:16320
        ds_load_b128 v[44:47], v4 offset:16448
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:12240
        ds_load_b128 v[52:55], v3 offset:12368
        ds_load_b128 v[56:59], v4 offset:16592
        ds_load_b128 v[60:63], v4 offset:16720
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        ds_load_b128 v[32:35], v3 offset:12512
        ds_load_b128 v[36:39], v3 offset:12640
        ds_load_b128 v[40:43], v4 offset:16864
        ds_load_b128 v[44:47], v4 offset:16992
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        ds_load_b128 v[48:51], v3 offset:12784
        ds_load_b128 v[52:55], v3 offset:12912
        ds_load_b128 v[56:59], v4 offset:17136
        ds_load_b128 v[60:63], v4 offset:17264
        s_wait_dscnt 0x4
        v_dual_fmac_f32 v64, v32, v40 :: v_dual_fmac_f32 v73, v33, v41
        v_dual_fmac_f32 v65, v32, v41 :: v_dual_fmac_f32 v72, v33, v40
        v_dual_fmac_f32 v66, v32, v42 :: v_dual_fmac_f32 v75, v33, v43
        v_dual_fmac_f32 v67, v32, v43 :: v_dual_fmac_f32 v74, v33, v42
        v_dual_fmac_f32 v68, v32, v44 :: v_dual_fmac_f32 v77, v33, v45
        v_dual_fmac_f32 v69, v32, v45 :: v_dual_fmac_f32 v76, v33, v44
        v_dual_fmac_f32 v70, v32, v46 :: v_dual_fmac_f32 v79, v33, v47
        v_dual_fmac_f32 v71, v32, v47 :: v_dual_fmac_f32 v78, v33, v46
        v_dual_fmac_f32 v80, v34, v40 :: v_dual_fmac_f32 v89, v35, v41
        v_dual_fmac_f32 v81, v34, v41 :: v_dual_fmac_f32 v88, v35, v40
        v_dual_fmac_f32 v82, v34, v42 :: v_dual_fmac_f32 v91, v35, v43
        v_dual_fmac_f32 v83, v34, v43 :: v_dual_fmac_f32 v90, v35, v42
        v_dual_fmac_f32 v84, v34, v44 :: v_dual_fmac_f32 v93, v35, v45
        v_dual_fmac_f32 v85, v34, v45 :: v_dual_fmac_f32 v92, v35, v44
        v_dual_fmac_f32 v86, v34, v46 :: v_dual_fmac_f32 v95, v35, v47
        v_dual_fmac_f32 v87, v34, v47 :: v_dual_fmac_f32 v94, v35, v46
        v_dual_fmac_f32 v96, v36, v40 :: v_dual_fmac_f32 v105, v37, v41
        v_dual_fmac_f32 v97, v36, v41 :: v_dual_fmac_f32 v104, v37, v40
        v_dual_fmac_f32 v98, v36, v42 :: v_dual_fmac_f32 v107, v37, v43
        v_dual_fmac_f32 v99, v36, v43 :: v_dual_fmac_f32 v106, v37, v42
        v_dual_fmac_f32 v100, v36, v44 :: v_dual_fmac_f32 v109, v37, v45
        v_dual_fmac_f32 v101, v36, v45 :: v_dual_fmac_f32 v108, v37, v44
        v_dual_fmac_f32 v102, v36, v46 :: v_dual_fmac_f32 v111, v37, v47
        v_dual_fmac_f32 v103, v36, v47 :: v_dual_fmac_f32 v110, v37, v46
        v_dual_fmac_f32 v112, v38, v40 :: v_dual_fmac_f32 v121, v39, v41
        v_dual_fmac_f32 v113, v38, v41 :: v_dual_fmac_f32 v120, v39, v40
        v_dual_fmac_f32 v114, v38, v42 :: v_dual_fmac_f32 v123, v39, v43
        v_dual_fmac_f32 v115, v38, v43 :: v_dual_fmac_f32 v122, v39, v42
        v_dual_fmac_f32 v116, v38, v44 :: v_dual_fmac_f32 v125, v39, v45
        v_dual_fmac_f32 v117, v38, v45 :: v_dual_fmac_f32 v124, v39, v44
        v_dual_fmac_f32 v118, v38, v46 :: v_dual_fmac_f32 v127, v39, v47
        v_dual_fmac_f32 v119, v38, v47 :: v_dual_fmac_f32 v126, v39, v46
        s_wait_dscnt 0x0
        v_dual_fmac_f32 v64, v48, v56 :: v_dual_fmac_f32 v73, v49, v57
        v_dual_fmac_f32 v65, v48, v57 :: v_dual_fmac_f32 v72, v49, v56
        v_dual_fmac_f32 v66, v48, v58 :: v_dual_fmac_f32 v75, v49, v59
        v_dual_fmac_f32 v67, v48, v59 :: v_dual_fmac_f32 v74, v49, v58
        v_dual_fmac_f32 v68, v48, v60 :: v_dual_fmac_f32 v77, v49, v61
        v_dual_fmac_f32 v69, v48, v61 :: v_dual_fmac_f32 v76, v49, v60
        v_dual_fmac_f32 v70, v48, v62 :: v_dual_fmac_f32 v79, v49, v63
        v_dual_fmac_f32 v71, v48, v63 :: v_dual_fmac_f32 v78, v49, v62
        v_dual_fmac_f32 v80, v50, v56 :: v_dual_fmac_f32 v89, v51, v57
        v_dual_fmac_f32 v81, v50, v57 :: v_dual_fmac_f32 v88, v51, v56
        v_dual_fmac_f32 v82, v50, v58 :: v_dual_fmac_f32 v91, v51, v59
        v_dual_fmac_f32 v83, v50, v59 :: v_dual_fmac_f32 v90, v51, v58
        v_dual_fmac_f32 v84, v50, v60 :: v_dual_fmac_f32 v93, v51, v61
        v_dual_fmac_f32 v85, v50, v61 :: v_dual_fmac_f32 v92, v51, v60
        v_dual_fmac_f32 v86, v50, v62 :: v_dual_fmac_f32 v95, v51, v63
        v_dual_fmac_f32 v87, v50, v63 :: v_dual_fmac_f32 v94, v51, v62
        v_dual_fmac_f32 v96, v52, v56 :: v_dual_fmac_f32 v105, v53, v57
        v_dual_fmac_f32 v97, v52, v57 :: v_dual_fmac_f32 v104, v53, v56
        v_dual_fmac_f32 v98, v52, v58 :: v_dual_fmac_f32 v107, v53, v59
        v_dual_fmac_f32 v99, v52, v59 :: v_dual_fmac_f32 v106, v53, v58
        v_dual_fmac_f32 v100, v52, v60 :: v_dual_fmac_f32 v109, v53, v61
        v_dual_fmac_f32 v101, v52, v61 :: v_dual_fmac_f32 v108, v53, v60
        v_dual_fmac_f32 v102, v52, v62 :: v_dual_fmac_f32 v111, v53, v63
        v_dual_fmac_f32 v103, v52, v63 :: v_dual_fmac_f32 v110, v53, v62
        v_dual_fmac_f32 v112, v54, v56 :: v_dual_fmac_f32 v121, v55, v57
        v_dual_fmac_f32 v113, v54, v57 :: v_dual_fmac_f32 v120, v55, v56
        v_dual_fmac_f32 v114, v54, v58 :: v_dual_fmac_f32 v123, v55, v59
        v_dual_fmac_f32 v115, v54, v59 :: v_dual_fmac_f32 v122, v55, v58
        v_dual_fmac_f32 v116, v54, v60 :: v_dual_fmac_f32 v125, v55, v61
        v_dual_fmac_f32 v117, v54, v61 :: v_dual_fmac_f32 v124, v55, v60
        v_dual_fmac_f32 v118, v54, v62 :: v_dual_fmac_f32 v127, v55, v63
        v_dual_fmac_f32 v119, v54, v63 :: v_dual_fmac_f32 v126, v55, v62
        // the epilogue: v1 = t0 + 4 tx, v2 = o0 + 4 ty; the bias of the lane's outputs
        v_lshlrev_b32 v24, 2, v2
        v_add_nc_u32 v25, 128, v24
        global_load_b128 v[16:19], v24, s[10:11]
        global_load_b128 v[20:23], v25, s[10:11]
        s_wait_loadcnt 0x0
        s_cmp_lg_u64 s[12:13], 0
        s_cbranch_scc1 .Lresidual
        s_cmp_lg_u32 s51, 0
        s_cbranch_scc1 .Lgelu_tokens
        // token 0: t = t0 + 4 tx + 0
        v_add_nc_u32 v7, 0, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_plain_0
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v64, v16
        v_add_f32 v41, v65, v17
        v_add_f32 v42, v66, v18
        v_add_f32 v43, v67, v19
        v_add_f32 v44, v68, v20
        v_add_f32 v45, v69, v21
        v_add_f32 v46, v70, v22
        v_add_f32 v47, v71, v23
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_plain_0:
        s_mov_b32 exec_lo, s31
        // token 1: t = t0 + 4 tx + 1
        v_add_nc_u32 v7, 1, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_plain_1
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v72, v16
        v_add_f32 v41, v73, v17
        v_add_f32 v42, v74, v18
        v_add_f32 v43, v75, v19
        v_add_f32 v44, v76, v20
        v_add_f32 v45, v77, v21
        v_add_f32 v46, v78, v22
        v_add_f32 v47, v79, v23
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_plain_1:
        s_mov_b32 exec_lo, s31
        // token 2: t = t0 + 4 tx + 2
        v_add_nc_u32 v7, 2, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_plain_2
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v80, v16
        v_add_f32 v41, v81, v17
        v_add_f32 v42, v82, v18
        v_add_f32 v43, v83, v19
        v_add_f32 v44, v84, v20
        v_add_f32 v45, v85, v21
        v_add_f32 v46, v86, v22
        v_add_f32 v47, v87, v23
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_plain_2:
        s_mov_b32 exec_lo, s31
        // token 3: t = t0 + 4 tx + 3
        v_add_nc_u32 v7, 3, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_plain_3
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v88, v16
        v_add_f32 v41, v89, v17
        v_add_f32 v42, v90, v18
        v_add_f32 v43, v91, v19
        v_add_f32 v44, v92, v20
        v_add_f32 v45, v93, v21
        v_add_f32 v46, v94, v22
        v_add_f32 v47, v95, v23
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_plain_3:
        s_mov_b32 exec_lo, s31
        // token 4: t = t0 + 4 tx + 32
        v_add_nc_u32 v7, 32, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_plain_4
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v96, v16
        v_add_f32 v41, v97, v17
        v_add_f32 v42, v98, v18
        v_add_f32 v43, v99, v19
        v_add_f32 v44, v100, v20
        v_add_f32 v45, v101, v21
        v_add_f32 v46, v102, v22
        v_add_f32 v47, v103, v23
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_plain_4:
        s_mov_b32 exec_lo, s31
        // token 5: t = t0 + 4 tx + 33
        v_add_nc_u32 v7, 33, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_plain_5
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v104, v16
        v_add_f32 v41, v105, v17
        v_add_f32 v42, v106, v18
        v_add_f32 v43, v107, v19
        v_add_f32 v44, v108, v20
        v_add_f32 v45, v109, v21
        v_add_f32 v46, v110, v22
        v_add_f32 v47, v111, v23
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_plain_5:
        s_mov_b32 exec_lo, s31
        // token 6: t = t0 + 4 tx + 34
        v_add_nc_u32 v7, 34, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_plain_6
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v112, v16
        v_add_f32 v41, v113, v17
        v_add_f32 v42, v114, v18
        v_add_f32 v43, v115, v19
        v_add_f32 v44, v116, v20
        v_add_f32 v45, v117, v21
        v_add_f32 v46, v118, v22
        v_add_f32 v47, v119, v23
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_plain_6:
        s_mov_b32 exec_lo, s31
        // token 7: t = t0 + 4 tx + 35
        v_add_nc_u32 v7, 35, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_plain_7
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v120, v16
        v_add_f32 v41, v121, v17
        v_add_f32 v42, v122, v18
        v_add_f32 v43, v123, v19
        v_add_f32 v44, v124, v20
        v_add_f32 v45, v125, v21
        v_add_f32 v46, v126, v22
        v_add_f32 v47, v127, v23
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_plain_7:
        s_mov_b32 exec_lo, s31
        s_endpgm
.Lresidual:
        // token 0: t = t0 + 4 tx + 0
        v_add_nc_u32 v7, 0, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_residual_0
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        global_load_b128 v[32:35], v24, s[12:13]
        global_load_b128 v[36:39], v25, s[12:13]
        v_add_f32 v40, v64, v16
        v_add_f32 v41, v65, v17
        v_add_f32 v42, v66, v18
        v_add_f32 v43, v67, v19
        v_add_f32 v44, v68, v20
        v_add_f32 v45, v69, v21
        v_add_f32 v46, v70, v22
        v_add_f32 v47, v71, v23
        s_wait_loadcnt 0x0
        v_add_f32 v40, v40, v32
        v_add_f32 v41, v41, v33
        v_add_f32 v42, v42, v34
        v_add_f32 v43, v43, v35
        v_add_f32 v44, v44, v36
        v_add_f32 v45, v45, v37
        v_add_f32 v46, v46, v38
        v_add_f32 v47, v47, v39
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_residual_0:
        s_mov_b32 exec_lo, s31
        // token 1: t = t0 + 4 tx + 1
        v_add_nc_u32 v7, 1, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_residual_1
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        global_load_b128 v[32:35], v24, s[12:13]
        global_load_b128 v[36:39], v25, s[12:13]
        v_add_f32 v40, v72, v16
        v_add_f32 v41, v73, v17
        v_add_f32 v42, v74, v18
        v_add_f32 v43, v75, v19
        v_add_f32 v44, v76, v20
        v_add_f32 v45, v77, v21
        v_add_f32 v46, v78, v22
        v_add_f32 v47, v79, v23
        s_wait_loadcnt 0x0
        v_add_f32 v40, v40, v32
        v_add_f32 v41, v41, v33
        v_add_f32 v42, v42, v34
        v_add_f32 v43, v43, v35
        v_add_f32 v44, v44, v36
        v_add_f32 v45, v45, v37
        v_add_f32 v46, v46, v38
        v_add_f32 v47, v47, v39
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_residual_1:
        s_mov_b32 exec_lo, s31
        // token 2: t = t0 + 4 tx + 2
        v_add_nc_u32 v7, 2, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_residual_2
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        global_load_b128 v[32:35], v24, s[12:13]
        global_load_b128 v[36:39], v25, s[12:13]
        v_add_f32 v40, v80, v16
        v_add_f32 v41, v81, v17
        v_add_f32 v42, v82, v18
        v_add_f32 v43, v83, v19
        v_add_f32 v44, v84, v20
        v_add_f32 v45, v85, v21
        v_add_f32 v46, v86, v22
        v_add_f32 v47, v87, v23
        s_wait_loadcnt 0x0
        v_add_f32 v40, v40, v32
        v_add_f32 v41, v41, v33
        v_add_f32 v42, v42, v34
        v_add_f32 v43, v43, v35
        v_add_f32 v44, v44, v36
        v_add_f32 v45, v45, v37
        v_add_f32 v46, v46, v38
        v_add_f32 v47, v47, v39
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_residual_2:
        s_mov_b32 exec_lo, s31
        // token 3: t = t0 + 4 tx + 3
        v_add_nc_u32 v7, 3, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_residual_3
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        global_load_b128 v[32:35], v24, s[12:13]
        global_load_b128 v[36:39], v25, s[12:13]
        v_add_f32 v40, v88, v16
        v_add_f32 v41, v89, v17
        v_add_f32 v42, v90, v18
        v_add_f32 v43, v91, v19
        v_add_f32 v44, v92, v20
        v_add_f32 v45, v93, v21
        v_add_f32 v46, v94, v22
        v_add_f32 v47, v95, v23
        s_wait_loadcnt 0x0
        v_add_f32 v40, v40, v32
        v_add_f32 v41, v41, v33
        v_add_f32 v42, v42, v34
        v_add_f32 v43, v43, v35
        v_add_f32 v44, v44, v36
        v_add_f32 v45, v45, v37
        v_add_f32 v46, v46, v38
        v_add_f32 v47, v47, v39
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_residual_3:
        s_mov_b32 exec_lo, s31
        // token 4: t = t0 + 4 tx + 32
        v_add_nc_u32 v7, 32, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_residual_4
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        global_load_b128 v[32:35], v24, s[12:13]
        global_load_b128 v[36:39], v25, s[12:13]
        v_add_f32 v40, v96, v16
        v_add_f32 v41, v97, v17
        v_add_f32 v42, v98, v18
        v_add_f32 v43, v99, v19
        v_add_f32 v44, v100, v20
        v_add_f32 v45, v101, v21
        v_add_f32 v46, v102, v22
        v_add_f32 v47, v103, v23
        s_wait_loadcnt 0x0
        v_add_f32 v40, v40, v32
        v_add_f32 v41, v41, v33
        v_add_f32 v42, v42, v34
        v_add_f32 v43, v43, v35
        v_add_f32 v44, v44, v36
        v_add_f32 v45, v45, v37
        v_add_f32 v46, v46, v38
        v_add_f32 v47, v47, v39
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_residual_4:
        s_mov_b32 exec_lo, s31
        // token 5: t = t0 + 4 tx + 33
        v_add_nc_u32 v7, 33, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_residual_5
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        global_load_b128 v[32:35], v24, s[12:13]
        global_load_b128 v[36:39], v25, s[12:13]
        v_add_f32 v40, v104, v16
        v_add_f32 v41, v105, v17
        v_add_f32 v42, v106, v18
        v_add_f32 v43, v107, v19
        v_add_f32 v44, v108, v20
        v_add_f32 v45, v109, v21
        v_add_f32 v46, v110, v22
        v_add_f32 v47, v111, v23
        s_wait_loadcnt 0x0
        v_add_f32 v40, v40, v32
        v_add_f32 v41, v41, v33
        v_add_f32 v42, v42, v34
        v_add_f32 v43, v43, v35
        v_add_f32 v44, v44, v36
        v_add_f32 v45, v45, v37
        v_add_f32 v46, v46, v38
        v_add_f32 v47, v47, v39
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_residual_5:
        s_mov_b32 exec_lo, s31
        // token 6: t = t0 + 4 tx + 34
        v_add_nc_u32 v7, 34, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_residual_6
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        global_load_b128 v[32:35], v24, s[12:13]
        global_load_b128 v[36:39], v25, s[12:13]
        v_add_f32 v40, v112, v16
        v_add_f32 v41, v113, v17
        v_add_f32 v42, v114, v18
        v_add_f32 v43, v115, v19
        v_add_f32 v44, v116, v20
        v_add_f32 v45, v117, v21
        v_add_f32 v46, v118, v22
        v_add_f32 v47, v119, v23
        s_wait_loadcnt 0x0
        v_add_f32 v40, v40, v32
        v_add_f32 v41, v41, v33
        v_add_f32 v42, v42, v34
        v_add_f32 v43, v43, v35
        v_add_f32 v44, v44, v36
        v_add_f32 v45, v45, v37
        v_add_f32 v46, v46, v38
        v_add_f32 v47, v47, v39
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_residual_6:
        s_mov_b32 exec_lo, s31
        // token 7: t = t0 + 4 tx + 35
        v_add_nc_u32 v7, 35, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_residual_7
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        global_load_b128 v[32:35], v24, s[12:13]
        global_load_b128 v[36:39], v25, s[12:13]
        v_add_f32 v40, v120, v16
        v_add_f32 v41, v121, v17
        v_add_f32 v42, v122, v18
        v_add_f32 v43, v123, v19
        v_add_f32 v44, v124, v20
        v_add_f32 v45, v125, v21
        v_add_f32 v46, v126, v22
        v_add_f32 v47, v127, v23
        s_wait_loadcnt 0x0
        v_add_f32 v40, v40, v32
        v_add_f32 v41, v41, v33
        v_add_f32 v42, v42, v34
        v_add_f32 v43, v43, v35
        v_add_f32 v44, v44, v36
        v_add_f32 v45, v45, v37
        v_add_f32 v46, v46, v38
        v_add_f32 v47, v47, v39
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_residual_7:
        s_mov_b32 exec_lo, s31
        s_endpgm
.Lgelu_tokens:
        // token 0: t = t0 + 4 tx + 0
        v_add_nc_u32 v7, 0, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_gelu_0
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v64, v16
        v_add_f32 v41, v65, v17
        v_add_f32 v42, v66, v18
        v_add_f32 v43, v67, v19
        v_add_f32 v44, v68, v20
        v_add_f32 v45, v69, v21
        v_add_f32 v46, v70, v22
        v_add_f32 v47, v71, v23
        s_call_b64 s[48:49], .Lgelu
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_gelu_0:
        s_mov_b32 exec_lo, s31
        // token 1: t = t0 + 4 tx + 1
        v_add_nc_u32 v7, 1, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_gelu_1
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v72, v16
        v_add_f32 v41, v73, v17
        v_add_f32 v42, v74, v18
        v_add_f32 v43, v75, v19
        v_add_f32 v44, v76, v20
        v_add_f32 v45, v77, v21
        v_add_f32 v46, v78, v22
        v_add_f32 v47, v79, v23
        s_call_b64 s[48:49], .Lgelu
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_gelu_1:
        s_mov_b32 exec_lo, s31
        // token 2: t = t0 + 4 tx + 2
        v_add_nc_u32 v7, 2, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_gelu_2
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v80, v16
        v_add_f32 v41, v81, v17
        v_add_f32 v42, v82, v18
        v_add_f32 v43, v83, v19
        v_add_f32 v44, v84, v20
        v_add_f32 v45, v85, v21
        v_add_f32 v46, v86, v22
        v_add_f32 v47, v87, v23
        s_call_b64 s[48:49], .Lgelu
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_gelu_2:
        s_mov_b32 exec_lo, s31
        // token 3: t = t0 + 4 tx + 3
        v_add_nc_u32 v7, 3, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_gelu_3
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v88, v16
        v_add_f32 v41, v89, v17
        v_add_f32 v42, v90, v18
        v_add_f32 v43, v91, v19
        v_add_f32 v44, v92, v20
        v_add_f32 v45, v93, v21
        v_add_f32 v46, v94, v22
        v_add_f32 v47, v95, v23
        s_call_b64 s[48:49], .Lgelu
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_gelu_3:
        s_mov_b32 exec_lo, s31
        // token 4: t = t0 + 4 tx + 32
        v_add_nc_u32 v7, 32, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_gelu_4
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v96, v16
        v_add_f32 v41, v97, v17
        v_add_f32 v42, v98, v18
        v_add_f32 v43, v99, v19
        v_add_f32 v44, v100, v20
        v_add_f32 v45, v101, v21
        v_add_f32 v46, v102, v22
        v_add_f32 v47, v103, v23
        s_call_b64 s[48:49], .Lgelu
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_gelu_4:
        s_mov_b32 exec_lo, s31
        // token 5: t = t0 + 4 tx + 33
        v_add_nc_u32 v7, 33, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_gelu_5
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v104, v16
        v_add_f32 v41, v105, v17
        v_add_f32 v42, v106, v18
        v_add_f32 v43, v107, v19
        v_add_f32 v44, v108, v20
        v_add_f32 v45, v109, v21
        v_add_f32 v46, v110, v22
        v_add_f32 v47, v111, v23
        s_call_b64 s[48:49], .Lgelu
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_gelu_5:
        s_mov_b32 exec_lo, s31
        // token 6: t = t0 + 4 tx + 34
        v_add_nc_u32 v7, 34, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_gelu_6
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v112, v16
        v_add_f32 v41, v113, v17
        v_add_f32 v42, v114, v18
        v_add_f32 v43, v115, v19
        v_add_f32 v44, v116, v20
        v_add_f32 v45, v117, v21
        v_add_f32 v46, v118, v22
        v_add_f32 v47, v119, v23
        s_call_b64 s[48:49], .Lgelu
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_gelu_6:
        s_mov_b32 exec_lo, s31
        // token 7: t = t0 + 4 tx + 35
        v_add_nc_u32 v7, 35, v1
        v_cmp_gt_u32 vcc_lo, s36, v7
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lskip_gelu_7
        v_mul_lo_u32 v24, v7, s47
        v_add_nc_u32 v24, v24, v2
        v_lshlrev_b32 v24, 2, v24
        v_add_nc_u32 v25, 128, v24
        v_add_f32 v40, v120, v16
        v_add_f32 v41, v121, v17
        v_add_f32 v42, v122, v18
        v_add_f32 v43, v123, v19
        v_add_f32 v44, v124, v20
        v_add_f32 v45, v125, v21
        v_add_f32 v46, v126, v22
        v_add_f32 v47, v127, v23
        s_call_b64 s[48:49], .Lgelu
        global_store_b128 v24, v[40:43], s[4:5]
        global_store_b128 v25, v[44:47], s[4:5]
.Lskip_gelu_7:
        s_mov_b32 exec_lo, s31
        s_endpgm
.Lgelu:
        v_mul_f32 v38, v40, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v38, v38
        v_and_b32 v32, 0x80000000, v38
        v_and_b32 v33, 0x7fffffff, v38
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v34, v33, v33
        v_mul_f32 v34, 2.0, v34
        v_add_f32 v34, -1.0, v34
        v_mov_b32 v35, 0xaf6050a4
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x318e34b9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb3a14f68, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x35a4326c, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb7931cc9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x39641552, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbb15c816, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3ca2a1b4, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbe0fe8b1, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3f7728f6, v35
        v_mul_f32 v35, v33, v35
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v34, 0x3f2f57ac, v33
        v_add_f32 v34, 0xbfd7abd6, v34
        v_mov_b32 v36, 0x3964b69f
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x37747a27, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbad4cbbe, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3acf644c, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b5a7ffc, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc13dc7b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bf0d391, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bd4b623, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbce90c2b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3d38c34d, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbd388367, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3cfaac72, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc643668, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b7e27e8, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3f7fdf03, v36
        v_mov_b32 v37, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v36
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v35, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v36, v36, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v38, v36, v38, s52
        v_add_f32 v38, v38, 1.0
        v_mul_f32 v38, v38, v40
        v_mul_f32 v40, v38, 0.5
        v_mul_f32 v38, v41, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v38, v38
        v_and_b32 v32, 0x80000000, v38
        v_and_b32 v33, 0x7fffffff, v38
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v34, v33, v33
        v_mul_f32 v34, 2.0, v34
        v_add_f32 v34, -1.0, v34
        v_mov_b32 v35, 0xaf6050a4
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x318e34b9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb3a14f68, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x35a4326c, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb7931cc9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x39641552, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbb15c816, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3ca2a1b4, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbe0fe8b1, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3f7728f6, v35
        v_mul_f32 v35, v33, v35
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v34, 0x3f2f57ac, v33
        v_add_f32 v34, 0xbfd7abd6, v34
        v_mov_b32 v36, 0x3964b69f
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x37747a27, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbad4cbbe, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3acf644c, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b5a7ffc, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc13dc7b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bf0d391, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bd4b623, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbce90c2b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3d38c34d, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbd388367, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3cfaac72, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc643668, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b7e27e8, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3f7fdf03, v36
        v_mov_b32 v37, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v36
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v35, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v36, v36, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v38, v36, v38, s52
        v_add_f32 v38, v38, 1.0
        v_mul_f32 v38, v38, v41
        v_mul_f32 v41, v38, 0.5
        v_mul_f32 v38, v42, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v38, v38
        v_and_b32 v32, 0x80000000, v38
        v_and_b32 v33, 0x7fffffff, v38
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v34, v33, v33
        v_mul_f32 v34, 2.0, v34
        v_add_f32 v34, -1.0, v34
        v_mov_b32 v35, 0xaf6050a4
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x318e34b9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb3a14f68, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x35a4326c, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb7931cc9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x39641552, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbb15c816, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3ca2a1b4, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbe0fe8b1, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3f7728f6, v35
        v_mul_f32 v35, v33, v35
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v34, 0x3f2f57ac, v33
        v_add_f32 v34, 0xbfd7abd6, v34
        v_mov_b32 v36, 0x3964b69f
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x37747a27, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbad4cbbe, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3acf644c, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b5a7ffc, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc13dc7b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bf0d391, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bd4b623, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbce90c2b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3d38c34d, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbd388367, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3cfaac72, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc643668, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b7e27e8, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3f7fdf03, v36
        v_mov_b32 v37, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v36
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v35, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v36, v36, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v38, v36, v38, s52
        v_add_f32 v38, v38, 1.0
        v_mul_f32 v38, v38, v42
        v_mul_f32 v42, v38, 0.5
        v_mul_f32 v38, v43, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v38, v38
        v_and_b32 v32, 0x80000000, v38
        v_and_b32 v33, 0x7fffffff, v38
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v34, v33, v33
        v_mul_f32 v34, 2.0, v34
        v_add_f32 v34, -1.0, v34
        v_mov_b32 v35, 0xaf6050a4
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x318e34b9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb3a14f68, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x35a4326c, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb7931cc9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x39641552, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbb15c816, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3ca2a1b4, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbe0fe8b1, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3f7728f6, v35
        v_mul_f32 v35, v33, v35
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v34, 0x3f2f57ac, v33
        v_add_f32 v34, 0xbfd7abd6, v34
        v_mov_b32 v36, 0x3964b69f
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x37747a27, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbad4cbbe, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3acf644c, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b5a7ffc, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc13dc7b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bf0d391, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bd4b623, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbce90c2b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3d38c34d, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbd388367, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3cfaac72, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc643668, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b7e27e8, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3f7fdf03, v36
        v_mov_b32 v37, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v36
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v35, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v36, v36, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v38, v36, v38, s52
        v_add_f32 v38, v38, 1.0
        v_mul_f32 v38, v38, v43
        v_mul_f32 v43, v38, 0.5
        v_mul_f32 v38, v44, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v38, v38
        v_and_b32 v32, 0x80000000, v38
        v_and_b32 v33, 0x7fffffff, v38
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v34, v33, v33
        v_mul_f32 v34, 2.0, v34
        v_add_f32 v34, -1.0, v34
        v_mov_b32 v35, 0xaf6050a4
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x318e34b9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb3a14f68, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x35a4326c, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb7931cc9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x39641552, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbb15c816, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3ca2a1b4, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbe0fe8b1, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3f7728f6, v35
        v_mul_f32 v35, v33, v35
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v34, 0x3f2f57ac, v33
        v_add_f32 v34, 0xbfd7abd6, v34
        v_mov_b32 v36, 0x3964b69f
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x37747a27, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbad4cbbe, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3acf644c, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b5a7ffc, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc13dc7b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bf0d391, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bd4b623, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbce90c2b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3d38c34d, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbd388367, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3cfaac72, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc643668, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b7e27e8, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3f7fdf03, v36
        v_mov_b32 v37, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v36
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v35, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v36, v36, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v38, v36, v38, s52
        v_add_f32 v38, v38, 1.0
        v_mul_f32 v38, v38, v44
        v_mul_f32 v44, v38, 0.5
        v_mul_f32 v38, v45, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v38, v38
        v_and_b32 v32, 0x80000000, v38
        v_and_b32 v33, 0x7fffffff, v38
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v34, v33, v33
        v_mul_f32 v34, 2.0, v34
        v_add_f32 v34, -1.0, v34
        v_mov_b32 v35, 0xaf6050a4
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x318e34b9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb3a14f68, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x35a4326c, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb7931cc9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x39641552, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbb15c816, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3ca2a1b4, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbe0fe8b1, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3f7728f6, v35
        v_mul_f32 v35, v33, v35
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v34, 0x3f2f57ac, v33
        v_add_f32 v34, 0xbfd7abd6, v34
        v_mov_b32 v36, 0x3964b69f
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x37747a27, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbad4cbbe, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3acf644c, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b5a7ffc, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc13dc7b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bf0d391, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bd4b623, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbce90c2b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3d38c34d, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbd388367, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3cfaac72, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc643668, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b7e27e8, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3f7fdf03, v36
        v_mov_b32 v37, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v36
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v35, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v36, v36, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v38, v36, v38, s52
        v_add_f32 v38, v38, 1.0
        v_mul_f32 v38, v38, v45
        v_mul_f32 v45, v38, 0.5
        v_mul_f32 v38, v46, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v38, v38
        v_and_b32 v32, 0x80000000, v38
        v_and_b32 v33, 0x7fffffff, v38
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v34, v33, v33
        v_mul_f32 v34, 2.0, v34
        v_add_f32 v34, -1.0, v34
        v_mov_b32 v35, 0xaf6050a4
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x318e34b9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb3a14f68, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x35a4326c, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb7931cc9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x39641552, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbb15c816, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3ca2a1b4, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbe0fe8b1, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3f7728f6, v35
        v_mul_f32 v35, v33, v35
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v34, 0x3f2f57ac, v33
        v_add_f32 v34, 0xbfd7abd6, v34
        v_mov_b32 v36, 0x3964b69f
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x37747a27, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbad4cbbe, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3acf644c, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b5a7ffc, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc13dc7b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bf0d391, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bd4b623, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbce90c2b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3d38c34d, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbd388367, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3cfaac72, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc643668, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b7e27e8, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3f7fdf03, v36
        v_mov_b32 v37, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v36
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v35, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v36, v36, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v38, v36, v38, s52
        v_add_f32 v38, v38, 1.0
        v_mul_f32 v38, v38, v46
        v_mul_f32 v46, v38, 0.5
        v_mul_f32 v38, v47, 0x3f3504f3
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s52, v38, v38
        v_and_b32 v32, 0x80000000, v38
        v_and_b32 v33, 0x7fffffff, v38
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v34, v33, v33
        v_mul_f32 v34, 2.0, v34
        v_add_f32 v34, -1.0, v34
        v_mov_b32 v35, 0xaf6050a4
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x318e34b9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb3a14f68, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x35a4326c, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xb7931cc9, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x39641552, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbb15c816, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3ca2a1b4, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0xbe0fe8b1, v35
        v_mul_f32 v35, v35, v34
        v_add_f32 v35, 0x3f7728f6, v35
        v_mul_f32 v35, v33, v35
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v34, 0x3f2f57ac, v33
        v_add_f32 v34, 0xbfd7abd6, v34
        v_mov_b32 v36, 0x3964b69f
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x37747a27, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbad4cbbe, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3acf644c, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b5a7ffc, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc13dc7b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bf0d391, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3bd4b623, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbce90c2b, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3d38c34d, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbd388367, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3cfaac72, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0xbc643668, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3b7e27e8, v36
        v_mul_f32 v36, v36, v34
        v_add_f32 v36, 0x3f7fdf03, v36
        v_mov_b32 v37, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v36
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v35, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v36, v36, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v38, v36, v38, s52
        v_add_f32 v38, v38, 1.0
        v_mul_f32 v38, v38, v47
        v_mul_f32 v47, v38, 0.5
        s_setpc_b64 s[48:49]
