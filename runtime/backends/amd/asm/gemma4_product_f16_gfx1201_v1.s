// =============================================================================
// File: gemma4_product_f16_gfx1201_v1.s
// Description: Project-owned gfx1201 exact F16 product of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane an output row of half-precision weights, four tokens a workgroup, sixteen accumulators a token summing the columns congruent to their lane modulo 16 in ascending order as a separate multiply and add, then the fixed tree (l + 8, l + 4, then 0 + 2 and 1 + 3, then the two): the CPU oracle's dense product bit for bit, denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_product_f16_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x30
        s_wait_kmcnt 0x0
        // the workgroup's token tile (low bits) and row tile
        s_lshl_b32 s28, 1, s18
        s_sub_u32 s28, s28, 1
        s_and_b32 s20, ttmp9, s28
        s_lshl_b32 s20, s20, 2
        s_lshr_b32 s21, ttmp9, s18
        s_cmp_ge_u32 s20, s16
        s_cbranch_scc1 .Lp_end
        // each token of the tile, the last token where the tile runs past it
        s_sub_u32 s29, s16, 1
        s_add_u32 s24, s20, 0
        s_min_u32 s24, s24, s29
        s_add_u32 s25, s20, 1
        s_min_u32 s25, s25, s29
        s_add_u32 s26, s20, 2
        s_min_u32 s26, s26, s29
        s_add_u32 s27, s20, 3
        s_min_u32 s27, s27, s29
        // v1: this lane's output row
        s_lshl_b32 s28, s21, 6
        v_add_nc_u32 v1, s28, v0
        v_cmp_gt_u32 vcc_lo, s14, v1
        s_and_saveexec_b32 s19, vcc_lo
        s_cbranch_execz .Lp_end
        // v2: the row's byte offset, 2K a row
        s_lshr_b32 s22, s15, 4
        s_lshl_b32 s28, s15, 1
        v_mul_u32_u24 v2, s28, v1
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mov_b32 v52, 0
        v_mov_b32 v53, 0
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        v_mov_b32 v56, 0
        v_mov_b32 v57, 0
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        v_mov_b32 v60, 0
        v_mov_b32 v61, 0
        v_mov_b32 v62, 0
        v_mov_b32 v63, 0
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
        s_mov_b32 s23, 0
.Lf16_step:
        global_load_dwordx4 v[4:7], v2, s[6:7]
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:16
        s_wait_loadcnt 0x0
        v_cvt_f32_f16 v12, v4
        v_lshrrev_b32 v4, 16, v4
        v_cvt_f32_f16 v13, v4
        v_cvt_f32_f16 v14, v5
        v_lshrrev_b32 v5, 16, v5
        v_cvt_f32_f16 v15, v5
        v_cvt_f32_f16 v16, v6
        v_lshrrev_b32 v6, 16, v6
        v_cvt_f32_f16 v17, v6
        v_cvt_f32_f16 v18, v7
        v_lshrrev_b32 v7, 16, v7
        v_cvt_f32_f16 v19, v7
        v_cvt_f32_f16 v20, v8
        v_lshrrev_b32 v8, 16, v8
        v_cvt_f32_f16 v21, v8
        v_cvt_f32_f16 v22, v9
        v_lshrrev_b32 v9, 16, v9
        v_cvt_f32_f16 v23, v9
        v_cvt_f32_f16 v24, v10
        v_lshrrev_b32 v10, 16, v10
        v_cvt_f32_f16 v25, v10
        v_cvt_f32_f16 v26, v11
        v_lshrrev_b32 v11, 16, v11
        v_cvt_f32_f16 v27, v11
        s_mul_i32 s29, s24, s15
        s_lshl_b32 s30, s23, 4
        s_add_u32 s29, s29, s30
        s_lshl_b32 s29, s29, 2
        s_load_dwordx16 s[36:51], s[8:9], s29
        s_wait_kmcnt 0x0
        v_mul_f32 v92, s36, v12
        v_add_f32 v28, v28, v92
        v_mul_f32 v92, s37, v13
        v_add_f32 v29, v29, v92
        v_mul_f32 v92, s38, v14
        v_add_f32 v30, v30, v92
        v_mul_f32 v92, s39, v15
        v_add_f32 v31, v31, v92
        v_mul_f32 v92, s40, v16
        v_add_f32 v32, v32, v92
        v_mul_f32 v92, s41, v17
        v_add_f32 v33, v33, v92
        v_mul_f32 v92, s42, v18
        v_add_f32 v34, v34, v92
        v_mul_f32 v92, s43, v19
        v_add_f32 v35, v35, v92
        v_mul_f32 v92, s44, v20
        v_add_f32 v36, v36, v92
        v_mul_f32 v92, s45, v21
        v_add_f32 v37, v37, v92
        v_mul_f32 v92, s46, v22
        v_add_f32 v38, v38, v92
        v_mul_f32 v92, s47, v23
        v_add_f32 v39, v39, v92
        v_mul_f32 v92, s48, v24
        v_add_f32 v40, v40, v92
        v_mul_f32 v92, s49, v25
        v_add_f32 v41, v41, v92
        v_mul_f32 v92, s50, v26
        v_add_f32 v42, v42, v92
        v_mul_f32 v92, s51, v27
        v_add_f32 v43, v43, v92
        s_mul_i32 s29, s25, s15
        s_lshl_b32 s30, s23, 4
        s_add_u32 s29, s29, s30
        s_lshl_b32 s29, s29, 2
        s_load_dwordx16 s[36:51], s[8:9], s29
        s_wait_kmcnt 0x0
        v_mul_f32 v92, s36, v12
        v_add_f32 v44, v44, v92
        v_mul_f32 v92, s37, v13
        v_add_f32 v45, v45, v92
        v_mul_f32 v92, s38, v14
        v_add_f32 v46, v46, v92
        v_mul_f32 v92, s39, v15
        v_add_f32 v47, v47, v92
        v_mul_f32 v92, s40, v16
        v_add_f32 v48, v48, v92
        v_mul_f32 v92, s41, v17
        v_add_f32 v49, v49, v92
        v_mul_f32 v92, s42, v18
        v_add_f32 v50, v50, v92
        v_mul_f32 v92, s43, v19
        v_add_f32 v51, v51, v92
        v_mul_f32 v92, s44, v20
        v_add_f32 v52, v52, v92
        v_mul_f32 v92, s45, v21
        v_add_f32 v53, v53, v92
        v_mul_f32 v92, s46, v22
        v_add_f32 v54, v54, v92
        v_mul_f32 v92, s47, v23
        v_add_f32 v55, v55, v92
        v_mul_f32 v92, s48, v24
        v_add_f32 v56, v56, v92
        v_mul_f32 v92, s49, v25
        v_add_f32 v57, v57, v92
        v_mul_f32 v92, s50, v26
        v_add_f32 v58, v58, v92
        v_mul_f32 v92, s51, v27
        v_add_f32 v59, v59, v92
        s_mul_i32 s29, s26, s15
        s_lshl_b32 s30, s23, 4
        s_add_u32 s29, s29, s30
        s_lshl_b32 s29, s29, 2
        s_load_dwordx16 s[36:51], s[8:9], s29
        s_wait_kmcnt 0x0
        v_mul_f32 v92, s36, v12
        v_add_f32 v60, v60, v92
        v_mul_f32 v92, s37, v13
        v_add_f32 v61, v61, v92
        v_mul_f32 v92, s38, v14
        v_add_f32 v62, v62, v92
        v_mul_f32 v92, s39, v15
        v_add_f32 v63, v63, v92
        v_mul_f32 v92, s40, v16
        v_add_f32 v64, v64, v92
        v_mul_f32 v92, s41, v17
        v_add_f32 v65, v65, v92
        v_mul_f32 v92, s42, v18
        v_add_f32 v66, v66, v92
        v_mul_f32 v92, s43, v19
        v_add_f32 v67, v67, v92
        v_mul_f32 v92, s44, v20
        v_add_f32 v68, v68, v92
        v_mul_f32 v92, s45, v21
        v_add_f32 v69, v69, v92
        v_mul_f32 v92, s46, v22
        v_add_f32 v70, v70, v92
        v_mul_f32 v92, s47, v23
        v_add_f32 v71, v71, v92
        v_mul_f32 v92, s48, v24
        v_add_f32 v72, v72, v92
        v_mul_f32 v92, s49, v25
        v_add_f32 v73, v73, v92
        v_mul_f32 v92, s50, v26
        v_add_f32 v74, v74, v92
        v_mul_f32 v92, s51, v27
        v_add_f32 v75, v75, v92
        s_mul_i32 s29, s27, s15
        s_lshl_b32 s30, s23, 4
        s_add_u32 s29, s29, s30
        s_lshl_b32 s29, s29, 2
        s_load_dwordx16 s[36:51], s[8:9], s29
        s_wait_kmcnt 0x0
        v_mul_f32 v92, s36, v12
        v_add_f32 v76, v76, v92
        v_mul_f32 v92, s37, v13
        v_add_f32 v77, v77, v92
        v_mul_f32 v92, s38, v14
        v_add_f32 v78, v78, v92
        v_mul_f32 v92, s39, v15
        v_add_f32 v79, v79, v92
        v_mul_f32 v92, s40, v16
        v_add_f32 v80, v80, v92
        v_mul_f32 v92, s41, v17
        v_add_f32 v81, v81, v92
        v_mul_f32 v92, s42, v18
        v_add_f32 v82, v82, v92
        v_mul_f32 v92, s43, v19
        v_add_f32 v83, v83, v92
        v_mul_f32 v92, s44, v20
        v_add_f32 v84, v84, v92
        v_mul_f32 v92, s45, v21
        v_add_f32 v85, v85, v92
        v_mul_f32 v92, s46, v22
        v_add_f32 v86, v86, v92
        v_mul_f32 v92, s47, v23
        v_add_f32 v87, v87, v92
        v_mul_f32 v92, s48, v24
        v_add_f32 v88, v88, v92
        v_mul_f32 v92, s49, v25
        v_add_f32 v89, v89, v92
        v_mul_f32 v92, s50, v26
        v_add_f32 v90, v90, v92
        v_mul_f32 v92, s51, v27
        v_add_f32 v91, v91, v92
        v_add_nc_u32 v2, 32, v2
        s_add_u32 s23, s23, 1
        s_cmp_lt_u32 s23, s22
        s_cbranch_scc1 .Lf16_step
        // the fixed tree of each token's sixteen
        v_add_f32 v28, v28, v36
        v_add_f32 v29, v29, v37
        v_add_f32 v30, v30, v38
        v_add_f32 v31, v31, v39
        v_add_f32 v32, v32, v40
        v_add_f32 v33, v33, v41
        v_add_f32 v34, v34, v42
        v_add_f32 v35, v35, v43
        v_add_f32 v28, v28, v32
        v_add_f32 v29, v29, v33
        v_add_f32 v30, v30, v34
        v_add_f32 v31, v31, v35
        v_add_f32 v28, v28, v30
        v_add_f32 v29, v29, v31
        v_add_f32 v96, v28, v29
        v_add_f32 v44, v44, v52
        v_add_f32 v45, v45, v53
        v_add_f32 v46, v46, v54
        v_add_f32 v47, v47, v55
        v_add_f32 v48, v48, v56
        v_add_f32 v49, v49, v57
        v_add_f32 v50, v50, v58
        v_add_f32 v51, v51, v59
        v_add_f32 v44, v44, v48
        v_add_f32 v45, v45, v49
        v_add_f32 v46, v46, v50
        v_add_f32 v47, v47, v51
        v_add_f32 v44, v44, v46
        v_add_f32 v45, v45, v47
        v_add_f32 v97, v44, v45
        v_add_f32 v60, v60, v68
        v_add_f32 v61, v61, v69
        v_add_f32 v62, v62, v70
        v_add_f32 v63, v63, v71
        v_add_f32 v64, v64, v72
        v_add_f32 v65, v65, v73
        v_add_f32 v66, v66, v74
        v_add_f32 v67, v67, v75
        v_add_f32 v60, v60, v64
        v_add_f32 v61, v61, v65
        v_add_f32 v62, v62, v66
        v_add_f32 v63, v63, v67
        v_add_f32 v60, v60, v62
        v_add_f32 v61, v61, v63
        v_add_f32 v98, v60, v61
        v_add_f32 v76, v76, v84
        v_add_f32 v77, v77, v85
        v_add_f32 v78, v78, v86
        v_add_f32 v79, v79, v87
        v_add_f32 v80, v80, v88
        v_add_f32 v81, v81, v89
        v_add_f32 v82, v82, v90
        v_add_f32 v83, v83, v91
        v_add_f32 v76, v76, v80
        v_add_f32 v77, v77, v81
        v_add_f32 v78, v78, v82
        v_add_f32 v79, v79, v83
        v_add_f32 v76, v76, v78
        v_add_f32 v77, v77, v79
        v_add_f32 v99, v76, v77
        // each stored token's sum at token · ldo + row
        s_add_u32 s28, s20, 0
        s_cmp_ge_u32 s28, s16
        s_cbranch_scc1 .Lp_end
        s_mul_i32 s28, s28, s17
        v_add_nc_u32 v3, s28, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v96, s[4:5]
        s_add_u32 s28, s20, 1
        s_cmp_ge_u32 s28, s16
        s_cbranch_scc1 .Lp_end
        s_mul_i32 s28, s28, s17
        v_add_nc_u32 v3, s28, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v97, s[4:5]
        s_add_u32 s28, s20, 2
        s_cmp_ge_u32 s28, s16
        s_cbranch_scc1 .Lp_end
        s_mul_i32 s28, s28, s17
        v_add_nc_u32 v3, s28, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v98, s[4:5]
        s_add_u32 s28, s20, 3
        s_cmp_ge_u32 s28, s16
        s_cbranch_scc1 .Lp_end
        s_mul_i32 s28, s28, s17
        v_add_nc_u32 v3, s28, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v99, s[4:5]
.Lp_end:
        s_endpgm
